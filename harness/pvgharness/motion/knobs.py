"""Parametric knobs over a HY motion clip: tempo, amplitude, phase alignment.

A bound pose prior is no longer a dead list of joint angles. It is a **baseline** (identity knobs, written by
``bind`` from one cached HY sample) plus a small set of knobs the host or the Coder can turn. Knob application
is pure resampling + rotation-domain scaling of the cached sample; it never calls HY, never re-renders and
never touches root path / yaw / timing (those stay the plan's).

  tempo.scale     r   source seconds consumed per world second (baseline r = 1). The clip's source window
                      becomes [src0, src0 + r*D], D = interval length, clipped to the available source.
                      r > 1 = faster (more action per second), r < 1 = slow motion.
                      OBSERVABLE: a feature at world time t_base with r = 1 moves to t0 + (t_base - t0)/r.
                      Checked by ``checks/motion_prior.prior_tempo_test`` on the actual trace.
  tempo.phases    piecewise rate over normalised interval fractions (charge slow / strike fast):
                      [{"from":0,"to":0.4,"scale":0.6},{"from":0.4,"to":1.0,"scale":1.4}].
  amplitude.scale a   every local joint rotation is scaled in the rotation domain about its rest orientation
                      (identity for local joints): R' = exp(a * log R). a = 0 -> rest pose, 1 -> as generated.
                      OBSERVABLE: the SO(3) angle from rest of every masked joint scales by a (exactly,
                      before the hinge guard). Checked by ``prior_amplitude_test``.
  amplitude.joints    per-joint override {joint: scale} merged over the global scale.
  align.at_s      T   put the clip's motion-energy peak at world time T (phase alignment / contact point).
                      OBSERVABLE: the trace's measured peak time equals T within tolerance.

The **hinge guard** keeps an amplitude knob from pushing a knee / elbow into a reversed bend: a hinge joint's
per-frame scale is clamped so the bad-side bend stays below REVERSAL_GUARD_DEG. Clamping is reported
(``clamped_frames``) and makes the amplitude test report ``unobservable`` instead of pass — a clamped
amplitude no longer scales linearly, so claiming pass would be a fake green.

Validation is strict: an unknown knob, an out-of-range value or an unknown joint raises KnobError and the
caller keeps the baseline. Nothing is silently clamped into something plausible.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

from .smplh import FPS_SRC, H_REF, load_npz, mat_euler, mat_quat, quat_mat, source_rotations
from .pose import euler_matrix
from .select import HINGES, HINGE_AXIS_DEG

SCHEMA = "pvg-pose-knobs/0.1"
VERSION = "pose-knobs/1"

TEMPO_RANGE = (0.25, 2.0)          # source seconds per world second
PHASE_SCALE_RANGE = (0.25, 2.0)
AMPLITUDE_RANGE = (0.0, 1.8)       # 0 = rest pose (straight limbs), 1 = as generated
REVERSAL_GUARD_DEG = 5.0           # hinge guard (select.py rejects a reversal at 10 deg)
PEAK_JOINTS = ("l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_hip", "r_hip", "l_knee", "r_knee")


class KnobError(ValueError):
    """A knob set the host must refuse (unknown field, out-of-range value, unknown joint)."""


def defaults() -> dict:
    return {"tempo": {"scale": 1.0}, "amplitude": {"scale": 1.0}, "align": {}}


def _num(v, lo, hi, what):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
        raise KnobError(f"{what}: not a finite number ({v!r})")
    v = float(v)
    if not lo <= v <= hi:
        raise KnobError(f"{what}: {v:g} outside [{lo:g}, {hi:g}]")
    return v


def normalize(raw, joints=()):
    """Fill defaults and validate. Raises KnobError on anything the host cannot honour exactly."""
    raw = raw or {}
    if not isinstance(raw, dict):
        raise KnobError("knobs must be an object")
    for key in raw:
        if key not in ("tempo", "amplitude", "align"):
            raise KnobError(f"unknown knob {key!r}")
    known = set(joints)
    out = defaults()

    tempo = raw.get("tempo") or {}
    if not isinstance(tempo, dict):
        raise KnobError("tempo must be an object")
    out["tempo"]["scale"] = _num(tempo.get("scale", 1.0), *TEMPO_RANGE, "tempo.scale")
    phases = tempo.get("phases")
    if phases:
        if not isinstance(phases, list) or not phases:
            raise KnobError("tempo.phases must be a non-empty list")
        prev, acc = 0.0, []
        for p in phases:
            if not isinstance(p, dict):
                raise KnobError("tempo.phases entries must be objects")
            a = _num(p.get("from", prev), 0.0, 1.0, "tempo.phases.from")
            b = _num(p.get("to", 1.0), 0.0, 1.0, "tempo.phases.to")
            if b <= a:
                raise KnobError(f"tempo.phases: empty phase [{a:g},{b:g}]")
            if abs(a - prev) > 1e-9:
                raise KnobError(f"tempo.phases: gap at {a:g} (expected {prev:g})")
            acc.append({"from": a, "to": b,
                        "scale": _num(p.get("scale", 1.0), *PHASE_SCALE_RANGE, "tempo.phases.scale")})
            prev = b
        if abs(prev - 1.0) > 1e-9:
            raise KnobError(f"tempo.phases must cover [0,1], ends at {prev:g}")
        out["tempo"]["phases"] = acc

    amp = raw.get("amplitude") or {}
    if not isinstance(amp, dict):
        raise KnobError("amplitude must be an object")
    out["amplitude"]["scale"] = _num(amp.get("scale", 1.0), *AMPLITUDE_RANGE, "amplitude.scale")
    per = amp.get("joints") or {}
    if per:
        if not isinstance(per, dict):
            raise KnobError("amplitude.joints must be an object")
        bad = [j for j in per if known and j not in known]
        if bad:
            raise KnobError(f"amplitude.joints: unknown joint(s) {sorted(bad)}")
        out["amplitude"]["joints"] = {j: _num(per[j], *AMPLITUDE_RANGE, f"amplitude.joints.{j}")
                                      for j in sorted(per)}

    align = raw.get("align") or {}
    if not isinstance(align, dict):
        raise KnobError("align must be an object")
    if "at_s" in align:
        out["align"]["at_s"] = _num(align["at_s"], 0.0, 1e4, "align.at_s")
    if "joints" in align:
        js = align["joints"]
        if not isinstance(js, list) or not js or (known and any(j not in known for j in js)):
            raise KnobError(f"align.joints must be a non-empty list of known joints, got {js!r}")
        out["align"]["joints"] = list(js)
    return out


def digest(knobs) -> str:
    return hashlib.sha256(json.dumps(normalize(knobs), sort_keys=True).encode()).hexdigest()[:10]


def identity(knobs) -> bool:
    return digest(knobs) == digest(defaults())


# --------------------------------------------------------------------------- SO(3) helpers
def _log(R):
    q = mat_quat(R)
    if q[0] < 0:
        q = -q
    n = float(np.linalg.norm(q[1:]))
    return q[1:] / n * 2 * math.atan2(n, q[0]) if n > 1e-12 else np.zeros(3)


def _exp(v):
    a = float(np.linalg.norm(v))
    if a < 1e-12:
        return np.eye(3)
    k = np.asarray(v, float) / a
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * (K @ K)


def _slerp(mats, t_out, t_in):
    q = np.stack([mat_quat(m) for m in mats])
    out = np.empty((len(t_out), 3, 3))
    for i, t in enumerate(t_out):
        j = max(0, min(int(np.searchsorted(t_in, t, side="right") - 1), len(t_in) - 2))
        u = min(max((t - t_in[j]) / (t_in[j + 1] - t_in[j]), 0.0), 1.0)
        a, b = q[j], q[j + 1]
        d = float(np.dot(a, b))
        if d < 0:
            b, d = -b, -d
        if d > 0.9995:
            qq = a + u * (b - a)
        else:
            th = math.acos(d)
            qq = (math.sin((1 - u) * th) * a + math.sin(u * th) * b) / math.sin(th)
        out[i] = quat_mat(qq / np.linalg.norm(qq))
    return out


def _euler_curve(times, mats):
    E = np.asarray([mat_euler(m) for m in mats])
    E = np.degrees(np.unwrap(np.radians(E), axis=0))     # the DSL lerps Euler: no +-180 flips between keys
    return {"keys": [{"t": float(t), "value": [round(float(v), 4) for v in e]} for t, e in zip(times, E)],
            "interpolation": "linear"}


def frame_times(t0, t1, fps):
    """World key times covering [t0, t1]: explicit t0, every frame time inside, explicit t1."""
    eps = 1e-9
    times = [f / fps for f in range(int(math.ceil(t0 * fps - eps)), int(math.ceil(t1 * fps - eps)))]
    if not times or times[0] - t0 > eps:
        times.insert(0, t0)
    if t1 - times[-1] > eps:
        times.append(t1)
    return times


# --------------------------------------------------------------------------- time warp
def _rate(knobs):
    phases = knobs.get("tempo", {}).get("phases")
    if phases:
        def rate(u):
            for p in phases:
                if u <= p["to"]:
                    return p["scale"]
            return phases[-1]["scale"]
        return rate
    s = knobs["tempo"]["scale"]
    return lambda u: s


WARP_GRID = 401


def warp_curve(knobs, D, avail_s):
    """-> (u_grid, v_norm, rbar, L, clipped). v_norm(u) = normalised source position, L = source seconds."""
    rate = _rate(knobs)
    grid = np.linspace(0.0, 1.0, WARP_GRID)
    r = np.array([rate(u) for u in grid])
    du = grid[1] - grid[0]
    cum = np.concatenate([[0.0], np.cumsum((r[1:] + r[:-1]) * 0.5 * du)])
    rbar = float(cum[-1])
    v = cum / rbar if rbar > 1e-12 else grid
    L = min(rbar * D, float(avail_s))
    return grid, v, rbar, L, bool(rbar * D > float(avail_s) + 1e-9)


def source_times(knobs, times, t0, t1, avail_s, src0=0.0):
    grid, v, rbar, L, clipped = warp_curve(knobs, float(t1 - t0), avail_s)
    u = np.clip((np.asarray(times, float) - t0) / float(t1 - t0), 0.0, 1.0)
    src = src0 + np.interp(u, grid, v) * L
    return src, {"source_rate_mean": round(rbar, 6), "source_seconds": round(L, 6),
                 "tempo_clipped": clipped, "src0_s": round(float(src0), 6)}


# --------------------------------------------------------------------------- source clip
class Source:
    """One cached HY sample: per-joint CWM local rotations on the SOURCE grid (no resampling)."""

    def __init__(self, npz_path, height=H_REF, kind="humanoid"):
        poses, trans = load_npz(npz_path)
        self.kind = kind
        self.t_src, self.rot, self.root_pos, self.root_rot = source_rotations(poses, trans, height, kind)
        self.avail_s = float(self.t_src[-1])
        self._cum = None
        self.npz = str(npz_path)

    def local(self, joint, src_times):
        return _slerp(self.rot[joint], np.clip(src_times, 0.0, self.avail_s), self.t_src)

    def energy_cum(self, joints=PEAK_JOINTS):
        """(energy per source frame, cumulative) over the whole source grid (computed once, cached)."""
        if self._cum is None:
            js = [j for j in joints if j in self.rot]
            if not js:
                return None, None
            T = len(self.t_src)
            energy = np.zeros(T)
            for j in js:
                ms = self.rot[j]
                step = np.array([float(np.linalg.norm(_log(ms[i - 1].T @ ms[i]))) if i else 0.0 for i in range(T)])
                energy += np.degrees(step)
            self._cum = (energy, np.cumsum(energy))
        return self._cum

    def energy_mark(self, joints=PEAK_JOINTS):
        """A warp-affine phase mark: the source time at which the cumulative motion energy reaches an
        ABSOLUTE threshold (half the energy of the source's first half second).

        Why not the argmax or a centroid: both depend on how much of the clip the window consumes, so they
        move on their own when ``tempo.scale`` changes the window length. An absolute energy threshold is a
        property of the source alone: the world time that reaches it is exactly ``t0 + s_mark / r`` for a
        uniform tempo, which is the law ``prior_tempo_test`` checks on the rendered trace."""
        js = [j for j in joints if j in self.rot]
        if not js:
            return None
        T = len(self.t_src)
        energy = np.zeros(T)
        per = {}
        for j in js:
            ms = self.rot[j]
            step = np.array([float(np.linalg.norm(_log(ms[i - 1].T @ ms[i]))) if i else 0.0 for i in range(T)])
            energy += np.degrees(step)
            per[j] = round(float(np.degrees(max(float(np.linalg.norm(_log(m))) for m in ms))), 3)
        cum = np.cumsum(energy)
        half = max(2, int(round(0.5 * FPS_SRC)))
        thresh = 0.5 * float(cum[min(half, T - 1)])
        if thresh <= 1e-12:
            return None
        k = int(np.searchsorted(cum, thresh))
        if k >= T - 1:
            return None
        span = float(cum[k] - cum[k - 1]) if k else float(cum[k])
        u = (thresh - float(cum[k - 1])) / span if k and span > 1e-12 else 0.0
        s_mark = float(self.t_src[k - 1] + u / FPS_SRC) if k else 0.0
        return {"source_mark_s": round(s_mark, 6), "source_energy_mark_deg": round(thresh, 4),
                "per_joint_peak_deg": per}

    @staticmethod
    def energy_mark_time(times, mats_by_joint, thresh):
        """World time at which the cumulative energy of the given rotations reaches ``thresh`` (None if it
        never does inside the window)."""
        times = np.asarray(times, float)
        energy = np.zeros(len(times))
        for ms in mats_by_joint.values():
            step = np.array([float(np.linalg.norm(_log(ms[i - 1].T @ ms[i]))) if i else 0.0
                             for i in range(len(times))])
            energy += np.degrees(step)
        cum = np.cumsum(energy)
        if cum[-1] < thresh:
            return None
        k = int(np.searchsorted(cum, thresh))
        span = float(cum[k] - cum[k - 1]) if k else float(cum[k])
        u = (thresh - float(cum[k - 1])) / span if k and span > 1e-12 else 0.0
        return float(times[k - 1] + u * (times[k] - times[k - 1])) if k else float(times[0])


def _cum_inverse(cum, t_src, y):
    """Source time at which the cumulative energy reaches ``y`` (cum is monotone non-decreasing)."""
    if y <= cum[0]:
        return float(t_src[0])
    if y >= cum[-1]:
        return float(t_src[-1])
    k = int(np.searchsorted(cum, y))
    span = float(cum[k] - cum[k - 1])
    u = (y - float(cum[k - 1])) / span if span > 1e-12 else 0.0
    return float(t_src[k - 1] + u * (t_src[k] - t_src[k - 1]))


def predicted_mark(source: "Source", knobs: dict, t0: float, t1: float, avail_s: float, src0: float,
                   thresh: float):
    """World time of the energy mark for a given window start (None when the window never accumulates it)."""
    _, cum = source.energy_cum()
    if cum is None:
        return None
    D = float(t1 - t0)
    grid, v, rbar, L, _ = warp_curve(knobs, D, avail_s)
    if L <= 1e-9:
        return None
    s_hit = _cum_inverse(cum, source.t_src, float(np.interp(src0, source.t_src, cum)) + thresh)
    if s_hit >= src0 + L - 1e-9:
        return None
    u = float(np.interp((s_hit - src0) / L, v, grid))
    return t0 + u * D


def solve_align(source: "Source", knobs: dict, t0: float, t1: float, avail_s: float, target: float,
                thresh: float):
    """src0 that puts the energy mark on ``target``.

    The mark is "cumulative energy FROM THE WINDOW START reaches ``thresh``" -- not a fixed source position,
    because starting later (src0 > 0) only moves the mark earlier if the later part of the clip is more
    energetic. There is no closed form, so this searches the source grid for the window start whose predicted
    mark is closest to the beat, and reports the miss in SECONDS (clamped when it is over one frame) instead
    of quietly shipping a pose that misses it.
    -> (src0, clamped, |predicted - target| in seconds)."""
    D = float(t1 - t0)
    grid, v, rbar, L, _ = warp_curve(knobs, D, avail_s)
    if L <= 1e-9:
        return 0.0, True, None
    cand = np.linspace(0.0, max(0.0, float(avail_s) - L), 1025)
    marks = [predicted_mark(source, knobs, t0, t1, avail_s, float(s), thresh) for s in cand]
    errs = np.array([abs(m - target) if m is not None else float("inf") for m in marks])
    k = int(errs.argmin())
    if not np.isfinite(errs[k]):
        return 0.0, True, None
    best, err = float(cand[k]), float(errs[k])
    return round(best, 6), bool(err > 1.0 / 24.0), round(err, 5)


def amplitude_mats(mats, scale, joint):
    """Scale rotations about the rest orientation (identity) with a hinge guard on knees / elbows."""
    if abs(scale - 1.0) < 1e-12:
        return mats, 0
    out, clamped = np.empty_like(mats), 0
    hinge = HINGES.get(joint)
    for i, R in enumerate(mats):
        v = _log(R)
        a = scale
        if hinge:
            ang = float(np.linalg.norm(v))
            if ang > 1e-9 and abs(v[1]) / ang >= math.cos(math.radians(HINGE_AXIS_DEG)):
                bad = v[1] * hinge                     # > 0 = bending the wrong way
                if bad > 1e-9 and bad * a > math.radians(REVERSAL_GUARD_DEG):
                    a = min(a, math.radians(REVERSAL_GUARD_DEG) / bad)
                    clamped += 1
        out[i] = _exp(v * a)
    return out, clamped


def build(source: Source, interval, fps, knobs, joints, provenance=None, root_reference=None,
          base_peak=None, src0=None, align=None):
    """Cached sample + knobs -> (pose asset dict, report). Pure: no HY, no IO, no root authoring."""
    knobs = normalize(knobs, joints)
    t0, t1 = float(interval[0]), float(interval[1])
    D = t1 - t0
    avail = source.avail_s
    peak = base_peak or source.energy_mark()
    # src0 = where this motion's window starts inside the clip (its offset in the span the clip was generated
    # over). align may move it; the baseline (identity-knob) reference always uses the un-aligned offset.
    src0 = 0.0 if src0 is None else float(src0)
    src0 = min(max(src0, 0.0), max(0.0, avail - 0.05))
    base_src0 = src0
    align_clamped = False
    align_residual = None
    if align is not None and peak:
        src0, align_clamped, align_residual = solve_align(source, knobs, t0, t1, avail, float(align),
                                                          float(peak["source_energy_mark_deg"]))
    src0 = min(src0, max(0.0, avail - 0.05))
    times = frame_times(t0, t1, fps)
    src, warp_meta = source_times(knobs, times, t0, t1, avail, src0)
    amp_global = float(knobs["amplitude"]["scale"])
    per = knobs["amplitude"].get("joints") or {}
    curves, clamped_total, peaks, clamped_by_joint, built, base_peaks = {}, 0, {}, {}, {}, {}
    for j in joints:
        raw = source.local(j, src)
        base_peaks[j] = round(float(np.degrees(max(float(np.linalg.norm(_log(m))) for m in raw))), 3)
        ms, cl = amplitude_mats(raw, float(per.get(j, amp_global)), j)
        clamped_total += cl
        if cl:
            clamped_by_joint[j] = cl
        built[j] = ms
        curves[j] = _euler_curve(times, ms)
        ang = np.array([float(np.linalg.norm(_log(m))) for m in ms])
        peaks[j] = {"peak_deg": round(float(np.degrees(ang.max())), 3),
                    "peak_time_s": round(float(times[int(ang.argmax())]), 4)}
    base_peak_world = None
    if peak:                  # numeric prediction: the same procedure (and joints) the trace measurement uses
        base_peak_world = Source.energy_mark_time(times, {j: built[j] for j in PEAK_JOINTS if j in built},
                                                  float(peak["source_energy_mark_deg"]))
    r1_peak_world = None      # where the mark sits with identity knobs at this window's own offset (tempo reference;
    if peak:                  # may lie past t1 - with r > 1 the window then reaches it)
        _, cum = source.energy_cum()
        if cum is not None:
            y = float(np.interp(base_src0, source.t_src, cum)) + float(peak["source_energy_mark_deg"])
            if y < float(cum[-1]):
                r1_peak_world = round(t0 + _cum_inverse(cum, source.t_src, y) - base_src0, 4)
    asset = {
        "schema": "pvg-pose-asset/0.1", "rig": "humanoid", "coordinates": "cwm_local_xyz_deg", "fps": fps,
        "interval_s": [t0, t1], "time_base": "world_seconds", "local_rotations": curves,
        "root_reference": root_reference or {
            "note": "HY native root; NOT consumed (root_policy=plan_override, the IR root path/yaw render)"},
        "parametric": {"schema": SCHEMA, "version": VERSION, "knobs": knobs, "knob_digest": digest(knobs),
                       "source": {"npz": source.npz, "available_s": round(avail, 6),
                                  "src0_s": round(src0, 6), "base_src0_s": round(base_src0, 6)},
                       "warp": warp_meta, "align_at_s": align, "align_clamped": align_clamped,
                       "align_residual": align_residual, "peak": peaks,
                       "baseline_centroid": peak, "baseline_window_peak_deg": base_peaks,
                       "baseline_mark_world_s": r1_peak_world,
                       "predicted_mark_world_s": base_peak_world, "energy_mark_deg": (peak or {}).get("source_energy_mark_deg"),
                       "clamped_frames": int(clamped_total), "clamped_by_joint": clamped_by_joint,
                       "fps_src": FPS_SRC},
        "provenance": dict(provenance or {}),
    }
    report = {"knobs": knobs, "knob_digest": digest(knobs), "identity": identity(knobs), "warp": warp_meta,
              "src0_s": round(src0, 6), "align_clamped": align_clamped, "align_residual": align_residual,
              "align_unavailable": bool(align is not None and not peak),
              "clamped_frames": int(clamped_total), "clamped_by_joint": clamped_by_joint, "peak": peaks,
              "baseline_mark_world_s": r1_peak_world, "predicted_mark_world_s": base_peak_world,
              "frames": len(times)}
    return asset, report


def bytes_of(asset: dict) -> bytes:
    return json.dumps(asset, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def rebake(asset: dict, knobs) -> tuple:
    """Apply knobs to an asset produced by ``build`` (reloads the cached sample it names)."""
    par = asset.get("parametric") or {}
    src = par.get("source") or {}
    if not src.get("npz"):
        raise KnobError("asset has no parametric.source.npz: knobs cannot be applied")
    source = Source(src["npz"])
    return build(source, asset["interval_s"], asset["fps"], knobs, list(asset["local_rotations"]),
                 provenance=asset.get("provenance"), root_reference=asset.get("root_reference"),
                 base_peak=par.get("baseline_centroid"), src0=src.get("base_src0_s", src.get("src0_s")), align=(knobs or {}).get("align", {}).get("at_s")
                 if isinstance(knobs, dict) else None)


# --------------------------------------------------------------------------- the Coder-editable knob file
KNOBS_FILE = "pose_knobs.json"
NOTE = ("Turn these knobs and the harness re-bakes shot_code/ir_plan.json before the next dry_run. "
        "Root path, yaw, timing, camera and set dressing stay the plan's - they are not knobs.")


def knobs_path(p):
    return p.code_dir / KNOBS_FILE


def write_defaults(p, catalog_entries) -> bool:
    """Seed shot_code/pose_knobs.json with the host's current knobs (once; a Coder's edits are kept)."""
    path = knobs_path(p)
    if path.exists() or not catalog_entries:
        return False
    data = {"schema": SCHEMA, "note": NOTE,
            "ranges": {"tempo.scale": list(TEMPO_RANGE), "tempo.phases[].scale": list(PHASE_SCALE_RANGE),
                       "amplitude.scale": list(AMPLITUDE_RANGE), "align.at_s": "inside the motion's interval"},
            "motions": {e["motion_id"]: (e.get("knobs") or defaults()) for e in catalog_entries}}
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    return True


def rebake_production(p, log=None) -> dict:
    """Re-apply shot_code/pose_knobs.json: new effective assets, updated IR + catalog, re-seeded ir_plan.json.

    Never calls HY (the cached sample the asset names is re-sampled) and never changes roots. A knob the host
    cannot honour exactly is rejected (logged, baseline kept) - it is never clamped into something plausible.
    """
    out = {"applied": {}, "rejected": {}, "changed": False, "skipped": "no bound prior"}
    cat_path = p.ir_dir / "hy_motion" / "catalog.json"
    if not cat_path.is_file() or not p.ir_path.exists():
        return out
    try:
        catalog = json.loads(cat_path.read_text())
        ir = json.loads(p.ir_path.read_text())
        requested = json.loads(knobs_path(p).read_text()) if knobs_path(p).exists() else {}
    except (OSError, ValueError) as exc:
        out["skipped"] = f"unreadable: {type(exc).__name__}: {exc}"
        return out
    entries = catalog.get("entries") or []
    if not entries:
        return out
    out["skipped"] = None
    motions = {m["id"]: m for m in ir.get("motions", [])}
    by_motion = {e["motion_id"]: e for e in entries}
    for mid, raw in (requested.get("motions") or {}).items():
        e = by_motion.get(mid)
        m = motions.get(mid)
        if e is None or m is None or not m.get("pose_source"):
            out["rejected"][mid] = "unknown_or_unbound_motion"
            continue
        current = Path(m["pose_source"]["asset"])
        try:
            base = json.loads(current.read_text())
            want = normalize(raw, list(base.get("local_rotations", {})))
        except (OSError, ValueError) as exc:
            out["rejected"][mid] = f"{type(exc).__name__}: {exc}"
            continue
        except KnobError as exc:
            out["rejected"][mid] = str(exc)
            continue
        if (base.get("parametric") or {}).get("knob_digest") == digest(want):
            continue
        try:
            asset, rep = rebake(base, want)
        except (KnobError, ValueError, OSError) as exc:
            out["rejected"][mid] = f"rebake_failed: {exc}"
            continue
        data = bytes_of(asset)
        sha = hashlib.sha256(data).hexdigest()
        path = current.with_name(f"{mid}.{sha[:16]}.json")
        tmp = path.with_name(f".{path.name}.tmp")
        tmp.write_bytes(data)
        os.replace(tmp, path)
        m["pose_source"] = {"asset": str(path.resolve()), "hash": sha, "root_policy": "plan_override"}
        e.update(asset=m["pose_source"]["asset"], hash=sha, knobs=rep["knobs"], knob_digest=rep["knob_digest"])
        out["applied"][mid] = {"knobs": rep["knobs"], "warp": rep["warp"], "src0_s": rep["src0_s"],
                               "clamped_frames": rep["clamped_frames"],
                               "align_clamped": rep["align_clamped"], "hash": sha[:16]}
        out["changed"] = True
    if not out["changed"]:
        return out
    cat_path.write_text(json.dumps(catalog, indent=2, ensure_ascii=False))
    p.ir_path.write_text(json.dumps(ir, indent=2, ensure_ascii=False))
    try:
        from ..ir.skeleton import seed

        seed(p.ir_path, p.code_dir)
        out["replanned"] = True
    except (ValueError, KeyError, OSError, TypeError) as exc:      # a plan that will not lower must not stop the round
        out["replanned"] = f"failed: {type(exc).__name__}: {exc}"
    if log:
        log("hy knobs", applied=sorted(out["applied"]), rejected=out["rejected"])
    return out


# --------------------------------------------------------------------------- measurement on the actual trace
def trace_energy_mark(trace, actor_id, frames, joints=PEAK_JOINTS, fps=24.0, thresh=None):
    """(energy-mark time in s, {joint: peak SO(3) deg from rest}) measured on the render trace.

    The mark is the world time at which the cumulative motion energy of the masked joints reaches the
    absolute threshold the asset recorded (``parametric.energy_mark_deg``) -- a property of the source, not
    of the window, so a uniform tempo of r must move it to ``t0 + (t_base - t0)/r`` and ``align.at_s`` must
    put it on the beat. (None, {}) when the trace carries no joint rotations for that actor."""
    from ..render.scene_dsl.trace_map import JOINT_MAP, JOINT_PARENTS

    if not trace.actors.get(actor_id, {}).get("joint_quat"):
        return None, {}
    mats = {}
    for j in joints:
        if j not in JOINT_MAP or JOINT_PARENTS.get(j) is None:
            continue
        try:
            mats[j] = trace.joint_local_rotations(actor_id, JOINT_MAP[j], JOINT_MAP[JOINT_PARENTS[j]], frames)
        except (KeyError, ValueError, IndexError, TypeError):
            return None, {}
    if not mats:
        return None, {}
    per = {j: round(float(np.degrees(max(float(np.linalg.norm(_log(m))) for m in ms))), 3)
           for j, ms in mats.items()}
    if thresh is None:
        return None, per
    return Source.energy_mark_time([f / fps for f in frames], mats, float(thresh)), per
