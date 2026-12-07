"""Planning-level kinematics of a ControlIR: measurements for the Planner + the repairs it may call.

The Coder's dry runs kept bouncing plans back to the Planner for numbers the host can fix without an LLM:
a root that speeds up / stalls between its keys (peak 2.38 m/s, 1.10 m/s at a corner), a camera that whips
(167 deg/s) and a person out of the frame. ``measure`` finds them on the plan itself (no render); ``fix``
repairs what it can:

* root pace   - re-time the root-path keys inside the segment so moving stretches share one pace (holds keep
                their duration, the endpoints keep their times; yaw / phase keys follow the same time warp);
* camera whip - low-pass the camera's position / look-at per frame inside each shot until the turn rate is
                under the limit (the cut frames are never smoothed across);
* framing     - pull the camera back along its view line (one factor per camera, <= 1.6x) until every person
                the shot lists as visible is mostly in frame.

The Planner owns these decisions: ``check_plan`` reports every finding of ``measure`` as its to-do, and the
Planner fixes it (the arithmetic repairs below are its tools: ``even_root_pace`` / ``smooth_camera`` /
``pull_back_camera``, each reporting before / after), edits the keys itself, or declares the finding intended (a
sprint start, a whip pan, an entrance). The host never rewrites the plan on its own unless the legacy
``[plan_assist].fixer`` is switched on (``fix`` after every planning session; default off).
All thresholds are planning-level measurements (the proxy plans the video), not decisions.
"""
from __future__ import annotations

import copy
from typing import List, Tuple

import numpy as np

from .compiler import _in_view, _planned_trace, camera_matrix, entity_position, plan_check, resolve
from .model import sample

SWITCHES = ("fixer", "kinematics_check", "numeric_conflicts")


DEFAULTS = {"fixer": False, "kinematics_check": True, "numeric_conflicts": True}


def plan_assist(name: str) -> bool:
    """[plan_assist].<name> (PVG_PLAN_<NAME>). fixer (the host rewriting the plan by itself) is off by default:
    the Planner repairs with the tools; kinematics_check / numeric_conflicts are on."""
    from .. import config

    if name not in SWITCHES:
        raise KeyError(name)
    return bool(config.setting("plan_assist", name, DEFAULTS[name], f"PVG_PLAN_{name.upper()}"))

PACE_HI = 1.35            # a moving stretch faster than 1.35x the segment's moving pace is a spike ...
PACE_LO = 0.65            # ... slower than 0.65x is a stall (holds - no displacement - are not stretches)
PACE_MIN_MEAN = 0.3       # m/s: slower segments are shuffles / adjustments, not paced travel
HOLD_M = 1e-3
CAM_MAX_DEG_S = 150.0     # = checks/camera.py assert_smooth's default
CAM_MAX_SMOOTH_S = 1.0    # widest moving average tried (seconds)
CAM_POP_S = 0.5           # legacy fixer only: it smooths runs over the limit for < 0.5 s (the Planner decides now)
FRAME_OUT_FRAC = 0.25     # a person out of frame on > 25% of the shot's frames is a finding (entrances are fine)
FRAME_BLOCK_FRAC = 0.5    # ... on > 50% it blocks the plan gate when the host cannot fix it
FRAME_MIN_FRAC = 0.5      # a person is "in frame" when >= half its sample points project inside
PULLBACK_MAX = 1.6
BODY = ((0.0, 0.0), (0.0, 0.28), (0.0, 0.53), (0.0, 0.72), (0.0, 0.93), (0.2, 0.8), (-0.2, 0.8))  # (lateral, h)


def _d(ir) -> dict:
    return ir.to_dict() if hasattr(ir, "to_dict") else copy.deepcopy(ir)


# ------------------------------------------------------------------ measure
def _pace(m) -> dict | None:
    rp = m["root_path"]
    if rp.get("interpolation", "linear") != "linear":
        return None
    t0, t1 = m["interval"]
    ks = [k for k in rp["keys"] if t0 - 1e-9 <= k["t"] <= t1 + 1e-9]
    if len(ks) < 3:
        return None
    P = np.asarray([k["value"] for k in ks], float)[:, :2]
    dt = np.diff([k["t"] for k in ks])
    dist = np.linalg.norm(np.diff(P, axis=0), axis=1)
    mov = (dist > HOLD_M) & (dt > 1e-6)
    if mov.sum() < 2:
        return None
    mean = float(dist[mov].sum() / dt[mov].sum())
    if mean < PACE_MIN_MEAN:
        return None
    v = dist[mov] / dt[mov]
    return {"mean": round(mean, 3), "max": round(float(v.max()), 3), "min": round(float(v.min()), 3)}


def _cam_runs(ir, cam_id) -> List[List[int]]:
    """Contiguous frame runs the camera films (its shots; a camera without shots: its interval)."""
    frames = []
    shots = [s for s in ir.shots if s["camera_id"] == cam_id]
    if shots:
        for s in shots:
            a, b = s["output_interval"]
            frames.append(list(range(int(round(a * ir.fps)), min(int(round(b * ir.fps)), ir.nframes))))
    else:
        a, b = ir.get("cameras", cam_id)["interval"]
        frames.append(list(range(int(round(a * ir.fps)), min(int(round(b * ir.fps)), ir.nframes))))
    return [f for f in frames if len(f) >= 3]


def _turn_rate(ir, cam, frames) -> np.ndarray:
    F = np.asarray([-camera_matrix(ir, cam, f / ir.fps)[:3, 2] for f in frames])
    c = np.clip(np.sum(F[1:] * F[:-1], axis=1), -1, 1)
    return np.degrees(np.arccos(c)) * ir.fps


def _frame_frac(ir, tr, cam_id, ent, t) -> float:
    h = float(ent.get("height") or 1.75)
    p = entity_position(ir, ent["id"], t)
    yaw = np.radians(float(sample(_orient(ir, ent["id"], t), t)) if _orient(ir, ent["id"], t) else 0.0)
    side = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
    pts = [p + side * a + np.array([0, 0, z * h]) for a, z in BODY]
    return sum(_in_view(tr.project(cam_id, q, t)) for q in pts) / len(pts)


def _orient(ir, eid, t):
    for m in ir.motions:
        if m["actor_id"] == eid and m["interval"][0] - 1e-9 <= t <= m["interval"][1] + 1e-9:
            return m["root_orientation"]
    return None


def _framing(ir, cam_id, tr=None, step=3) -> list:
    tr = tr or _planned_trace(ir)
    out = []
    for s in (s for s in ir.shots if s["camera_id"] == cam_id):
        people = [e for e in ir.entities if e["id"] in (s.get("visible_entities") or []) and e["category"] == "person"]
        a, b = s["output_interval"]
        for e in people:
            fr = range(int(round(a * ir.fps)), min(int(round(b * ir.fps)), ir.nframes), step)
            fracs = [(f, _frame_frac(ir, tr, cam_id, e, f / ir.fps)) for f in fr]
            bad = [(f, x) for f, x in fracs if x < FRAME_MIN_FRAC]
            if fracs and len(bad) > FRAME_OUT_FRAC * len(fracs):
                f, x = min(bad, key=lambda y: y[1])
                out.append({"shot": s["id"], "entity": e["id"], "frames_out": len(bad), "frames": len(fracs),
                            "worst_t": round(f / ir.fps, 2), "worst_frac": round(x, 2)})
    return out


def measure(ir) -> List[dict]:
    """Planning-level kinematic findings of a plan (empty = clean)."""
    ir = resolve(_d(ir))
    found = []
    for m in ir.motions:
        p = _pace(m)
        if p and (p["max"] > PACE_HI * p["mean"] or p["min"] < PACE_LO * p["mean"]):
            found.append({"id": f"kinematics:pace:{m['id']}", "kind": "pace", "block": True, "target": m["id"],
                          "measured": p,
                          "message": f"root pace uneven: {p['min']:.2f}-{p['max']:.2f} m/s around a {p['mean']:.2f} "
                                     f"m/s segment pace (spike > {PACE_HI}x / stall < {PACE_LO}x)"})
    tr = _planned_trace(ir)
    for cam in ir.cameras:
        for run in _cam_runs(ir, cam["id"]):
            w = _turn_rate(ir, cam, run)
            if w.size and float(w.max()) > CAM_MAX_DEG_S:
                i = int(np.argmax(w))
                over = np.flatnonzero(w > CAM_MAX_DEG_S)
                t_a, t_b = run[int(over[0])] / ir.fps, (run[int(over[-1])] + 1) / ir.fps
                over_s = len(over) / ir.fps
                found.append({"id": f"kinematics:camera_turn:{cam['id']}@{run[0]}", "kind": "camera_turn", "block": True,
                              "target": cam["id"], "measured": round(float(w[i]), 1),
                              "window_s": [round(t_a, 3), round(t_b, 3)], "over_s": round(over_s, 3),
                              "message": f"{cam['id']} turns {w[i]:.0f} deg/s at t={run[i] / ir.fps:.2f}s, over "
                                         f"{CAM_MAX_DEG_S:g} deg/s for {over_s:.2f}s in [{t_a:.2f},{t_b:.2f})"})
        for row in _framing(ir, cam["id"], tr):
            found.append({"id": f"kinematics:framing:{row['shot']}:{row['entity']}", "kind": "framing",
                          "block": row["frames_out"] > FRAME_BLOCK_FRAC * row["frames"],
                          "target": cam["id"], "measured": row,
                          "message": f"{row['entity']} mostly out of frame in {row['shot']} on {row['frames_out']}/"
                                     f"{row['frames']} sampled frames (worst {row['worst_frac']:.0%} visible at "
                                     f"t={row['worst_t']}s)"})
    return found


# ------------------------------------------------------------------ fix
def _retime(m) -> bool:
    t0, t1 = m["interval"]
    keys = m["root_path"]["keys"]
    idx = [i for i, k in enumerate(keys) if t0 - 1e-9 <= k["t"] <= t1 + 1e-9]
    ts = np.asarray([keys[i]["t"] for i in idx], float)
    P = np.asarray([keys[i]["value"] for i in idx], float)[:, :2]
    dt, dist = np.diff(ts), np.linalg.norm(np.diff(P, axis=0), axis=1)
    hold = dist <= HOLD_M
    free = float(dt[~hold].sum())
    if free <= 1e-6 or dist[~hold].sum() <= 0:
        return False
    new_dt = np.where(hold, dt, dist / dist[~hold].sum() * free)
    nts = np.concatenate([[ts[0]], ts[0] + np.cumsum(new_dt)])
    nts[-1] = ts[-1]

    def warp(t):
        return float(np.interp(t, ts, nts)) if ts[0] - 1e-9 <= t <= ts[-1] + 1e-9 else t

    for i, t in zip(idx, nts):
        keys[i]["t"] = round(float(t), 6)
    for fld in ("root_orientation", "phase"):
        for k in m[fld]["keys"]:
            k["t"] = round(warp(k["t"]), 6)
    return True


def _smooth_camera(d, ir, cam_id, limit: float = CAM_MAX_DEG_S, window=None, pops_only: bool = True) -> bool:
    """Low-pass the camera's position / look-at per frame over its runs that turn faster than ``limit``
    (``window`` = (t0, t1): only frames inside it; pops_only: legacy fixer, runs over the limit < CAM_POP_S)."""
    cam_d = next(c for c in d["cameras"] if c["id"] == cam_id)
    cam = ir.get("cameras", cam_id)
    ext = cam_d["extrinsics"]
    if "position" not in ext or "look_at" not in ext:
        return False
    a, b = cam["interval"]
    frames = list(range(int(round(a * ir.fps)), min(int(round(b * ir.fps)) + 1, ir.nframes + 1)))
    P = {f: np.asarray(sample(ext["position"], f / ir.fps), float) for f in frames}
    L = {f: np.asarray(sample(ext["look_at"], f / ir.fps), float) for f in frames}
    changed = False
    for run in _cam_runs(ir, cam_id):
        if window is not None:
            run = [f for f in run if window[0] * ir.fps - 1e-6 <= f < window[1] * ir.fps - 1e-6]
            if len(run) < 3:
                continue
        w0 = _turn_rate(ir, cam, run)
        if float(w0.max()) <= limit or (pops_only and (w0 > limit).sum() / ir.fps >= CAM_POP_S):
            continue
        best = None
        for w in range(3, int(CAM_MAX_SMOOTH_S * ir.fps) + 2, 2):
            k = np.ones(w) / w
            pad = w // 2
            for src, dst_key in ((P, "p"), (L, "l")):
                arr = np.asarray([src[f] for f in run])
                sm = np.stack([np.convolve(np.pad(arr[:, j], pad, mode="edge"), k, mode="valid") for j in range(3)], 1)
                if dst_key == "p":
                    sp = sm
                else:
                    sl = sm
            F = sl - sp
            F /= np.maximum(np.linalg.norm(F, axis=1, keepdims=True), 1e-9)
            rate = np.degrees(np.arccos(np.clip(np.sum(F[1:] * F[:-1], axis=1), -1, 1))) * ir.fps
            if float(rate.max()) <= limit * 0.95:
                best = (sp, sl)
                break
        if best is None:                 # smoothing cannot tame it: a fast move, not a pop - leave it alone
            continue
        for f, p_, l_ in zip(run, *best):
            P[f], L[f] = p_, l_
        changed = True
    if changed:
        ext["position"] = {"keys": [{"t": round(f / ir.fps, 6), "value": [round(float(x), 4) for x in P[f]]}
                                    for f in frames], "interpolation": "linear"}
        ext["look_at"] = {"keys": [{"t": round(f / ir.fps, 6), "value": [round(float(x), 4) for x in L[f]]}
                                   for f in frames], "interpolation": "linear"}
    return changed


def _pull_back(d, cam_id) -> bool:
    ir = resolve(d)
    if not _framing(ir, cam_id):
        return False
    base = copy.deepcopy(next(c for c in d["cameras"] if c["id"] == cam_id)["extrinsics"])
    if "position" not in base or "look_at" not in base:
        return False
    best = (len(_framing(ir, cam_id)), 1.0)
    for f in np.arange(1.1, PULLBACK_MAX + 1e-9, 0.1):
        ext = next(c for c in d["cameras"] if c["id"] == cam_id)["extrinsics"]
        ext["position"] = copy.deepcopy(base["position"])
        for k in ext["position"]["keys"]:
            la = np.asarray(sample(base["look_at"], k["t"]), float)
            k["value"] = [round(float(x), 4) for x in la + (np.asarray(k["value"], float) - la) * f]
        n = len(_framing(resolve(d), cam_id))
        if n < best[0]:
            best = (n, float(f))
        if n == 0:
            break
    ext = next(c for c in d["cameras"] if c["id"] == cam_id)["extrinsics"]
    ext["position"] = copy.deepcopy(base["position"])
    if best[1] == 1.0:
        return False
    for k in ext["position"]["keys"]:
        la = np.asarray(sample(base["look_at"], k["t"]), float)
        k["value"] = [round(float(x), 4) for x in la + (np.asarray(k["value"], float) - la) * best[1]]
    return True


# ------------------------------------------------------------------ Planner tools (explicit repairs)
OPTIONS = {
    "pace": "even_root_pace('{target}') re-times its keys to one pace (endpoints and holds kept), or edit the keys "
            "yourself; declare_intended if the speed change IS the action (a sprint start, a stop, a lunge)",
    "camera_turn": "smooth_camera('{target}', t0, t1) low-passes the turn in that window, or re-key / slow the "
                   "camera or cut; declare_intended for a whip pan / fast orbit the storyboard asks for",
    "framing": "pull_back_camera('{target}', factor) moves it back along its view line, or re-aim / reframe / "
               "move the person / drop it from visible_entities; declare_intended for an entrance / exit",
}


def options(f: dict) -> str:
    return OPTIONS[f["kind"]].format(target=f["target"])


def _peak_turn(d, cam_id, window=None) -> float:
    ir = resolve(d)
    cam = ir.get("cameras", cam_id)
    best = 0.0
    for run in _cam_runs(ir, cam_id):
        if window is not None:
            run = [f for f in run if window[0] * ir.fps - 1e-6 <= f < window[1] * ir.fps - 1e-6]
        if len(run) >= 3:
            best = max(best, float(_turn_rate(ir, cam, run).max()))
    return round(best, 1)


def even_root_pace(d, motion_id: str) -> Tuple[dict, dict]:
    """-> (new plan dict, report). One pace for the moving stretches of the motion's root path."""
    d = copy.deepcopy(_d(d))
    m = next((m for m in d["motions"] if m["id"] == motion_id), None)
    if m is None:
        raise ValueError(f"no motion {motion_id!r}")
    before = _pace(m)
    if before is None:
        raise ValueError(f"{motion_id}: not a paced linear root path with >= 3 keys (nothing to even)")
    if not _retime(m):
        raise ValueError(f"{motion_id}: no moving stretch to re-time")
    return d, {"pace_before": before, "pace_after": _pace(m)}


def smooth_camera(d, cam_id: str, t0=None, t1=None, max_deg_s: float = CAM_MAX_DEG_S) -> Tuple[dict, dict]:
    """-> (new plan dict, report): the camera's turns above max_deg_s inside [t0, t1) (default: all) smoothed."""
    d = copy.deepcopy(_d(d))
    if not any(c["id"] == cam_id for c in d["cameras"]):
        raise ValueError(f"no camera {cam_id!r}")
    window = None if t0 is None or t1 is None else (float(t0), float(t1))
    before = _peak_turn(d, cam_id, window)
    if not _smooth_camera(d, resolve(d), cam_id, float(max_deg_s), window, pops_only=False):
        raise ValueError(f"{cam_id}: nothing above {max_deg_s:g} deg/s there, or a 1 s moving average cannot "
                         f"bring it under (peak {before:g} deg/s): re-key the camera or declare_intended")
    return d, {"peak_deg_s_before": before, "peak_deg_s_after": _peak_turn(d, cam_id, window)}


def pull_back_camera(d, cam_id: str, factor: float) -> Tuple[dict, dict]:
    """-> (new plan dict, report): every position key moved along its view line to factor x its distance from
    the look-at point (1 < factor <= 3); report = persons out of frame before / after."""
    if not 1.0 < float(factor) <= 3.0:
        raise ValueError("factor must be in (1, 3]")
    d = copy.deepcopy(_d(d))
    cam = next((c for c in d["cameras"] if c["id"] == cam_id), None)
    if cam is None:
        raise ValueError(f"no camera {cam_id!r}")
    ext = cam["extrinsics"]
    if "position" not in ext or "look_at" not in ext:
        raise ValueError(f"{cam_id}: needs position + look_at extrinsics")
    rows = lambda x: [f"{r['shot']}:{r['entity']} {r['frames_out']}/{r['frames']}"  # noqa: E731
                      for r in _framing(resolve(x), cam_id)]
    before = rows(d)
    base = copy.deepcopy(ext)
    for k in ext["position"]["keys"]:
        la = np.asarray(sample(base["look_at"], k["t"]), float)
        k["value"] = [round(float(x), 4) for x in la + (np.asarray(k["value"], float) - la) * float(factor)]
    return d, {"out_of_frame_before": before, "out_of_frame_after": rows(d)}


def gate_fails(d) -> set:
    return _gate_fails(d)


def _gate_fails(d) -> set:
    return {r["id"] for r in plan_check(d)["constraint_results"] if r["verdict"] != "pass"}


def fix(ir) -> Tuple[dict, List[dict], List[dict]]:
    """LEGACY host fixer ([plan_assist].fixer, default off) -> (fixed IR dict, applied repairs, residual
    findings). A repair that makes the static gate fail anything new is reverted. Never raises for an unfixable
    finding (it stays in the residual)."""
    d = _d(ir)
    applied = []
    base_fail = _gate_fails(d)
    for f in measure(d):
        trial = copy.deepcopy(d)
        try:
            if f["kind"] == "pace":
                ok = _retime(next(m for m in trial["motions"] if m["id"] == f["target"]))
            elif f["kind"] == "camera_turn":
                ok = _smooth_camera(trial, resolve(trial), f["target"])
            else:
                ok = _pull_back(trial, f["target"])
        except (ValueError, KeyError, IndexError, StopIteration) as exc:
            applied.append({"finding": f["id"], "kept": False, "why": f"{type(exc).__name__}: {exc}"[:200]})
            continue
        if not ok:
            continue
        new_fail = _gate_fails(trial) - base_fail
        if new_fail:
            applied.append({"finding": f["id"], "kept": False, "why": "gate: " + ", ".join(sorted(new_fail))[:200]})
            continue
        d = trial
        applied.append({"finding": f["id"], "kind": f["kind"], "kept": True})
    return d, applied, measure(d)
