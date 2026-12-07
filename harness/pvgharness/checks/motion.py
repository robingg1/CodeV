"""Blocking / motion checks (capability a). All measure trace.json, not scene code."""

from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np

from .base import expect, fail_if
from .trace import Trace


def displacement(tr: Trace, actor: str, t0: float, t1: float) -> float:
    d = tr.root(actor, t1) - tr.root(actor, t0)
    return float(np.hypot(d[0], d[1]))


def path_length(tr: Trace, actor: str, t0: float, t1: float) -> float:
    r = tr.roots(actor)[tr.frame(t0): tr.frame(t1) + 1, :2]
    return float(np.sum(np.linalg.norm(np.diff(r, axis=0), axis=1))) if len(r) > 1 else 0.0


def yaw_delta(tr: Trace, actor: str, t0: float, t1: float) -> float:
    return tr.yaw(actor, t1) - tr.yaw(actor, t0)


def travel_heading(tr: Trace, actor: str, t0: float, t1: float) -> float:
    d = tr.root(actor, t1) - tr.root(actor, t0)
    return math.degrees(math.atan2(d[1], d[0]))


def assert_displacement(tr, actor, t0, t1, meters, tol=0.02):
    """Straight-line distance between root positions at t0 and t1."""
    return expect(f"{actor} displacement {t0:.2f}-{t1:.2f}s [m]", displacement(tr, actor, t0, t1), meters, tol)


def assert_path_length(tr, actor, t0, t1, meters, tol=0.03):
    return expect(f"{actor} path length {t0:.2f}-{t1:.2f}s [m]", path_length(tr, actor, t0, t1), meters, tol)


def assert_yaw_delta(tr, actor, t0, t1, deg, tol=1.0):
    """Facing change, + = turned left (CCW)."""
    return expect(f"{actor} yaw change {t0:.2f}-{t1:.2f}s [deg, +left]", yaw_delta(tr, actor, t0, t1), deg, tol)


def assert_facing(tr, actor, t, yaw, tol=2.0):
    m = tr.yaw(actor, t)
    err = (m - yaw + 180) % 360 - 180
    return expect(f"{actor} facing at {t:.2f}s [deg]", yaw + err, yaw, tol)


def assert_position(tr, actor, t, xy, tol=0.05):
    """Ground (x, y) of an actor's root, or of any point name tr.point() reads ("A.wrist.R", "A.head", a prop)."""
    p = tr.root(actor, t) if actor in tr.actors else tr.point(actor, t)
    err = float(np.hypot(p[0] - xy[0], p[1] - xy[1]))
    return expect(f"{actor} position at {t:.2f}s err to {tuple(xy)} [m] (at {p[0]:.3f},{p[1]:.3f})", err, 0.0, tol)


def assert_travel_heading(tr, actor, t0, t1, yaw, tol=2.0):
    m = travel_heading(tr, actor, t0, t1)
    err = (m - yaw + 180) % 360 - 180
    return expect(f"{actor} travel direction {t0:.2f}-{t1:.2f}s [deg]", yaw + err, yaw, tol)


def assert_speed(tr, actor, t0, t1, mps, tol=0.1):
    v = path_length(tr, actor, t0, t1) / max(t1 - t0, 1e-6)
    return expect(f"{actor} mean speed {t0:.2f}-{t1:.2f}s [m/s]", v, mps, tol)


def assert_stationary(tr, actor, t0, t1, tol=0.01):
    return expect(f"{actor} root travel while stationary {t0:.2f}-{t1:.2f}s [m]",
                  path_length(tr, actor, t0, t1), 0.0, tol)


def foot_slide(tr: Trace, actor: str, t0: float, t1: float) -> float:
    """Mean horizontal speed (m/s) of whichever ankle is planted (lower & near the ground)."""
    H = tr.height(actor)
    L = tr.joints(actor, "ankle.L")[tr.frame(t0): tr.frame(t1) + 1]
    R = tr.joints(actor, "ankle.R")[tr.frame(t0): tr.frame(t1) + 1]
    speeds = []
    for i in range(1, len(L)):
        planted = L if L[i, 2] < R[i, 2] else R
        if planted[i, 2] > 0.06 * H:
            continue
        speeds.append(np.hypot(*(planted[i, :2] - planted[i - 1, :2])) * tr.fps)
    return float(np.mean(speeds)) if speeds else 0.0


def assert_foot_slide(tr, actor, t0, t1, max_mps=0.35):
    return expect(f"{actor} planted-foot slide {t0:.2f}-{t1:.2f}s [m/s]", foot_slide(tr, actor, t0, t1), 0.0, max_mps)


def _aabb_dist_xy(p, lo, hi) -> float:
    dx = max(lo[0] - p[0], 0.0, p[0] - hi[0])
    dy = max(lo[1] - p[1], 0.0, p[1] - hi[1])
    return math.hypot(dx, dy)


# ------------------------------------------------- body artefacts only the trace can see (M02 / M03 / M04)
# Ground penetration, a root height jump and a joint bending the wrong way were all visible in trace.json
# and none of them was asserted anywhere: a clip could ship with a body under the floor or a knee folded
# backwards and still read all green. The three thresholds below are either the bench GT's own tolerance
# (displacement 0.02 m) or read off the shipped DSL traces — they are not picked to look reasonable:
#
#   GROUND_TOL     0.02 m — measured over the 105 capsule-carrying traces in output/, the lowest drawn body
#                  point never goes below z = 0 at all (worst = 0.0000 m), so 2 cm is >30x the noise floor.
#                  It is also the contact-residual tol and the bench GT displacement tol: one vocabulary.
#   ROOT_STEP_TOL  0.25 m/frame = 6 m/s at 24 fps. The deepest jump the bench GT ever asks for is
#                  jete_apex_m = 1.35 m -> ballistic takeoff sqrt(2*9.81*1.35) = 5.15 m/s = 0.214 m/frame,
#                  so every declared jump stays feasible. Measured p95 of the per-actor worst step over 392
#                  shipped actor-traces is 0.096 m; the actors above 0.25 m/frame (0.36-0.46, i.e. 8.7-11 m/s)
#                  are faster than their own apex requires, which is exactly what this catches.
#   HYPEREXT_TOL   10 deg — anatomical: 5-10 deg of recurvatum is within normal limits, past it a limb reads
#                  as broken. The trace carries world joint positions and no local joint angles, so the bend
#                  direction has to be read by projecting the bend onto the body's left axis; over the shipped
#                  DSL finals that projection's own residual reaches 9.7 deg (motion_soccer_penalty/P1, an arm
#                  mid-celebration, out of the sagittal plane). 10 deg is therefore where the measurement stops
#                  telling a broken limb from a limb bent out of plane. The knee floor is 0.00 deg over the
#                  same traces, so a knee folded backwards is caught long before that.
GROUND_TOL = 0.02
ROOT_STEP_TOL = 0.25
HYPEREXT_TOL = 10.0
# a limb is only judged when its bend axis is within 45 deg of the body's left axis: a limb raised out of
# the sagittal plane has no readable bend sign from world joint positions, and guessing it is how a correct
# overhead arm gets reported as a broken elbow
_SAGITTAL_COS = math.cos(math.radians(45.0))
_BEND = {"knee": ("hip.", "knee.", "ankle.", 1.0), "elbow": ("shoulder.", "elbow.", "wrist.", -1.0)}


def ground_clearance(tr: Trace, actor: str) -> dict:
    """{worst_m, frame} — how deep the body's lowest drawn point sits under the floor (z = 0); 0 = touching,
    negative = through it.

    CWM bakes humanoids with ``plant=True``, which shifts the body so its lowest *drawn* point is exactly at
    root z (``proxy_scene/rig.py``, ``fk``), so root z is the ground contact height by construction — that is the
    first term. The second is the body's capsule bottom (``min(z_a, z_b) - r``), which is what catches a
    body that was placed with plant off or with a track key below the floor."""
    from .interaction import DEFAULT_CAPSULE_KEYS

    R = tr.roots(actor)
    lo = np.array(R[:, 2], dtype=float)
    J = tr.actors[actor].get("joints") or {}
    for a, b, r in (tr.actors[actor].get("capsules") or DEFAULT_CAPSULE_KEYS):
        if a in J and b in J:
            za = np.asarray(J[a], dtype=float)[:len(lo), 2]
            zb = np.asarray(J[b], dtype=float)[:len(lo), 2]
            lo = np.minimum(lo, np.minimum(za, zb) - float(r))
    f = int(np.argmin(lo)) if len(lo) else 0
    return {"worst_m": float(lo[f]) if len(lo) else 0.0, "frame": f}


def root_height_step(tr: Trace, actor: str) -> dict:
    """{worst_m, worst_mps, frame} — the largest single-frame change of the root's height (Z)."""
    z = np.asarray(tr.roots(actor)[:, 2], dtype=float)
    d = np.abs(np.diff(z)) if len(z) > 1 else np.zeros(1)
    f = int(np.argmax(d))
    return {"worst_m": float(d[f]), "worst_mps": float(d[f] * tr.fps), "frame": f}


def joint_flexion(tr: Trace, actor: str, joint: str) -> np.ndarray:
    """Signed flexion (deg) of ``joint`` ('knee.L' / 'elbow.R') per frame: positive = bends the anatomical
    way, negative = bends the wrong way (hyperextension), NaN where the sign cannot be read.

    The bend angle is the rotation from the proximal bone to the distal one about the body's left axis
    (``Trace.body_axis(actor, t, 'left')``) — knees flex backwards, elbows forwards, hence the per-joint
    sign. The sign is only trustworthy while the limb actually bends in the body's sagittal plane, so
    frames whose bend axis is more than 45 deg off that plane (or whose bones are degenerate) are NaN:
    they are reported as not observable instead of being guessed."""
    kind, _, side = str(joint).partition(".")
    if kind not in _BEND:
        raise KeyError(f"{joint!r}: only {sorted(_BEND)} have a bend direction")
    par, mid, end, sgn = _BEND[kind]
    J = tr.actors[actor]["joints"]
    n = len(tr.roots(actor))
    P = np.asarray(J[f"{par}{side}"], dtype=float)[:n]
    M = np.asarray(J[f"{mid}{side}"], dtype=float)[:n]
    D = np.asarray(J[f"{end}{side}"], dtype=float)[:n]
    A, B = M - P, D - M
    na, nb = np.linalg.norm(A, axis=1), np.linalg.norm(B, axis=1)
    good = (na > 1e-6) & (nb > 1e-6)
    ah = A / np.where(na[:, None] > 1e-6, na[:, None], 1.0)
    bh = B / np.where(nb[:, None] > 1e-6, nb[:, None], 1.0)
    cr = np.cross(ah, bh)
    left = np.stack([tr.body_axis(actor, f / tr.fps, "left") for f in range(n)])
    sn = np.sum(cr * left, axis=1)
    phi = np.degrees(np.arctan2(sn, np.sum(ah * bh, axis=1)))
    mag = np.linalg.norm(cr, axis=1)
    legible = good & (mag > 1e-6) & (np.abs(sn) >= _SAGITTAL_COS * mag)
    return np.where(legible, sgn * phi, np.nan)


def hyperextension(tr: Trace, actor: str) -> dict:
    """{worst_deg, joint, frame} — the deepest wrong-way bend over knee.L/R and elbow.L/R (0 = none)."""
    worst, wj, wf = 0.0, "", 0
    for j in ("knee.L", "knee.R", "elbow.L", "elbow.R"):
        if j not in (tr.actors[actor].get("joints") or {}):
            continue
        phi = joint_flexion(tr, actor, j)
        if np.all(np.isnan(phi)):
            continue
        f = int(np.nanargmin(phi))
        if float(phi[f]) < worst:
            worst, wj, wf = float(phi[f]), j, f
    return {"worst_deg": worst, "joint": wj, "frame": wf}


def hyperextension_spans(tr: Trace, actor: str, tol: float = HYPEREXT_TOL, gap: int = 2) -> list:
    """Every stretch of frames where a knee / elbow bends more than ``tol`` the wrong way, per joint:
    [{joint, f0, f1, frames, worst_deg, worst_frame}] in time order. Runs separated by at most ``gap`` frames
    (unreadable or briefly under tol) are one span, so a flickering bend reads as one problem."""
    spans = []
    for j in ("knee.L", "knee.R", "elbow.L", "elbow.R"):
        if j not in (tr.actors[actor].get("joints") or {}):
            continue
        phi = joint_flexion(tr, actor, j)
        bad = np.flatnonzero(np.nan_to_num(phi, nan=0.0) < -tol)
        if not len(bad):
            continue
        runs, start = [], 0
        for k in range(1, len(bad) + 1):
            if k == len(bad) or bad[k] - bad[k - 1] > gap + 1:
                runs.append(bad[start:k])
                start = k
        for r in runs:
            w = int(r[np.argmin(phi[r])])
            spans.append({"joint": j, "f0": int(r[0]), "f1": int(r[-1]), "frames": int(len(r)),
                          "worst_deg": float(-phi[w]), "worst_frame": w})
    return sorted(spans, key=lambda s: (s["f0"], s["joint"]))


def _bodies(tr: Trace) -> list:
    return [a for a in sorted(tr.actors) if (tr.actors[a].get("joints") or {})]


def ground_penetration_test(tol: float = GROUND_TOL):
    """Built-in M02: no body sinks through the floor (z = 0) by more than ``tol``."""
    def test_motion_no_ground_penetration(tr):
        bad = []
        for a in _bodies(tr):
            r = ground_clearance(tr, a)
            if r["worst_m"] < -tol:
                bad.append(f"{a}: {abs(r['worst_m']) * 100:.1f} cm under the floor at frame {r['frame']} "
                           f"(t={r['frame'] / tr.fps:.2f}s)")
        fail_if(bool(bad), "bodies sink through the ground: " + "; ".join(bad)
                + f" [tol {tol * 100:.0f} cm]. Humanoids are baked with plant=True, so the body's lowest "
                  "drawn point sits at root z — raise the root / the track's z, do not lower the ground.")
        return {"n_bodies": len(_bodies(tr)), "tol_m": tol}

    test_motion_no_ground_penetration.__doc__ = (f"[harness] no body sinks through the floor "
                                                 f"(z = 0, tol {tol * 100:.0f} cm)")
    return test_motion_no_ground_penetration


def root_height_test(tol: float = ROOT_STEP_TOL):
    """Built-in M03: the root's height never jumps by more than ``tol`` metres in one frame.

    Not a "no jumping" rule — a jump is fine, a teleport is not. ``tol`` is a vertical *speed* limit
    (``tol * fps`` m/s) set above the ballistic takeoff the bench's own deepest jump needs."""
    def test_motion_root_height_continuous(tr):
        bad = []
        for a in _bodies(tr):
            r = root_height_step(tr, a)
            if r["worst_m"] > tol:
                bad.append(f"{a}: {r['worst_m'] * 100:.1f} cm in one frame at frame {r['frame']} "
                           f"(t={r['frame'] / tr.fps:.2f}s) = {r['worst_mps']:.1f} m/s")
        fail_if(bool(bad), "root height jumps: " + "; ".join(bad)
                + f" [tol {tol * 100:.0f} cm/frame = {tol * 24:.1f} m/s at 24 fps]. A jump is fine — this is "
                  "a teleport: spread the vertical move over frames, or relax() it with the apex you need.")
        return {"n_bodies": len(_bodies(tr)), "tol_m_per_frame": tol}

    test_motion_root_height_continuous.__doc__ = (f"[harness] root height changes by at most "
                                                  f"{tol * 100:.0f} cm per frame (no teleport)")
    return test_motion_root_height_continuous


def hyperextension_test(tol: float = HYPEREXT_TOL, max_spans: int = 16):
    """Built-in M04: no knee/elbow bends backwards by more than ``tol`` degrees. The failure lists every bad
    span (joint, time range, frame count, deepest bend), not just the worst frame, so one Coder edit can fix all."""
    def test_motion_no_hyperextension(tr):
        spans = [(a, s) for a in _bodies(tr) for s in hyperextension_spans(tr, a, tol)]
        spans.sort(key=lambda x: -x[1]["worst_deg"])
        lines = [f"{a}.{s['joint']} {s['f0'] / tr.fps:.2f}-{s['f1'] / tr.fps:.2f}s (frames {s['f0']}-{s['f1']}, "
                 f"{s['frames']} bad, worst {s['worst_deg']:.1f} deg at {s['worst_frame'] / tr.fps:.2f}s)"
                 for a, s in spans[:max_spans]]
        more = f"\n  ... and {len(spans) - max_spans} more span(s)" if len(spans) > max_spans else ""
        fail_if(bool(spans), f"joints bend the wrong way in {len(spans)} span(s):\n  " + "\n  ".join(lines) + more
                + f"\n[tol {tol:.0f} deg; knee flexes backwards, elbow forwards]. Fix EVERY span above, not only the "
                  "worst. Do not flip joint signs (that moves the hand off its target): re-solve the arm with "
                  "pvgdsl.elbow.reach (same wrist target, elbow swivelled onto the anatomical bend; pole = the prior's "
                  "elbow direction or up / forward-up for raised arms); for a knee, re-solve the leg IK with a "
                  "forward pole.")
        return {"n_bodies": len(_bodies(tr)), "tol_deg": tol}

    test_motion_no_hyperextension.__doc__ = (f"[harness] no knee/elbow bends more than {tol:.0f}° the "
                                             "wrong way (hyperextension)")
    return test_motion_no_hyperextension


# "effect": fire / smoke / energy volumes have no body — a person standing in a fire column is staging, not a collision
COLLISION_IGNORE = ("terrain", "road_paved", "ground", "floor", "person", "effect")


def assert_no_collision(tr, actor, t0=0.0, t1=None, props: Optional[Sequence[str]] = None, radius=0.22,
                        ignore_semantic=COLLISION_IGNORE):
    """Actor body (cylinder of ``radius`` around root) must not enter any prop's footprint.
    Not counted: props whose top is below 0.25 m (markers, rugs), the ground / floor, effects (fire, smoke), person-category entities
    (clothes, hair, masks: bodies against bodies are assert_no_interpenetration's job) and whatever the actor
    itself carries or wears at that moment, nor a prop hidden at that moment. A compound prop (a revolving door) is tested part by part."""
    t1 = tr.duration if t1 is None else t1
    ignore = set(ignore_semantic or ()) | set(COLLISION_IGNORE)    # a test's own list adds to the defaults
    names = list(props) if props else [n for n, p in tr.props.items()
                                       if p["semantic"] not in ignore and not n.startswith("floor_")
                                       and p["bbox_max"][2] > 0.25]
    worst, where = float("inf"), None
    for f in tr.frames(t0, t1):
        p = tr.roots(actor)[f]
        t = f / tr.fps
        for n in names:
            if tr.held_by_at(n, t) == actor or not tr.visible(n, t):     # a hidden prop is parked, not there
                continue
            for lo, hi in tr.prop_part_boxes(n, t):
                d = _aabb_dist_xy(p, lo, hi) - radius
                if d < worst:
                    worst, where = d, (n, t)
    fail_if(worst < 0, f"{actor} collides with {where[0] if where else '?'} at t={where[1] if where else 0:.2f}s "
                       f"(penetration {-worst:.3f} m)")
    return worst
