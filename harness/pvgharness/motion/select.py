"""Candidate screening for HY clips (deterministic, numpy only).

Fixed seed list in, per-seed REAL metrics + reject reasons out, one selected seed or none. Screening is a minimum
sanity filter, not a quality approval: it does not observe hand-prop contact / grip, foot locking, interpenetration
or semantic readability, and the rendered root (path + yaw) is always the plan's (root_policy=plan_override).
"""
from __future__ import annotations

import math

import numpy as np

from .smplh import LOCAL_JOINTS, Clip, frame_times, heading_track, mat_quat, tilt_deg

RULES_VERSION = "hy-screen/3"     # /2: native-vs-plan yaw is report-only; /3: static clips rejected, rank by motion
MIN_LIMB_EXCURSION_DEG = 10.0  # a hard span's clip must move: max limb-joint excursion from its first frame (real static HY clip: 0.2 deg)
LIMB_JOINTS = ("l_shoulder", "l_elbow", "r_shoulder", "r_elbow", "l_hip", "l_knee", "r_hip", "r_knee")
REVERSAL_DEG = 10.0          # knee ry < -10 / elbow ry > +10 (local hinge sign, CWM rig) = reversal
HINGE_AXIS_DEG = 45.0        # the sign is only observable while the bend axis is within 45 deg of the hinge axis
MIN_OBSERVABLE = 0.9         # fraction of frames per hinge joint whose bend sign is observable
MAX_STEP_DEG = 30.0          # SO(3) per-frame joint rotation at 24 fps (research combos: 44-62 deg/frame)
MAX_TILT_DEG = 15.0          # HY root pitch/roll that plan_override throws away
MAX_YAW_DIFF_DEG = 45.0      # |HY native yaw total - plan yaw total|: REPORTED only (plan_override renders the plan yaw)
WARP_RANGE = (0.9, 1.1)      # source seconds per world second
HINGES = {"l_knee": -1, "r_knee": -1, "l_elbow": 1, "r_elbow": 1}   # sign of a reversed bend


def _logvec(R):
    q = mat_quat(R)
    if q[0] < 0:
        q = -q
    n = float(np.linalg.norm(q[1:]))
    return q[1:] / n * 2 * math.atan2(n, q[0]) if n > 1e-12 else np.zeros(3)


def _stats(x):
    x = np.asarray(x, float)
    return {"p95": round(float(np.percentile(x, 95)), 4), "max": round(float(x.max()), 4)} if x.size else None


def screen(clip: Clip, fps: float, plan_yaw_deg: float) -> dict:
    """Metrics over the clip's whole span at the IR frame rate, plus the list of failed rules."""
    times = frame_times(*clip.span, fps)
    reasons, metrics = [], {"frames": len(times), "time_warp_k": round(clip.k, 4)}
    if not WARP_RANGE[0] <= clip.k <= WARP_RANGE[1]:
        reasons.append("time_warp_out_of_range")
    R = {j: clip.local(j, times) for j in LOCAL_JOINTS}
    if not all(np.isfinite(r).all() for r in R.values()):
        return {"metrics": metrics, "reasons": reasons + ["non_finite"]}
    hinge = {}
    for j, bad_sign in HINGES.items():
        observable = bad = 0
        worst = 0.0
        for r in R[j]:
            v = np.degrees(_logvec(r))
            ang = float(np.linalg.norm(v))
            if ang < 5.0:
                observable += 1
                continue
            if abs(v[1]) / ang < math.cos(math.radians(HINGE_AXIS_DEG)):
                continue
            observable += 1
            flex = math.copysign(ang, v[1])
            if flex * bad_sign > REVERSAL_DEG:
                bad += 1
                worst = max(worst, flex * bad_sign)
        hinge[j] = {"observable": observable, "total": len(times), "reversed_frames": bad,
                    "worst_reversal_deg": round(worst, 3)}
        if bad:
            reasons.append(f"reversal:{j}")
        if observable < MIN_OBSERVABLE * len(times):
            reasons.append(f"reversal_unobservable:{j}")
    metrics["hinge"] = hinge
    steps = {j: [math.degrees(float(np.linalg.norm(_logvec(a.T @ b)))) for a, b in zip(r, r[1:])]
             for j, r in R.items()}
    flat = [s for v in steps.values() for s in v]
    metrics["so3_step_deg_per_frame"] = _stats(flat)
    metrics["so3_step_max_by_joint"] = {j: round(max(v), 3) for j, v in steps.items() if v}
    if flat and max(flat) > MAX_STEP_DEG:
        reasons.append("joint_jump")
    # a hard span is routed to the prior because it is a big move: a clip that barely moves (HY often returns a
    # near-rest pose for short windows) is not a prior for it, however smooth it is
    exc = {j: round(max(math.degrees(float(np.linalg.norm(_logvec(R[j][0].T @ m)))) for m in R[j]), 3)
           for j in LIMB_JOINTS if j in R}
    metrics["limb_excursion_deg"] = exc
    metrics["limb_excursion_sum_deg"] = round(sum(exc.values()), 3)
    if not exc or max(exc.values()) < MIN_LIMB_EXCURSION_DEG:
        reasons.append("static_clip")
    inc = np.stack([[_logvec(a.T @ b) for a, b in zip(r, r[1:])] for r in R.values()], 1)
    if len(inc) >= 4:
        metrics["so3_jerk_deg_per_frame3_p95_report_only"] = round(
            float(np.percentile(np.degrees(np.linalg.norm(np.diff(inc, n=2, axis=0), axis=2)), 95)), 4)
    _, Rr = clip.root(times)
    tilt = [tilt_deg(r) for r in Rr]
    metrics["hy_root_tilt_deg_max"] = round(max(tilt), 3)
    if max(tilt) > MAX_TILT_DEG:
        reasons.append("root_tilt")
    yaw = heading_track(Rr)
    native = float(yaw[-1] - yaw[0])
    metrics["yaw"] = {"plan_total_deg": round(plan_yaw_deg, 3), "hy_native_total_deg": round(native, 3),
                      "abs_diff_deg": round(abs(native - plan_yaw_deg), 3),
                      "profile_mismatch": abs(native - plan_yaw_deg) > MAX_YAW_DIFF_DEG,
                      "note": "report only: rendered yaw is the plan's; native HY yaw is compared, never used or gated"}
    if _soft():
        # experimental (PVG_HY_SCREEN=soft): hinge-sign unobservability and moderate root tilt are recorded as
        # warnings instead of rejections; the actual-trace gates (no_hyperextension, motion_prior_no_reversal)
        # stay the authority on the render. Default (unset) = the strict rules above.
        soft = [r for r in reasons if r.startswith("reversal_unobservable:")
                or (r == "root_tilt" and metrics["hy_root_tilt_deg_max"] <= SOFT_MAX_TILT_DEG)]
        if soft:
            metrics["soft_warnings"] = soft
            reasons = [r for r in reasons if r not in soft]
    return {"metrics": metrics, "reasons": reasons}


SOFT_MAX_TILT_DEG = 45.0


def _soft() -> bool:
    import os

    return os.environ.get("PVG_HY_SCREEN", "").strip().lower() == "soft"


def select(results: dict) -> int | None:
    """results: seed -> screen() result (or {"reasons": [...]}); seed order is the configured order.
    Among passing seeds the one with the most limb motion wins (screening already bounds per-frame jumps; the
    old "smallest max step" rule systematically picked the stillest clip); ties keep the configured order."""
    ok = [(-r["metrics"].get("limb_excursion_sum_deg", 0.0), i, seed) for i, (seed, r) in enumerate(results.items())
          if not r["reasons"]]
    return min(ok)[2] if ok else None
