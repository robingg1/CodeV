"""Multi-actor staging for HY-bound spans: who stands where, facing whom, at what distance, and when.

HY-Motion generates ONE person. A two-person fight is therefore built as **N solo clips + one host-side
alignment**, never as one joint generation. This module owns the alignment layer:

  * ``engagement``  -- at a declared time the two actors must stand ``gap_m`` apart (measured on the plan's
    root paths) and each must face the other within ``facing_tol_deg``.
  * ``window``      -- each actor's prior-bound span is its own action window; ``stagger_s`` shifts an actor's
    clip inside its window so attack and defence alternate (A strikes while B blocks, then B counters).
  * ``phase``       -- ``align.at_s`` puts one actor's motion-energy peak on the declared contact beat.

Everything here is a *correction* of what the Planner already authored: the measured gap / facing on the plan's
root curves is compared with the declared target and only the residual is written back into the IR root curves
(a smooth ramp in / out around the span, so nothing outside the span moves). Every edit is recorded with its
before / after numbers in ``01_ir/hy_motion/stage.json``. If a quantity cannot be observed (no two person
entities, no motion covering the engagement time, an actor standing exactly on top of the other) the edit is
reported ``unobservable`` and **not** applied -- never guessed.

The IR root path / yaw remain the plan's: this module moves them the way a blocking director would, and the
trace gate then compares the actual render against the corrected plan.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np

SCHEMA = "pvg-stage/0.1"
SPEC_FILE = "hy_stage.json"
RAMP_S = 0.3                 # ramp length of a root correction around the span
DEFAULT_GAP_M = (1.10, 1.70)  # plausible staff / striking range for a 1.75 m humanoid
DEFAULT_FACING_TOL_DEG = 25.0


def load_spec(p) -> dict:
    """inputs/hy_stage.json, else $PVG_HY_STAGE (a production's inputs/ is created empty, so the operator
    points at a file next to the case). {} = staging off (measurement only, no root edits)."""
    from .. import config

    path = p.inputs_dir / SPEC_FILE
    env = config.setting("hy_motion", "stage_file", "", "PVG_HY_STAGE")
    path = Path(env).expanduser() if env and not path.exists() else path
    try:
        return json.loads(path.read_text()) or {}
    except (OSError, ValueError):
        return {}


def tempo_headroom(spec: dict, default=1.0) -> float:
    """Generation length multiplier: a longer HY sample is the headroom tempo>1 and align consume."""
    try:
        v = float(spec.get("tempo_headroom", default))
    except (TypeError, ValueError):
        return default
    return v if 0.5 <= v <= 4.0 else default


def _yaw_at(ir, actor_id, t):
    from ..ir.compiler import _yaw, _motion
    from ..ir.model import sample

    m = _motion(ir, actor_id, t) if hasattr(_motion, "__call__") else None
    if m is None:
        return None
    return float(_yaw(sample(m["root_orientation"], t)))


def _pos_at(ir, actor_id, t):
    from ..ir.compiler import entity_position

    return np.asarray(entity_position(ir, actor_id, t), float)


def angdiff(a, b):
    return (a - b + 180.0) % 360.0 - 180.0


def measure(ir, a, b, t):
    """-> dict(gap_m, yaw_a_to_b, yaw_b_to_a, facing_err_a, facing_err_b) or None when unobservable."""
    try:
        pa, pb = _pos_at(ir, a, t), _pos_at(ir, b, t)
        ya, yb = _yaw_at(ir, a, t), _yaw_at(ir, b, t)
    except (KeyError, ValueError, IndexError, TypeError):
        return None
    if ya is None or yb is None:
        return None
    d = pb[:2] - pa[:2]
    gap = float(np.linalg.norm(d))
    if gap < 1e-6:
        return None
    to_b = math.degrees(math.atan2(d[1], d[0]))
    to_a = math.degrees(math.atan2(-d[1], -d[0]))
    return {"at_s": t, "gap_m": round(gap, 4), "yaw_a_to_b_deg": round(to_b, 3), "yaw_b_to_a_deg": round(to_a, 3),
            "facing_err_a_deg": round(angdiff(ya, to_b), 3), "facing_err_b_deg": round(angdiff(yb, to_a), 3),
            "yaw_a_deg": round(ya, 3), "yaw_b_deg": round(yb, 3)}


def _ramp(t, t0, t1, ramp=RAMP_S):
    if t <= t0 - ramp or t >= t1 + ramp:
        return 0.0
    if t0 <= t <= t1:
        return 1.0
    u = (t - (t0 - ramp)) / ramp if t < t0 else (t1 + ramp - t) / ramp
    u = min(max(u, 0.0), 1.0)
    return u * u * (3 - 2 * u)


def _add_keys(curve, times):
    """Ensure ``curve`` has a key at every t in times (value = current evaluation)."""
    from ..ir.model import sample

    keys = curve["keys"]
    for t in times:
        if any(abs(k["t"] - t) < 1e-9 for k in keys):
            continue
        v = sample(curve, t)
        keys.append({"t": float(t), "value": v if isinstance(v, float) else [float(x) for x in v]})
    keys.sort(key=lambda k: k["t"])
    return curve


def _offset_curve(curve, fn, times):
    """Add fn(t) (scalar for orientation, 3-vector for path) with the ramp's own key times inserted."""
    _add_keys(curve, times)
    for k in curve["keys"]:
        d = fn(k["t"])
        if abs(d) < 1e-12:
            continue
        if isinstance(k["value"], list):
            k["value"] = [float(x) + d[i] for i, x in enumerate(k["value"])]
        else:
            k["value"] = float(k["value"]) + d
    return curve


def plan(ir, spec: dict) -> tuple:
    """-> (edits, report). edits: {actor_id: {"yaw_deg": fn-args, "pos_m": [dx,dy,dz]}} keyed by span index."""
    from ..ir.compiler import _motion

    reports, edits = [], []
    persons = {e["id"] for e in ir["entities"] if e.get("category") == "person"}
    motions = sorted(ir.get("motions", []), key=lambda m: (m["interval"][0], m["id"]))
    for i, eng in enumerate(spec.get("engagements") or []):
        a, b = eng.get("actors") or [None, None]
        at = eng.get("at_s")
        gap = tuple(eng.get("gap_m") or DEFAULT_GAP_M)
        tol = float(eng.get("facing_tol_deg", DEFAULT_FACING_TOL_DEG))
        row = {"engagement": i, "actors": [a, b], "at_s": at, "gap_m": list(gap), "facing_tol_deg": tol}
        if a not in persons or b not in persons:      # the plan's ids are the Planner's choice; fall back to
            bound = sorted({m["actor_id"] for m in motions if m.get("pose_source")} & persons)  # the two that
            if len(bound) >= 2:                                                                 # carry a prior
                a, b = bound[0], bound[1]
                row["actors"] = [a, b]
                row["actors_resolved_by"] = "fallback_first_two_prior_actors"
            else:
                row.update(status="unobservable", reason="engagement needs two person entities with a prior")
                reports.append(row)
                continue
        if at is None:
            wa = [m for m in motions if m["actor_id"] == a and m.get("pose_source")]
            wb = [m for m in motions if m["actor_id"] == b and m.get("pose_source")]
            if not wa or not wb:
                row.update(status="unobservable", reason="no prior-bound motion for both actors")
                reports.append(row)
                continue
            at = 0.5 * (max(wa[0]["interval"][0], wb[0]["interval"][0])
                        + min(max(m["interval"][1] for m in wa), max(m["interval"][1] for m in wb)))
            row["at_s"] = round(at, 4)
            row["at_s_resolved_by"] = "fallback_midpoint_of_prior_windows"
        m = measure(ir, a, b, float(at))
        if m is None:
            row.update(status="unobservable", reason="root path/yaw not observable at at_s")
            reports.append(row)
            continue
        row.update(m)
        ma = next((x for x in motions if x["actor_id"] == a and x["interval"][0] <= at <= x["interval"][1]), None)
        mb = next((x for x in motions if x["actor_id"] == b and x["interval"][0] <= at <= x["interval"][1]), None)
        if ma is None or mb is None:
            row.update(status="unobservable", reason="no motion covers the engagement time for both actors")
            reports.append(row)
            continue
        span0 = min(ma["interval"][0], mb["interval"][0])
        span1 = max(ma["interval"][1], mb["interval"][1])
        gap_lo, gap_hi = float(gap[0]), float(gap[-1])
        need_gap = m["gap_m"] < gap_lo or m["gap_m"] > gap_hi
        target_gap = min(max(m["gap_m"], gap_lo), gap_hi)
        shift = (target_gap - m["gap_m"]) * 0.5
        u = np.array([math.cos(math.radians(m["yaw_a_to_b_deg"])), math.sin(math.radians(m["yaw_a_to_b_deg"]))])
        row["corrections"] = {}
        if need_gap:
            row["corrections"]["gap_m"] = {"from": m["gap_m"], "to": round(target_gap, 4),
                                           "shift_each_m": round(shift, 4)}
        if abs(m["facing_err_a_deg"]) > tol:
            row["corrections"]["yaw_a_deg"] = {"from": m["yaw_a_deg"], "delta": round(-m["facing_err_a_deg"], 3)}
        if abs(m["facing_err_b_deg"]) > tol:
            row["corrections"]["yaw_b_deg"] = {"from": m["yaw_b_deg"], "delta": round(-m["facing_err_b_deg"], 3)}
        row["span_s"] = [span0, span1]
        row["status"] = "corrected" if row["corrections"] else "already_ok"
        reports.append(row)
        if not row["corrections"]:
            continue
        times = [span0 - RAMP_S, span0, span1, span1 + RAMP_S]
        for actor, delta_yaw, sign in ((a, -m["facing_err_a_deg"] if abs(m["facing_err_a_deg"]) > tol else 0.0, -1.0),
                                       (b, -m["facing_err_b_deg"] if abs(m["facing_err_b_deg"]) > tol else 0.0, 1.0)):
            edit = {"actor_id": actor, "motion_ids": [ma["id"]] if actor == a else [mb["id"]],
                    "interval_s": [span0, span1], "times": times,
                    "yaw_deg": round(delta_yaw, 4),
                    "pos_m": [round(float(sign * shift * u[0]), 4), round(float(sign * shift * u[1]), 4), 0.0]
                    if need_gap else [0.0, 0.0, 0.0]}
            edits.append(edit)
    return edits, {"schema": SCHEMA, "engagements": reports, "edits": edits}


def apply(ir: dict, edits: list) -> dict:
    """Copy of ``ir`` with the staged root corrections applied (yaw added, XY position shifted)."""
    out = copy.deepcopy(ir)
    by_actor = {}
    for m in out.get("motions", []):
        by_actor.setdefault(m["actor_id"], []).append(m)
    for e in edits:
        t0, t1 = e["interval_s"]
        times = [t for t in e["times"] if t >= 0.0]
        for m in by_actor.get(e["actor_id"], []):
            if not (m["interval"][0] >= t0 - 1e-9 and m["interval"][1] <= t1 + 1e-9):
                continue                      # only the motions inside the staged span move
            if e["yaw_deg"]:
                _offset_curve(m["root_orientation"], lambda t: e["yaw_deg"] * _ramp(t, t0, t1), times)
            if any(abs(v) > 1e-9 for v in e["pos_m"]):
                _offset_curve(m["root_path"], lambda t: [v * _ramp(t, t0, t1) for v in e["pos_m"]], times)
    return out


def windows(ir, spec: dict) -> dict:
    """Per-actor action windows (their hard spans) + the declared stagger / phase beat, for the record."""
    out = {}
    for actor, cfg in (spec.get("per_actor") or {}).items():
        out[actor] = {"stagger_s": cfg.get("stagger_s"), "align_at_s": (cfg.get("align") or {}).get("at_s"),
                      "role": cfg.get("role")}
    return out
