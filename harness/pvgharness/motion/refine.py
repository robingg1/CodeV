"""Closed-loop refinement of a motion prior: measure the render, turn the residual into the next conditioning.

This is the mechanism that makes "1-2 calls, precisely driven" a claim that can be checked instead of a hope.

  generate (HY)  ->  control layer (knobs)  ->  bake / render  ->  trace
        ^                                                            |
        |________ residual -> re-conditioning (knobs | regenerate) __|

**The control layer** is the small set of quantities a director actually asks for -- beat (when the strike
lands), rate (how fast), excursion (how wide), facing/stance (who stands where). ``motion/knobs.py`` turns
these into per-frame local rotations. Coder and host only ever move the control layer; the per-frame pose is
always derived, never hand-edited.

**The residual** is measured on the ACTUAL trace (``trace.json``), never on the asset or the plan:

  pose_dev        max SO(3) error between the trace's local joint rotations and the asset  -> is the prior
                  being honoured at all (a pipeline question, not a knob question)
  peak_err        measured motion-energy peak time - the declared beat                     -> align.at_s
  amplitude_err   measured peak excursion - target excursion (per joint)                   -> amplitude.scale
  reversal        worst wrong-way knee / elbow bend inside the window                      -> regenerate
  staging_err     gap / facing at the declared engagement                                  -> host root edit

**Re-conditioning** is deterministic and ordered by cost:

  1. knob    (free, no HY call): align.at_s for a phase error, amplitude.scale for an excursion error,
             a host root edit for a staging error. These are exact inverses of the knob's own definition,
             so they converge in one step when the clip itself is usable.
  2. reseed  (one HY call, same text): when the clip is structurally broken -- a reversed hinge, a joint
             jump, a tilted root -- no knob can fix it (scaling a rotation preserves its sign).
  3. re-prompt / re-slice (one HY call per sub-span): when every seed of the whole-span clip fails, split
             the span and condition each part separately (charge / strike / recover).

**Convergence**: every residual inside its tolerance, or the step budget is spent. The loop never reports a
pass it cannot observe: a residual with no evidence is ``unobservable`` and the loop stops with that status.

Prototype status: ``measure`` / ``propose`` / ``apply_knobs`` are used by ``tests/test_motion_prior_refine.py``
against a real bake. ``regenerate`` is implemented as a *request* (what to call next) -- the loop prints it and
the host decides, because a HY call must stay under the operator's control (cache, GPU, licence).
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np

from . import knobs

SCHEMA = "pvg-prior-refine/0.1"
POSE_TOL_DEG = 2.0
PEAK_TOL_S = 2.0 / 24.0          # 2 frames
AMPLITUDE_TOL_DEG = 3.0
REVERSAL_TOL_DEG = 10.0
MAX_AMPLITUDE_STEP = 1.0         # never jump the whole range in one go


# --------------------------------------------------------------------------- measure
def measure(trace, items) -> list:
    """items from ``checks/motion_prior._items`` -> one residual row per bound motion (trace-only evidence)."""
    from ..checks.motion_prior import _frames, _local_mats
    from ..ir.model import sample
    from ..motion.pose import euler_matrix

    rows = []
    for it in items:
        frames = _frames(it["interval"], it["fps"], trace.n_frames)
        par = it["parametric"]
        row = {"motion_id": it["motion_id"], "actor_id": it["actor_id"], "interval_s": it["interval"],
               "frames": len(frames), "knobs": par.get("knobs") or knobs.defaults()}
        if not frames or not trace.actors.get(it["actor_id"], {}).get("joint_quat"):
            row.update(observable=False, reason="no joint_quat for this actor / window")
            rows.append(row)
            continue
        peak, per_joint = knobs.trace_energy_mark(trace, it["actor_id"], frames, fps=it["fps"],
                                                   thresh=par.get("energy_mark_deg"))
        expected = par.get("predicted_mark_world_s")
        if expected is None:
            expected = par.get("baseline_mark_world_s")
        row.update(observable=True, peak_time_s=peak, peak_expected_s=expected,
                   peak_err_s=None if (peak is None or expected is None) else round(peak - float(expected), 4),
                   per_joint_peak_deg=per_joint)
        # pose deviation
        curves = it["asset"].get("local_rotations", {})
        worst = 0.0
        for j in it["mask"]:
            if j not in curves:
                continue
            try:
                actual = _local_mats(trace, it["actor_id"], j, None, frames)
            except (KeyError, ValueError, IndexError, TypeError):
                continue
            exp = [euler_matrix(sample(curves[j], f / it["fps"])) for f in frames]
            worst = max(worst, max(float(math.degrees(np.linalg.norm(knobs._log(E.T @ A))))
                                   for E, A in zip(exp, actual)))
        row["pose_dev_deg"] = round(worst, 3)
        # reversal (hinge sign on the actual trace)
        worst_rev, joint = 0.0, None
        for j, sign in knobs.HINGES.items():
            if j not in it["mask"]:
                continue
            try:
                ms = _local_mats(trace, it["actor_id"], j, None, frames)
            except (KeyError, ValueError, IndexError, TypeError):
                continue
            for m in ms:
                v = knobs._log(m)
                ang = float(np.linalg.norm(v))
                if ang < 5.0 or abs(v[1]) / ang < math.cos(math.radians(knobs.HINGE_AXIS_DEG)):
                    continue
                flex = math.copysign(math.degrees(ang), v[1]) * sign
                if flex > worst_rev:
                    worst_rev, joint = flex, j
        row.update(reversal_deg=round(worst_rev, 3), reversal_joint=joint)
        rows.append(row)
    return rows


def staging_residual(trace, spec_root: Path) -> list:
    """Gap / facing residuals at each declared engagement, measured on the trace roots."""
    path = Path(spec_root) / "01_ir" / "hy_motion" / "stage.json"
    if not path.is_file():
        return []
    try:
        doc = json.loads(path.read_text())
    except (OSError, ValueError):
        return []
    out = []
    for eng in doc.get("engagements") or []:
        a, b = eng.get("actors") or [None, None]
        at = eng.get("at_s")
        if a not in trace.actors or b not in trace.actors or at is None:
            out.append({"engagement": eng.get("engagement"), "observable": False})
            continue
        f = min(max(int(round(at * trace.fps)), 0), trace.n_frames - 1)
        pa, pb = np.asarray(trace.roots(a)[f], float), np.asarray(trace.roots(b)[f], float)
        ya, yb = float(trace.yaws(a)[f]), float(trace.yaws(b)[f])
        d = pb[:2] - pa[:2]
        gap = float(np.linalg.norm(d))
        to_b = math.degrees(math.atan2(d[1], d[0]))
        to_a = math.degrees(math.atan2(-d[1], -d[0]))
        lo, hi = float(eng["gap_m"][0]), float(eng["gap_m"][-1])
        out.append({"engagement": eng.get("engagement"), "observable": True, "gap_m": round(gap, 4),
                    "gap_err_m": round(min(gap - hi, lo - gap, 0.0) if gap > hi else (lo - gap if gap < lo else 0.0), 4),
                    "facing_err_a_deg": round((ya - to_b + 180) % 360 - 180, 3),
                    "facing_err_b_deg": round((yb - to_a + 180) % 360 - 180, 3),
                    "facing_tol_deg": eng.get("facing_tol_deg", 25.0)})
    return out


# --------------------------------------------------------------------------- propose
def propose(row, target: dict | None = None) -> dict:
    """One residual row -> the cheapest action that can fix it. Never guesses: no evidence -> unobservable."""
    target = target or {}
    if not row.get("observable"):
        return {"kind": "unobservable", "motion_id": row["motion_id"], "reason": row.get("reason")}
    if row.get("pose_dev_deg", 0.0) > POSE_TOL_DEG:
        return {"kind": "pipeline", "motion_id": row["motion_id"],
                "reason": f"the render does not honour the bound asset (pose dev {row['pose_dev_deg']} deg); "
                          "a knob cannot fix a pose the pipeline dropped"}
    if row.get("reversal_deg", 0.0) > REVERSAL_TOL_DEG:
        return {"kind": "regenerate", "motion_id": row["motion_id"], "why": "reseed",
                "reason": f"{row.get('reversal_joint')} bends {row['reversal_deg']} deg the wrong way in the "
                          "clip itself; amplitude scaling preserves the sign, so the sample must be replaced"}
    want_peak = target.get("peak_at_s")
    if want_peak is not None and row.get("peak_err_s") is not None:
        # the residual-free correction: ask for the beat directly (align is defined as "peak at T")
        if abs(row["peak_time_s"] - float(want_peak)) > PEAK_TOL_S:
            return {"kind": "knob", "motion_id": row["motion_id"], "section": "align",
                    "value": {"at_s": float(want_peak)},
                    "reason": f"peak at {row['peak_time_s']}s, beat is {want_peak}s"}
    want_amp = target.get("amplitude")
    if want_amp and row.get("per_joint_peak_deg"):
        cur = float((row["knobs"].get("amplitude") or {}).get("scale", 1.0))
        errs = []
        for j, want in want_amp.items():
            got = row["per_joint_peak_deg"].get(j)
            if got is None or got <= 1.0:
                continue
            errs.append(want / got)
        if errs:
            factor = float(np.clip(float(np.mean(errs)), 1.0 / (1 + MAX_AMPLITUDE_STEP), 1 + MAX_AMPLITUDE_STEP))
            new = float(np.clip(cur * factor, *knobs.AMPLITUDE_RANGE))
            if abs(new - cur) > 0.02:
                return {"kind": "knob", "motion_id": row["motion_id"], "section": "amplitude",
                        "value": {"scale": round(new, 4)},
                        "reason": f"excursion off by {factor:.2f}x vs target {want_amp}"}
    return {"kind": "converged", "motion_id": row["motion_id"]}


def knob_patch(current: dict, action: dict) -> dict:
    """The next knob set: an align action replaces align, an amplitude action multiplies amplitude.scale."""
    out = copy.deepcopy(current or knobs.defaults())
    if action.get("section") == "align":
        out["align"] = dict(action["value"])
    elif action.get("section") == "amplitude":
        out["amplitude"] = {**out.get("amplitude", {}), **action["value"]}
    return out


def converged(rows, targets) -> bool:
    for row in rows:
        if not row.get("observable"):
            return False
        if row.get("pose_dev_deg", 0.0) > POSE_TOL_DEG or row.get("reversal_deg", 0.0) > REVERSAL_TOL_DEG:
            return False
        t = (targets or {}).get(row["motion_id"]) or {}
        if t.get("peak_at_s") is not None and row.get("peak_err_s") is not None:
            if abs(row["peak_time_s"] - float(t["peak_at_s"])) > PEAK_TOL_S:
                return False
        for j, want in (t.get("amplitude") or {}).items():
            got = (row.get("per_joint_peak_deg") or {}).get(j)
            if got is None or abs(got - float(want)) > AMPLITUDE_TOL_DEG + 0.03 * float(want):
                return False
    return True


# --------------------------------------------------------------------------- loop
def step(prod, targets, items, trace) -> dict:
    """One refinement step: measure the current trace, propose, write the knobs, re-bake the plan."""
    rows = measure(trace, items)
    actions = [propose(r, (targets or {}).get(r["motion_id"])) for r in rows]
    patches = {}
    for a in actions:
        if a["kind"] == "knob":
            cur = patches.get(a["motion_id"]) or next(
                (r["knobs"] for r in rows if r["motion_id"] == a["motion_id"]), knobs.defaults())
            patches[a["motion_id"]] = knob_patch(cur, a)
    applied = {}
    if patches:
        path = knobs.knobs_path(prod)
        try:
            current = json.loads(path.read_text()) if path.exists() else {}
        except (OSError, ValueError):
            current = {}
        merged = {**current, "schema": knobs.SCHEMA,
                  "motions": {**(current.get("motions") or {}), **patches}}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(merged, indent=2, ensure_ascii=False))
        applied = knobs.rebake_production(prod)
    return {"rows": rows, "actions": actions, "knobs_written": patches, "rebake": applied,
            "converged": converged(rows, targets), "trace": str(getattr(trace, "path", ""))}


def loop(prod, targets, steps=2, bake=None, log=None) -> dict:
    """bake(): () -> Trace. At most ``steps`` refinement steps; every step is recorded."""
    from ..checks.motion_prior import _items

    history = []
    for i in range(max(1, int(steps))):
        trace = bake() if bake else None
        if trace is None:
            break
        items = _items(prod.root)
        res = step(prod, targets, items, trace)
        res["step"] = i
        history.append(res)
        if log:
            log("hy refine", step=i, converged=res["converged"],
                actions=[(a["kind"], a.get("motion_id")) for a in res["actions"]])
        if res["converged"]:
            break
    return {"schema": SCHEMA, "steps": history,
            "converged": bool(history) and history[-1]["converged"],
            "hy_generations": 0,      # knob steps never call HY; regenerate requests do (host decides)
            "regenerate_requests": [a for h in history for a in h["actions"] if a["kind"] == "regenerate"]}
