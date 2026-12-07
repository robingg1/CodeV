"""Built-in checks for a bound motion prior (HY pose asset + its knobs) against the ACTUAL render trace.

These close the loop the asset alone cannot: ``ir/compiler.contract_check`` compares the trace with the asset
the IR names, but nothing verified that the *knobs* did what they claim. Four observables, all measured on
``trace.json`` and never on the asset or on the plan:

  pose        the trace's local joint rotations vs the asset (the pose gate's own contract, re-run as a
              spec test so it shows up in the dailies report).
  tempo       the motion-energy peak time. With ``tempo.scale = r`` a feature that sits at ``t_base`` with
              r = 1 must sit at ``t0 + (t_base - t0)/r``; with ``align.at_s = T`` it must sit at T.
  amplitude   the peak SO(3) angle from rest of every masked joint must be ``a`` x the baseline peak.
              Joints whose baseline exceeds AMPLITUDE_LINEAR_MAX_DEG (near the Euler wrap) or that the hinge
              guard clamped are reported **unobservable**, not passed.
  staging     at each declared engagement time: the two actors' root distance and each one's facing error
              toward the other, both read from the trace's root positions / yaws.

**Unobservable is never a pass**: a quantity with no evidence is returned in the test's ``unobservable`` list
and the test raises only when the pipeline owes the evidence (a bound prior whose trace has no
``joint_quat``). Nothing here is inferred from the plan, the seed or the asset's own self-report.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from .base import fail_if
from .trace import Trace

PEAK_TOL_S = 3.0 / 24.0              # 3 frames at 24 fps
AMPLITUDE_TOL_DEG = 3.0              # numeric + resampling noise
AMPLITUDE_REL_TOL = 0.03
AMPLITUDE_LINEAR_MAX_DEG = 120.0     # beyond this the log-map angle wraps and scaling is not linear
STAGING_GAP_TOL_M = 0.12
STAGING_FACING_TOL_DEG = 12.0


def _items(root: Path):
    """[(motion_id, actor_id, interval, fps, asset, mask, parametric, provenance)] from the host's catalog."""
    cat = root / "01_ir" / "hy_motion" / "catalog.json"
    if not cat.is_file():
        return []
    try:
        doc = json.loads(cat.read_text())
        ir = json.loads((root / "01_ir" / "control_ir.json").read_text())
    except (OSError, ValueError):
        return []
    out = []
    for e in doc.get("entries") or []:
        m = next((x for x in ir.get("motions", []) if x["id"] == e["motion_id"]), None)
        if not m or not m.get("pose_source"):
            continue
        try:
            asset = json.loads(Path(m["pose_source"]["asset"]).read_text())
        except (OSError, ValueError):
            continue
        out.append({"motion_id": e["motion_id"], "actor_id": e["actor_id"], "interval": list(m["interval"]),
                    "fps": float(ir.get("fps", 24.0)), "asset": asset, "mask": list(m.get("joint_mask") or []),
                    "parametric": asset.get("parametric") or {}})
    return out


def _frames(interval, fps, n_frames):
    f0, f1 = math.ceil(interval[0] * fps - 1e-9), math.ceil(interval[1] * fps - 1e-9)
    return [f for f in range(f0, min(f1, n_frames))]


def _local_mats(trace, actor, joint, parent, frames):
    from ..render.scene_dsl.trace_map import JOINT_MAP, JOINT_PARENTS

    return trace.joint_local_rotations(actor, JOINT_MAP[joint], JOINT_MAP[JOINT_PARENTS[joint]], frames)


def _angle(R):
    from ..motion.knobs import _log

    return float(np.degrees(np.linalg.norm(_log(R))))


# --------------------------------------------------------------------------- pose
def prior_pose_test(root: Path, tol_deg: float = 2.0):
    """[harness] the render's local joint rotations match the bound prior asset (SO(3) per frame, 2°)"""

    def test_motion_prior_pose_deviation(tr):
        from ..ir.model import sample
        from ..motion.knobs import _log

        items = _items(root)
        if not items:
            return {"unobservable": "no bound prior in this production"}
        worst, unobs = {}, []
        for it in items:
            frames = _frames(it["interval"], it["fps"], tr.n_frames)
            if not frames or not tr.actors.get(it["actor_id"], {}).get("joint_quat"):
                unobs.append(f"{it['motion_id']}: joint_quat missing")
                continue
            curves = it["asset"].get("local_rotations", {})
            from ..motion.pose import euler_matrix

            for j in it["mask"]:
                if j not in curves:
                    continue
                try:
                    actual = _local_mats(tr, it["actor_id"], j, None, frames)
                except (KeyError, ValueError, IndexError, TypeError):
                    unobs.append(f"{it['motion_id']}.{j}")
                    continue
                exp = [euler_matrix(sample(curves[j], f / it["fps"])) for f in frames]
                err = max(float(np.degrees(np.linalg.norm(_log(E.T @ A)))) for E, A in zip(exp, actual))
                worst[f"{it['motion_id']}.{j}"] = round(err, 3)
        if unobs and not worst:
            fail_if(True, "unobservable: a bound prior is in the plan but the trace carries no joint "
                          "rotations for it: " + ", ".join(unobs[:6]))
        bad = {k: v for k, v in worst.items() if v > tol_deg}
        fail_if(bool(bad), "prior pose not honoured by the render: "
                + "; ".join(f"{k}: {v} deg" for k, v in sorted(bad.items())[:6]) + f" [tol {tol_deg} deg]")
        return {"max_deg_by_joint": worst, "tol_deg": tol_deg, "unobservable": unobs}

    return test_motion_prior_pose_deviation


# --------------------------------------------------------------------------- tempo / phase
def prior_tempo_test(root: Path, tol_s: float = PEAK_TOL_S):
    """[harness] the prior's motion-energy peak sits where tempo/align say (3 frames)"""

    def test_motion_prior_tempo(tr):
        from ..motion.knobs import PEAK_JOINTS, trace_energy_mark

        items = _items(root)
        if not items:
            return {"unobservable": "no bound prior in this production"}
        rows, unobs = [], []
        for it in items:
            par = it["parametric"]
            knobs = (par.get("knobs") or {})
            scale = float(knobs.get("tempo", {}).get("scale", 1.0))
            align = par.get("align_at_s")
            moved = abs(scale - 1.0) > 1e-9 or bool(par.get("phases")) or align is not None
            if not moved:
                continue
            frames = _frames(it["interval"], it["fps"], tr.n_frames)
            peak, _ = trace_energy_mark(tr, it["actor_id"], frames, PEAK_JOINTS, it["fps"],
                                    par.get("energy_mark_deg"))
            if peak is None:
                unobs.append(it["motion_id"])
                continue
            t0 = it["interval"][0]
            if align is not None and par.get("align_clamped"):
                unobs.append(f"{it['motion_id']}: align is clamped ({par.get('align_residual')} s off the beat), "
                             "the beat is unreachable with this clip")
                continue
            if align is not None:
                expected = float(align)
            elif par.get("phases") or scale == 1.0 and False:
                expected = par.get("predicted_mark_world_s")
            else:
                base = par.get("baseline_mark_world_s")
                if base is None:
                    unobs.append(f"{it['motion_id']}: baseline mark unknown")
                    continue
                expected = t0 + (float(base) - t0) / scale
            if expected is None:
                unobs.append(f"{it['motion_id']}: no predicted mark")
                continue
            rows.append({"motion": it["motion_id"], "measured_s": round(peak, 4),
                         "expected_s": round(expected, 4), "err_s": round(peak - expected, 4),
                         "tempo": scale, "align_at_s": align,
                         "tempo_clipped": bool((par.get("warp") or {}).get("tempo_clipped"))})
        fail_if(bool(unobs) and not rows, "unobservable: knobbed prior but no joint rotations in the trace: "
                + ", ".join(unobs[:6]))
        bad = [r for r in rows if abs(r["err_s"]) > tol_s]
        fail_if(bool(bad), "tempo/align knob not honoured: "
                + "; ".join(f"{r['motion']}: peak at {r['measured_s']}s, expected {r['expected_s']}s "
                            f"(err {r['err_s']:+.3f}s)" for r in bad[:4]) + f" [tol {tol_s * 1000:.0f} ms]")
        return {"rows": rows, "tol_s": tol_s, "unobservable": unobs}

    return test_motion_prior_tempo


# --------------------------------------------------------------------------- amplitude
def prior_amplitude_test(root: Path, tol_deg: float = AMPLITUDE_TOL_DEG):
    """[harness] the prior's joint excursion is amplitude.scale x the baseline peak (3°)"""

    def test_motion_prior_amplitude(tr):
        from ..motion.knobs import PEAK_JOINTS

        items = _items(root)
        if not items:
            return {"unobservable": "no bound prior in this production"}
        rows, unobs = [], []
        for it in items:
            par = it["parametric"]
            knobs = par.get("knobs") or {}
            a = float(knobs.get("amplitude", {}).get("scale", 1.0))
            per = knobs.get("amplitude", {}).get("joints") or {}
            if abs(a - 1.0) < 1e-9 and not per:
                continue
            base = par.get("baseline_window_peak_deg") or (par.get("baseline_centroid") or {}).get("per_joint_peak_deg") or {}
            clamped = par.get("clamped_by_joint") or {}
            frames = _frames(it["interval"], it["fps"], tr.n_frames)
            if not frames or not tr.actors.get(it["actor_id"], {}).get("joint_quat"):
                unobs.append(it["motion_id"])
                continue
            for j in it["mask"]:
                aj = float(per.get(j, a))
                if abs(aj - 1.0) < 1e-9 or j not in base or j not in PEAK_JOINTS:
                    continue
                if base[j] > AMPLITUDE_LINEAR_MAX_DEG:
                    unobs.append(f"{it['motion_id']}.{j} (baseline {base[j]} deg > "
                                 f"{AMPLITUDE_LINEAR_MAX_DEG:g}: rotation wraps, scaling not linear)")
                    continue
                if j in clamped:
                    unobs.append(f"{it['motion_id']}.{j} (hinge guard clamped {clamped[j]} frames)")
                    continue
                try:
                    ms = _local_mats(tr, it["actor_id"], j, None, frames)
                except (KeyError, ValueError, IndexError, TypeError):
                    unobs.append(f"{it['motion_id']}.{j}")
                    continue
                measured = max(_angle(m) for m in ms)
                expected = aj * float(base[j])
                tol = tol_deg + AMPLITUDE_REL_TOL * expected
                rows.append({"joint": f"{it['motion_id']}.{j}", "measured_deg": round(measured, 3),
                             "expected_deg": round(expected, 3), "scale": aj,
                             "err_deg": round(measured - expected, 3), "tol_deg": round(tol, 3)})
        fail_if(bool(unobs) and not rows, "unobservable: " + "; ".join(unobs[:6]))
        bad = [r for r in rows if abs(r["err_deg"]) > r["tol_deg"]]
        fail_if(bool(bad), "amplitude knob not honoured: "
                + "; ".join(f"{r['joint']}: {r['measured_deg']} deg, expected {r['expected_deg']} "
                            f"(x{r['scale']})" for r in bad[:6]))
        return {"rows": rows, "unobservable": unobs}

    return test_motion_prior_amplitude


# --------------------------------------------------------------------------- staging
def prior_staging_test(root: Path, gap_tol_m: float = STAGING_GAP_TOL_M):
    """[harness] at each declared engagement the two actors stand at the staged distance and face each other"""

    def test_motion_prior_staging(tr):
        path = root / "01_ir" / "hy_motion" / "stage.json"
        if not path.is_file():
            return {"unobservable": "no staging declaration in this production"}
        try:
            doc = json.loads(path.read_text())
        except (OSError, ValueError):
            fail_if(True, "unobservable: stage.json unreadable")
        rows, unobs = [], []
        for eng in doc.get("engagements") or []:
            if eng.get("status") == "unobservable":
                unobs.append(f"engagement {eng.get('engagement')}: {eng.get('reason')}")
                continue
            a, b = eng.get("actors") or [None, None]
            at = eng.get("at_s")
            if a not in tr.actors or b not in tr.actors or at is None:
                unobs.append(f"engagement {eng.get('engagement')}: actors/time missing from the trace")
                continue
            f = min(max(int(round(at * tr.fps)), 0), tr.n_frames - 1)
            try:
                pa, pb = np.asarray(tr.roots(a)[f], float), np.asarray(tr.roots(b)[f], float)
                ya, yb = float(tr.yaws(a)[f]), float(tr.yaws(b)[f])
            except (KeyError, IndexError, ValueError, TypeError) as exc:
                unobs.append(f"engagement {eng.get('engagement')}: {type(exc).__name__}")
                continue
            d = pb[:2] - pa[:2]
            gap = float(np.linalg.norm(d))
            to_b = math.degrees(math.atan2(d[1], d[0]))
            to_a = math.degrees(math.atan2(-d[1], -d[0]))
            err_a = (ya - to_b + 180) % 360 - 180
            err_b = (yb - to_a + 180) % 360 - 180
            rows.append({"engagement": eng.get("engagement"), "at_s": at,
                         "gap_m": round(gap, 4), "gap_target_m": eng.get("gap_m"),
                         "facing_err_a_deg": round(err_a, 3), "facing_err_b_deg": round(err_b, 3),
                         "facing_tol_deg": eng.get("facing_tol_deg")})
        fail_if(bool(unobs) and not rows, "unobservable: " + "; ".join(unobs[:6]))
        bad = []
        for r in rows:
            lo, hi = float(r["gap_target_m"][0]), float(r["gap_target_m"][-1])
            if r["gap_m"] < lo - gap_tol_m or r["gap_m"] > hi + gap_tol_m:
                bad.append(f"engagement {r['engagement']} @{r['at_s']}s: gap {r['gap_m']} m outside "
                           f"[{lo}, {hi}] ±{gap_tol_m}")
            tol = float(r["facing_tol_deg"] or STAGING_FACING_TOL_DEG)
            for side, err in (("a", r["facing_err_a_deg"]), ("b", r["facing_err_b_deg"])):
                if abs(err) > tol:
                    bad.append(f"engagement {r['engagement']} @{r['at_s']}s: actor {side} faces "
                               f"{err:+.1f} deg off the partner (tol {tol})")
        fail_if(bool(bad), "staging not honoured: " + "; ".join(bad[:6]))
        return {"rows": rows, "unobservable": unobs, "gap_tol_m": gap_tol_m}

    return test_motion_prior_staging


# --------------------------------------------------------------------------- hinge guard
def prior_reversal_test(root: Path, tol_deg: float = 10.0):
    """[harness] no knee/elbow inside a prior window bends the wrong way (10°)"""

    def test_motion_prior_no_reversal(tr):
        items = _items(root)
        if not items:
            return {"unobservable": "no bound prior in this production"}
        from ..motion.knobs import HINGES, HINGE_AXIS_DEG, _log

        bad, unobs, checked = [], [], 0
        for it in items:
            frames = _frames(it["interval"], it["fps"], tr.n_frames)
            if not frames or not tr.actors.get(it["actor_id"], {}).get("joint_quat"):
                unobs.append(it["motion_id"])
                continue
            for j, sign in HINGES.items():
                if j not in it["mask"]:
                    continue
                try:
                    ms = _local_mats(tr, it["actor_id"], j, None, frames)
                except (KeyError, ValueError, IndexError, TypeError):
                    unobs.append(f"{it['motion_id']}.{j}")
                    continue
                checked += 1
                worst = 0.0
                for i, m in enumerate(ms):
                    v = _log(m)
                    ang = float(np.linalg.norm(v))
                    if ang < 5.0 or abs(v[1]) / ang < math.cos(math.radians(HINGE_AXIS_DEG)):
                        continue
                    flex = math.copysign(math.degrees(ang), v[1])
                    worst = max(worst, flex * sign)
                if worst > tol_deg:
                    bad.append(f"{it['motion_id']}.{j}: {worst:.1f} deg the wrong way")
        fail_if(bool(unobs) and not checked, "unobservable: " + ", ".join(unobs[:6]))
        fail_if(bool(bad), "prior window contains reversed joints: " + "; ".join(bad[:6])
                + f" [tol {tol_deg:g} deg]")
        return {"windows_checked": checked, "tol_deg": tol_deg, "unobservable": unobs}

    return test_motion_prior_no_reversal


# --------------------------------------------------------------------------- reference mode
PERFORMED_MIN_DEG = 8.0          # broad motion-present check; preserving the prior is audited separately
PERFORMED_MAX_DEG = 20.0         # large outlier ROM must not make a legitimate local adaptation fail
PERFORMED_MIN_FRAC = 0.2


def _cards(root: Path) -> list:
    rdir = root / "01_ir" / "hy_motion" / "reference"
    try:
        ids = json.loads((root / "01_ir" / "hy_motion" / "reference.json").read_text()).get("motions") or []
        return [json.loads((rdir / f"{mid}.card.json").read_text()) for mid in ids]
    except (OSError, ValueError):
        return []


def reference_performed_test(root: Path):
    """[harness] every hard move with a HY reference is visibly performed in its window (coarse; similarity to the
    reference is reported, not gated)"""

    def test_motion_prior_reference_performed(tr):
        from ..motion.reference import GROUPS
        from ..motion.pose import quat_matrix
        from ..render.scene_dsl.trace_map import EXTRA_JOINT_MAP, JOINT_MAP

        rows, lazy, unobs = [], [], []
        for c in _cards(root):
            frames = _frames(c["interval_s"], tr.fps, tr.n_frames)
            if len(frames) < 2 or not tr.actors.get(c["actor_id"], {}).get("joint_quat"):
                unobs.append(c["motion_id"])
                continue
            exc = {}
            local = tr.actors[c["actor_id"]].get("joint_local_quat") or {}
            for j in {j for js in GROUPS.values() for j in js}:
                name = JOINT_MAP.get(j) or EXTRA_JOINT_MAP.get(j)
                q = local.get(name)
                if not q or any(f >= len(q) or q[f] is None for f in frames):
                    continue
                try:
                    ms = [quat_matrix(q[f]) for f in frames]
                except (KeyError, ValueError, IndexError, TypeError):
                    continue
                exc[j] = max(_angle(ms[0].T @ m) for m in ms)
            if not exc:
                unobs.append(c["motion_id"])
                continue
            ref = max(c["range_of_motion_deg"].values() or [0.0])
            need = min(PERFORMED_MAX_DEG, max(PERFORMED_MIN_DEG, PERFORMED_MIN_FRAC * ref))
            got = max(exc.values())
            group = {g: round(max(exc.get(j, 0.0) for j in js)) for g, js in GROUPS.items()}
            rows.append({"motion_id": c["motion_id"], "trace_max_deg": round(got), "reference_max_deg": ref,
                         "need_deg": round(need), "trace_by_group": group,
                         "reference_by_group": c["range_of_motion_deg"]})
            if got < need:
                lazy.append(f"{c['actor_id']}/{c['motion_id']} [{c['interval_s'][0]:g},{c['interval_s'][1]:g}) s: "
                            f"limbs move at most {got:.0f} deg (need >= {need:.0f}; the reference moves {ref:g})")
        fail_if(bool(unobs) and not rows, "unobservable: " + ", ".join(unobs[:6]))
        fail_if(bool(lazy), "hard move not performed: " + "; ".join(lazy[:4]))
        return {"motions": rows, "unobservable": unobs}

    return test_motion_prior_reference_performed


def reference_composed_test(root: Path):
    """[harness] a trusted host composition must reach the rendered trace for each reference."""
    def test_motion_prior_reference_composed(tr):
        from ..render.scene_dsl.trace_map import EXTRA_JOINT_MAP, JOINT_MAP

        report = tr.meta.get("motion_prior_compose") or {}
        actors = report.get("actors") or {}
        index = root / "01_ir" / "hy_motion" / "reference.json"
        try:
            ids = json.loads(index.read_text()).get("motions") or []
        except (OSError, ValueError):
            ids = []
        cards = _cards(root)
        missing = (["reference index unreadable"] if not ids and not cards else [])
        missing += [f"{mid}: missing reference card" for mid in ids
                   if mid not in {card["motion_id"] for card in cards}]
        observed = []
        for card in cards:
            aid, mid = card["actor_id"], card["motion_id"]
            row = actors.get(aid, {}).get(mid) or {}
            kept = row.get("prior_joints") or []
            if not row.get("frames") or not kept:
                missing.append(f"{aid}/{mid}: prior was not composed or was fully replaced")
                continue
            if (max(card.get("range_of_motion_deg", {}).values() or [0]) >= 30
                    and not row.get("prior_motion_joints")):
                missing.append(f"{aid}/{mid}: all visibly moving prior joints were replaced")
            joints = tr.actors.get(aid, {}).get("joint_local_quat") or {}
            valid, checked, changed = 0, 0, []
            for j, samples in (row.get("expected_local_quat") or {}).items():
                mapped = JOINT_MAP.get(j) or EXTRA_JOINT_MAP.get(j)
                rotations = joints.get(mapped) if mapped else None
                if not rotations:
                    continue
                valid += 1
                for frame, expected in samples.items():
                    frame = int(frame)
                    if frame >= len(rotations) or rotations[frame] is None:
                        missing.append(f"{aid}/{mid}: {j} has no rotation at frame {frame}")
                        continue
                    actual = rotations[frame]
                    dot = abs(sum(float(a) * float(b) for a, b in zip(expected, actual)))
                    angle = math.degrees(2 * math.acos(min(1.0, dot)))
                    checked += 1
                    if angle > 1.0:
                        changed.append(f"{j}@{frame}={angle:.1f}°")
            if not valid or not checked:
                missing.append(f"{aid}/{mid}: no observable retained joints in final trace")
            if changed:
                missing.append(f"{aid}/{mid}: prior overwritten after composition: " + ", ".join(changed[:3]))
            observed.append({"actor_id": aid, "motion_id": mid, "frames": row["frames"],
                             "prior_joints": len(kept), "authored_joints": row.get("authored_joints") or [],
                             "contact_ik_joints": row.get("contact_ik_joints") or [],
                             "observable_joints": valid, "checked_rotations": checked})
        fail_if(bool(missing), "prior use unobservable: " + "; ".join(missing[:5]))
        return {"motions": observed}

    return test_motion_prior_reference_composed


PIN_STILL_DEG = 0.5      # an authored joint moving less than this per frame ...
PIN_MIN_S = 0.25         # ... for this long ...
PIN_PRIOR_DEG = 30.0     # ... while the reference swings it by more than this is pinned (a clamp / frozen fit)
BURST_REPORT_S = 0.12    # report-only: the performed burst more than this away from the plan's beat


def _quat_angle(a, b) -> float:
    return math.degrees(2 * math.acos(min(1.0, abs(sum(float(x) * float(y) for x, y in zip(a, b))))))


def reference_pinned_test(root: Path):
    """[harness] an adapted ('replace') joint is not frozen at one angle while the reference swings it — the
    signature of an IK result clamped / flipped into place instead of an adapted performance"""

    def test_motion_prior_no_pinned_joint(tr):
        from ..render.scene_dsl.trace_map import EXTRA_JOINT_MAP, JOINT_MAP

        report = (tr.meta.get("motion_prior_compose") or {}).get("actors") or {}
        pinned, rows = [], []
        need = max(2, int(round(PIN_MIN_S * tr.fps)))
        for aid, moves in report.items():
            local = tr.actors.get(aid, {}).get("joint_local_quat") or {}
            for mid, row in moves.items():
                for j, samples in (row.get("authored_prior_quat") or {}).items():
                    q = local.get(JOINT_MAP.get(j) or EXTRA_JOINT_MAP.get(j) or "")
                    frames = sorted(int(f) for f in samples)
                    if not q or len(frames) < need:
                        continue
                    run = [frames[0]]
                    for f in frames[1:] + [None]:
                        still = (f is not None and f == run[-1] + 1 and f < len(q) and q[f] is not None
                                 and q[run[-1]] is not None and _quat_angle(q[run[-1]], q[f]) < PIN_STILL_DEG)
                        if still:
                            run.append(f)
                            continue
                        if len(run) >= need:
                            ref = [samples[str(g)] for g in run]
                            swing = max(_quat_angle(ref[0], r) for r in ref)
                            if swing > PIN_PRIOR_DEG:
                                pinned.append(f"{aid}/{mid} {j} frozen {run[0] / tr.fps:.2f}-{(run[-1] + 1) / tr.fps:.2f} s "
                                              f"while the reference swings it {swing:.0f}°")
                        run = [f] if f is not None else []
                rows.append({"actor_id": aid, "motion_id": mid,
                             "authored_joints": sorted((row.get("authored_prior_quat") or {}))})
        fail_if(bool(pinned), "pinned joints (clamped / frozen instead of adapted; adapt with an offset edit or "
                              "move the target, never clamp after IK): " + "; ".join(pinned[:4]))
        return {"motions": rows}

    return test_motion_prior_no_pinned_joint


def reference_impact_test(root: Path):
    """[harness, report-only] the performed burst of each hard move vs the plan's beat (the impact should land
    on the body's fastest moment); measured on the trace, reported for the dailies, never gated"""

    def test_motion_prior_impact_on_burst(tr):
        from ..motion.reference import LIMB_JOINTS
        from ..render.scene_dsl.trace_map import EXTRA_JOINT_MAP, JOINT_MAP

        report = (tr.meta.get("motion_prior_compose") or {}).get("actors") or {}
        rows, warn = [], []
        for aid, moves in report.items():
            local = tr.actors.get(aid, {}).get("joint_local_quat") or {}
            for mid, row in moves.items():
                w0, w1 = row.get("window_s") or (None, None)
                if w0 is None:
                    continue
                f0, f1 = max(1, int(math.ceil(w0 * tr.fps))), min(tr.n_frames - 1, int(w1 * tr.fps))
                speed = []
                for f in range(f0, f1 + 1):
                    s = 0.0
                    for j in LIMB_JOINTS:
                        q = local.get(JOINT_MAP.get(j) or EXTRA_JOINT_MAP.get(j) or "")
                        if q and f < len(q) and q[f] is not None and q[f - 1] is not None:
                            s += _quat_angle(q[f - 1], q[f])
                    speed.append(s)
                if not speed or max(speed) <= 0:
                    continue
                performed = (f0 + int(np.argmax(speed))) / tr.fps
                beat = row.get("beat_s")
                r = {"actor_id": aid, "motion_id": mid, "performed_peak_s": round(performed, 3),
                     "reference_peak_s": row.get("burst_peak_s"), "beat_s": beat}
                rows.append(r)
                if beat is not None and abs(performed - beat) > BURST_REPORT_S:
                    warn.append(f"{aid}/{mid}: body burst at {performed:.2f} s, plan beat {beat:.2f} s")
        return {"motions": rows, "report_only": True, "warnings": warn}

    return test_motion_prior_impact_on_burst


def rewrite_justified_test(root: Path):
    """[harness] every "replace" edit (the Coder's authored angles win over the reference) states why: a basis
    from reference.REPLACE_BASES and, except for contact_target, the card diagnostics (<motion_id>:H<n>) or the
    Body Inspector ("body_inspector") it answers. A replace without a measured reason discards a good prior."""

    def test_motion_prior_rewrite_justified(tr):
        from ..motion.reference import REPLACE_BASES

        report = tr.meta.get("motion_prior_compose") or {}
        health = {c["motion_id"]: {h["id"] for h in c.get("health") or []} for c in _cards(root)}
        bad, rows = [], []
        for e in report.get("edits") or []:
            if not isinstance(e, dict) or e.get("mode", "offset" if "offset" in e else "replace") != "replace":
                continue
            mid, basis = e.get("motion_id"), e.get("basis")
            diag = e.get("diag") or []
            diag = [diag] if isinstance(diag, str) else list(diag)
            where = f"{mid} {e.get('interval_s')} {','.join(e.get('joints') or [])}"
            rows.append({"motion_id": mid, "interval_s": e.get("interval_s"), "basis": basis, "diag": diag})
            if basis not in REPLACE_BASES:
                bad.append(f"{where}: basis {basis!r} (give one of {', '.join(REPLACE_BASES)})")
                continue
            if basis == "contact_target":
                continue
            known = health.get(mid, set())
            cited = [d for d in diag if d == "body_inspector" or d in known]
            if not cited:
                bad.append(f"{where}: basis {basis} cites {diag or 'nothing'}; the card of {mid} has "
                           f"{sorted(known) or 'no diagnostics'} - use knobs / offset edits, or cite the "
                           "Body Inspector finding (\"body_inspector\")")
        fail_if(bool(bad), "unjustified rewrite of the motion prior: " + "; ".join(bad[:4]))
        return {"replace_edits": rows}

    return test_motion_prior_rewrite_justified


KICK_TRACE_M = 0.7       # an ankle this high above the actor's floor while the other foot is down = a kick
SUPPORT_TRACE_M = 0.3
STRIKE_TRACE_MS = 6.5    # wrist speed relative to the pelvis = an arm strike (as reference.STRIKE_WRIST_MS)
EVENT_GAP_S = 0.25
EDGE_S = 0.15            # an event this close to a window that asks for it belongs to that window


INVERT_TRACE_M = 0.05    # legs (mean of knees + ankles) this far above the head = upside down (reference.INVERT_DZ)
INVERT_TRACE_S = 0.08


def trace_events(tr, actor: str) -> list:
    """Kicks / arm strikes / inversions (body upside down: a roll / flip) the PERFORMED body does (final trace,
    world positions): [{"t", "limb", "kind"}]."""
    J = tr.actors.get(actor, {}).get("joints") or {}
    need = ("hips", "ankle.L", "ankle.R", "wrist.L", "wrist.R")
    if any(not J.get(k) for k in need):
        return []
    try:
        P = {k: np.asarray(J[k], float) for k in need}
    except (TypeError, ValueError):
        return []
    n = min(len(v) for v in P.values())
    if n < 3:
        return []
    P = {k: v[:n] for k, v in P.items()}
    floor = float(min(P["ankle.L"][:, 2].min(), P["ankle.R"][:, 2].min()))
    out = []

    def peaks(val, ok):
        cand = [k for k in range(1, n - 1) if ok[k] and val[k] >= val[k - 1] and val[k] >= val[k + 1]]
        keep = []
        for k in sorted(cand, key=lambda k: -val[k]):
            if all(abs(k - j) / tr.fps >= EVENT_GAP_S for j in keep):
                keep.append(k)
        return sorted(keep)

    for side, other in (("L", "R"), ("R", "L")):
        h = P[f"ankle.{side}"][:, 2] - floor
        g = P[f"ankle.{other}"][:, 2] - floor
        for k in peaks(h, (h >= KICK_TRACE_M) & (g <= SUPPORT_TRACE_M)):
            out.append({"t": round(k / tr.fps, 2), "limb": f"{side.lower()}_leg", "kind": "kick"})
        w = np.linalg.norm(np.gradient(P[f"wrist.{side}"] - P["hips"], 1.0 / tr.fps, axis=0), axis=1)
        for k in peaks(w, w >= STRIKE_TRACE_MS):
            out.append({"t": round(k / tr.fps, 2), "limb": f"{side.lower()}_arm", "kind": "strike"})
    try:
        K = sum(np.asarray(J[k], float)[:n, 2] for k in ("knee.L", "knee.R", "ankle.L", "ankle.R")) / 4.0
        inv = K - np.asarray(J["head"], float)[:n, 2]
    except (KeyError, TypeError, ValueError, IndexError):
        inv = None
    if inv is not None and len(inv) == n:
        k = 0
        while k < n:
            if inv[k] > INVERT_TRACE_M:
                j = k
                while j + 1 < n and inv[j + 1] > INVERT_TRACE_M:
                    j += 1
                if (j - k + 1) / tr.fps >= INVERT_TRACE_S:
                    m = k + int(np.argmax(inv[k:j + 1]))
                    out.append({"t": round(m / tr.fps, 2), "t1": round(j / tr.fps, 2), "limb": "body",
                                "kind": "inversion"})
                k = j + 1
            else:
                k += 1
    return sorted(out, key=lambda e: e["t"])


def event_performed_test(root: Path):
    """[harness] a roll / flip the plan asks for is performed: the window whose expected events include an
    "inversion" (body upside down) must show one in the final trace - both knees above the head - within the
    window (+- EDGE_S), legs above the head. Coarse joint ROM (reference_performed) cannot see this: a crouch-and-stand moves the
    legs as much as a roll does."""

    def test_motion_prior_event_performed(tr):
        from ..motion.reference import expected_events

        report = (tr.meta.get("motion_prior_compose") or {}).get("actors") or {}
        rows, miss = [], []
        for c in _cards(root):
            plan = {"intent": c.get("intent"), "prior_class": c.get("prior_class"),
                    "expected_events": c.get("expected_events")}
            exp = [x for x in expected_events(plan) if x.get("kind") == "inversion"]
            if not exp:
                continue
            aid, mid = c["actor_id"], c["motion_id"]
            w = (report.get(aid, {}).get(mid) or {}).get("window_s") or c["interval_s"]
            got = [e for e in trace_events(tr, aid) if e["kind"] == "inversion"
                   and w[0] - EDGE_S <= e["t"] < w[1] + EDGE_S]
            rows.append({"actor_id": aid, "motion_id": mid, "window_s": w, "inversions": got})
            if not got:
                ref = [e for e in c.get("group_events") or [] if e.get("kind") == "inversion"]
                where = "; the reference clip turns over at " + ", ".join(
                    f"{e['t']:g}s ({e.get('motion_id')})" for e in ref) if ref else "; the reference never does"
                miss.append(f"{aid}/{mid} [{w[0]:g},{w[1]:g}) s: the plan asks for a roll / flip but the body "
                            f"never turns upside down (legs above the head){where}")
        fail_if(bool(miss), "inversion not performed: " + "; ".join(miss[:4]))
        return {"motions": rows}

    return test_motion_prior_event_performed


def duplicate_technique_test(root: Path):
    """[harness] a technique the plan asks for once is performed once: within one generated clip (a run-up +
    kick, a step + strike), a kick / strike of the requested kind must not ALSO show up in a neighbouring window
    that does not ask for it - the reference's own kick left in the run-up while the Coder rebuilt the kick in
    its window reads as two kicks. Measured on the final trace."""

    def test_motion_prior_no_duplicate_technique(tr):
        from ..motion.reference import expected_events

        cards = _cards(root)
        report = (tr.meta.get("motion_prior_compose") or {}).get("actors") or {}
        groups = {}
        for c in cards:
            g = (c["actor_id"], (c.get("provenance") or {}).get("group") or c["motion_id"])
            groups.setdefault(g, []).append(c)
        dup, rows = [], []
        for (aid, gid), cs in groups.items():
            exp = {c["motion_id"]: c.get("expected_events")
                   if c.get("expected_events") is not None else expected_events(c) for c in cs}
            kinds = {x["kind"] for v in exp.values() for x in v}
            if not kinds:
                continue
            win = {c["motion_id"]: tuple((report.get(aid, {}).get(c["motion_id"]) or {}).get("window_s")
                                         or c["interval_s"]) for c in cs}
            evs = trace_events(tr, aid)
            lo, hi = min(w[0] for w in win.values()), max(w[1] for w in win.values())
            for e in evs:
                if e["kind"] not in kinds or not lo <= e["t"] < hi:
                    continue
                asks = [m for m, v in exp.items() if any(x["kind"] == e["kind"] for x in v)
                        and win[m][0] - EDGE_S <= e["t"] < win[m][1] + EDGE_S]
                inside = next((m for m, w in win.items() if w[0] <= e["t"] < w[1]), None)
                rows.append({**e, "actor_id": aid, "motion_id": inside, "planned": bool(asks)})
                if not asks and inside is not None:
                    want = ", ".join(f"{m} [{win[m][0]:g},{win[m][1]:g})" for m, v in exp.items()
                                     if any(x["kind"] == e["kind"] for x in v))
                    dup.append(f"{aid}: {e['limb']} {e['kind']} at {e['t']:.2f} s in {inside} (not asked there; "
                               f"the {e['kind']} belongs to {want})")
        fail_if(bool(dup), "technique performed again outside its window (adapt the neighbouring window too - "
                           "amplitude / an offset that keeps the leg down - or move it with peak_at): "
                           + "; ".join(dup[:4]))
        return {"events": rows}

    return test_motion_prior_no_duplicate_technique


def tests(root: Path) -> list:
    """All prior built-ins for a production folder (empty when nothing is bound / referenced)."""
    ref_index = root / "01_ir" / "hy_motion" / "reference.json"
    if _cards(root):
        return [reference_performed_test(root), reference_composed_test(root), reference_pinned_test(root),
                reference_impact_test(root), rewrite_justified_test(root), duplicate_technique_test(root),
                event_performed_test(root)]
    if ref_index.is_file():
        try:
            if json.loads(ref_index.read_text()).get("motions"):
                return [reference_composed_test(root)]
        except (OSError, ValueError):
            return [reference_composed_test(root)]
    if not _items(root):
        return []
    out = [prior_pose_test(root), prior_tempo_test(root), prior_amplitude_test(root), prior_reversal_test(root)]
    # staging only counts when engagements are declared: an empty/absent stage.json is "not applicable",
    # which must not show up as a passed spec (unobservable != pass)
    try:
        doc = json.loads((root / "01_ir" / "hy_motion" / "stage.json").read_text())
    except (OSError, ValueError):
        doc = {}
    if (doc or {}).get("engagements"):
        out.append(prior_staging_test(root))
    return out
