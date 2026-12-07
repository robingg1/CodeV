"""Additive IR checks. Legacy tests and their thresholds are deliberately unchanged."""
from __future__ import annotations

import numpy as np

from .base import fail_if
from ..render.scene_dsl.pvgdsl.frame_axis import event_window, frame_of


def required_contact_report(tr, event):
    """Endpoint-specific solver certificates cover every frame, not merely the start."""
    interval = event["interval"] if "interval" in event else [event["at"], event["at"] + 1 / tr.fps]
    f0, f1 = event_window(*interval, tr.fps, tr.n_frames)
    rows = []
    for i, contact in enumerate(event.get("contacts", [])):
        hits = [e for e in tr.contact_events
                if all(e.get(k) == contact.get(k) for k in ("a", "b", "part_a", "part_b"))
                and e.get("frame", tr.n_frames) <= f0 and e.get("frame_end", -1) >= f1
                and e.get("source") == "contacts" and e.get("kind") == "interval"]
        if len(hits) != 1:
            rows.append({"id": f"{event['id']}:{i}", "verdict": "fail",
                         "message": "missing or ambiguous required endpoint/full-window solver certificate",
                         "tested_frames": [], "required_frames": list(range(f0, f1 + 1))})
            continue
        hit = hits[0]
        residual = hit.get("residual_max")
        readable = residual is not None and np.isfinite(residual)
        passed = readable and residual <= contact["tol"] and hit.get("ok") is True
        rows.append({"id": f"{event['id']}:{i}", "verdict": "pass" if passed else "fail" if readable else "unobservable",
                     "message": "actual solver whole-window maximum, canonical endpoint match",
                     "measured": residual, "tolerance": contact["tol"],
                     "tested_frames": list(range(f0, f1 + 1)) if readable else [],
                     "required_frames": list(range(f0, f1 + 1))})
    return rows


def required_events_test(events, dependencies=()):
    """Missing actual Event records fail before any order comparison (G3)."""
    def test_motion_ir_required_events(tr):
        actual = tr.d.get("ir_event_observations", {})
        missing = []; bounds = {}
        for event in events:
            if event.get("contacts"):
                rows = required_contact_report(tr, event)
                if any(x["verdict"] != "pass" for x in rows):
                    missing.append(event["id"])
                else:
                    interval = event["interval"] if "interval" in event else [event["at"], event["at"] + 1 / tr.fps]
                    f0, f1 = event_window(*interval, tr.fps, tr.n_frames)
                    # These bounds come from matched actual engine certificates, not planned status labels.
                    hits = [x for x in tr.contact_events if x.get("frame", tr.n_frames) <= f0 and x.get("frame_end", -1) >= f1
                            and any(all(x.get(k) == c.get(k) for k in ("a", "b", "part_a", "part_b")) for c in event["contacts"])]
                    bounds[event["id"]] = (max(x["frame"] for x in hits) / tr.fps,
                                             (min(x["frame_end"] for x in hits) + 1) / tr.fps)
            else:
                obs = actual.get(event["id"])
                if (not obs or obs.get("status") != "completed" or obs.get("source") in {None, "plan", "compiler_label"}
                        or obs.get("actual_start") is None or obs.get("actual_end") is None):
                    missing.append(event["id"])
                else:
                    bounds[event["id"]] = (obs["actual_start"], obs["actual_end"])
        fail_if(bool(missing), "required events missing/not completed/unobservable: " + ", ".join(missing))
        bad = []
        for event in events:
            for previous in event.get("dependencies", []):
                if previous not in bounds:
                    bad.append(f"missing predecessor {previous}")
                elif bounds[previous][1] > bounds[event["id"]][0] + 1e-9:
                    bad.append(f"{previous}.end={bounds[previous][1]} > {event['id']}.start={bounds[event['id']][0]}")
        for dep in dependencies:
            if dep["predecessor"]["kind"] != "event" or dep["successor"]["kind"] != "event":
                bad.append(f"unsupported dependency observer {dep['id']}")
                continue
            a, b = dep["predecessor"]["id"], dep["successor"]["id"]
            if a not in bounds or b not in bounds:
                bad.append(f"{dep['id']}: required dependency endpoint missing")
                continue
            if dep["relation"] == "requires_pass":
                continue
            reference = bounds[a][1] if dep["relation"] == "after_completion" else bounds[a][0]
            lag = bounds[b][0] - reference
            lo, hi = dep["lag_range"]
            if not lo - 1e-9 <= lag <= hi + 1e-9:
                bad.append(f"{dep['id']}: actual lag {lag}s outside [{lo},{hi}]")
        fail_if(bool(bad), "event order: " + "; ".join(bad))
        return {"required_events": len(events), "actual_bounds": bounds}
    test_motion_ir_required_events.__doc__ = "[IR G3] all required actual events complete before checking DAG/lag"
    return test_motion_ir_required_events


def phase_report(tr, motion, sample_curve, tolerance_frames=2):
    """G1 geometric witness, explicitly unsupported for unregistered dance phases.

    Locomotion progress is measured from actual root distance; turn progress uses actual
    signed yaw. This does not claim semantic classification of complex local body poses.
    """
    action = motion["action"]
    if action not in {"walk", "run", "turn", "stand", "hold"}:
        return {"id": motion["id"], "verdict": "unobservable",
                "message": f"no registered phase observer for {action!r}", "tested_frames": [], "required_frames": []}
    actor = motion["actor_id"]
    if actor not in tr.actors:
        return {"id": motion["id"], "verdict": "unobservable", "message": "actual actor missing"}
    t0, t1 = motion["interval"]
    f0, f1 = event_window(t0, t1, tr.fps, tr.n_frames)
    frames = list(range(f0, min(f1 + 1, tr.n_frames)))
    if len(frames) < 2:
        return {"id": motion["id"], "verdict": "unobservable", "message": "phase interval contains fewer than 2 samples"}
    roots = tr.roots(actor)
    yaws = tr.yaws(actor)
    if len(roots) <= frames[-1] or len(yaws) <= frames[-1] or not np.isfinite(roots[frames]).all() or not np.isfinite(yaws[frames]).all():
        return {"id": motion["id"], "verdict": "unobservable", "message": "actual phase features incomplete"}
    if action in {"stand", "hold"}:
        displacement = float(np.max(np.linalg.norm(roots[frames] - roots[frames[0]], axis=1)))
        yaw_change = float(np.max(np.abs(yaws[frames] - yaws[frames[0]])))
        passed = displacement <= motion.get("path_tolerance", 0.02) and yaw_change <= motion.get("yaw_tolerance", 1.0)
        return {"id": motion["id"], "verdict": "pass" if passed else "fail", "message": "actual stationary phase features",
                "measured": {"displacement_m": displacement, "yaw_delta_deg": yaw_change},
                "tested_frames": frames, "required_frames": frames}
    if action == "turn":
        delta = sample_curve(motion["root_orientation"], t1) - sample_curve(motion["root_orientation"], t0)
        if abs(delta) < 1e-6:
            return {"id": motion["id"], "verdict": "unobservable", "message": "zero-angle turn has no phase witness"}
        origin = sample_curve(motion["root_orientation"], frames[0] / tr.fps)
        observed = (yaws[frames] - yaws[frames[0]]) / delta
        expected = np.asarray([(sample_curve(motion["root_orientation"], f / tr.fps) - origin) / delta for f in frames])
    else:
        times = sorted({t0, t1} | {k["t"] for k in motion["root_path"]["keys"] if t0 <= k["t"] <= t1})
        P = np.asarray([sample_curve(motion["root_path"], t) for t in times])
        distance = float(np.sum(np.linalg.norm(np.diff(P, axis=0), axis=1)))
        if distance < 1e-6:
            return {"id": motion["id"], "verdict": "unobservable", "message": "moving action has no displacement witness"}
        observed = np.r_[0, np.cumsum(np.linalg.norm(np.diff(roots[frames], axis=0), axis=1))] / distance
        start = sample_curve(motion["phase"], frames[0] / tr.fps)
        expected = np.asarray([sample_curve(motion["phase"], f / tr.fps) - start for f in frames])
    # Timing residual uses duration*progress only for explicitly linear phase. Other
    # profiles need an inverse curve observer rather than a made-up frame tolerance.
    if motion["phase"].get("interpolation", "linear") != "linear" or len(motion["phase"]["keys"]) != 2:
        return {"id": motion["id"], "verdict": "unsupported", "message": "nonlinear phase inverse observer not implemented"}
    residual = float(np.max(np.abs(observed - expected)) * (t1 - t0) * tr.fps)
    return {"id": motion["id"], "verdict": "pass" if residual <= tolerance_frames else "fail",
            "message": "actual root/yaw geometric progress (not compiler action labels)",
            "measured": {"max_timing_error_frames": residual}, "tolerance": tolerance_frames,
            "tested_frames": frames, "required_frames": frames}


def boundary_limits_test(certificates, tolerance_z=0.01):
    """G4 requires analytic one-sided endpoint certificates, never normal frame dz."""
    def test_motion_ir_one_sided_root_boundaries(tr):
        bad = []
        for cert in certificates:
            if not all(k in cert for k in ("left", "right", "source_hash")):
                bad.append(f"{cert.get('id')}: unobservable one-sided boundary certificate")
                continue
            residual = abs(cert["left"]["position"][2] - cert["right"]["position"][2])
            if residual > tolerance_z:
                bad.append(f"{cert['id']}: one-sided root Z jump {residual:.6f} m > {tolerance_z:.2f} m")
        fail_if(bool(bad), "IR root boundary: " + "; ".join(bad))
        return {"boundaries": len(certificates), "tolerance_z_m": tolerance_z, "observation": "analytic_compiled_curve_certificate"}
    test_motion_ir_one_sided_root_boundaries.__doc__ = "[IR G4] analytic single-sided root Z limits differ by <=1 cm"
    return test_motion_ir_one_sided_root_boundaries
