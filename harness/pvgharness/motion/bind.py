"""Host-managed HY-Motion binding: hard span -> HY candidates -> screening -> pose assets -> control IR.

Runs only from PVGProduction._audit_motion_routes when IR + motion router + [hy_motion] are all on. The LLM never
names an asset: the host writes pose_source {asset, hash, root_policy: plan_override} + joint_mask onto exactly
the HARD motions of a screened span, each with its own asset whose interval_s is that motion's interval, all sliced
from the SAME clip generated over the whole span. Easy / medium bridges inside the span are never locked (they keep
the default path). Root path / yaw / action / timing stay the plan's.

Ownership: a pose_source is the host's only if catalog.json lists the same motion + asset + hash + mask; anything
else (incl. a hand-written source pointing into the asset dir) is manual and is never stripped or overwritten.

Loop safety: routing always sees the BASE IR (current IR minus the bindings this module wrote, recorded in
01_ir/hy_motion/binding.json), so the route ir_sha256 / user overrides refer to the Planner's plan, and writing a
pose never re-triggers generation. A re-plan changes the base hash: nothing from the old plan is re-authorized
(assets are re-sliced from the content-keyed generation cache for the new intervals).

Every failure is recorded as hard_unresolved with its reason; the IR then keeps the plan's default motion.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import uuid
from pathlib import Path

from .. import config
from .router import ir_sha

SCHEMA = "pvg-hy-motion/0.1"
MIN_SECONDS = 0.5
UNSUPPORTED_CUES = ("three_axis_root", "person_contact", "multi_actor_sync", "flip_airborne")
GEN_MARGIN_S = 0.1           # generate slightly longer than the span so the clip covers it without a time warp
CLAIMS = ("A bound span carries an HY local-joint pose prior that passed minimum screening. It does not solve "
          "hand-prop grip / contact IK, multi-person contact, three-axis root or clip stitching; root path and yaw "
          "are the plan's. The pose gate on the actual trace decides whether the render honoured the asset.")


def knobs_schema() -> str:
    from .knobs import SCHEMA as K

    return K


def hy_dir(p) -> Path:
    return p.ir_dir / "hy_motion"


def assets_dir(p) -> Path:
    return hy_dir(p) / "assets"


def _read(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False))
    os.replace(tmp, path)


def _host_owned(p, m, catalog) -> bool:
    """Exactly a binding this module wrote: catalog entry with the same motion + asset + hash (+ mask), the asset
    inside the host asset dir. Anything else -- incl. a hand-written pose_source pointing into that dir -- is manual."""
    source = m.get("pose_source")
    if not isinstance(source, dict) or not source.get("asset") or source.get("root_policy") != "plan_override":
        return False
    try:
        if not Path(source["asset"]).resolve().is_relative_to(assets_dir(p).resolve()):
            return False
    except (OSError, ValueError):
        return False
    return any(e.get("motion_id") == m.get("id") and e.get("actor_id") == m.get("actor_id")
               and e.get("asset") == source["asset"] and e.get("hash") == source.get("hash")
               and e.get("joint_mask") == m.get("joint_mask") for e in catalog)


def base_ir(p, ir: dict) -> dict:
    """The Planner's plan without the bindings this module wrote (exact copy when the IR is the one we wrote)."""
    rec = _read(hy_dir(p) / "binding.json") or {}
    if rec.get("applied_ir_sha256") == ir_sha(ir):
        base = _read(hy_dir(p) / "base_ir.json")
        if base is not None and ir_sha(base) == rec.get("base_ir_sha256"):
            return base
    entries = (_read(hy_dir(p) / "catalog.json") or {}).get("entries") or []
    base = copy.deepcopy(ir)
    for m in base.get("motions", []):
        if _host_owned(p, m, entries):
            m.pop("pose_source", None)
            m.pop("joint_mask", None)
    return base


def _span_text(motions) -> str:
    parts = []
    for m in motions:
        t = (m.get("intent") or m.get("action") or "").strip().rstrip(".")
        if t and (not parts or parts[-1] != t):
            parts.append(t)
    return (". Then ".join(parts) + ".")[:1000] if parts else ""


def _precheck(p, base, span, segs, motions, compiler_gate):
    hard = [s for s in segs if s["tier"] == "hard"]
    bad = [s for s in hard if s["route"] != "prior_candidate"]
    if bad:
        return "unsupported_capability: " + ",".join(sorted({b for s in bad for b in s.get("blockers", [])}))
    # the clip is generated over the WHOLE span: a bridge needing three-axis root / contact / flips blocks it too
    blocked = sorted({c for s in segs for c in UNSUPPORTED_CUES if c in s.get("cues", {}) or c in s.get("blockers", [])})
    if blocked:
        return "unsupported_capability: " + ",".join(blocked)
    if not span.get("fits_hy_12s") or span["interval_s"][1] - span["interval_s"][0] > 12.0:
        return "span_longer_than_12s"
    if span["interval_s"][1] - span["interval_s"][0] < MIN_SECONDS:
        return f"span_shorter_than_{MIN_SECONDS:g}s"
    if base.get("entry", "make_spec.py") != "make_spec.py":
        return f"entry_pose_unobservable:{base.get('entry')}"      # main.js has no joint_quat / pose lowering
    if not compiler_gate:
        return "compiler_pose_gate_off (PVG_IR + PVG_MOTION_ROUTER must be on for the compiler)"
    if any(mid not in motions or motions[mid]["actor_id"] != span["actor_id"] for mid in span["motion_ids"]):
        return "span_motion_mismatch"
    if any(motions[mid].get("pose_source") for mid in span["motion_ids"]):
        return "manual_pose_source_present"
    return None


ARM_JOINTS = ("l_shoulder", "l_elbow", "l_wrist", "r_shoulder", "r_elbow", "r_wrist")


def _produce(p, base, resolved, span, hard_ids, cfg, log, spec=None, grip=False):
    from ..ir.compiler import _yaw
    from ..ir.model import sample
    from . import knobs
    from .pose import load_pose_asset
    from .prior_hy import MAX_SECONDS, generate
    from .select import RULES_VERSION, screen, select
    from .smplh import LOCAL_JOINTS, Clip, heading_track, tilt_deg

    import numpy as np

    spec = spec or {}
    by_id = {m["id"]: m for m in base["motions"]}
    rby_id = {m["id"]: m for m in resolved.motions}
    ms = sorted((by_id[mid] for mid in span["motion_ids"]), key=lambda m: (m["interval"][0], m["id"]))
    t0, t1 = span["interval_s"]
    text = _span_text(ms)
    # tempo/align consume source seconds: generate with headroom so scale>1 and a later contact beat are legal
    head = 1.0
    try:
        from . import stage
        head = stage.tempo_headroom(spec)
    except (ImportError, TypeError, ValueError):
        head = 1.0
    gen_s = round(min(MAX_SECONDS, (t1 - t0) * head + GEN_MARGIN_S), 4)
    plan_yaw = sum(_yaw(sample(rby_id[m["id"]]["root_orientation"], m["interval"][1]))
                   - _yaw(sample(rby_id[m["id"]]["root_orientation"], m["interval"][0])) for m in ms)
    gen = generate(cfg, text, gen_s, log=log)
    if log:     # cache hits are logged, not recorded in the routes: a resume must not rewrite motion_routes.json
        log("hy candidates", span=[t0, t1], cache={str(s): g["cache"] for s, g in gen.items()})
    fps = float(base.get("fps", 24.0))
    results, clips = {}, {}
    for seed in cfg.seeds:
        g = gen[seed]
        row = {"gen_key": g["key"]}
        if g.get("error") or g.get("npz") is None:
            results[seed] = {**row, "metrics": {}, "reasons": [g.get("error") or "missing_output"]}
            continue
        row["npz_sha256"] = hashlib.sha256(Path(g["npz"]).read_bytes()).hexdigest()
        try:
            clip = Clip(g["npz"], (t0, t1))
        except (ValueError, OSError) as exc:
            results[seed] = {**row, "metrics": {}, "reasons": [f"conversion_failed: {exc}"]}
            continue
        clips[seed] = clip
        results[seed] = {**row, **screen(clip, fps, plan_yaw)}
    chosen = select(results)
    weights = next(iter(gen.values()))["inputs"]["weights_sha256"]
    record = {"text": text, "generation_duration_s": gen_s, "config": cfg.public(), "weights_sha256": weights,
              "screen_rules": RULES_VERSION, "selected_seed": chosen,
              "candidates": {str(s): r for s, r in results.items()},
              "bridges_default_path": [m["id"] for m in ms if m["id"] not in hard_ids]}
    bindings, catalog = {}, []
    if chosen is None:
        return record, bindings, catalog
    # experimental (PVG_HY_GRIP_ARMS=free): in a hand-prop span (prop_grip) the HY arms know nothing about the
    # prop, so locking them makes the grip impossible; the prior then drives torso + legs only and the Coder keeps
    # the arms (grip IK), scored on the trace. Default (unset) = the full-body lock.
    grip = bool(grip) and os.environ.get("PVG_HY_GRIP_ARMS", "").strip().lower() == "free"
    mask = [j for j in LOCAL_JOINTS if not (grip and j in ARM_JOINTS)]
    record_mask = {"joint_mask": mask, "arms_free_for_grip": bool(grip)}
    adir = assets_dir(p)
    adir.mkdir(parents=True, exist_ok=True)
    source0 = knobs.Source(gen[chosen]["npz"])
    base_peak = source0.energy_mark()
    record.update(record_mask)
    record["parametric"] = {"knob_schema": knobs.SCHEMA, "version": knobs.VERSION,
                            "source_available_s": round(source0.avail_s, 4), "baseline_centroid": base_peak,
                            "tempo_headroom": head, "generation_duration_s": gen_s,
                            "ranges": {"tempo.scale": list(knobs.TEMPO_RANGE),
                                       "amplitude.scale": list(knobs.AMPLITUDE_RANGE),
                                       "align.at_s": "inside the motion interval"}}
    for m in ms:
        if m["id"] not in hard_ids:     # easy / medium bridges are never locked: they keep the default path
            continue
        prov = {"generator": "hy_motion_subprocess", "repo": str(cfg.repo), "model": cfg.model,
                "weights_sha256": weights, "text": text, "seed": chosen, "cfg": cfg.cfg, "threads": cfg.threads,
                "gen_key": results[chosen]["gen_key"], "source_npz_sha256": results[chosen]["npz_sha256"],
                "motion_id": m["id"], "actor_id": m["actor_id"], "base_ir_sha256": ir_sha(base),
                "screen_rules": RULES_VERSION}
        # the host's default knobs: the operator's request (hy_stage.json) + the per-actor contact beat
        mk = copy.deepcopy(knobs.defaults())
        pa = (spec.get("per_actor") or {}).get(m["actor_id"]) or {}
        pm = (spec.get("per_motion") or {}).get(m["id"]) or {}
        for req in (pa.get("knobs"), pm.get("knobs")):
            for section, body in (req or {}).items():
                if section not in mk or not isinstance(body, dict):
                    continue
                if section == "amplitude":
                    joints = {**(mk["amplitude"].get("joints") or {}), **(body.get("joints") or {})}
                    scale = body.get("scale", mk["amplitude"]["scale"])
                    mk["amplitude"] = {"scale": scale}
                    if joints:
                        mk["amplitude"]["joints"] = joints
                else:
                    mk[section] = {**mk[section], **body}
        beat = pa.get("align")
        if isinstance(beat, dict) and beat.get("at_s") is not None and m["interval"][0] <= beat["at_s"] <= m["interval"][1]:
            mk["align"] = {"at_s": float(beat["at_s"])}
        try:
            mk = knobs.normalize(mk, mask)        # a host request outside the ranges is a config error, logged
        except knobs.KnobError as exc:
            if log:
                log("hy knobs rejected", motion=m["id"], reason=str(exc))
            mk = copy.deepcopy(knobs.defaults())
        times = knobs.frame_times(m["interval"][0], m["interval"][1], fps)
        P, Rr = clips[chosen].root(times)
        yaw = heading_track(Rr)
        # the clip was generated over the whole span [t0, t1): this motion starts (m.t0 - t0) into it
        asset, rep = knobs.build(source0, m["interval"], fps, mk, mask, provenance=prov, base_peak=base_peak,
                                 src0=float(m["interval"][0]) - float(t0),
                                 align=mk.get("align", {}).get("at_s"),
                                 root_reference={"note": "HY native root; NOT consumed "
                                                         "(root_policy=plan_override, the IR root path/yaw render)",
                                                 "yaw_total_deg": round(float(yaw[-1] - yaw[0]), 3),
                                                 "tilt_deg_max": round(float(max(tilt_deg(r) for r in Rr)), 3),
                                                 "horizontal_drift_m": round(float(np.linalg.norm(P[-1, :2] - P[0, :2])), 4)})
        asset["provenance"].update({"span_s": list(span["interval_s"]),
                                    "src_window_s": [rep["src0_s"], round(rep["src0_s"] + rep["warp"]["source_seconds"], 6)],
                                    "time_warp_k": rep["warp"]["source_rate_mean"]})
        data = knobs.bytes_of(asset)
        sha = hashlib.sha256(data).hexdigest()
        path = adir / f"{m['id']}.{sha[:16]}.json"
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
            tmp.write_bytes(data)
            os.replace(tmp, path)
        source = {"asset": str(path.resolve()), "hash": sha, "root_policy": "plan_override"}
        load_pose_asset(source, mask, m["interval"], fps)            # the compiler's own contract, before binding
        bindings[m["id"]] = (source, mask)
        record.setdefault("parametric_reports", {})[m["id"]] = {
            "knobs": rep["knobs"], "knob_digest": rep["knob_digest"], "warp": rep["warp"],
            "src0_s": rep["src0_s"], "align_clamped": rep["align_clamped"], "clamped_frames": rep["clamped_frames"],
            "baseline_mark_world_s": rep["baseline_mark_world_s"], "source_available_s": round(source0.avail_s, 4)}
        catalog.append({"actor_id": m["actor_id"], "motion_id": m["id"], "interval_s": list(m["interval"]),
                        "span_s": [t0, t1], "asset": source["asset"], "hash": sha, "joint_mask": mask,
                        "seed": chosen, "gen_key": results[chosen]["gen_key"], "knobs": rep["knobs"],
                        "knob_digest": rep["knob_digest"]})
    return record, bindings, catalog


def apply(p, base: dict, routes: dict, cfg=None, log=None) -> tuple:
    """-> (routes with hy_motion section + per-segment prior status, IR changed?). Never raises for HY problems.
    Default ``[hy_motion].mode = "reference"``: the clip is a reference for the Coder (motion/reference.py),
    nothing is bound into the IR. ``"lock"``: the legacy per-frame pose binding below."""
    from . import reference

    if reference.mode() == "reference":
        return reference.apply(p, base, routes, cfg=cfg, log=log)
    if reference.load_index(p):
        reference.clear(p)
    from ..ir.compiler import resolve
    from .prior_hy import HYConfig, HYFailure, HYUnavailable

    doc = copy.deepcopy(routes)
    base_sha = ir_sha(base)
    info = {"schema": SCHEMA, "input_ir_sha256": base_sha, "claims": CLAIMS, "spans": []}
    segs = {s["motion_id"]: s for s in doc["segments"]}
    motions = {m["id"]: m for m in base.get("motions", [])}
    compiler_gate = config.motion_router_enabled() and config.ir_enabled()
    bindings, catalog, resolved = {}, [], None
    from . import stage
    spec = stage.load_spec(p)
    for i, span in enumerate(doc["hard_spans"]):
        in_span = [segs[mid] for mid in span["motion_ids"] if mid in segs]
        rec = {"span": i, "actor_id": span["actor_id"], "motion_ids": list(span["motion_ids"]),
               "interval_s": list(span["interval_s"]),
               "open_blockers": sorted({b for s in in_span for b in s.get("blockers", [])})}
        reason = _precheck(p, base, span, in_span, motions, compiler_gate)
        span_bind = {}
        if reason is None:
            try:
                resolved = resolved or resolve(base)
                cfg = cfg or HYConfig.from_settings()
                r, span_bind, cat = _produce(p, base, resolved, span,
                                             {s["motion_id"] for s in in_span if s["tier"] == "hard"}, cfg, log,
                                             spec=spec, grip=any("prop_grip" in (s.get("blockers") or [])
                                                                 or "prop_grip" in (s.get("cues") or {})
                                                                 for s in in_span))
                rec.update(r)
                catalog += cat
                if r["selected_seed"] is None:
                    reason = "no_candidate_passed: " + "; ".join(
                        f"seed {s}: {','.join(c['reasons'])}" for s, c in r["candidates"].items())
            except HYUnavailable as exc:
                reason = f"hy_unavailable: {exc}"
            except HYFailure as exc:
                reason = f"hy_failed: {exc}"
            except (ValueError, KeyError, IndexError, TypeError, OSError) as exc:
                reason = f"asset_failed: {type(exc).__name__}: {exc}"
                span_bind = {}
        rec.update(status="bound" if reason is None else "hard_unresolved", reason=reason)
        info["spans"].append(rec)
        bindings.update(span_bind)
    target = copy.deepcopy(base)
    for m in target.get("motions", []):
        if m["id"] in bindings:
            m["pose_source"], m["joint_mask"] = copy.deepcopy(bindings[m["id"]][0]), list(bindings[m["id"]][1])
    # Multi-actor staging: the host aligns the solo clips (facing / distance at the declared beat). Applied to
    # the plan's own root curves, recorded with before/after numbers; unobservable quantities are never guessed.
    stage_report = None
    if spec and bindings:
        try:
            edits, stage_report = stage.plan(target, spec)
            if edits:
                target = stage.apply(target, edits)
                if log:
                    log("hy staging", edits=len(edits),
                        corrected=[e["actor_id"] for e in edits])
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            stage_report = {"schema": stage.SCHEMA, "error": f"{type(exc).__name__}: {exc}", "engagements": []}
    if bindings:
        try:
            resolve(target)
        except (ValueError, KeyError, OSError) as exc:
            for rec in info["spans"]:
                if rec["status"] == "bound":
                    rec.update(status="hard_unresolved", reason=f"ir_validation_failed: {exc}")
            target, bindings, catalog = copy.deepcopy(base), {}, []
    for rec in info["spans"]:
        for mid in rec["motion_ids"]:
            s = segs.get(mid)
            if s is None:
                continue
            if s["tier"] != "hard":       # bridge: the clip spans it, but the default path renders it
                s["prior"] = {"span": rec["span"], "status": "bridge_default_path"}
            elif rec["status"] == "bound":
                s["status"] = "prior_bound"
                src = bindings[mid][0]
                s["prior"] = {"span": rec["span"], "asset": src["asset"], "hash": src["hash"],
                              "seed": rec["selected_seed"], "verification": "pose gate on the actual render trace"}
            else:
                s["status"] = "hard_unresolved"
                s["prior"] = {"span": rec["span"], "status": "hard_unresolved", "reason": rec["reason"]}
    target_sha = ir_sha(target)
    info["applied_ir_sha256"] = target_sha
    doc["hy_motion"] = info
    d = hy_dir(p)
    _write(d / "base_ir.json", base)
    _write(d / "catalog.json", {"schema": SCHEMA, "base_ir_sha256": base_sha, "entries": catalog})
    _write(d / "binding.json", {"base_ir_sha256": base_sha, "applied_ir_sha256": target_sha,
                                "motions": {mid: {"asset": b[0]["asset"], "hash": b[0]["hash"]}
                                            for mid, b in bindings.items()}})
    if stage_report is not None:
        _write(d / "stage.json", {**stage_report, "windows": stage.windows(target, spec),
                                  "applied_ir_sha256": target_sha})
    _write(d / "knobs.json", {"schema": knobs_schema(), "note": "the host's default knobs per bound motion; "
                              "shot_code/pose_knobs.json (Coder-editable) overrides them",
                              "motions": {mid: (e.get("knobs") or {}) for mid, e in
                                          ((m["id"], next((c for c in catalog if c["motion_id"] == m["id"]), {}))
                                           for m in base.get("motions", []) if m["id"] in bindings) if e}})
    changed = _read(p.ir_path) != target
    if changed:
        _write(p.ir_path, target)
    return doc, changed


def strip(p, ir: dict) -> bool:
    """HY switched off after an earlier HY run: drop exactly the host-owned bindings from the IR (manual poses stay).
    -> IR changed?"""
    from . import reference

    if reference.load_index(p):
        reference.clear(p)
    base = base_ir(p, ir)
    if base == ir:
        return False
    _write(p.ir_path, base)
    return True
