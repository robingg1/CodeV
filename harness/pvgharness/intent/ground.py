"""Harness glue of the reference-intent grounder (only imported when [ref_grounder].enabled / PVG_REF_GROUNDER).

    load_job      -> job_reference_meta(): dataset roles / sidecars (assets.json, read-only) + detector result
    production    -> ground_refs(): 00_intent/detect.json (always) and, for trigger / review, the deterministic
                     sidecar parse 00_intent/reference_intent.json; never raises, never calls a model
    director      -> director_block(): only for trigger with bound intents
    planner       -> load_intents(): the document the Planner binds into the IR (needs [ir] too)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

from .detect import detect
from .sidecar import build_reference_intent, intent_digest, open_items, parse_sidecar

INTENT_DIR = "00_intent"
DETECT_FILE = "detect.json"
INTENT_FILE = "reference_intent.json"


def _project_dir() -> Path:
    from ..config import PROJECT_DIR
    return PROJECT_DIR


def job_reference_meta(jsonl, row: dict, refs: List[dict], user_prompt: str, task_caption: str) -> dict:
    """pictures_meta from the dataset's <jsonl dir>/<package_id>/assets.json (if any) + the detector result."""
    pid = row.get("package_id") or ""
    assets_path = Path(jsonl).resolve().parent / pid / "assets.json" if pid else None
    assets, err = {}, None
    if assets_path is not None and assets_path.is_file():
        try:
            assets = json.loads(assets_path.read_text())
        except ValueError as e:
            err = f"assets.json unreadable: {e}"
    pics = {p.get("picture_n"): p for p in assets.get("pictures") or []}
    sidecars = {d.get("picture_n"): d.get("coordinates_path") for d in assets.get("derived") or []
                if d.get("coordinates_path")}
    roots = [_project_dir(), Path(jsonl).resolve().parent]
    meta = []
    for k, ref in enumerate(refs, 1):
        a = pics.get(k, {})
        m = {"n": k, "role": a.get("role"), "sha256": ref.get("sha256"),
             "assets_sha256": a.get("sha256"), "assets_input_sha256": a.get("input_sha256")}
        sc = sidecars.get(k)
        if sc:
            p = Path(sc) if Path(sc).is_absolute() else next((r / sc for r in roots if (r / sc).exists()), roots[0] / sc)
            m.update(sidecar_path=str(p), sidecar_ok=p.is_file())
        if a.get("intent_override") in ("trigger", "skip"):
            m["intent_override"] = a["intent_override"]
        meta.append(m)
    res = detect(user_prompt or None, task_caption or None, meta)
    from .sidecar import _SIDECAR_WORD
    return {"assets_path": str(assets_path) if assets_path and assets_path.is_file() else None,
            "assets_error": err, "pictures_meta": meta, "detect": res,
            "caption_cites_sidecar": bool(_SIDECAR_WORD.search(task_caption)) if task_caption else None}


def _write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False, default=str))


def ground_refs(prod, *, refresh: bool = False) -> dict:
    """The ground_refs production step. Returns {"decision", "tier", "status", ...}; writes only 00_intent/."""
    d = prod.root / INTENT_DIR
    src = prod.source or {}
    rg = src.get("ref_grounder")
    if rg is None:      # free-text shoot (no jsonl row): the brief is the user's text, pictures carry no roles
        meta = [{"n": k} for k in range(1, len(prod.images) + 1)]
        up, cap = src.get("user_prompt") or prod.prompt, None
        rg = {"assets_path": None, "pictures_meta": meta, "detect": detect(up, None, meta), "from": "prompt"}
    else:
        up, cap = src.get("user_prompt") or "", rg.get("caption_cites_sidecar")
    if refresh:
        import copy
        import hashlib

        rg = copy.deepcopy(rg)
        for m in rg["pictures_meta"]:
            n = int(m["n"])
            if 1 <= n <= len(prod.images):
                m["sha256"] = hashlib.sha256((prod.root / prod.images[n - 1]).read_bytes()).hexdigest()
            if m.get("sidecar_path"):
                m["sidecar_ok"] = Path(m["sidecar_path"]).is_file()
        rg["detect"] = detect(up, None, rg["pictures_meta"])
    det = rg["detect"]
    _write(d / DETECT_FILE, {**det, "pictures_meta": rg["pictures_meta"], "assets_path": rg.get("assets_path"),
                             "assets_error": rg.get("assets_error")})
    out = {"decision": det["decision"], "tier": det["tier"], "triggered_pictures": det["triggered_pictures"]}
    if det["tier"] == "skip":
        if refresh and (d / INTENT_FILE).exists():
            empty = {"schema": "pvg-ref-intent/0.1", "status": "skip", "intents": [], "conflicts": [],
                     "pictures": [], "detector": det}
            empty["digest"] = intent_digest(empty)
            _write(d / INTENT_FILE, empty)
        prod.log("grounder", "reference intent: skip", decision=det["decision"], n_images=det["n_images"])
        return {**out, "status": "skip"}
    status, problems, parsed = "ok", [], {}
    try:
        roots = [_project_dir()]
        if src.get("jsonl"):
            roots.append(Path(src["jsonl"]).parent)
        for m in rg["pictures_meta"]:
            if not m.get("sidecar_path"):
                continue
            pic = {"sha256": m.get("assets_sha256"), "input_sha256": m.get("assets_input_sha256")}
            parsed[int(m["n"])] = pr = parse_sidecar(Path(m["sidecar_path"]), pic, m.get("sha256"), roots)
            if not pr["all_ok"]:
                status = "partial"
                problems.append({"picture_n": m["n"], "failed": [c for c in pr["checks"] if not c["ok"]]})
        for p in det.get("pictures", []):
            if p.get("sidecar_status") in ("declared_missing", "invalid"):
                status = "partial"
                problems.append({"picture_n": p["picture_n"], "sidecar_status": p["sidecar_status"]})
        doc = build_reference_intent(prod.root.name if not src.get("package_id") else src["package_id"],
                                     up, cap, det, rg["pictures_meta"], parsed)
    except Exception as e:  # noqa: BLE001 — the grounder must never stop a production
        status = "partial"
        problems.append({"error": f"{type(e).__name__}: {e}"})
        doc = {"schema": "pvg-ref-intent/0.1", "case_id": src.get("package_id"), "pictures": [], "intents": [],
               "conflicts": [], "observations": [], "calibrations": []}
    doc.update(status=status, problems=problems, digest=None)
    doc["digest"] = intent_digest({k: v for k, v in doc.items() if k != "digest"})
    _write(d / INTENT_FILE, doc)
    bound = [i["id"] for i in doc["intents"] if i.get("status") == "bound"]
    prod.log("grounder", "reference intent parsed", decision=det["decision"], status=status,
             n_intents=len(doc["intents"]), bound=bound, open=open_items(doc), problems=problems or None)
    return {**out, "status": status, "bound": bound, "open": open_items(doc)}


def load_intents(prod) -> Optional[dict]:
    f = prod.root / INTENT_DIR / INTENT_FILE
    if not f.exists():
        return None
    try:
        return json.loads(f.read_text())
    except ValueError:
        return None


def director_block(prod) -> Optional[str]:
    """Sidecar block (text-confirmed trigger with bound intents) + the Grounder agent's summary (when it ran);
    None when neither applies (the brief stays byte-identical)."""
    blocks = [b for b in (_sidecar_block(prod), _grounding_block(prod) if prod.images else None) if b]
    return "\n".join(blocks) if blocks else None


def _grounding_block(prod) -> Optional[str]:
    from .grounder_agent import load_grounding

    doc = load_grounding(prod)
    if not doc or doc.get("status") == "not_requested":
        return None
    if doc.get("status") != "ok":
        veto = unavailable_holds(doc.get("reason")) if doc.get("status") == "unavailable" else True
        return (f"REFERENCE GROUNDING unavailable ({doc.get('reason')}): the harness has no validated reading of the "
                "pictures. Treat anything you take from them for layout / routes / cameras as your own assumption and "
                "list it under Assumptions" + ("; the take cannot be approved without it." if veto else "."))
    from .grounding import director_summary

    return director_summary(doc)


def _sidecar_block(prod) -> Optional[str]:
    doc = load_intents(prod)
    if not doc or (doc.get("detector") or {}).get("decision") != "trigger":
        return None
    bound = [i for i in doc.get("intents", []) if i.get("status") == "bound"]
    if not bound:
        return None
    L = ["REFERENCE INTENT (harness, deterministic from the coordinate sidecar of the picture(s) the user's text "
         "binds; user-authored: it overrides any path you would otherwise invent):"]
    for i in bound:
        m = i.get("metric") or {}
        if i["kind"] == "waypoint_at":
            L.append(f"- {i['id']}: <Picture {i['picture_n']}> waypoint {i['waypoint']} at t={m['t']:g} s, position "
                     f"{m['position']} m in that sidecar's own world frame, tolerance {m['tol_m']:g} m")
        else:
            L.append(f"- {i['id']} ({i['kind']}): {i['statement']}")
    L.append("Place these in your set with ONE rigid transform per picture (rotation about Z + translation, no "
             "scale): keep their relative geometry, distances and timing exactly, and say the transform you chose "
             "under Assumptions. The sidecar's metres are the user's contract; do not re-derive them from the image.")
    pending = [i for i in doc.get("intents", []) if i.get("status") == "needs_user"]
    if pending or any(not c.get("decided_by") for c in doc.get("conflicts", [])):
        L.append("Not decided by the user (do not resolve them yourself; list them under Assumptions as open): "
                 + "; ".join(f"{i['id']}: {i.get('why', i['statement'])}" for i in pending)
                 + "".join(f"; {c['id']}" for c in doc.get("conflicts", []) if not c.get("decided_by")))
    return "\n".join(L)


def hold_reasons(prod, ir_report: Optional[dict] = None) -> List[str]:
    """Why a take must not be approved under the grounder (M5): open plan issues, unbound required intents in the
    latest plan report, undecided conflicts / needs_user intents; with the Grounder agent (pictures present) also
    grounding_unavailable, its open user items, intent_coverage failures and grounding gate rows that did not pass
    on the actual trace (soft or unobservable included). Preview is still delivered."""
    reasons = [f"plan_issue_open:{(i.get('description') or '')[:120]}" for i in prod.plan_issues]
    rep = prod.ir_dir / "plan_report.json"
    if prod.ir_enabled and rep.exists():
        try:
            rows = json.loads(rep.read_text()).get("constraint_results", [])
        except ValueError:
            rows = []
        reasons += [f"plan_issue_open:{r['id']}" for r in rows
                    if str(r.get("id", "")).startswith("intent_bound:") and r.get("verdict") != "pass"]
    doc = load_intents(prod)
    if doc:
        reasons += open_items(doc)
    if getattr(prod, "ref_grounder_enabled", False) and prod.images:
        reasons += grounding_hold_reasons(prod, ir_report)
    return reasons


# grounding.json status "unavailable" reasons that are the AGENT's failure (time-out, backend, no accepted document):
# nobody re-runs it in a batch, so by default they are reported, not a veto. "invalid" (a status-ok document whose
# digest / crops / inputs no longer check) and "missing" (the step never ran) still hold.
AGENT_FAILURES = ("inputs_unreadable", "vision_off", "backend_no_images", "agent_error", "no_accepted_submission")


HOLD_MODES = ("hold", "advise_if_visual_ok")
# Grounding bookkeeping holds that do not override a fresh visual+L0 approval under hold_mode="advise_if_visual_ok"
VISUAL_OVERRIDABLE_PREFIXES = ("grounding_open:", "intent_coverage:", "grounding_gate:", "grounding_unbound:",
                               "grounding_sidecar:")


def hold_mode() -> str:
    """[ref_grounder].hold_mode / PVG_GROUNDER_HOLD_MODE: "auto" = "advise_if_visual_ok" under
    [motion_prior_v2] or [checks].authority="coder", else "hold" | "hold" (every hold reason vetoes) |
    "advise_if_visual_ok" (grounding bookkeeping holds become advisories when the take already passed L0 and
    received a fresh visual approval from the Verifier)."""
    from .. import config
    from ..checks.authority import coder_mode

    raw = str(config.setting("ref_grounder", "hold_mode", "auto", "PVG_GROUNDER_HOLD_MODE")).strip().lower()
    if raw in HOLD_MODES:
        return raw
    return "advise_if_visual_ok" if (config.motion_prior_v2() or coder_mode()) else "hold"


def split_visual_overridable(reasons: List[str]) -> tuple:
    """-> (hard_holds, overridable_holds) for hold_mode='advise_if_visual_ok'."""
    hard, soft = [], []
    for r in reasons:
        if str(r).startswith(VISUAL_OVERRIDABLE_PREFIXES):
            soft.append(r)
        else:
            hard.append(r)
    return hard, soft


def unavailable_holds(reason: Optional[str]) -> bool:
    """[ref_grounder].unavailable / PVG_GROUNDER_UNAVAILABLE: "advise" (default) = an agent failure is reported, not
    a veto | "hold" = every unavailable grounding vetoes (the pre-2026-10-29 rule)."""
    from .. import config

    mode = str(config.setting("ref_grounder", "unavailable", "advise", "PVG_GROUNDER_UNAVAILABLE")).strip().lower()
    return mode == "hold" or reason not in AGENT_FAILURES


def _grounder_policy() -> tuple:
    """(advisory_open_holds, soft_gate_holds) — [ref_grounder].advisory_open / .soft_gate ("hold" = the old rule)."""
    from .. import config

    adv = str(config.setting("ref_grounder", "advisory_open", "assume", "PVG_GROUNDER_ADVISORY_OPEN")).strip().lower()
    soft = str(config.setting("ref_grounder", "soft_gate", "advise", "PVG_GROUNDER_SOFT_GATE")).strip().lower()
    return adv == "hold", soft == "hold"


def refresh_actual_report(prod, ir_report: Optional[dict], trace_path) -> Optional[dict]:
    """ir_report with its actual-trace contract report re-run when the plan changed after the take was rendered
    (a replan after the review): the take's own trace judged against the CURRENT plan instead of a
    "stale_actual_report" veto nobody can clear. Unchanged when it is current or nothing can be re-run."""
    if not ir_report or not trace_path or not prod.ir_enabled or not prod.ir_path.exists():
        return ir_report
    rep = ir_report.get("post_raster_report") or ir_report.get("contract_report")
    try:
        from ..ir.compiler import contract_check, resolve
        from ..ir.model import digest

        ir = json.loads(prod.ir_path.read_text())
        if rep is not None and rep.get("grounding_ir_hash") == digest(resolve(ir).to_dict()):
            return ir_report
        aliases = (ir_report.get("manifest") or {}).get("aliases")
        fresh = contract_check(ir, trace_path, aliases)
    except Exception:  # noqa: BLE001 — keep the stored report (and its stale verdict)
        return ir_report
    return {**ir_report, "post_raster_report": fresh, "refreshed": True}


def grounding_advisories(prod, ir_report: Optional[dict] = None) -> List[dict]:
    """What the grounding hold no longer vetoes (advisory user items taken at their default_candidate, soft gate
    rows that did not pass): reported with the take, never silent."""
    adv: List[dict] = []
    grounding_hold_reasons(prod, ir_report, advisories=adv)
    return adv


def grounding_hold_reasons(prod, ir_report: Optional[dict] = None, advisories: Optional[List[dict]] = None) -> List[str]:
    """Grounding reasons that veto approval. Only what the Grounder itself marks BLOCKING (open_items.blocking /
    blocking needs_user conflicts) and HARD gate rows that do not pass hold the take. Advisory needs_user items
    (a default_candidate is given; nobody answers them in an unattended batch) are taken at their default and soft
    gate rows are advisory — both go to `advisories` (with [ref_grounder].advisory_open / .soft_gate = "hold"
    they hold, the pre-2026-10-29 rule)."""
    from .binding import GroundingBinder, load_valid
    from .grounder_agent import load_grounding

    adv = advisories if advisories is not None else []
    hold_adv, hold_soft = _grounder_policy()
    raw = load_grounding(prod)
    if (raw or {}).get("status") == "not_requested":    # agent_gate = "director" grounded no picture: nothing to hold
        adv.append({"kind": "grounding_not_requested", "id": "director", "untagged": (raw.get("request") or {}).get("untagged")})
        return []
    doc = load_valid(prod)
    sidecar = load_intents(prod) or {}
    if doc is None:
        reason = ((raw or {}).get("reason") if (raw or {}).get("status") == "unavailable" else None) \
            or ("invalid" if raw else "missing")
        if unavailable_holds(reason):
            return [f"grounding_unavailable:{reason}"]
        adv.append({"kind": "grounding_unavailable", "id": reason, "detail": str(raw.get("detail") or "")[:200]})
        return ["grounding_sidecar:partial"] if sidecar.get("status") == "partial" else []
    out = ["grounding_sidecar:partial"] if sidecar.get("status") == "partial" else []
    blocking = list((doc.get("open_items") or {}).get("blocking") or [])
    out += [f"grounding_open:{x}" for x in blocking]
    user_open = [i for i in doc.get("intents") or [] if i.get("status") == "needs_user"
                 and i.get("authority") == "user_explicit" and i["id"] not in blocking]
    ks = {k for i in user_open for k in i.get("conflicts") or []}
    linked = [c for c in doc.get("conflicts") or [] if c["id"] in ks and c.get("status") == "needs_user"
              and c["id"] not in blocking]
    if hold_adv:
        out += [f"grounding_open:{i['id']}" for i in user_open]
        out += [f"grounding_open:{c['id']}" for c in linked if f"grounding_open:{c['id']}" not in out]
    else:
        defaults = {c["id"]: c.get("default_candidate") for c in doc.get("conflicts") or []}
        for i in user_open:
            adv.append({"kind": "assumed_default", "id": i["id"], "intent_kind": i.get("kind"),
                        "default": next((defaults[k] for k in i.get("conflicts") or [] if defaults.get(k)), None)
                        or i.get("default_candidate")})
        adv += [{"kind": "assumed_default", "id": c["id"], "default": c.get("default_candidate")} for c in linked]
    if not prod.ir_enabled:
        if any(i.get("enforce") == "hard_candidate" for i in doc.get("intents") or []):
            out.append("grounding_unbound:ir_off (no plan binds the grounding's hard candidates)")
        return out
    if not prod.ir_path.exists():
        return out + ["intent_coverage:no_plan"]
    try:
        ir = json.loads(prod.ir_path.read_text())
        if sidecar:
            for c in ir.get("constraints") or []:
                source = c.get("source_intent") or {}
                if source.get("reference_intent_digest") and source["reference_intent_digest"] != sidecar.get("digest"):
                    out.append(f"grounding_sidecar:stale_binding:{c['id']}")
        b = GroundingBinder(doc, (ir.get("provenance") or {}).get("reference_grounding"))
        cov = b.coverage(ir)
    except Exception as e:  # noqa: BLE001 — an unreadable plan is a hold, not a crash
        return out + [f"intent_coverage:error:{type(e).__name__}: {e}"[:200]]
    out += [f"intent_coverage:{r['intent_id'] or r.get('kind')}:{(r.get('reason') or '')[:120]}"
            for r in cov["rows"] if r["verdict"] not in ("pass", "advisory")]
    adv += [{"kind": "intent_coverage_advisory", "id": r["intent_id"], "reason": (r.get("reason") or "")[:300]}
            for r in cov["rows"] if r["verdict"] == "advisory"]
    gcs = [c for c in ir.get("constraints") or [] if (c.get("source_intent") or {}).get("grounding_digest")]
    gi = [c["id"] for c in gcs]
    strength = {c["id"]: c.get("strength", "hard") for c in gcs}
    gated = [cid for cid in gi if hold_soft or strength[cid] == "hard"]      # rows whose failure vetoes
    rep = (ir_report or {}).get("post_raster_report") or (ir_report or {}).get("contract_report")
    if gi and rep is None:
        if gated:
            out.append("grounding_gate:not_checked (no actual-trace contract report for this take)")
        else:
            adv.append({"kind": "grounding_soft", "id": "not_checked", "verdict": "no actual-trace contract report"})
    elif gi:
        from ..ir.compiler import resolve
        from ..ir.model import digest

        if rep.get("grounding_ir_hash") != digest(resolve(ir).to_dict()):
            if gated:
                return out + ["grounding_gate:stale_actual_report"]
            adv.append({"kind": "grounding_soft", "id": "stale_actual_report", "verdict": "stale"})
            return out
        rows = {r["id"]: r for r in rep.get("constraint_results") or []}
        for cid in gi:
            r = rows.get(cid)
            if r is None or r.get("verdict") != "pass":
                v = (r or {}).get("verdict", "missing")
                if cid in gated:
                    out.append(f"grounding_gate:{cid}:{v}")
                else:
                    adv.append({"kind": "grounding_soft", "id": cid, "verdict": v,
                                "message": str((r or {}).get("message") or "")[:200]})
    return out
