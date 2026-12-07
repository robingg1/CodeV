"""Deterministic coordinate-sidecar parsing and the pvg-ref-intent/0.1 document (no model calls).

The parser checks that the fetched overlay matches the sidecar. The builder creates one
``waypoint_at`` intent per calibration waypoint, with text spans found by pattern, tolerance only from the user's own words (never invented).

Status rules (the harness never decides for the user):
  bound       text confirmed the picture (detector trigger), the sidecar validated, the text states a tolerance
              and does not contradict the sidecar's time
  needs_user  anything else (role prior only, no tolerance in the text, text/sidecar time conflict, a sidecar
              element without a world-space value)
The sidecar's metric coordinates are a user-designed contract, not a measurement of the image (REPORT §3.2): they
are never re-checked against overlay pixels.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Dict, List, Optional

SCHEMA = "pvg-ref-intent/0.1"
PARSER_VERSION = "sidecar-parse/1.0"
BINDABLE = ("waypoint_at",)              # intent kinds the IR can enforce (registered plan + actual observers)
ROLE_MAP = {"scene_overlay": "annotation_overlay", "layout": "layout_diagram"}   # dataset words -> plan words

_TOL = re.compile(r"(?:误差|偏差|容差|偏离)[^。；;\n]{0,10}?(?:不超过|不大于|不得超过|小于|≤|<=|在)\s*(\d+(?:\.\d+)?)\s*"
                  r"(厘米|cm|米|m)(?![A-Za-z])|\b(?:within|tolerance(?:\s+of)?)\s+(\d+(?:\.\d+)?)\s*(cm|m)\b", re.I)
_SIDECAR_WORD = re.compile(r"JSON|sidecar|坐标文件|随图坐标", re.I)


def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _resolve(path: str, roots: List[Path]) -> Path:
    p = Path(path)
    if p.is_absolute():
        return p
    for r in roots:
        if (r / p).exists():
            return r / p
    return roots[0] / p if roots else p


def parse_sidecar(path: Path, picture: Optional[dict] = None, fetched_sha256: Optional[str] = None,
                  roots: Optional[List[Path]] = None) -> dict:
    """picture: the dataset's assets.json picture entry (sha256 / input_sha256); fetched_sha256: sha of the bytes
    the job loaded for this picture. Never raises: an unreadable / inconsistent sidecar is a failed check."""
    from PIL import Image

    roots = list(roots or [])
    picture = picture or {}
    checks: List[dict] = []

    def chk(name, ok, detail=""):
        checks.append({"check": name, "ok": bool(ok), "detail": str(detail)})
    path = Path(path)
    out = {"parser_version": PARSER_VERSION, "sidecar_path": str(path), "sidecar_sha256": None, "checks": checks,
           "all_ok": False, "gaps": [], "data": None}
    try:
        raw = path.read_bytes()
        d = json.loads(raw)
    except (OSError, ValueError) as e:
        chk("sidecar_readable", False, f"{type(e).__name__}: {e}")
        return out
    out["sidecar_sha256"] = hashlib.sha256(raw).hexdigest()
    try:
        base, ov, cal, outp = d["base"], d["overlay"], d["calibration"], d["output"]
        W, H = int(base["width_px"]), int(base["height_px"])
        base_p = _resolve(base["source_path"], roots)
        chk("base_file_exists", base_p.is_file(), base_p)
        if base_p.is_file():
            chk("base_sha_matches_sidecar", sha256_file(base_p) == base["sha256"])
            with Image.open(base_p) as im:
                chk("base_size_matches_sidecar", list(im.size) == [W, H], im.size)
        out_p = _resolve(outp["path"], roots)
        chk("overlay_png_exists", out_p.is_file(), out_p)
        if out_p.is_file():
            osha = sha256_file(out_p)
            chk("overlay_sha_matches_sidecar", osha == outp["sha256"])
            chk("overlay_sha_matches_assets_input_sha", osha == picture.get("input_sha256"))
            with Image.open(out_p) as im:
                chk("overlay_same_size_as_base", list(im.size) == [W, H], im.size)
        chk("assets_base_sha_matches", picture.get("sha256") == base["sha256"])
        px = {w["n"]: (w["x"], w["y"]) for w in ov["waypoints_px"]}
        nm = {w["n"]: (w["u"], w["v"]) for w in ov["waypoints_normalized"]}
        err = max((max(abs(px[n][0] / W - nm[n][0]), abs(px[n][1] / H - nm[n][1])) for n in px), default=0.0)
        chk("px_normalized_consistent", sorted(px) == sorted(nm) and err < 1e-4, f"max |px/size - uv| = {err:.2e}")
        ww = cal["world_waypoints_m"]
        chk("world_ids_match_px_ids", sorted(w["n"] for w in ww) == sorted(px))
        chk("world_times_increasing", all(a["time_s"] < b["time_s"] for a, b in zip(ww, ww[1:])))
        if fetched_sha256 is not None:      # harness-only check: the job loaded exactly this overlay
            chk("fetched_bytes_match_overlay", fetched_sha256 == outp["sha256"])
    except (KeyError, TypeError, ValueError, OSError) as e:
        chk("sidecar_schema", False, f"{type(e).__name__}: {e}")
        return out
    gaps = []
    if "axes" not in cal and "frame" not in cal:
        gaps.append("calibration declares no axis convention (up axis / handedness / +y direction); z-up is inferred")
    if ov.get("continuation_px") and "continuation_world" not in cal:
        gaps.append("continuation_px given but no world continuation / end point / end time")
    if cal.get("status") == "manual_image_calibration":
        gaps.append("status=manual_image_calibration: world waypoints are hand-placed, no camera intrinsics/extrinsics")
    out.update(all_ok=all(c["ok"] for c in checks), gaps=gaps, data=d)
    return out


# ------------------------------------------------------------------ text evidence
def _spans(text: str, pattern: str, field: str = "user_prompt") -> List[dict]:
    return [{"field": field, "start": m.start(), "end": m.end(), "text": m.group(0)}
            for m in re.finditer(pattern, text or "")]


def tolerance_m(text: str):
    """(metres, span) of the user's own position tolerance, or (None, None)."""
    m = _TOL.search(text or "")
    if not m:
        return None, None
    v, unit = (m.group(1), m.group(2)) if m.group(1) else (m.group(3), m.group(4))
    val = float(v) / (100.0 if unit.lower() in ("厘米", "cm") else 1.0)
    return val, {"field": "user_prompt", "start": m.start(), "end": m.end(), "text": m.group(0)}


def waypoint_text(text: str, n: int):
    """(stated time or None, spans) for waypoint n."""
    timed = list(re.finditer(rf"(\d+(?:\.\d+)?)\s*(?:秒|s)\s*(?:时|后)?\s*(?:到达?|抵达|经过|飞到|过)\s*{n}\s*号(?:路)?点", text or ""))
    timed += list(re.finditer(rf"\b(?:at|by)\s+(\d+(?:\.\d+)?)\s*s(?:econds?)?\b[^.。]{{0,30}}?\bwaypoint\s*{n}\b", text or "", re.I))
    spans = [{"field": "user_prompt", "start": m.start(), "end": m.end(), "text": m.group(0)} for m in timed]
    spans += _spans(text, rf"从\s*{n}\s*号(?:路)?点出发")
    if not spans:
        spans = _spans(text, rf"(?<!\d){n}\s*号(?:路)?点|\bwaypoint\s*{n}\b")[:1]
    times = sorted({float(m.group(1)) for m in timed})
    return (times[0] if len(times) == 1 else None), spans, times


# ------------------------------------------------------------------ reference intent
def build_reference_intent(case_id: str, user_prompt: str, caption_cites_sidecar: Optional[bool], detect: dict,
                           pictures_meta: List[dict], parsed: Dict[int, dict]) -> dict:
    """parsed: {picture_n: parse_sidecar(...)} for every picture that declares a sidecar; caption_cites_sidecar:
    whether the (PE) task_caption mentions the coordinate file (None = no caption)."""
    up = user_prompt or ""
    by_pic = {p["picture_n"]: p for p in detect.get("pictures", [])}
    tol, tol_span = tolerance_m(up)
    intents, conflicts, observations, calibrations, pictures = [], [], [], [], []
    for m in pictures_meta:
        n = int(m["n"])
        role = m.get("role")
        pr = parsed.get(n)
        dp = by_pic.get(n, {})
        entry = {"picture_n": n, "role_declared": role, "role": ROLE_MAP.get(role, role),
                 "detect_decision": dp.get("decision", "skip"), "grounded": False}
        if m.get("sha256"):
            entry["fetched_sha256"] = m["sha256"]
        if m.get("sidecar_path"):
            entry["sidecar_path"] = str(m["sidecar_path"])
        if pr is not None:
            entry.update(sidecar_sha256=pr["sidecar_sha256"], sidecar_valid=pr["all_ok"],
                         failed_checks=[c["check"] for c in pr["checks"] if not c["ok"]])
        pictures.append(entry)
        if pr is None or not pr["all_ok"]:
            continue
        d, sc = pr["data"], pr["sidecar_sha256"]
        entry.update(grounded=True, source_sha256=d["output"]["sha256"], base_sha256=d["base"]["sha256"],
                     size=[d["base"]["width_px"], d["base"]["height_px"]])
        confirmed = dp.get("decision") == "trigger"
        pic_spans = [{**s, "text": up[s["start"]:s["end"]]} for s in dp.get("spans", []) if s["field"] == "user_prompt"]
        cal_id = f"cal_p{n}_sidecar_world"
        calibrations.append({"id": cal_id, "frame": f"sidecar_world:p{n}", "units": "m",
                             "up_axis": (d["calibration"].get("axes") or {}).get("up") or "z (inferred, undeclared)",
                             "source": d["calibration"].get("status"), "residual": None, "gaps": pr["gaps"]})
        for k, w in enumerate(d["overlay"]["waypoints_px"]):
            observations.append({"id": f"obs_p{n}_px_wp{w['n']}", "image_sha": d["output"]["sha256"],
                                 "kind": "waypoint_marker", "region_px": {"point": [w["x"], w["y"]]},
                                 "evidence": {"model": "sidecar", "parser": PARSER_VERSION,
                                              "json_pointer": f"/overlay/waypoints_px/{k}"}})
        for k, w in enumerate(d["calibration"]["world_waypoints_m"]):
            wn = w["n"]
            t_text, spans, times = waypoint_text(up, wn)
            iid = f"ri_p{n}_wp{wn}"
            why = []
            if not confirmed:
                why.append("role prior only: the text does not bind this picture (detector: "
                           f"{dp.get('decision', 'skip')}); confirm before it constrains the plan")
            if tol is None:
                why.append("the text states no position tolerance; the harness does not invent one")
            if len(times) > 1:
                why.append(f"the text gives several times for waypoint {wn}: {times}")
            if t_text is not None and abs(t_text - float(w["time_s"])) > 1e-6:
                cid = f"c_p{n}_time_wp{wn}"
                conflicts.append({"id": cid, "kind": "text_vs_sidecar_time", "intent_id": iid,
                                  "a": {"source": "user_prompt", "value_s": t_text, "spans": spans},
                                  "b": {"source": "sidecar", "value_s": w["time_s"],
                                        "json_pointer": f"/calibration/world_waypoints_m/{k}"},
                                  "default_candidate": None, "decided_by": None})
                why.append(f"text time {t_text:g} s vs sidecar time {w['time_s']:g} s ({cid})")
            intents.append({"id": iid, "kind": "waypoint_at", "picture_n": n, "waypoint": wn,
                            "statement": f"the subject that follows <Picture {n}>'s path passes waypoint {wn} at "
                                         f"t={float(w['time_s']):g} s" + (f" within {tol:g} m" if tol is not None else ""),
                            "target": None,
                            "metric": {"t": float(w["time_s"]), "position": [float(x) for x in w["position_m"]],
                                       "frame": f"sidecar_world:p{n}", "tol_m": tol},
                            "from_text": (spans or pic_spans) + ([tol_span] if tol_span else []),
                            "from_obs": [{"sidecar_sha256": sc, "json_pointer": f"/calibration/world_waypoints_m/{k}"},
                                         {"sidecar_sha256": sc, "json_pointer": f"/overlay/waypoints_px/{k}"}],
                            "authority": "user_authored", "bindable": True,
                            "status": "needs_user" if why else "bound", **({"why": "; ".join(why)} if why else {})})
        clear = d["calibration"].get("minimum_corridor_clearance_m")
        if clear is not None:
            intents.append({"id": f"ri_p{n}_clearance", "kind": "route_clearance", "picture_n": n,
                            "statement": f"keep at least {clear:g} m from the set geometry along the path",
                            "metric": {"min_m": float(clear), "against": "IR-planned set geometry"},
                            "from_text": _spans(up, r"(?:至少|不少于|≥)\s*" + re.escape(f"{clear:g}") + r"\s*米") or pic_spans,
                            "from_obs": [{"sidecar_sha256": sc, "json_pointer": "/calibration/minimum_corridor_clearance_m"}],
                            "authority": "user_authored", "bindable": False,
                            "status": "bound" if confirmed else "needs_user",
                            "observability": "not checked in the MVP (no clearance observer; part bboxes inflate)"})
        if d["overlay"].get("continuation_px") and "continuation_world" not in d["calibration"]:
            intents.append({"id": f"ri_p{n}_continue", "kind": "progress_direction", "picture_n": n,
                            "statement": "after the last waypoint keep moving along the drawn arrow", "metric": None,
                            "from_text": _spans(up, r"继续[^。；;\n]{0,20}") or pic_spans,
                            "from_obs": [{"sidecar_sha256": sc, "json_pointer": "/overlay/continuation_px"}],
                            "authority": "user_authored", "bindable": False, "status": "needs_user",
                            "why": "only continuation pixels; no world end point / end time"})
        if caption_cites_sidecar is False and _SIDECAR_WORD.search(up):
            conflicts.append({"id": f"c_p{n}_caption_dropped_sidecar", "kind": "caption_omission",
                              "a": {"source": "user_prompt", "spans": _spans(up, _SIDECAR_WORD.pattern)},
                              "b": {"source": "task_caption", "text": "(no mention of the coordinate sidecar)"},
                              "decided_by": "rule: user_prompt wins; the caption omission is recorded, not followed"})
    doc = {"schema": SCHEMA, "case_id": case_id, "detector": {k: detect.get(k) for k in
                                                             ("decision", "tier", "triggered_pictures", "warnings")},
           "pictures": pictures, "observations": observations, "calibrations": calibrations,
           "intents": intents, "conflicts": conflicts,
           "cache_key": {"prompt_sha256": hashlib.sha256(up.encode()).hexdigest(),
                         "source_image_sha": [p.get("source_sha256") for p in pictures if p.get("grounded")],
                         "sidecar_sha": [p.get("sidecar_sha256") for p in pictures if p.get("sidecar_sha256")],
                         "parser_version": PARSER_VERSION, "model_id": None},
           "validation": {str(n): {k: pr[k] for k in ("checks", "all_ok", "gaps")} for n, pr in parsed.items()}}
    return doc


def intent_digest(doc: dict) -> str:
    """Same canonical JSON digest as ir.model.digest (not imported: the grounder must not load the IR)."""
    body = {k: v for k, v in doc.items() if k != "validation"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def open_items(doc: dict) -> List[str]:
    """User decisions still pending: undecided conflicts and needs_user intents (block approval, not preview)."""
    out = [f"intent_conflict_open:{c['id']}" for c in doc.get("conflicts", []) if not c.get("decided_by")]
    out += [f"intent_needs_user:{i['id']}" for i in doc.get("intents", [])
            if i.get("status") == "needs_user" and i.get("authority") == "user_authored"]
    return out
