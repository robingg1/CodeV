"""Reference-intent trigger detector (pure function, stdlib only, no I/O, no model calls).

The result includes a review flag and routing tier.

detect(user_prompt, task_caption, pictures_meta) -> pvg-intent-detect/0.1 dict

Decision per picture, then per case:
  trigger               a picture is bound (explicitly or by a unique anaphor) to annotation/diagram evidence
                        AND an intent kind (route / camera / layout / timing / sidecar coordinates)
  intent_without_image  the text asks for such an intent but the bound picture number is out of range / no images
  ambiguous             intent text with an anaphor ("图上/按图/the diagram") that cannot be resolved to one picture
  review                nothing triggered, but a role prior (overlay / layout picture) or unbound intent text was
                        seen: deterministic sidecar parsing + human review only, never a VLM call
  skip                  everything else (identity pictures, plain scene photos, route/camera text not tied to a picture)

tier: trigger -> "vlm_eligible"; review / ambiguous / intent_without_image -> "review"; skip -> "skip".

Sources: user_prompt is scanned first (authority); task_caption only adds evidence for pictures the user_prompt
does not mention, and a caption claim that contradicts an explicit user identity-only statement is a warning,
never a trigger.  pictures_meta = [{"n": 1, "role": "identity|scene_overlay|layout|...", "sidecar_path": ...,
"sidecar_ok": bool, "intent_override": "trigger|skip"}] — role is a prior only (warnings), never a trigger.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional

SCHEMA = "pvg-intent-detect/0.1"
VERSION = "intent-detect/1.0 (rules = proto-2026-10-16d)"
TIERS = {"trigger": "vlm_eligible", "review": "review", "ambiguous": "review", "intent_without_image": "review",
         "skip": "skip"}
_REVIEW_WARNINGS = ("role_prior_unconfirmed", "unbound_intent_text")

_CN = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}


def _cn_int(s: str) -> int:
    if s.isdigit():
        return int(s)
    if s == "十":
        return 10
    if s.startswith("十"):
        return 10 + _CN[s[1]]
    if s.endswith("十"):
        return _CN[s[0]] * 10
    return _CN[s[0]] * 10 + _CN[s[-1]] if "十" in s else _CN[s]


# ---------------------------------------------------------------- picture references (explicit numbers)
_PIC_REFS = [
    re.compile(r"<\s*Picture\s*(\d+)\s*>", re.I),
    re.compile(r"(?<![A-Za-z])(?:Picture|Image|Figure|Fig\.)\s*#?(\d+)\b", re.I),
    re.compile(r"第\s*([一二两三四五六七八九十\d]+)\s*张\s*(?:参考)?(?:图片|图像|照片|截图|平面图|示意图|布局图|地图|图)"),
    # 图1 / 图 2 / 参考图3 — but not 构图1, 意图2, 地图3 (the char before 图 must not form another word)
    re.compile(r"(?<![构意试企蓝截插地])图\s*([1-9]\d?)(?![\d.]*\s*(?:米|秒|度|号|%|cm|m\b))"),
    re.compile(r"图片\s*([1-9]\d?)(?![\d.]*\s*(?:米|秒|度|%))"),
    re.compile(r"(?<![构意试企蓝截插地])图\s*([一二三四五六七八九十])(?![十百千样般致定])"),
]
# ---------------------------------------------------------------- anaphors to "the picture"
_ANAPHOR = re.compile(
    r"(?:按|依|照|据|如|随|见)\s*(?:参考)?图(?:上|中|示|所示)?|(?:下|附|左|右)图(?![案片])|上图(?![案片标])|(?<![构意试企蓝截插地])图(?:上|中|示)(?!片)|参考图|该图|此图|原图|"
    r"\b(?:the|this|that|attached|reference)\s+(?:picture|image|diagram|drawing|sketch|figure|floor\s*plan|map|overlay)\b|"
    r"\bas\s+(?:shown|drawn|marked|annotated)\b|\bshown\s+in\s+the\b", re.I)
# ---------------------------------------------------------------- evidence vocabularies
_MARK = re.compile(
    r"(?:红|蓝|绿|黄|青|紫|橙|白|黑|彩)色?(?:虚|实|曲|折)?线|虚线|实线|曲线|折线|箭头|标记|标注|图例|编号|号点|路点|"
    r"START|CONTINUE|"
    r"\b(?:arrows?|curves?|dashed|dotted|polylines?|markers?|marked|annotat\w*|legend|numbered|waypoints?|"
    r"(?:red|blue|green|yellow|cyan|purple|orange)\s+(?:line|curve|arrow|path)s?)\b", re.I)
_DIAGRAM = re.compile(
    r"平面图|布局图|俯视图|示意图|分镜图|机位图|动线图|路线图|编排参考|布局与编排|北在上|"
    r"\b(?:floor\s*-?plans?|layout\s+diagram|top-?down\s+(?:map|plan|diagram)|storyboard|shot-?plan|blocking\s+diagram|"
    r"overhead\s+plan|schematic)\b", re.I)
_KIND = {
    "route": re.compile(r"路线|路径|轨迹|动线|走位|路点|航线|航迹|行进方向|飞行方向|\b(?:route|path|paths|trajectory|trajectories|waypoints?|movement\s+paths?|flight\s+line)\b", re.I),
    "camera": re.compile(r"机位|镜头路线|运镜路线|镜头路径|相机路径|相机位置|拍摄位置|\b(?:camera\s+(?:path|position|blocking|placement|route)s?|"
                         r"camera\s+viewpoints?|shot-?plan)\b", re.I),
    "layout": re.compile(r"布局|摆位|座位|站位图|\b(?:layout|placement|floor\s*-?plan|blocking)\b", re.I),
    "timing": re.compile(r"时序|时间轴|\b(?:timing|time\s*line)\b", re.I),
}
_SIDECAR = re.compile(r"(?:随图|随附|附带|配套)?\s*(?:overlay\s*)?JSON|sidecar|坐标文件|world_(?:polyline|waypoints)_m|随图坐标", re.I)
# identity-only declarations and negations that cancel the intent words after them (same clause)
_IDENTITY_ONLY = re.compile(
    r"仅(?:保留|决定|取|用于|作为|作)?(?:外观)?身份|只(?:保留|决定|取|用)(?:其)?(?:外观)?身份|仅决定.{0,8}身份|仅分别决定.{0,12}身份|"
    r"同一身份|身份外观|身份图|"
    r"\b(?:identity\s+only|only\s+(?:for|determines?|defines?|provides?)\s+(?:the\s+)?(?:identity|appearance))\b", re.I)
_NEGATION = re.compile(r"不决定|不继承|不使用|不画进|不代表|并非|不是|不按|不参考|不作|无需|\b(?:not|never|does\s+not|do\s+not|without)\b", re.I)
_SCENE_ONLY = re.compile(r"(?:仅|只)(?:作|用作|当作|作为)?(?:场景|环境|背景|外观)(?:照片|参考|图)?(?!.*(?:路线|机位|布局))|"
                         r"\b(?:scene|background|environment)\s+(?:photo|reference)\s+only\b", re.I)
_CLAUSE = re.compile(r"[。；;！!？?\n]|，(?=\s*(?:最后|随后|然后|再|接着))|\.(?=\s+[<A-Z\u4e00-\u9fff])")
_LINE = re.compile(r"\n")
_HUD = re.compile(r"小地图|HUD|屏幕|显示屏|图标|minimap|\bscreen\b", re.I)


def _clauses(text: str):
    """Yield (start, end) of clauses; a 'line' groups clauses for anaphor resolution."""
    out, s = [], 0
    for m in _CLAUSE.finditer(text):
        if m.start() > s:
            out.append((s, m.start()))
        s = m.end()
    if s < len(text):
        out.append((s, len(text)))
    return out


def _lines(text: str):
    out, s = [], 0
    for m in _LINE.finditer(text):
        out.append((s, m.start()))
        s = m.end()
    out.append((s, len(text)))
    return out


def _refs(seg: str, base: int) -> List[tuple]:
    res = []
    for rx in _PIC_REFS:
        for m in rx.finditer(seg):
            try:
                n = _cn_int(m.group(1))
            except (KeyError, IndexError):
                continue
            res.append((n, base + m.start(), base + m.end()))
    # "Picture 2/3/4" lists
    for m in re.finditer(r"Picture\s*(\d+)((?:\s*/\s*\d+)+)", seg, re.I):
        for k in re.findall(r"\d+", m.group(2)):
            res.append((int(k), base + m.start(), base + m.end()))
    return sorted(set(res), key=lambda x: x[1])


def _scan(text: str, field: str):
    """Return per-clause evidence: list of dicts."""
    rows = []
    lines = _lines(text)
    for c0, c1 in _clauses(text):
        seg = text[c0:c1]
        if not seg.strip():
            continue
        line = next(i for i, (a, b) in enumerate(lines) if a <= c0 <= b)
        neg = _NEGATION.search(seg)
        cut = neg.start() if neg else len(seg)          # evidence after a negation word is cancelled

        def hits(rx, only_before=True):
            return [(field, c0 + m.start(), c0 + m.end(), m.group(0)) for m in rx.finditer(seg)
                    if not only_before or m.start() < cut]
        ev = {"field": field, "span": (c0, c1), "line": line, "refs": _refs(seg, c0),
              "anaphor": [m for m in _ANAPHOR.finditer(seg) if m.start() < cut],
              "mark": hits(_MARK), "diagram": hits(_DIAGRAM),
              "kinds": {k: hits(rx) for k, rx in _KIND.items()},
              "sidecar": hits(_SIDECAR),
              "identity_only": bool(_IDENTITY_ONLY.search(seg)),
              "scene_only": bool(_SCENE_ONLY.search(seg)),
              "negated_tail": bool(neg)}
        rows.append(ev)
    return rows


def _intent_strength(ev) -> tuple:
    kinds = sorted(k for k, v in ev["kinds"].items() if v)
    annot = bool(ev["mark"] or ev["diagram"])
    side = bool(ev["sidecar"])
    # An intent needs (annotation or diagram evidence) AND (a kind word or a sidecar reference),
    # or an explicit sidecar reference together with a kind word.
    ok = (annot and (kinds or side)) or (side and kinds)
    if side and "sidecar" not in kinds:
        kinds = kinds + ["sidecar_coordinates"]
    return ok, kinds


def detect(user_prompt: Optional[str], task_caption: Optional[str] = None,
           pictures_meta: Optional[List[dict]] = None) -> dict:
    meta = {int(p["n"]): p for p in (pictures_meta or [])}
    n_img = len(meta)
    pics: Dict[int, dict] = {}
    warnings: List[str] = []
    errors: List[dict] = []
    ambiguous: List[dict] = []
    user_mentions, user_identity, annotated = set(), set(), set()
    unbound: List[dict] = []

    def pic(n):
        return pics.setdefault(n, {"picture_n": n, "decision": "skip", "subtypes": set(), "spans": [],
                                   "rules": set(), "identity_only": False})

    sources = [("user_prompt", user_prompt or "")]
    if task_caption:
        sources.append(("task_caption", task_caption))
    for field, text in sources:
        if not text.strip():
            continue
        rows = _scan(text, field)
        # line-level antecedents: pictures mentioned explicitly on the same line
        by_line: Dict[int, List[int]] = {}
        for ev in rows:
            by_line.setdefault(ev["line"], []).extend(n for n, _, _ in ev["refs"])
        last_ref = None
        for ev in rows:
            refs = [n for n, _, _ in ev["refs"]]
            if field == "user_prompt":
                user_mentions.update(refs)
            if refs:
                last_ref = refs[-1]
            ok, kinds = _intent_strength(ev)
            if refs and (ev["mark"] or ev["diagram"]) and not ev["identity_only"]:
                annotated.update(refs)
            if ev["identity_only"] and refs:
                for n in refs:
                    p = pic(n); p["identity_only"] = True; p["rules"].add(f"{field}:identity_only")
                    if field == "user_prompt":
                        user_identity.add(n)
            if not ok:
                continue
            span = {"field": field, "start": ev["span"][0], "end": ev["span"][1]}
            # 1) explicit picture numbers in the same clause; several numbers -> split the clause at each number
            targets, rule = refs, "explicit_ref_same_clause"
            if len(set(refs)) > 1:
                starts = [a for _, a, _ in ev["refs"]]
                bounds = [ev["span"][0]] + starts[1:] + [ev["span"][1]]
                own = []
                for i, (n, _, _) in enumerate(ev["refs"]):
                    a, b = bounds[i], bounds[i + 1]
                    seg_txt = text[a:b]
                    has_annot = any(a <= h[1] < b for h in ev["mark"] + ev["diagram"])
                    if has_annot and not _IDENTITY_ONLY.search(seg_txt):
                        own.append(n)
                if own:
                    targets, rule = sorted(set(own)), "explicit_ref_own_segment"
                else:
                    warnings.append("multi_ref_clause_unsplit")
            # identity-only clause that also carries intent words for the SAME pictures: identity wins
            if ev["identity_only"] and targets and not ev["diagram"] and not ev["mark"]:
                continue
            if not targets and ev["anaphor"]:
                line_refs = sorted(set(by_line.get(ev["line"], [])))
                already = [n for n, p in pics.items() if p["decision"] == "trigger"]
                cand_meta = [n for n, m in meta.items() if n not in user_identity]
                if len(line_refs) == 1:
                    targets, rule = line_refs, "anaphor_same_line"
                elif len(already) == 1:
                    targets, rule = already, "anaphor_prior_trigger"
                elif len(annotated - user_identity) == 1:
                    targets, rule = sorted(annotated - user_identity), "anaphor_unique_annotated_picture"
                elif n_img == 1:
                    targets, rule = [1], "anaphor_single_image"
                elif n_img == 0:
                    errors.append({"code": "intent_without_image", "span": span, "reason": "anaphor but no images"})
                    continue
                elif len(cand_meta) == 1 and n_img > 1:
                    targets, rule = cand_meta, "anaphor_only_non_identity_picture"
                elif ev["sidecar"] and len([n for n, m in meta.items() if m.get("sidecar_path")]) == 1:
                    targets, rule = [n for n, m in meta.items() if m.get("sidecar_path")], "anaphor_sidecar_meta_unique"
                else:
                    ambiguous.append({"span": span, "candidates": line_refs or sorted(meta),
                                      "reason": "anaphor cannot be resolved to one picture"})
                    continue
            if not targets and ev["sidecar"]:
                with_sc = [n for n, m in meta.items() if m.get("sidecar_path")]
                if len(with_sc) == 1:
                    targets, rule = with_sc, "sidecar_meta_unique"
                elif last_ref is not None and ev["line"] == next((e["line"] for e in rows if last_ref in
                                                                  [r for r, _, _ in e["refs"]]), -1):
                    targets, rule = [last_ref], "sidecar_same_line"
                else:
                    already = [n for n, p in pics.items() if p["decision"] == "trigger"]
                    if len(already) == 1:
                        targets, rule = already, "sidecar_prior_trigger"
                    else:
                        errors.append({"code": "intent_without_image", "span": span,
                                       "reason": "text cites a coordinate file but no picture/sidecar is bound"})
                        continue
            if not targets:
                seg_txt = text[ev["span"][0]:ev["span"][1]]
                if not _HUD.search(seg_txt):
                    unbound.append({"field": field, "start": ev["span"][0], "end": ev["span"][1]})
                continue
            if not (ev["mark"] or ev["diagram"]) and ev["sidecar"] and not any(meta.get(n, {}).get("sidecar_path") for n in targets):
                # only a coordinate-file citation, no drawn marks bound here and no sidecar attached: nothing to ground
                if not any(n in annotated or pics.get(n, {}).get("decision") == "trigger" for n in targets):
                    errors.append({"code": "intent_without_image", "span": span, "picture_n": targets,
                                   "reason": "coordinate file cited but no annotated picture or sidecar is attached"})
                    continue
            for n in targets:
                if n < 1 or n > n_img:
                    errors.append({"code": "intent_without_image", "picture_n": n, "span": span,
                                   "reason": f"picture {n} referenced but only {n_img} attached"})
                    continue
                p = pic(n)
                if field == "task_caption" and n in user_identity:
                    warnings.append(f"caption_claims_intent_user_identity_only:picture{n}")
                    continue
                if field == "task_caption" and p["decision"] != "trigger":
                    p["rules"].add("caption_only_evidence")
                p["decision"] = "trigger"
                p["subtypes"].update(kinds)
                p["spans"].append(span)
                p["rules"].add(rule)
    # overrides and role priors (priors only warn)
    for n, m in meta.items():
        p = pic(n)
        ov = m.get("intent_override")
        if ov in ("trigger", "skip"):
            p["decision"] = ov; p["rules"].add(f"override:{ov}")
        role = (m.get("role") or "").lower()
        if p["decision"] == "trigger" and role == "identity":
            warnings.append(f"role_prior_conflict:picture{n}:declared_identity_but_text_binds_intent")
        if p["decision"] != "trigger" and role in {"scene_overlay", "annotation_overlay", "layout", "layout_diagram"}:
            warnings.append(f"role_prior_unconfirmed:picture{n}:{role}")
        if p["decision"] == "trigger":
            if m.get("sidecar_path"):
                p["sidecar_status"] = "provided" if m.get("sidecar_ok", True) else "invalid"
            elif "sidecar_coordinates" in p["subtypes"]:
                p["sidecar_status"] = "declared_missing"
                warnings.append(f"sidecar_declared_missing:picture{n}")
            else:
                p["sidecar_status"] = "none"
    trig = sorted(n for n, p in pics.items() if p["decision"] == "trigger" and 1 <= n <= max(n_img, 0))
    if unbound:
        warnings.append("unbound_intent_text")
        prior = [n for n, m in meta.items() if (m.get("role") or "").lower() in
                 {"scene_overlay", "annotation_overlay", "layout", "layout_diagram"} and n not in trig]
        if not trig and prior:
            # annotation-style intent text that names no picture, while metadata says an overlay/layout exists:
            # do not trigger on a role prior; ask for review (still zero VLM calls)
            ambiguous.append({"span": unbound[0], "candidates": prior, "reason": "intent text not bound to a picture; role prior suggests overlay/layout"})
    if trig:
        decision = "trigger"
    elif errors:
        decision = "intent_without_image"
    elif ambiguous:
        decision = "ambiguous"
    elif any(w.startswith(_REVIEW_WARNINGS) for w in warnings):
        decision = "review"          # role prior / unbound intent text only: sidecar parse + human review, no VLM
    else:
        decision = "skip"
    out_pics = []
    for n in sorted(pics):
        p = pics[n]
        if not (1 <= n <= n_img):
            continue
        out_pics.append({"picture_n": n, "decision": p["decision"], "subtypes": sorted(p["subtypes"]),
                         "identity_only_declared": p["identity_only"], "rules": sorted(p["rules"]),
                         "spans": p["spans"], "sidecar_status": p.get("sidecar_status"),
                         "confidence": (0.9 if any(r.startswith("explicit") or r.startswith("override") for r in p["rules"])
                                        else 0.7) if p["decision"] == "trigger" else None})
    return {"schema": SCHEMA, "detector_version": VERSION, "decision": decision, "tier": TIERS[decision],
            "triggered_pictures": trig,
            "pictures": out_pics, "errors": errors, "ambiguous": ambiguous, "warnings": sorted(set(warnings)),
            "n_images": n_img, "vlm_calls": 0}
