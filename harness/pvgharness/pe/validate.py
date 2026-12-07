"""PE text parsing + the hard checks the fixed PE must pass (white-model / proxy format, "B").

Format (as the d1-pe proxy output): sections `key:` on their own line - subject_definitions, summary,
retention_analysis, detailed_description, overall_soundscape, non_diegetic_music. With the white-model video:
  subject_definitions  + "<Video 1> 是目标视频各镜头的结构参考，定义了…"
  summary              mentions <Video 1>
  retention_analysis   "<Subject N> (出现在 [Shot a], [Shot b]): fully_preserved - …" per subject
                       + "<Video 1> (结构轮廓与动作调度): fully_preserved - …"
  detailed_description one [Shot k] per white-model shot (= one uninterrupted camera take, facts.py merges the
                       trace's windows where the camera carries on), cut times exactly the take's; no cut word
                       inside a shot's text except where it starts; several shots are grouped as
                       "[Shot Group g] (00:00.000-00:02.625, Shot1-1): [Shot 1] …" and a later shot of a group starts
                       "[Shot k] 在 00:02.625，…"
"""

from __future__ import annotations

import re
from typing import Dict, List, Tuple

SECTION_RX = re.compile(r"^([a-z][a-z_]*):[ \t]*$", re.M)
TS_RX = r"(\d{2}):(\d{2}\.\d{3})"
GROUP_RX = re.compile(r"\[Shot Group (\d+)\]\s*\(\s*" + TS_RX + r"\s*-\s*" + TS_RX + r"\s*,\s*Shot\s*(\d+)\s*-\s*(\d+)\s*\)")
SHOT_RX = re.compile(r"\[Shot (\d+)\]")
SHOT_AT_RX = re.compile(r"\[Shot (\d+)\]\s*在\s*" + TS_RX)
RET_RX = re.compile(r"^<(Subject \d+|Video \d+)>\s*\(([^)]*)\)\s*:", re.M)
VIDEO_DEF = "<Video 1> 是"
VIDEO_RET = "<Video 1> (结构轮廓与动作调度):"
KEEP_SECTIONS = ("overall_soundscape", "non_diegetic_music")

ANGLE_UP_RX = re.compile(r"仰视|仰拍|低角度")
ANGLE_DOWN_RX = re.compile(r"俯视|俯拍|俯瞰|鸟瞰|顶视")
STATIC_RX = re.compile(r"固定镜头|镜头固定|静止镜头|镜头保持不动")
ORBIT_RX = re.compile(r"环绕|绕拍|绕着")
FRONT_RX = re.compile(r"正面朝向镜头|面向镜头|正对镜头|面朝镜头")
BACK_RX = re.compile(r"背对镜头|背朝镜头|背向镜头")
CUT_RX = re.compile(r"硬切|跳切|切至|切到|切入|切换至|切换到|镜头切换|画面切换|切换镜头|剪辑至|剪辑到|转切|切镜")
CUT_LEAD = 14     # a [Shot k] may open with its own cut ("[Shot 2] 在 00:02.625，镜头切至…"): the first chars after the time


def sections(pe: str) -> Dict[str, str]:
    """{key: body} in document order (dict order)."""
    ms = list(SECTION_RX.finditer(pe or ""))
    return {m.group(1): pe[m.end():(ms[i + 1].start() if i + 1 < len(ms) else len(pe))].strip()
            for i, m in enumerate(ms)}


def subject_pictures(defs: str) -> Dict[int, int]:
    out = {}
    for ln in defs.splitlines():
        m = re.match(r"\s*<Subject (\d+)>\s*是\s*<Picture (\d+)>", ln)
        if m:
            out[int(m.group(1))] = int(m.group(2))
    return out


def shot_texts(desc: str) -> Dict[int, str]:
    """[Shot k] -> its text (up to the next [Shot ...] / [Shot Group ...])."""
    ms = list(re.finditer(r"\[Shot (?:Group )?\d+\]", desc))
    out = {}
    for i, m in enumerate(ms):
        k = SHOT_RX.fullmatch(m.group(0))
        if k:
            out.setdefault(int(k.group(1)), desc[m.end():(ms[i + 1].start() if i + 1 < len(ms) else len(desc))])
    return out


def check(pe: str, draft: str, facts: dict, report: dict) -> Tuple[List[str], List[str]]:
    """(errors, warnings) of a fixed PE against the draft (pe_result_online), the measured facts and the agent's
    report. Errors reject the submission."""
    err, warn = [], []
    tol = 1.0 / float(facts.get("fps") or 24) + 1e-3
    S, D = sections(pe), sections(draft)
    shots = facts["shots"]
    n = len(shots)
    # 1. sections
    want = [k for k in D if k]
    missing = [k for k in want if k not in S]
    if missing:
        err.append(f"sections missing (keep every section of the draft): {missing}")
    order = [k for k in S if k in want]
    if order != [k for k in want if k in S]:
        err.append(f"section order {order} differs from the draft's {want}")
    for k in ("subject_definitions", "summary", "retention_analysis", "detailed_description"):
        if k not in S:
            err.append(f"section {k}: is required")
    if err:
        return err, warn
    # 2. subjects + <Video 1>
    sp, dp = subject_pictures(S["subject_definitions"]), subject_pictures(D.get("subject_definitions", ""))
    if dp and sp != dp:
        err.append(f"subject_definitions: <Subject N> -> <Picture M> must stay as in the draft {dp}, got {sp}")
    if VIDEO_DEF not in S["subject_definitions"]:
        err.append("subject_definitions: add the white-model line \"<Video 1> 是目标视频各镜头的结构参考，定义了…\"")
    if "<Video 1>" not in S["summary"]:
        err.append("summary: say that shots and action blocking follow <Video 1>")
    # 3. retention: who appears in which shot
    rows = {m.group(1): m.group(2) for m in RET_RX.finditer(S["retention_analysis"])}
    if not any(ln.strip().startswith(VIDEO_RET) for ln in S["retention_analysis"].splitlines()):
        err.append(f"retention_analysis: add the line \"{VIDEO_RET} fully_preserved - …\"")
    pic_person = {p["picture"]: a for a, p in facts["people"].items() if p.get("picture")}
    for s_n, pic in sp.items():
        tag = f"Subject {s_n}"
        if tag not in rows:
            err.append(f"retention_analysis: no row for <{tag}>")
            continue
        got = sorted({int(x) for x in re.findall(r"\[Shot (\d+)\]", rows[tag])})
        a = pic_person.get(pic)
        exp = [s["k"] for s in shots if s["people"][a]["appears"]] if a else None
        if exp is not None and not exp:
            # Measured: the white model never shows this subject in any shot. Demanding "(出现在
            # [Shot a], ...)" here is unsatisfiable - the row must be allowed to say so, or the PE
            # can never be accepted no matter how many times it is rewritten (5 of 48 runs burned
            # their whole submit budget on exactly this). Report it, then accept the honest row.
            nm = facts["people"][a]["name"]
            if got:
                err.append(f"retention_analysis <{tag}> ({nm}): the white model never shows it - write "
                           f"(未出现在画面中), not [Shot {got[0]}]")
            elif not re.search(r"未出现|不在画面|未入镜|not in frame", rows[tag], re.I):
                warn.append(f"retention_analysis <{tag}> ({nm}): measured as never in frame - say "
                            f"(未出现在画面中)")
            continue
        if not got:
            err.append(f"retention_analysis <{tag}>: list the shots it appears in as (出现在 [Shot a], [Shot b])")
        if any(k > n or k < 1 for k in got):
            err.append(f"retention_analysis <{tag}>: shots {got} - the take has [Shot 1]..[Shot {n}]")
        if exp is not None and got != exp:
            err.append(f"retention_analysis <{tag}> ({facts['people'][a]['name']}): appears in {exp} in the "
                       f"white model (measured), not {got}")
    # 4. shot structure = the white model's cuts
    desc = S["detailed_description"]
    ks = [int(m.group(1)) for m in SHOT_RX.finditer(desc)]
    if ks != list(range(1, n + 1)):
        err.append(f"detailed_description: [Shot k] must be exactly [Shot 1]..[Shot {n}] once each in order (the "
                   f"white model's {n} shots), found {ks}")
    cut = {s["k"]: (s["t0"], s["t1"]) for s in shots}
    groups = [(int(m.group(1)), int(m.group(2)) * 60 + float(m.group(3)), int(m.group(4)) * 60 + float(m.group(5)),
               int(m.group(6)), int(m.group(7))) for m in GROUP_RX.finditer(desc)]
    if n > 1:
        if not groups:
            err.append("detailed_description: several shots -> group them as [Shot Group g] (00:00.000-00:02.625, "
                       "Shot1-1): [Shot 1] …")
        else:
            covered = []
            for g, t0, t1, a, b in groups:
                covered += list(range(a, b + 1))
                if a in cut and abs(t0 - cut[a][0]) > tol:
                    err.append(f"[Shot Group {g}] starts {t0:.3f}s, [Shot {a}] starts {cut[a][0]:.3f}s in the white model")
                if b in cut and abs(t1 - cut[b][1]) > tol:
                    err.append(f"[Shot Group {g}] ends {t1:.3f}s, [Shot {b}] ends {cut[b][1]:.3f}s in the white model")
            if covered != list(range(1, n + 1)):
                err.append(f"[Shot Group] ranges must tile Shot1..Shot{n} in order, got {covered}")
            firsts = {a for _, _, _, a, _ in groups}
            at = {int(m.group(1)): int(m.group(2)) * 60 + float(m.group(3)) for m in SHOT_AT_RX.finditer(desc)}
            for k in range(1, n + 1):
                if k in firsts:
                    continue
                if k not in at:
                    err.append(f"[Shot {k}] inside a group: write \"[Shot {k}] 在 {shots[k - 1]['t0_ts']}，…\"")
                elif abs(at[k] - cut[k][0]) > tol:
                    err.append(f"[Shot {k}] 在 {at[k]:.3f}s, the white model cuts at {shots[k - 1]['t0_ts']}")
    # 5. per shot: camera words vs the measured camera, who is in frame
    texts = shot_texts(desc)
    subj_of = {pic_person[p]: s for s, p in sp.items() if p in pic_person}
    for s in shots:
        t = texts.get(s["k"], "")
        if not t:
            continue
        cam = s["camera"]
        body = re.sub(r"^\s*在\s*" + TS_RX + r"\s*[，,:：]?", "", t)
        lead = 0 if s["k"] == 1 else CUT_LEAD
        m = next((m for m in CUT_RX.finditer(body) if m.start() >= lead), None)
        if m:
            err.append(f"[Shot {s['k']}]: \"{body[max(0, m.start() - 12):m.end() + 12].strip()}\" - the white model "
                       f"does not cut inside [Shot {s['k']}] ({s['t0_ts']}-{s['t1_ts']} is one continuous camera take): "
                       "describe how the camera MOVES there (推 / 拉 / 摇 / 移 / 升降 / 环绕 / 变焦, 随后… / 紧接着镜头…), "
                       "never 切至 / 硬切 / 切换")
        if cam["angle"] in ("俯视", "高空俯视") and ANGLE_UP_RX.search(t):
            err.append(f"[Shot {s['k']}]: says 仰视 / 仰拍, the white-model camera looks DOWN (pitch {cam['pitch_deg']}°)")
        if cam["angle"] == "仰视" and ANGLE_DOWN_RX.search(t):
            err.append(f"[Shot {s['k']}]: says 俯视, the white-model camera looks UP (pitch {cam['pitch_deg']}°)")
        if STATIC_RX.search(t) and cam["moves"] != ["固定"]:
            err.append(f"[Shot {s['k']}]: says the camera is fixed, it moves: {', '.join(cam['moves'])}")
        if ORBIT_RX.search(t) and abs(cam.get("orbit_deg") or 0) < 15:
            err.append(f"[Shot {s['k']}]: says 环绕, the camera sweeps only {cam.get('orbit_deg')}° around the subject")
        on = [a for a, p in s["people"].items() if p["appears"]]
        for a in on:
            p = s["people"][a]
            tag = f"<Subject {subj_of[a]}>" if a in subj_of else None
            if not ((tag and tag in t) or p["name"] in t):
                err.append(f"[Shot {s['k']}]: {p['name']} ({tag or a}) is in frame in the white model; describe them")
        if len(on) == 1:
            f = s["people"][on[0]].get("facing_camera")
            if f == "背面" and FRONT_RX.search(t):
                err.append(f"[Shot {s['k']}]: says facing the camera, the white model shows the back")
            if f == "正面" and BACK_RX.search(t):
                err.append(f"[Shot {s['k']}]: says back to the camera, the white model shows the front")
        if cam["angle"] == "平视" and (ANGLE_UP_RX.search(t) or ANGLE_DOWN_RX.search(t)):
            warn.append(f"[Shot {s['k']}]: names 俯/仰, measured pitch {cam['pitch_deg']}° (平视)")
    # 6. report: user actions + justified changes
    ua = report.get("user_actions") if isinstance(report, dict) else None
    if not isinstance(ua, list) or not ua:
        err.append("report.user_actions: list every action the user_prompt names: {act, shot, in_white_model, note}")
    else:
        for x in ua:
            if not isinstance(x, dict) or not str(x.get("act") or "").strip() or "in_white_model" not in x:
                err.append(f"report.user_actions entry {x!r}: needs act, shot, in_white_model (true / false), note")
            elif x.get("shot") is not None and x["shot"] not in range(1, n + 1):
                err.append(f"report.user_actions {x['act']!r}: shot {x['shot']} does not exist (1..{n})")
            elif not x["in_white_model"] and not str(x.get("note") or "").strip():
                err.append(f"report.user_actions {x['act']!r}: not in the white model - say what it shows instead")
    changed = {c.get("section") for c in (report.get("changes") or []) if isinstance(c, dict)} if isinstance(report, dict) else set()
    for k in KEEP_SECTIONS:
        if k in D and k in S and S[k].strip() != D[k].strip() and k not in changed:
            err.append(f"{k}: changed without a report.changes entry (sound sections stay as the draft unless the "
                       "picture contradicts them)")
    if len(pe) > 1.8 * len(draft) + 1500:
        err.append(f"too long ({len(pe)} chars vs draft {len(draft)}): tighten, keep the draft's density")
    return err, warn



# ---------------------------------------------------------------------------------------------------------------
# Style transfer (pe-stylist): the accepted pe_fixed PE -> the same PE in another rendering style (jsonl
# style_transfer). Scope "render": only the look changes - art style, materials, light, colour. Everything the
# structure check holds (sections, subjects, <Video 1>, shots, cuts, who is in which shot, sound, dialogue) must
# stay exactly as in pe_fixed.

STYLE_DEF = "参考图仅提供"          # subject_definitions: "参考图仅提供身份与外观设计，画面风格统一转换为<style>。"
DIALOGUE_RX = re.compile(r"<d>(.*?)</d>", re.S)
TAG_RX = re.compile(r"<(?!/?d>)([^<>\n]{1,80})>")
REF_TAG_RX = re.compile(r"(?:Subject|Picture|Video) \d+")


def style_paragraph(desc: str) -> str:
    """detailed_description before its first [Shot ...] / [Shot Group ...]: the style / light paragraph."""
    m = re.search(r"\[Shot (?:Group )?\d+\]", desc or "")
    return (desc[:m.start()] if m else desc or "").strip()


def _sounds(text: str) -> List[str]:
    return sorted(t for t in TAG_RX.findall(text or "") if not REF_TAG_RX.fullmatch(t.strip()))


def _lines_starting(text: str, head: str) -> List[str]:
    return [ln.strip() for ln in (text or "").splitlines() if ln.strip().startswith(head)]


def check_style(pe: str, base: str, facts: dict, report: dict, base_report: dict = None) -> Tuple[List[str], List[str]]:
    """(errors, warnings) of a styled PE against the accepted pe_fixed text (`base`) it was made from.

    report = {"style": {"keywords": [...], "removed_terms": [...]}, "changes": [{"section", "what"}]}:
    keywords = the target-style words the text now uses, removed_terms = the base's own style words it dropped."""
    err, warn = [], []
    rep = report if isinstance(report, dict) else {}
    # 1. the white-model checks still hold (base plays the draft: sections, order, sound sections, length);
    #    user_actions were settled by the fixer, they are not the stylist's job.
    e0, w0 = check(pe, base, facts, {**(base_report or {}), "changes": rep.get("changes") or []})
    err += [e for e in e0 if not e.startswith("report.user_actions")]
    warn += w0
    if any(e.startswith(("sections missing", "section ")) for e in e0):
        return err, warn
    S, B = sections(pe), sections(base)
    # 2. structure identical to pe_fixed
    if subject_pictures(S["subject_definitions"]) != subject_pictures(B["subject_definitions"]):
        err.append("subject_definitions: <Subject N> 是 <Picture M> must stay exactly as in pe_fixed")
    for sec, head in (("subject_definitions", VIDEO_DEF), ("retention_analysis", VIDEO_RET)):
        if _lines_starting(S[sec], head) != _lines_starting(B[sec], head):
            err.append(f"{sec}: the \"{head}…\" line is structure - copy it from pe_fixed unchanged")
    rb = {m.group(1): m.group(2) for m in RET_RX.finditer(B["retention_analysis"])}
    rs = {m.group(1): m.group(2) for m in RET_RX.finditer(S["retention_analysis"])}
    for tag, shots_in in rb.items():
        if rs.get(tag) != shots_in:
            err.append(f"retention_analysis <{tag}>: keep \"({shots_in})\" exactly as in pe_fixed, got ({rs.get(tag)})")
    ds, db = S["detailed_description"], B["detailed_description"]
    for rx, what in ((GROUP_RX, "[Shot Group] headers"), (SHOT_AT_RX, "\"[Shot k] 在 MM:SS.mmm\" times")):
        if [m.group(0) for m in rx.finditer(ds)] != [m.group(0) for m in rx.finditer(db)]:
            err.append(f"detailed_description: {what} must stay exactly as in pe_fixed")
    ts, tb = shot_texts(ds), shot_texts(db)
    for k, t in tb.items():
        u = ts.get(k, "")
        if [x.strip() for x in DIALOGUE_RX.findall(u)] != [x.strip() for x in DIALOGUE_RX.findall(t)]:
            err.append(f"[Shot {k}]: the dialogue <d>…</d> must stay word for word as in pe_fixed")
        if _sounds(u) != _sounds(t):
            err.append(f"[Shot {k}]: sound tags {_sounds(t)} must stay as in pe_fixed, got {_sounds(u)}")
    # 3. the style really changed
    st = rep.get("style") if isinstance(rep.get("style"), dict) else None
    if st is None:
        err.append("report.style: {\"keywords\": [target-style words used], \"removed_terms\": [pe_fixed style words dropped]}")
        return err, warn
    kws = [str(x).strip() for x in st.get("keywords") or [] if str(x).strip()]
    gone = [str(x).strip() for x in st.get("removed_terms") or [] if str(x).strip()]
    if not kws:
        err.append("report.style.keywords: list the target-style words the PE now uses (1-8 short phrases)")
    para, base_para = style_paragraph(ds), style_paragraph(db)
    if para == base_para:
        err.append("detailed_description: rewrite the style paragraph (before [Shot ...]) in the target style")
    miss = [k for k in kws if k not in para]
    if miss:
        err.append(f"detailed_description style paragraph: missing the style keywords {miss}")
    if kws and not any(k in S["summary"] for k in kws):
        err.append("summary: name the target style (one of report.style.keywords)")
    sdef = _lines_starting(S["subject_definitions"], STYLE_DEF)
    if not sdef:
        err.append(f"subject_definitions: add the line \"{STYLE_DEF}身份与外观设计，画面风格统一转换为<目标风格>。\"")
    elif kws and not any(k in sdef[0] for k in kws):
        err.append(f"subject_definitions \"{STYLE_DEF}…\": name the target style (one of report.style.keywords)")
    if not gone:
        warn.append("report.style.removed_terms is empty: no pe_fixed style word was dropped")
    # the old look must not drive the shots or the subjects: dialogue / sound tags are kept verbatim, so skip them
    body = "\n".join([DIALOGUE_RX.sub("", TAG_RX.sub("", ds))] +
                     [ln for ln in S["subject_definitions"].splitlines() if not ln.strip().startswith(STYLE_DEF)])
    left = [g for g in gone if g in body]
    if left:
        err.append(f"removed_terms {left} still appear in detailed_description / subject_definitions: restyle them")
    pics = subject_pictures(S["subject_definitions"])
    for n in pics:
        row = next((ln for ln in S["retention_analysis"].splitlines() if ln.strip().startswith(f"<Subject {n}>")), "")
        if row and "partially_preserved" not in row:
            warn.append(f"retention_analysis <Subject {n}>: the look changes - usually partially_preserved "
                        f"(身份/款式保留，画风由 … 转换为 …)")
    return err, warn
