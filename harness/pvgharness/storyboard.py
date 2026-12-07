"""Read the machine-relevant tables of a storyboard.md (no LLM): Shot list lens columns (built-in lens test,
downstream prompt) and the Cast table (manifest ``cast`` field). Column lookup is by header keyword, so extra /
reordered columns are fine; cells that do not parse are None."""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence

from .render.scene_dsl.pvgdsl.frame_axis import DEFAULT_FPS

_NUM = r"(\d+(?:\.\d+)?)"


def section(sb: str, name: str) -> str:
    m = re.search(rf"(?ims)^##\s*{re.escape(name)}\b[^\n]*\n(.*?)(?=^##\s|\Z)", sb)
    return m.group(1) if m else ""


def table(sb: str, name: str) -> List[Dict[str, str]]:
    """The FIRST markdown table of section ``name`` -> rows {lower-cased header: cell}."""
    rows: List[List[str]] = []
    for ln in section(sb, name).splitlines():
        s = ln.strip()
        if s.startswith("|"):
            cells = [c.strip() for c in s.strip("|").split("|")]
            if not all(set(c) <= set("-: ") for c in cells):
                rows.append(cells)
        elif rows:
            break
    if len(rows) < 2:
        return []
    head = [h.lower() for h in rows[0]]
    return [dict(zip(head, r + [""] * (len(head) - len(r)))) for r in rows[1:]]


def _col(row: Dict[str, str], *keys: str) -> Optional[str]:
    for h, v in row.items():
        if any(k in h for k in keys):
            return v
    return None


def _first(rx: str, s: Optional[str]) -> Optional[float]:
    m = re.search(rx, s or "", re.I)
    return float(m.group(1)) if m else None


def _xy(s: Optional[str]) -> Optional[List[float]]:
    """The first ``(x, y)`` pair of a Cast 'start pos' cell ('\\(0.85,-0.35\\) 坐') -> [0.85, -0.35]."""
    m = re.search(r"[（(]\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*[)）]", s or "")
    return [float(m.group(1)), float(m.group(2))] if m else None


def shutter_angle(shutter: Optional[str], fps: float = DEFAULT_FPS) -> Optional[float]:
    """'1/50s' -> 360 * fps / 50 (deg); '172.8°' / '180 deg' -> as is."""
    if not shutter:
        return None
    m = re.search(r"1\s*/\s*" + _NUM, shutter)
    if m:
        return round(360.0 * fps / float(m.group(1)), 2)
    return _first(_NUM + r"\s*(?:°|deg)", shutter)


def _focus(cell: Optional[str]) -> Optional[str]:
    m = re.match(r"\s*`?([A-Za-z_][\w]*)", cell or "")
    return m.group(1) if m and m.group(1).lower() not in ("none", "auto", "na") else None


# a Shot list move cell saying the shot carries on the previous shot's camera take (stage "continues": true renders
# "continuous from shotN (no cut)")
CONTINUES_RX = re.compile(r"continuous from|continues from|\bno cut\b|不切|无切|一镜到底", re.I)


def shot_lens(sb: str, fps: float = DEFAULT_FPS) -> List[dict]:
    """[{shot, focal, focal_keys, continues, fstop, shutter, shutter_angle, kelvin, focus}] from the Shot list (None =
    not given; focal_keys = the values of a zoom cell "24→35"; continues = the move cell says no cut from the previous
    shot; focus = the entity id of the focus-target cell)."""
    out = []
    for r in table(sb, "Shot list"):
        shot = re.sub(r"[`*]", "", r.get("shot", "")).strip()
        if not shot:
            continue
        sh = _col(r, "shutter", "快门")
        fc = _col(r, "focal", "焦距") or ""
        nums = [float(x) for x in re.findall(_NUM, fc)]
        focal = nums[0] if len(nums) == 1 else None                             # "35→85" (a zoom): not one value
        zoom = nums if len(nums) >= 2 and re.search(r"→|->|~|～|\bto\b", fc) else None
        mv = _col(r, "move", "运镜") or ""
        out.append({"shot": shot, "focal": focal, "focal_keys": zoom,
                    "continues": bool(CONTINUES_RX.search(mv)),
                    "fstop": _first(r"f\s*/?\s*" + _NUM, _col(r, "f-stop", "fstop", "aperture", "光圈")) or
                    _first(r"^\s*" + _NUM, _col(r, "f-stop", "fstop", "aperture", "光圈")),
                    "shutter": (sh or "").strip() or None, "shutter_angle": shutter_angle(sh, fps),
                    "kelvin": _first(r"(\d{4,5})", _col(r, "wb", "kelvin", "色温")),
                    "focus": _focus(_col(r, "focus", "对焦"))})
    return out


def cast(sb: str) -> List[dict]:
    """[{id, name, picture, appearance, color, height_m}] from the Cast table ([] when 'none')."""
    out = []
    for r in table(sb, "Cast"):
        cid = re.sub(r"[`*]", "", r.get("id", "")).strip()
        if not cid or cid.lower() == "none":
            continue
        pic = _col(r, "picture", "参考图")
        pn = re.search(r"(\d+)", pic or "")
        out.append({"id": cid, "name": (_col(r, "name", "姓名") or "").strip() or None,
                    "picture": int(pn.group(1)) if pn else None,
                    "appearance": (_col(r, "appearance", "外观") or "").strip() or None,
                    "color": (_col(r, "colour", "color", "颜色") or "").strip() or None,
                    "height_m": _first(_NUM, _col(r, "height")),
                    "start_pos": _xy(_col(r, "start pos", "start"))})
    return out


def shot_rows(sb: str) -> List[Dict[str, str]]:
    return table(sb, "Shot list")


def _right_axis(pos: Sequence[float], look: Sequence[float]):
    """Camera position + look-at -> (forward, right) of the shot; screen x grows along ``right``."""
    f = [look[i] - pos[i] for i in range(3)]
    n = sum(v * v for v in f) ** 0.5
    f = [v / n for v in f]
    r = [f[1] * 1.0, -f[0] * 1.0, 0.0]                      # cross(forward, +Z up)
    m = sum(v * v for v in r) ** 0.5
    return f, ([v / m for v in r] if m else [1.0, 0.0, 0.0])


def _screen_x(pos: Sequence[float], look: Sequence[float], p: Sequence[float]) -> float:
    """Screen x of world point ``p`` in units of tan(fov/2): monotone in the rendered x, so it orders."""
    f, r = _right_axis(pos, look)
    d = [p[0] - pos[0], p[1] - pos[1], (p[2] if len(p) > 2 else 0.0) - pos[2]]
    depth = sum(d[i] * f[i] for i in range(3))
    return sum(d[i] * r[i] for i in range(3)) / depth if depth > 1e-6 else 0.0


def bench_name_map(gt: dict, cast_recs: Sequence[dict], camera: Optional[dict] = None) -> dict:
    """``bench.gt`` subject ids -> this storyboard's Cast ids, derived — not guessed, not assumed equal.

    The bench names its subjects in its own vocabulary (rally: ``pang / wu / ma / liu``) while the
    storyboard and the trace carry entity ids (``A1..A4``), so ``bench.gt.layout`` reached the standing
    order check with names no trace has: 18 relations declared, 0 observable, 4 unmatched — a green
    check that checked nothing.

    The mapping is ``frame_order_left_to_right`` zipped with the Cast ids **in that same left-to-right
    order**, measured by projecting the Cast table's start positions through the camera the *board
    declared* for the opening shot. The camera and the positions are both declared plan, never the
    rendered trace, so the check still measures the render against something it did not come from.

    Cross-check: ``cast_pos`` (the bench's own positions, ``*_start`` of a subject that walks) projected
    through the same camera must come out in the order ``frame_order_left_to_right`` declares. It is the
    bench's arithmetic agreeing with itself; when it disagrees — or a piece is missing, or the counts do
    not match — ``{}`` comes back and the subjects stay unmatched, which the check reports instead of
    passing them."""
    order = [str(s) for s in (gt or {}).get("frame_order_left_to_right") or ()]
    start = {str(c["id"]): c["start_pos"] for c in cast_recs or () if c.get("start_pos")}
    cam = camera or {}
    pos, look = cam.get("pos"), cam.get("look_at")
    if not order or not start or not pos or not look or len(start) != len(order):
        return {}
    ids = sorted(start, key=lambda i: _screen_x(pos, look, start[i]))
    cast_pos = (gt or {}).get("cast_pos") or {}
    if cast_pos:
        def _at(name):                                     # a walking subject has two: the frame order
            return cast_pos.get(name) or cast_pos.get(f"{name}_start")   # is written for where it starts
        pts = {n: _at(n) for n in order}
        if not all(pts.values()):
            return {}
        if [n for n in sorted(order, key=lambda n: _screen_x(pos, look, pts[n]))] != order:
            return {}                                      # the bench contradicts itself: do not map it
    return dict(zip(order, ids))


# ----------------------------------------------------------------------------- continuity: axis + cameras
_AXIS_PAIR = re.compile(r"([A-Za-z_]\w*)\s*(?:–|—|-|~|→|→)\s*([A-Za-z_]\w*)")
_AXIS_CNST = re.compile(r"\b([xy])\s*[=≈~]\s*(-?\d+(?:\.\d+)?)")
_SHOT_RANGE = re.compile(r"shot\s*(\d+)\s*(?:–|—|-|~)\s*(\d+)", re.I)
_SHOT_ONE = re.compile(r"shot\s*(\d+)", re.I)
_AXIS_SPAN = 1000.0          # a declared axis is a line: sample it far enough that every camera is inside it


def _axis_shots(text: str) -> List[str]:
    out: List[str] = []
    rest = text
    for m in _SHOT_RANGE.finditer(text):
        out += [f"shot{k}" for k in range(int(m.group(1)), int(m.group(2)) + 1)]
        rest = rest.replace(m.group(0), " ")
    for m in _SHOT_ONE.finditer(rest):
        out.append(f"shot{m.group(1)}")
    return sorted(set(out), key=lambda s: (len(s), s))


def action_axis(sb: str) -> List[dict]:
    """The Continuity section's declared action line(s) -> ``[{shots, axis, kind, note}]``.

    ``axis`` is ``[target1, target2]`` — either two entity ids ("A2–A1", resolved against the trace at
    check time) or two world points for a declared world line ("x=0" / "y≈-0.3"). A board that names no
    axis, or a single-shot board, gives ``[]`` and the 180° test is not added. This is the source the
    built-in axis-side check reads: without it the Coder can move a camera to the other side of the line
    and nothing in the pipeline notices."""
    out = []
    for ln in sb.splitlines():
        if "轴线" not in ln or "没有" in ln and "不涉及" in ln:
            continue
        text = ln.partition("轴线")[2].split("。")[0]
        if "没有" in text or "不涉及" in text:
            continue
        shots = _axis_shots(ln)
        pair = _AXIS_PAIR.search(text)
        cnst = _AXIS_CNST.search(text)
        if pair:
            out.append({"shots": shots, "kind": "pair", "axis": [pair.group(1), pair.group(2)],
                        "note": f"{pair.group(1)}–{pair.group(2)}"})
        elif cnst:
            c = float(cnst.group(2))
            a, b = ((c, -_AXIS_SPAN, 0.0), (c, _AXIS_SPAN, 0.0)) if cnst.group(1) == "x" \
                else ((-_AXIS_SPAN, c, 0.0), (_AXIS_SPAN, c, 0.0))
            out.append({"shots": shots, "kind": "line", "axis": [a, b], "note": f"{cnst.group(1)}={c:g}"})
    return out


def shot_cameras(sb: str) -> List[dict]:
    """[{shot, pos, look_at, heading, tilt}] from the Shot list's angle / position column — the camera the
    board declared, so a check can say how far the rendered one moved (metres and degrees)."""
    out = []
    for r in table(sb, "Shot list"):
        shot = re.sub(r"[`*]", "", r.get("shot", "")).strip()
        if not shot:
            continue
        cell = _col(r, "angle", "position", "机位") or ""
        pm = re.search(r"(?:位置|起点|机位)?\s*[（(]\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*[)）]", cell)
        lm = re.search(r"看\s*(?:向)?\s*[（(]\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*[)）]", cell)
        hd = re.search(r"heading\s*[≈~=:]?\s*(-?[\d.]+)\s*°", cell, re.I)
        tl = re.search(r"(?:俯|tilt)\s*[≈~=:]?\s*(-?[\d.]+)\s*°", cell, re.I)
        out.append({"shot": shot,
                    "pos": [float(x) for x in pm.groups()] if pm else None,
                    "look_at": [float(x) for x in lm.groups()] if lm else None,
                    "heading": float(hd.group(1)) if hd else None,
                    "tilt": float(tl.group(1)) if tl else None})
    return out


# ----------------------------------------------------------------------------- downstream (video model) handoff
WHITE_MODEL_NOTE = ("附件视频是低精度白模动作参考，只用于确定人物的站位、相对朝向、动作节奏与时机以及镜头运动；白模人物的外形、"
                    "白色/灰色材质、比例、地面和背景一律不要照搬；人物外貌、服装、发型以参考图和文字描述为准；手指、表情、衣物等"
                    "细节动作由你自行补全，动作要比白模更自然舒展。")


def _rgb(s: Optional[str]) -> Optional[list]:
    """First (r, g, b) triple in a Cast colour cell; 0–1 floats or 0–255 ints -> 0–1 floats."""
    m = re.search(r"\(?\s*" + _NUM + r"\s*,\s*" + _NUM + r"\s*,\s*" + _NUM + r"\s*\)?", s or "")
    if not m:
        return None
    v = [float(x) for x in m.groups()]
    return [round(x / 255.0, 4) for x in v] if max(v) > 1.0 else v


def cast_records(sb: str, source: Optional[dict] = None) -> List[dict]:
    """Machine-readable cast [{id, name, picture, appearance, color, color_text}]: the storyboard's Cast table,
    name filled from the job's user_prompt mapping (source.cast_names, by picture) when the board has none."""
    names = {int(k): v for k, v in ((source or {}).get("cast_names") or {}).items()}
    out = []
    for c in cast(sb):
        name = c["name"] if c["name"] and c["name"] not in ("-", "—") else names.get(c["picture"])
        out.append({"id": c["id"], "name": name, "picture": c["picture"], "appearance": c["appearance"],
                    "color": _rgb(c["color"]), "color_text": c["color"]})
    return out


def _named(text: str, source: dict, cast_recs: List[dict]) -> str:
    """<Subject N> -> name (via subject_pictures + cast names) so the downstream text reads like a script."""
    pic_name = {c["picture"]: c["name"] for c in cast_recs if c.get("picture") and c.get("name")}
    pic_name.update({int(k): v for k, v in (source.get("cast_names") or {}).items() if int(k) not in pic_name})
    subj = {int(k): int(v) for k, v in (source.get("subject_pictures") or {}).items()}
    def sub(m):
        pic = subj.get(int(m.group(1)))
        return pic_name.get(pic) or (f"<Picture {pic}>" if pic else m.group(0))   # unnamed subject (a set): its picture
    return re.sub(r"<Subject (\d+)>", sub, text)


# ----------------------------------------------------------------------------- dialogue speakers (precedence rule)
_DLG = re.compile(r"\s*（台词：(.*?)）")
_UP_LINE = re.compile(r"(?:[（(]\s*画外音?\s*([^）)]*?)\s*[）)]|([^\s：:“”\"（()，,。；]{1,8})\s*[:：])\s*[“\"]([^”\"]+)[”\"]")


def _bigrams(s: str) -> set:
    s = re.sub(r"[\W_]+", "", s)
    return {s[i:i + 2] for i in range(len(s) - 1)}


def _known(token: Optional[str], names: List[str]) -> Optional[str]:
    hits = [n for n in names if n and token and n in token]
    return max(hits, key=len) if hits else None


def user_prompt_lines(source: dict, names: List[str]) -> List[tuple]:
    """[(speaker name, line)] from the parsed user_prompt segments ("台词：胖猴：“…”", "（画外音胖猴）“…”")."""
    out = []
    for seg in ((source.get("user_prompt_parsed") or {}).get("shots") or []):
        for m in _UP_LINE.finditer(seg.get("content") or ""):
            who = _known(m.group(1) or m.group(2), names)
            if who:
                out.append((who, m.group(3).strip()))
    return out


def assign_speakers(text: str, up_lines: List[tuple], names: List[str], min_cover: float = 0.5) -> tuple:
    """Caption shot text -> (text without its dialogue spans, [(speaker, line, source)]). The line text stays the
    caption's (it matches the target audio); the speaker follows the precedence rule: the user_prompt line that
    covers >= min_cover of the caption line's character bigrams decides (caption diarisation is unreliable), else
    the last name written before the line in the caption ("caption")."""
    lines = []
    for m in _DLG.finditer(text):
        line, bg = m.group(1).strip(), _bigrams(m.group(1))
        best, cover = None, 0.0
        for who, ul in up_lines:
            c = len(bg & _bigrams(ul)) / len(bg) if bg else 0.0
            if c > cover:
                best, cover = who, c
        before = text[:m.start()]
        cap_who = max(((before.rfind(n), n) for n in names if n and n in before), default=(-1, None))[1]
        if best and cover >= min_cover:
            lines.append((best, line, "user_prompt" if best != cap_who else "both"))
        else:
            lines.append((cap_who, line, "caption"))
    body = re.sub(r"[ \t]+([，。；）])", r"\1", _DLG.sub("", text))
    return body.strip(), lines


# ----------------------------------------------------------------------------- lighting / tone from the caption
_LIGHT = re.compile(r"色调|冷调|暖调|人造光|自然光|灯光|光线|照明|光源|日光|霓虹|逆光|顶光|烛光")


def light_tone(brief: str) -> Optional[str]:
    """Clauses of the task_caption that describe light colour / tone ("整体呈冷色调；充满科技感的紫色人造光…") —
    the scene's light sources, kept apart from the camera white balance. The user_prompt part is not searched."""
    cap = (brief or "").split("用户原始需求（user_prompt）")[0]
    for sent in re.split(r"[。\n]", cap):
        if _LIGHT.search(sent) and "<Subject" not in sent:
            cl = [c.strip() for c in re.split(r"[，,；;]", sent) if _LIGHT.search(c)]
            if cl:
                return "；".join(cl)
    return None


# ----------------------------------------------------------------------------- measured shot facts (trace)
def _fmt_t(t: float) -> str:
    return f"{round(float(t), 3):g}"


def trace_shot_facts(tr, rows: List[Dict[str, str]], lens: List[dict], actor_ids, end_s: float = 0.0) -> List[dict]:
    """Per storyboard row, numbers measured on the delivered trace (R3: the downstream text quotes the engine, not the
    board): t0 / t1 (the last shot ends at the target length end_s when given), focal, f-stop, exposure, WB, focus
    target and the shot size on the shot's subject (focus actor, else the first actor of "must show"; head-anchored
    measured_size at the shot's middle frame)."""
    from .checks.camera import SIZE_ZH, measured_size
    from .checks.lens import _median, _shot_cam

    out = []
    for k, r in enumerate(rows):
        lp = lens[k] if k < len(lens) else {"shot": r.get("shot", "")}
        s = _shot_cam(tr, {"shot": lp.get("shot") or re.sub(r"[`*]", "", r.get("shot", "")).strip()}, k)
        if s is None:
            out.append({})
            continue
        cam = (tr.cameras.get(s["camera"]) or {})
        f0, f1 = s["frames"]
        fv = [v for v in (cam.get("focus_target") or [])[max(f0 - tr.f0, 0): f1 - tr.f0 + 1] if v]
        focus = max(set(fv), key=fv.count) if fv else None
        t0, t1 = s["t"]
        if end_s and k == len(rows) - 1:
            t1 = min(t1, end_s)          # n_frames / fps can overshoot the target length (362 / 24 = 15.083 > 15.072)
        subj = focus if focus in actor_ids else next(
            (a for a in re.findall(r"[A-Za-z_]\w*", _col(r, "must show") or "") if a in actor_ids), None)
        size = frac = None
        if subj:
            try:
                code, frac = measured_size(tr, s["camera"], subj, ((f0 + f1) // 2) / tr.fps)
                size = f"{SIZE_ZH[code]}（{code}）" if code else None
            except Exception:  # noqa: BLE001 — a degenerate frame must not block delivery
                size = None
        sa = _median(tr, s, "shutter_angle")
        out.append({"t0": t0, "t1": t1, "focal": _median(tr, s, "lens"), "fstop": _median(tr, s, "fstop"),
                    "exposure": (sa / (360.0 * tr.fps)) if sa else None, "kelvin": _median(tr, s, "white_balance_k"),
                    "focus": focus, "subject": subj, "size": size, "frac": frac})
    return out


def world_state_lines(tr) -> List[str]:
    """【世界状态】 of the downstream prompt: per state its value at every shot's first / last frame (from the
    delivered trace) and the HUD elements on screen. [] when the trace carries no world state."""
    ws = (tr.d.get("world_state") if tr is not None else None) or {}
    states = ws.get("states") or {}
    if not states:
        return []
    out = ["", "【世界状态】（数值取自交付白模的逐帧状态，画面中的场景状态与 UI 数值必须一致、连续，切镜不重置）"]
    for sid, st in states.items():
        vals, unit = st.get("values") or [], st.get("unit") or ""
        segs = []
        for k, s in enumerate(tr.shot_list):
            f0, f1 = (min(max(int(x), 0), len(vals) - 1) for x in s["frames"])
            segs.append(f"镜头{k + 1} {vals[f0]:.3g}→{vals[f1]:.3g}{unit}")
        out.append(f"- {st.get('label') or sid}：" + "；".join(segs))
    hud = ws.get("hud") or {}
    if hud:
        out.append("- 游戏 HUD 固定在画面角落、不随镜头漂移：" + "、".join(
            f"{k}（{v.get('kind')}，显示 {(states.get(v.get('state')) or {}).get('label') or v.get('state')}）"
            for k, v in hud.items()))
    return out


def downstream_prompt(sb: str, source: Optional[dict] = None, cast_recs: Optional[List[dict]] = None,
                      trace=None, brief: str = "") -> str:
    """Draft prompt for the video model that gets the white-model reel as motion reference: realistic cast looks,
    a global line (frame, camera white balance vs the scene's light colour from the caption), one paragraph per shot
    (timing, MEASURED shot size and lens values from the delivered trace when given, else the board's cells; caption
    text with speakers by the precedence rule) and the strong white-model note."""
    source = source or {}
    cast_recs = cast_records(sb, source) if cast_recs is None else cast_recs
    L = ["【人物外观】"]
    for c in cast_recs:
        who = c["name"] or c["id"]
        ref = f"（参考图 <Picture {c['picture']}>）" if c.get("picture") else ""
        L.append(f"- {who}{ref}：{c.get('appearance') or c.get('color_text') or '（未写外观）'}")
    if len(L) == 1:
        L.append("- （无人物）")
    rows = shot_rows(sb)
    fps = float(source.get("fps") or 24)
    lens = shot_lens(sb, fps)
    ids = {c["id"]: c["name"] or c["id"] for c in cast_recs}
    names = sorted({n for n in list(ids.values()) + list((source.get("cast_names") or {}).values()) if n},
                   key=len, reverse=True)
    tr = None
    if trace is not None:
        from .checks import Trace
        tr = trace if isinstance(trace, Trace) else Trace(trace)
    end_s = float(source.get("duration_sec") or 0.0)
    facts = trace_shot_facts(tr, rows, lens, set(tr.actors), end_s) if tr is not None else [{} for _ in rows]

    g = []
    res = source.get("target_resolution") or (tr.meta.get("resolution") if tr is not None else None)
    if res and all(res):
        g.append(f"画幅 {res[0]}×{res[1]} @ {fps:g} fps，全画幅 36 mm 传感器（水平），焦距按全画幅等效")
    wbs = sorted({round(f["kelvin"]) for f in facts if f.get("kelvin")} or
                 {round(lp["kelvin"]) for lp in lens if lp.get("kelvin")})
    if wbs:
        g.append("相机白平衡 " + "/".join(f"{w}K" for w in wbs) + (
            "（日光平衡；是相机设定，不是光源颜色）" if wbs == [5600] else "（相机设定，不是光源颜色）"))
    tone = light_tone(brief)
    if tone:
        g.append(f"场景光源与色调（取自 task_caption）：{tone}")
    if g:
        L += ["", "【全局】", "；".join(g) + "。"]
    L += ["", "【镜头】"]
    texts = source.get("caption_shot_text") or []
    if len(texts) != len(rows):          # the board merged / split the caption's shots: use the board's own rows
        texts = []
    up_lines = user_prompt_lines(source, names)
    for k, r in enumerate(rows):
        lp, fa = (lens[k] if k < len(lens) else {}), (facts[k] if k < len(facts) else {})
        focal = fa.get("focal") or lp.get("focal")
        fstop = fa.get("fstop") or lp.get("fstop")
        shutter = f"1/{round(1.0 / fa['exposure']):d}s" if fa.get("exposure") else lp.get("shutter") or ""
        kelvin = fa.get("kelvin") or lp.get("kelvin")
        focus = fa.get("focus") or lp.get("focus")
        params = [f"{focal:g}mm" if focal else (_col(r, "focal") or "").strip(), f"f/{fstop:g}" if fstop else "",
                  shutter, f"{kelvin:g}K" if kelvin else "", f"焦点：{ids.get(focus, focus)}面部" if focus in ids
                  else (f"焦点：{focus}" if focus else "")]
        params = " ".join(x for x in params if x and x != "-")
        size = fa.get("size") or (_col(r, "size") or "").strip()
        move = (_col(r, "move") or "").strip()
        t0 = _fmt_t(fa["t0"]) if fa.get("t0") is not None else r.get("t_start", "?")
        t1 = _fmt_t(fa["t1"]) if fa.get("t1") is not None else r.get("t_end", "?")
        head = f"镜头{k + 1}（{t0}–{t1} s，{size}" + (f"，{params}" if params else "") + (f"，{move}" if move else "") + "）"
        if k < len(texts) and texts[k]:
            body, lines = assign_speakers(_named(texts[k], source, cast_recs), up_lines, names)
            if lines:
                body += "　台词（说话人按语义以 user_prompt 为准）：" + "；".join(
                    f"{who or '画外'}：「{ln}」" for who, ln, _ in lines)
        else:
            body = "；".join(x for x in ((_col(r, "composition") or "").strip(),
                                        ("画面需看到：" + (_col(r, "must show") or "").strip())
                                        if _col(r, "must show") else "") if x)
        L.append(f"{head}：{body}" if body else head)
    L += world_state_lines(tr)
    L += ["", "【白模说明】", WHITE_MODEL_NOTE]
    return "\n".join(L) + "\n"
