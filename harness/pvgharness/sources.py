"""jsonl job input (rally / MiniMax-H3 caption rows, CWM job format) → brief + ordered reference pictures +
target duration.

    pvg shoot --jsonl FILE --id <package_id | asset_id> [--output RUN_DIR] …

Rules (docs/plan_threejs_and_jsonl.md §B, rally_lab4 prep):
* row = exact package_id match, else asset_id; several hits = error. Accepts jsonl or a JSON array.
* brief = ``task_caption`` (no input_caption fallback) + the user's original request ``user_prompt`` as its own
  section. task_caption's top-level ``key:`` sections are kept except the non-visual ones (soundscape / music);
  its embedded ``user_prompt:`` section is moved out (row field ``user_prompt`` wins, else that section). Inline
  sound tags / <scenetrans> / speaker ids are removed; ``<Subject N>`` / ``<Picture N>`` stay;
  ``<d>[Chinese]…</d>`` becomes "（台词：…）".
* user_prompt (2026-10-13 decision: the story uses BOTH texts): names per picture (第一张图片=刘飞飞), per-shot
  time / shot size / camera parameters (f/5.6, 24mm, 1/50s, 5600K) / transitions are parsed (``parse_user_prompt``)
  and put into the brief as a table next to the caption's shots, with the precedence rule: length and cut points
  from task_caption (it matches the target video); lens parameters, names, shot-size intent and transitions from
  user_prompt; conflicts go to Assumptions and shots are matched by ORDER, not by second.
* 2026-10-27: task_caption / input_caption are NEVER read (ground truth); prompt_source is fixed to ``user``. Historic modes:
  ``both`` = caption + user_prompt section (above); ``caption`` = task_caption only; ``user`` = **user_prompt
  only** — no task_caption text at all, no PRECEDENCE block, and the shot table carries only user_prompt
  columns. Duration / resolution / reference pictures still come from target_video and cond_image.
* pictures = ``cond_image[]`` in order (``<Picture N>`` = cond_image[N-1] = inputs/images/imageN), long side
  shrunk to 2048; cos_url first, local path fallback.
* duration = ``target_video.duration_sec``; nframes = round(duration * fps), fps default 24. It goes into the
  brief header AND into the production (a built-in duration test holds the Coder to it, ±1 frame).
"""

from __future__ import annotations

import json
import re
import tempfile
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from . import config

MAX_SIDE = 2048
DROP_SECTIONS = ("overall_soundscape", "non_diegetic_music", "diegetic_sound", "soundscape", "music", "user_prompt")
PROMPT_SOURCES = ("both", "caption", "user")     # [sources].prompt_source (PVG_PROMPT_SOURCE)
_CN = {c: i for i, c in enumerate("零一二三四五六七八九十", 0)}
SHOT_SIZES = ("大远景", "远景", "大全景", "全景", "中全景", "中景", "中近景", "近景", "大特写", "特写")
_ALLOW_TAG = re.compile(r"^(Subject \d+|Picture \d+|d|/d)$")


@dataclass
class JobSpec:
    prompt: str
    images: List[str]
    duration_sec: float
    fps: int
    nframes: int
    source: dict = field(default_factory=dict)


def prompt_source() -> str:
    """Always ``user`` (2026-10-27 decision): the pipeline never reads task_caption / input_caption — they
    describe the TARGET video (ground truth). The story is built from user_prompt + pictures only;
    [sources].prompt_source / PVG_PROMPT_SOURCE are ignored."""
    return "user"


MIN_SIDE, LONG_SIDE = 64, 1920


def _sane_resolution(w, h):
    """target_video width/height; a row that stores the ASPECT ("16" × "9") instead of pixels is scaled to a
    1920 long side (a 16×9 render is a 16-pixel frame the label pass / preview mosaic cannot use)."""
    try:
        wi, hi = int(float(w)), int(float(h))
    except (TypeError, ValueError):
        return w, h
    if wi <= 0 or hi <= 0 or min(wi, hi) >= MIN_SIDE:
        return w, h
    k = LONG_SIDE / max(wi, hi)
    return int(round(wi * k / 2) * 2), int(round(hi * k / 2) * 2)


def read_rows(path) -> List[dict]:
    txt = Path(path).read_text()
    s = txt.lstrip()
    if s.startswith("["):
        return json.loads(s)
    return [json.loads(ln) for ln in txt.splitlines() if ln.strip()]


def bench_gt(source: dict) -> dict:
    """``bench.gt`` of the job's row — the standing order / contact events / cut points the harness holds
    the Coder to. New runs carry it in ``source["bench_gt"]``; older run folders are re-resolved from the
    jsonl (source["jsonl"] + package_id) so a check added later still finds it."""
    gt = (source or {}).get("bench_gt")
    if gt:
        return gt
    path, jid = (source or {}).get("jsonl"), (source or {}).get("package_id")
    if not path or not jid or not Path(path).is_file():
        return {}
    try:
        return (find_row(read_rows(path), jid).get("bench") or {}).get("gt") or {}
    except Exception:                                     # noqa: BLE001 — a moved dataset must not break a run
        return {}


def find_row(rows: List[dict], job_id: str) -> dict:
    hits = [r for r in rows if r.get("package_id") == job_id] or [r for r in rows if r.get("asset_id") == job_id]
    if not hits:
        ids = [r.get("package_id") for r in rows[:10]]
        raise KeyError(f"no row with package_id / asset_id {job_id!r} (first ids: {ids})")
    if len(hits) > 1:
        raise KeyError(f"{len(hits)} rows match {job_id!r}")
    return hits[0]


def caption_sections(cap: str) -> tuple:
    parts = re.split(r"(?m)^([a-z_]+):\s*$", cap)
    return parts[0].strip(), dict(zip(parts[1::2], [s.strip() for s in parts[2::2]]))


def clean_caption(cap: str) -> tuple:
    """-> (brief text, kept section names, {dropped section: chars})."""
    pre, secs = caption_sections(cap)
    dropped = {k: len(v) for k, v in secs.items() if k in DROP_SECTIONS}
    kept = {k: _clean_text(v) for k, v in secs.items() if k not in DROP_SECTIONS}
    body = ([_clean_text(pre)] if pre else []) + [f"{k}:\n{v}" for k, v in kept.items()]
    return "\n\n".join(body), list(kept), dropped


def _clean_text(t: str) -> str:
    t = t.replace("<scenetrans>", "")
    t = re.sub(r"<([^<>]+)>", lambda m: m.group(0) if _ALLOW_TAG.match(m.group(1)) else "", t)
    t = re.sub(r"<d>\s*\[Chinese\]\s*", "（台词：", t)
    t = re.sub(r"<d>\s*", "（台词：", t).replace("</d>", "）")
    t = re.sub(r"\s*\(S\d+\)", "", t)
    t = re.sub(r"[ \t]+([，。；）])", r"\1", t)
    return re.sub(r"[ \t]+", " ", t).strip()


# ----------------------------------------------------------------------------- user_prompt
def _cn_int(s: str) -> int:
    """'3' / '三' / '十二' -> int."""
    if s.isdigit():
        return int(s)
    if "十" in s:
        a, _, b = s.partition("十")
        return (_CN.get(a, 1) if a else 1) * 10 + (_CN.get(b, 0) if b else 0)
    return _CN.get(s, 0)


def _size_in(text: str) -> Optional[str]:
    hits = [(text.find(z), -len(z), z) for z in SHOT_SIZES if z in text]
    return min(hits)[2] if hits else None


def parse_user_prompt(up: str) -> dict:
    """{names: {picture N: {name, note}}, shots: [{k, t0, t1, size, move, content, focal, fstop, shutter, kelvin,
    transition}]} — best effort; missing fields are None."""
    names = {}
    for m in re.finditer(r"第\s*([一二三四五六七八九十\d]+)\s*张(?:图片|图)\s*[=＝:：]\s*([^，,。；;（(=＝]+)"
                         r"(?:[（(]([^）)]*)[）)])?", up):
        names[_cn_int(m.group(1))] = {"name": m.group(2).strip(), "note": (m.group(3) or "").strip() or None}
    marks = list(re.finditer(r"(\d+(?:\.\d+)?)\s*[-–—~至到]\s*(\d+(?:\.\d+)?)\s*(?:秒|s\b)", up))
    shots = []
    for k, m in enumerate(marks):
        seg = up[m.end(): marks[k + 1].start() if k + 1 < len(marks) else len(up)]
        head = re.split(r"画面内容|参数|结尾衔接", seg)[0]
        head = re.sub(r"^\s*[(（][^)）]*[)）]\s*[:：]?", "", head).strip(" ：:。")
        size = _size_in(head)
        move = re.sub(r"^[，,\s]+", "", head.split(size, 1)[1]).strip(" ，,。") if size else head or None
        cm = re.search(r"画面内容\s*[:：](.*?)(?=参数\s*[:：]|结尾衔接|$)", seg, re.S)
        pm = re.search(r"参数\s*[:：]([^。\n]*)", seg)
        params = pm.group(1) if pm else ""
        fs = re.search(r"f\s*/\s*(\d+(?:\.\d+)?)", params, re.I)
        fo = re.search(r"(\d+(?:\.\d+)?)\s*mm", params, re.I)
        sh = re.search(r"1\s*/\s*\d+(?:\.\d+)?\s*s?", params)
        kv = re.search(r"(\d{4,5})\s*K\b", params)
        tm = re.search(r"结尾衔接\s*[:：]([^。\n]*)", seg)
        shots.append({"k": k + 1, "t0": float(m.group(1)), "t1": float(m.group(2)), "size": size,
                      "move": move or None, "content": cm.group(1).strip(" 。") if cm else None,
                      "focal": float(fo.group(1)) if fo else None, "fstop": float(fs.group(1)) if fs else None,
                      "shutter": sh.group(0).replace(" ", "") if sh else None,
                      "kelvin": float(kv.group(1)) if kv else None,
                      "transition": tm.group(1).strip() if tm else None})
    return {"names": names, "shots": shots}


def caption_shots(cap: str, duration: float = 0.0) -> List[dict]:
    """[{k, t0, t1, size, text}] from task_caption's detailed_description ``[Shot k] 在 mm:ss.sss …``."""
    _, secs = caption_sections(cap)
    dd = secs.get("detailed_description", "")
    marks = list(re.finditer(r"\[Shot (\d+)\]", dd))
    out = []
    for i, m in enumerate(marks):
        txt = dd[m.end(): marks[i + 1].start() if i + 1 < len(marks) else len(dd)]
        txt = re.split(r"\[Shot Group", txt)[0]
        tm = re.search(r"^\s*在\s*(\d+):(\d+(?:\.\d+)?)", txt)
        if tm:
            t0 = int(tm.group(1)) * 60 + float(tm.group(2))
        else:
            g = re.findall(r"\((\d+):(\d+(?:\.\d+)?)-", dd[: m.start()])
            t0 = int(g[-1][0]) * 60 + float(g[-1][1]) if g and i else 0.0
        out.append({"k": int(m.group(1)), "t0": round(t0, 3), "size": _size_in(txt[:40]),
                    "text": _clean_text(re.sub(r"^\s*在\s*\d+:\d+(?:\.\d+)?\s*[，,]\s*", "", txt)).strip()})
    for a, b in zip(out, out[1:] + [None]):
        a["t1"] = b["t0"] if b else (round(duration, 3) if duration else None)
    return out


def subject_pictures(cap: str) -> Dict[int, int]:
    """<Subject N> -> the first <Picture M> of its subject_definitions line."""
    _, secs = caption_sections(cap)
    out = {}
    for ln in secs.get("subject_definitions", "").splitlines():
        m = re.search(r"<Subject (\d+)>.*?<Picture (\d+)>", ln)
        if m:
            out.setdefault(int(m.group(1)), int(m.group(2)))
    return out


PRECEDENCE = """冲突裁定规则（task_caption vs user_prompt，harness 规定）:
1. 总时长与切点以 task_caption 为准（它与目标视频对齐）：TARGET LENGTH 与 [Shot k] 的起止时间；画面里看得见的内容（谁入画、站位、朝向、动作）、台词文本也以 task_caption 为准。caption 的说话人归属常出错，语义上明显时以 user_prompt 为准。
2. 镜头参数（焦距、f 值、快门、色温）、人物姓名、景别意图、镜头之间的衔接以 user_prompt 为准：Shot list 的 focal mm / f-stop / shutter / WB K 列逐镜头照抄下表（harness 内置测试会检查焦距 ±1 mm 与参数记录），焦距锁定，景别靠机位距离实现；Cast 的 name 列用姓名映射。user_prompt 里不与 caption 冲突的动作细节（如镊子、手抖）可以合并进来。
3. 两者冲突（时长、镜头数、景别、动作）时写进 Assumptions，并写明时间映射方式：按镜头序号对应（user_prompt 第 k 段 ↔ task_caption [Shot k]），不按秒对应；镜头数不同时说明如何合并 / 拆分。"""


def user_prompt_block(up: str, parsed: dict, cshots: List[dict], subj_pics: Dict[int, int],
                       with_caption: bool = True) -> str:
    """with_caption=False (prompt_source=user): no PRECEDENCE / no task_caption columns — there is no caption."""
    L = ["用户原始需求（user_prompt）:", _clean_text(up), ""]
    if with_caption:
        L += [PRECEDENCE, ""]
    names = parsed.get("names") or {}
    if names:
        pic2subj = {p: s for s, p in subj_pics.items()}
        L.append("姓名映射（user_prompt 第 N 张图片 = <Picture N>）：" + "；".join(
            f"<Picture {n}>" + (f" = <Subject {pic2subj[n]}>" if n in pic2subj else "") + f" = {v['name']}"
            + (f"（{v['note']}）" if v.get("note") else "") for n, v in sorted(names.items())))
    ups = parsed.get("shots") or []
    if ups:
        n = max(len(ups), len(cshots))
        if with_caption and cshots and len(cshots) != len(ups):
            L.append(f"注意：镜头数不同（task_caption {len(cshots)} 个 vs user_prompt {len(ups)} 段），只有前 "
                     f"{min(len(ups), len(cshots))} 个按序号对应，其余的合并 / 拆分方式写进 Assumptions。")
        up_len = ups[-1]["t1"] if ups else 0
        if with_caption and cshots and cshots[-1].get("t1") and abs(up_len - cshots[-1]["t1"]) > 0.5:
            L.append(f"注意：user_prompt 时间轴 {up_len:g} s ≠ task_caption {cshots[-1]['t1']:g} s — 按镜头序号对应，"
                     "不按秒对应。")
        if not with_caption:
            L += ["镜头（user_prompt 段落，按序号）:",
                  "| k | 时间 (s) | 景别 / 运动 | focal mm | f-stop | shutter | WB K | 结尾衔接 |",
                  "|---|---|---|---|---|---|---|---|"]
            f0 = lambda v, fmt="{:g}": "-" if v is None else fmt.format(v)   # noqa: E731
            for k in range(n):
                u = ups[k] if k < len(ups) else {}
                L.append(f"| {k + 1} | {f0(u.get('t0'))}–{f0(u.get('t1'))} | "
                         f"{u.get('size') or '-'}{'，' + u['move'] if u.get('move') else ''} | "
                         f"{f0(u.get('focal'))} | {f0(u.get('fstop'), 'f/{:g}')} | {u.get('shutter') or '-'} | "
                         f"{f0(u.get('kelvin'))} | {u.get('transition') or '-'} |")
            return "\n".join(L)
        L += ["镜头对照（按序号对应）:",
              "| k | task_caption 时间 (s) | caption 景别 | user_prompt 时间 (s) | user_prompt 景别 / 运动 | focal mm | "
              "f-stop | shutter | WB K | 结尾衔接 |", "|---|---|---|---|---|---|---|---|---|---|"]
        f = lambda v, fmt="{:g}": "-" if v is None else fmt.format(v)   # noqa: E731
        for k in range(n):
            c = cshots[k] if k < len(cshots) else {}
            u = ups[k] if k < len(ups) else {}
            L.append(f"| {k + 1} | {f(c.get('t0'))}–{f(c.get('t1'))} | {c.get('size') or '-'} | "
                     f"{f(u.get('t0'))}–{f(u.get('t1'))} | {u.get('size') or '-'}{'，' + u['move'] if u.get('move') else ''} | "
                     f"{f(u.get('focal'))} | {f(u.get('fstop'), 'f/{:g}')} | {u.get('shutter') or '-'} | "
                     f"{f(u.get('kelvin'))} | {u.get('transition') or '-'} |")
    return "\n".join(L)


def _fetch(c: dict, dst_dir: Path, n: int, with_sha: bool = False) -> tuple:
    """with_sha (reference-intent grounder on): also record the sha256 of the ORIGINAL bytes (before shrinking)."""
    from PIL import Image

    src, raw = None, None
    # the *_cos.jsonl rows carry the URL in "path" and the on-disk copy in "local_path"
    path = str(c.get("path") or "")
    urls = [u for u in (c.get("cos_url"), path) if u and re.match(r"https?://", str(u))]
    for url in urls:
        try:
            with urllib.request.urlopen(url, timeout=30) as r:   # noqa: S310 — dataset-provided URL
                raw = r.read()
            src = url
            break
        except Exception:  # noqa: BLE001 — fall back to the local path
            raw = None
    if raw is None:
        cands = [Path(x) for x in (path, c.get("local_path")) if x and not re.match(r"https?://", str(x))]
        p = next((q for q in cands if q.is_file()), None)
        if p is None:
            raise FileNotFoundError(f"cond_image[{n - 1}]: neither url {urls} nor local path "
                                    f"{[str(q) for q in cands]} is readable")
        src = str(p)
        raw = p.read_bytes()
    import io

    im = Image.open(io.BytesIO(raw))
    im.load()
    w, h = im.size
    s = min(1.0, MAX_SIDE / max(w, h))
    png = im.format == "PNG"
    dst = dst_dir / f"picture{n}{'.png' if png else '.jpg'}"
    im2 = im.convert("RGB")
    if s < 1:
        im2 = im2.resize((round(w * s), round(h * s)), Image.LANCZOS)
    im2.save(dst, **({} if png else {"quality": 92}))
    meta = {"tag": f"Picture {n}", "cond_index": n - 1, "src": src, "src_size": [w, h],
            "size": list(im2.size), "declared_size": [c.get("width"), c.get("height")]}
    if with_sha:
        import hashlib

        meta["sha256"] = hashlib.sha256(raw).hexdigest()
    return dst, meta


def load_job(jsonl, job_id: str, fps: Optional[int] = None, stage_dir: Optional[Path] = None,
             previs: bool = True) -> JobSpec:
    """Build a JobSpec from a jsonl row.

    previs=True  -> brief 头部带 "White-model previs: ..." 一句（three.js 白模预演通道专用）。
    previs=False -> 不带该句；任何要把 prompt 直接喂给视频模型（d1 / Seedance）的路径必须传 False，
                    否则 "White-model" 字样会泄漏进生成条件，导致出片变成灰模人偶（历史事故）。
    """
    psrc = prompt_source()
    rows = read_rows(jsonl)
    r = find_row(rows, job_id)
    cap = ""                          # task_caption is never read (ground truth of the target video)
    if not cap and psrc != "user":
        raise ValueError(f"{job_id}: empty task_caption")
    tv = dict(r.get("target_video") or {})
    tv["width"], tv["height"] = _sane_resolution(tv.get("width"), tv.get("height"))
    fps = int(fps or (float(tv["fps"]) if str(tv.get("fps") or "").strip() else 24))
    dur = float(tv.get("duration_sec") or 0.0)
    nframes = round(dur * fps) if dur else 0
    body, kept, dropped = ("", [], {}) if psrc == "user" else clean_caption(cap)
    stage = Path(stage_dir or tempfile.mkdtemp(prefix="pvg_job_"))
    stage.mkdir(parents=True, exist_ok=True)
    images, refs = [], []
    grounder = config.ref_grounder_enabled()
    for n, c in enumerate(r.get("cond_image") or [], 1):
        dst, meta = _fetch(c, stage, n, with_sha=grounder)
        images.append(str(dst))
        refs.append(meta)
    head = []
    if dur:
        head.append(f"TARGET LENGTH: {dur:.3f} s = {nframes} frames @ {fps} fps (the whole clip must be exactly "
                    f"{nframes} frames; the last shot runs to {dur:.3f} s).")
    if tv.get("width") and tv.get("height"):
        head.append(f"TARGET RESOLUTION: {tv['width']}×{tv['height']} (DSL: preview_resolution [{tv['width']}, "
                    f"{tv['height']}]; the aspect sets the vertical field of view).")
    if images:
        head.append(f"REFERENCE PICTURES: <Picture N> = attached image N, N = 1..{len(images)}.")
    if previs:
        head.append("White-model previs: blocking, body masses, props, layout, action and cameras only; sound, "
                    "dialogue audio and facial expressions are not rendered (dialogue tells who speaks / looks "
                    "where).")
    prompt = "\n".join(head) + ("\n\n" + body if body else "")
    up = (r.get("user_prompt") or "").strip()
    parsed, cshots, subj = {}, caption_shots(cap, dur), subject_pictures(cap)
    if psrc == "user":
        if not up:
            raise ValueError(f"{job_id}: empty user_prompt (prompt_source=user)")
        parsed = parse_user_prompt(up)
        prompt += "\n\n" + user_prompt_block(up, parsed, [], {}, with_caption=False)
    elif psrc != "caption" and up:
        parsed = parse_user_prompt(up)
        prompt += "\n\n" + user_prompt_block(up, parsed, cshots, subj)
    mentioned = sorted({int(x) for x in re.findall(r"<Picture (\d+)>", cap)})
    source = {"jsonl": str(Path(jsonl).resolve()), "package_id": r.get("package_id"), "asset_id": r.get("asset_id"),
              "duration_sec": dur, "fps": fps, "nframes": nframes,
              "target_resolution": [tv.get("width"), tv.get("height")], "pictures_mentioned": mentioned,
              "refs": refs, "kept_sections": kept, "dropped_sections": dropped, "raw_chars": len(cap),
              "brief_chars": len(prompt), "input_caption_used": False, "model": r.get("model"),
              "prompt_source": psrc,
              "user_prompt": up or None,
              "user_prompt_parsed": parsed or None, "caption_shots": [{k: v for k, v in c.items() if k != "text"}
                                                                       for c in cshots],
              "caption_shot_text": [c["text"] for c in cshots], "subject_pictures": subj,
              "cast_names": {str(n): v["name"] for n, v in (parsed.get("names") or {}).items()},
              "bench_gt": (r.get("bench") or {}).get("gt") or {}, "previs": previs}
    if grounder:                      # imported only when on: the default path never loads the grounder
        from .intent.ground import job_reference_meta

        source["ref_grounder"] = job_reference_meta(jsonl, r, refs, up, cap)
    return JobSpec(prompt=prompt, images=images, duration_sec=dur, fps=fps, nframes=nframes, source=source)
