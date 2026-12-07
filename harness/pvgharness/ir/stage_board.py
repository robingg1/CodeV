"""Director storyboard <-> stage (pvg-stage/1), for [ir].planner = "lite".

In lite mode the Director writes ONE "## Stage" section holding a JSON block (cast, set, blocking, shots, ...) instead
of the Cast / Set / Blocking / Shot list tables. The host renders those four tables from the stage, so every
downstream reader (Verifier, PE, lens / shot-contract checks, storyboard.py parsers) sees the usual board and the
tables can never disagree with the plan the stage compiles to (ir/stage_compile.py).

  board_from_director(text) -> (board, stage, errors)   the Director's reply -> rendered storyboard + stage
  director_view(board, stage) -> text                    the board as the Director wrote it (for a revision)
"""
from __future__ import annotations

import json
import re
from typing import List, Optional, Tuple

from .stage_compile import SCHEMA, _is_keys, _num, motion_calls, normalize

TABLES = ("Cast", "Set", "Blocking", "Shot list")
_FENCE = chr(96) * 3


def _section_rx(name: str) -> re.Pattern:
    return re.compile(rf"(?ims)^##[ \t]*{re.escape(name)}\b[^\n]*\n.*?(?=^##\s|\Z)")


def _json_blocks(text: str) -> List[str]:
    rx = re.compile(_FENCE + r"[ \t]*(?:json)?[^\n]*\n(.*?)\n[ \t]*" + _FENCE, re.S)
    return [m.group(1) for m in rx.finditer(text or "")]


def extract(text: str) -> Tuple[Optional[dict], List[str]]:
    """The stage JSON of a Director reply (the block under "## Stage", else any block naming pvg-stage) -> (stage,
    errors). A stage with structural errors is returned with them (the caller decides)."""
    sec = _section_rx("Stage").search(text or "")
    blocks = _json_blocks(sec.group(0)) if sec else []
    blocks += [b for b in _json_blocks(text) if "pvg-stage" in b and b not in blocks]
    if not blocks:
        return None, ["no '## Stage' JSON block in the storyboard"]
    try:
        stage = json.loads(blocks[0])
    except ValueError as e:
        return None, [f"the Stage block is not valid JSON: {e}"]
    if not isinstance(stage, dict):
        return None, ["the Stage block must be a JSON object"]
    return stage, validate(stage)


def validate(stage: dict) -> List[str]:
    """Structural problems a compile could not even report row by row (empty / unknown references)."""
    err = []
    if stage.get("schema", SCHEMA) != SCHEMA:
        err.append(f"schema must be {SCHEMA!r}")
    for k in ("cast", "set", "blocking", "shots", "carry", "object_paths"):
        if k in stage and not isinstance(stage[k], list):
            err.append(f"'{k}' must be a list")
    if err:
        return err
    ids = [c.get("id") for c in stage.get("cast", [])] + [e.get("id") for e in stage.get("set", [])]
    if any(not i for i in ids):
        err.append("every cast / set row needs an id")
    dup = sorted({i for i in ids if i and ids.count(i) > 1})
    if dup:
        err.append(f"duplicate ids: {dup}")
    cast = {c.get("id") for c in stage.get("cast", [])}
    for b in stage.get("blocking", []):
        if b.get("actor") not in cast:
            err.append(f"blocking row {b.get('id') or b.get('t0')}: actor {b.get('actor')!r} is not in the cast")
        if not all(isinstance(b.get(k), (int, float)) for k in ("t0", "t1")):
            err.append(f"blocking row of {b.get('actor')!r}: t0 / t1 must be numbers")
    def vec(where, v, n=(2, 3), keys_ok=False):
        if v is None:
            return
        if keys_ok and _is_keys(v):
            v = [x for row in v for x in row]
        elif not (isinstance(v, list) and len(v) in n):
            err.append(f"{where}: must be a list of {' or '.join(map(str, n))} numbers, got {json.dumps(v)[:60]}")
            return
        if not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v):
            err.append(f"{where}: numbers only, got {json.dumps(v, ensure_ascii=False)[:80]}")

    for c in stage.get("cast", []):
        vec(f"cast {c.get('id')}.pos", c.get("pos"))
    for e in stage.get("set", []):
        vec(f"set {e.get('id')}.pos", e.get("pos"))
        vec(f"set {e.get('id')}.size", e.get("size"), (3,))
    for r in stage.get("blocking", []):
        vec(f"blocking {r.get('id') or r.get('actor')}.to", r.get("to"))
        for k in ("via", "path"):
            if r.get(k) is not None:
                vec(f"blocking {r.get('id') or r.get('actor')}.{k}", r.get(k), keys_ok=True)
    if not stage.get("shots"):
        err.append("no shots")
    for s in stage.get("shots", []):
        if not s.get("id") or not all(isinstance(s.get(k), (int, float)) for k in ("t0", "t1")):
            err.append(f"shot {s.get('id')!r}: needs id, t0, t1")
        vec(f"shot {s.get('id')}.position", s.get("position"), (3,), keys_ok=True)
        if not isinstance(s.get("look_at"), str):            # an entity id is allowed: the camera aims at it
            vec(f"shot {s.get('id')}.look_at", s.get("look_at"), (3,), keys_ok=True)
    return err


# ----------------------------------------------------------------------------- rendering
def _g(v) -> str:
    return f"{round(float(v), 3):g}"


def _xyz(p) -> str:
    return "(" + ", ".join(_g(x) for x in p) + ")"


def _cell(v) -> str:
    if v is None or v == "" or v == []:
        return "-"
    if isinstance(v, (list, tuple)):
        v = ", ".join(str(x) for x in v)
    return re.sub(r"\s+", " ", str(v)).replace("|", "/").strip() or "-"


def _row(cells) -> str:
    return "| " + " | ".join(_cell(c) for c in cells) + " |"


def _az_label(az: float) -> str:
    a = (az + 180.0) % 360.0 - 180.0
    for lim, name in ((22.5, "front"), (67.5, "front-left"), (112.5, "left side"), (157.5, "back-left")):
        if abs(a) <= lim:
            return name if a >= 0 or name == "front" else name.replace("left", "right")
    return "back"


def _angle(s: dict) -> str:
    parts = []
    if s.get("azimuth") is not None:
        parts.append(f"azimuth {_g(s['azimuth'])}° ({_az_label(float(s['azimuth']))})")
    if s.get("elevation") is not None:
        el = float(s["elevation"])
        parts.append(f"elevation {el:+g}° ({'high angle' if el >= 5 else 'low angle' if el <= -5 else 'eye level'})")
    pos, look = s.get("position"), s.get("look_at")
    if pos is not None:
        p0 = pos[0][1:] if _is_keys(pos) else pos
        parts.append(("起点 " if _is_keys(pos) else "位置 ") + _xyz(p0))
    if isinstance(look, str):
        parts.append(f"aim at {look}")
    elif look is not None:
        parts.append("看 " + _xyz(look[0][1:] if _is_keys(look) else look))
    if s.get("angle"):
        parts.append(str(s["angle"]))
    return "; ".join(parts) or "-"


def _focal(s: dict) -> str:
    f = s.get("focal_mm")
    if _is_keys(f):
        return "→".join(_g(k[1]) for k in f)
    v = _num(f[0] if isinstance(f, list) and f else f)
    return _g(v) if v is not None else "-"


def render_tables(stage: dict, fps: float = 24.0) -> str:
    """The Cast / Set / Blocking / Shot list sections (director.md's columns) of a stage."""
    st = normalize(stage)
    out = ["## Cast", "| id | name | picture | appearance (clothes, hair, build) | height_m | colour (r,g,b) | "
                      "start pos (x,y) | start yaw |", "|---|---|---|---|---|---|---|---|"]
    if not st.get("cast"):
        out = ["## Cast", "none"]
    for c in st.get("cast", []):
        pic = c.get("picture")
        out.append(_row([c["id"], c.get("name"), f"<Picture {pic}>" if isinstance(pic, int) else pic,
                         c.get("appearance"), _g(c["height"]) if c.get("height") else None,
                         _xyz(c["colour"]) if c.get("colour") else c.get("color"),
                         _xyz((c.get("pos") or [0, 0])[:2]), _g(c.get("yaw", 0))]))
    out += ["", "## Set", "| name | type (box/cylinder/wall/room/marker) | size (m) | position (bottom centre x,y,z) "
                          "| yaw | semantic |", "|---|---|---|---|---|---|"]
    for e in st.get("set", []):
        out.append(_row([e["id"], e.get("type") or e.get("category"),
                         " × ".join(_g(x) for x in e["size"]) if e.get("size") else None,
                         _xyz(e.get("pos") or [0, 0, 0]), _g(e.get("yaw", 0)),
                         "; ".join(x for x in (e.get("semantic") or e.get("category"), e.get("note")) if x)]))
    calls, _ = motion_calls(st, fps)
    ends = {}
    for c in calls:
        ends[c["motion_id"]] = c
    out += ["", "## Blocking", "| actor | id | t_start | t_end | action | parameters (numbers) | end pos (x,y) / end yaw |",
            "|---|---|---|---|---|---|---|"]
    for b in sorted(st.get("blocking", []), key=lambda b: (str(b.get("actor")), float(b.get("t0", 0)))):
        last = ends.get(b["id"]) or next((ends[k] for k in reversed(list(ends)) if k.startswith(b["id"] + "_")), None)
        params = []
        if b.get("body"):
            params.append(b["body"])
        if b.get("from"):
            params.append("from " + "; ".join(f"{k} {_xyz(v) if isinstance(v, list) else _g(v)}"
                                              for k, v in b["from"].items()))
        for k, label in (("via", "via"), ("path", "path")):
            if b.get(k):
                params.append(f"{label} " + ", ".join(f"t{_g(r[0])} {_xyz(r[1:3])}" for r in b[k]))
        if b.get("ease"):
            params.append(f"ease-{b['ease']}")
        if b.get("speed"):
            params.append("speed " + "–".join(_g(x) for x in b["speed"] if x is not None) + " m/s")
        if b.get("beat_s") is not None:
            params.append(f"beat {_g(b['beat_s'])} s")
        end = "-"
        if last:
            p = last["path"][-1][1:3] if _is_keys(last["path"]) else last["path"][:2]
            y = last["yaw"][-1][1] if _is_keys(last["yaw"]) else last["yaw"][0]
            end = f"{_xyz(p)} / {_g(y)}°"
        out.append(_row([b["actor"], b["id"], _g(b["t0"]), _g(b["t1"]), b.get("action"), "; ".join(params), end]))
    out += ["", "## Shot list",
            "| shot | t_start | t_end | camera | size | angle (azimuth/height or position) | focal mm | f-stop | "
            "focus (actor id) | shutter | WB K | move (type + numbers + timing) | must show (actor ids, props) | "
            "composition |", "|" + "---|" * 14]
    prev = None
    for s in sorted(st.get("shots", []), key=lambda x: float(x.get("t0", 0))):
        move = s.get("move") or "static"
        if s.get("continues") and prev:     # storyboard.CONTINUES_RX reads this back (no-cut harness test)
            move = f"continuous from {prev} (no cut); {move}"
        prev = s.get("id")
        fs = _num(s.get("fstop"))
        must = list(s.get("must_show") or [])
        if s.get("subject") and s["subject"] in must:     # the shot contract reads the first must-show as the subject
            must = [s["subject"]] + [m for m in must if m != s["subject"]]
        out.append(_row([s["id"], _g(s["t0"]), _g(s["t1"]), s.get("camera"), s.get("size"), _angle(s), _focal(s),
                         f"f/{_g(fs)}" if fs else None, s.get("focus"), s.get("shutter"),
                         _g(_num(s["wb_k"])) if _num(s.get("wb_k")) else None, move,
                         must, s.get("composition")]))
    return "\n".join(out) + "\n"


def _drop(text: str, names) -> str:
    for n in names:
        text = _section_rx(n).sub("", text)
    return text


def board_from_director(text: str, fps: float = 24.0) -> Tuple[str, Optional[dict], List[str]]:
    """Director reply -> (storyboard with the four tables rendered in place of the Stage section, stage, errors).
    On errors the text comes back unchanged and stage may be None."""
    stage, errors = extract(text)
    if stage is None or errors:
        return text, stage, errors
    try:
        tables = render_tables(stage, fps)
    except Exception as e:  # noqa: BLE001 — a stage the renderer cannot read is a stage error for the Director
        return text, stage, [f"the stage could not be rendered: {type(e).__name__}: {e}"]
    rx = _section_rx("Stage")
    m = rx.search(text)
    body = _drop(text[:m.start()], TABLES) + "\0" + _drop(text[m.end():], TABLES) if m else _drop(text, TABLES) + "\0"
    cont = _section_rx("Continuity").search(body.replace("\0", ""))
    if not m and cont:
        body = body.replace("\0", "")
        body = body[:cont.start()] + "\0" + body[cont.start():]
    return body.replace("\0", tables.rstrip("\n") + "\n\n"), normalize(stage), []


def director_view(board: str, stage: dict) -> str:
    """The rendered board as the Director wrote it: the four tables folded back into one Stage section."""
    m = _section_rx("Cast").search(board)
    block = "## Stage\n" + _FENCE + "json\n" + json.dumps(stage, ensure_ascii=False, indent=1) + "\n" + _FENCE + "\n\n"
    if not m:
        return _drop(board, TABLES).rstrip("\n") + "\n\n" + block
    return _drop(board[:m.start()], TABLES) + block + _drop(board[m.start():], TABLES)
