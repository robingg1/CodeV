"""World State: abstract quantities of the story world that change over time (SHIP HP, cabin water depth,
BODY HEAT, fire energy, snow depth, time of day …), declared once and shown by the harness in two ways:

* **HUD** — a fixed screen-space game UI (bars / text) drawn by the harness over every frame
  (render/hud.py). The proxy gets it twice: burned into the shaded frames, and as a separate layer
  (aux/hud.mp4 + aux/hud_mask.mp4, the clean frames as aux/shaded_clean.mp4).
* **bindings** — world objects that must show the same value (water surface height, a bar of snow growing,
  fire glow, sun strength). Transform channels are applied before the bake / probe, so the engine trace
  (props bbox) measures them; material / light channels are applied per frame in the page.

Who writes what (2026-10-16, user decision):
  Director extracts the states from the brief into the storyboard section ``## World State`` (three tables:
  states / HUD / bindings) -> ``parse_storyboard``; the Planner (IR on) validates and may correct it into
  ``ControlIR.world_state``; with the IR off the storyboard tables are used directly. ``sync`` writes the
  effective declaration to ``03_code/current/world_state.json`` — the file the render backend reads.

Declared = keys + interpolation + tolerance (no per-frame copies); per-frame values are always sampled from
the keys (``sample``) — in the page (bindings), on the host (HUD, trace annotation) with the same formula.
The engine's per-frame values land in ``trace.json["world_state"]`` and checks/world_state.py compares them
(and the measured HUD pixels / prop boxes) with the declaration.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

FILE = "world_state.json"
SEED = "world_state_seed.json"         # [world_state].role = advice: the storyboard's suggestion (harness-owned)
GROUPS = ("states", "hud", "bindings")
INTERPS = ("linear", "hold", "smoothstep")
MONOTONIC = ("inc", "dec", "none")
HUD_KINDS = ("bar", "text")
AFFINE_KEYS = ("a", "b", "c", "d", "tx", "ty")
# channel -> (value kind, where it is applied)
CHANNELS = {
    "pos_x": ("scalar", "transform"), "pos_y": ("scalar", "transform"), "pos_z": ("scalar", "transform"),
    "scale": ("scalar", "transform"), "scale_x": ("scalar", "transform"), "scale_y": ("scalar", "transform"),
    "scale_z": ("scalar", "transform"), "visible": ("scalar", "transform"),
    "color": ("rgb", "page"), "emissive": ("scalar", "page"),
    "sun_strength": ("scalar", "world"), "env_intensity": ("scalar", "world"), "background": ("rgb", "world"),
}
WORLD_TARGET = "world"
DEFAULT_COLORS = [[224, 64, 64], [255, 170, 40], [70, 160, 255], [90, 200, 120], [200, 120, 255]]
_ID = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
_NUM = r"-?\d+(?:\.\d+)?"


class WorldStateError(ValueError):
    pass


# ------------------------------------------------------------------ sampling (same formula as ir.model.sample / worldstate.js)
def sample(st: dict, t: float) -> float:
    """Clamped evaluation of a state's keys [[t, v], ...]; ``hold`` switches exactly at a key's own time."""
    keys = st["keys"]
    if t <= keys[0][0]:
        return float(keys[0][1])
    if t >= keys[-1][0]:
        return float(keys[-1][1])
    i = next(i for i in range(1, len(keys)) if t < keys[i][0])
    (ta, va), (tb, vb) = keys[i - 1], keys[i]
    mode = st.get("interp", "linear")
    if mode == "hold":
        return float(va)
    w = (t - ta) / (tb - ta)
    if mode == "smoothstep":
        w = w * w * (3 - 2 * w)
    return float(va) * (1 - w) + float(vb) * w


def map_value(m: Sequence, v: float):
    """Piecewise-linear map [[v, out], ...] (out scalar or [r, g, b]), clamped at both ends."""
    def lerp(a, b, w):
        if isinstance(a, (list, tuple)):
            return [float(x) * (1 - w) + float(y) * w for x, y in zip(a, b)]
        return float(a) * (1 - w) + float(b) * w

    if v <= m[0][0]:
        return lerp(m[0][1], m[0][1], 0.0)
    if v >= m[-1][0]:
        return lerp(m[-1][1], m[-1][1], 0.0)
    i = next(i for i in range(1, len(m)) if v < m[i][0])
    (va, a), (vb, b) = m[i - 1], m[i]
    return lerp(a, b, (v - va) / (vb - va) if vb > va else 1.0)


def states_by_id(ws: dict) -> Dict[str, dict]:
    return {s["id"]: s for s in ws.get("states") or []}


def values_at(ws: dict, t: float) -> Dict[str, float]:
    return {s["id"]: sample(s, t) for s in ws.get("states") or []}


def binding_value(ws: dict, b: dict, t: float):
    return map_value(b["map"], sample(states_by_id(ws)[b["state"]], t))


def channel_kind(channel: str) -> str:
    return CHANNELS[channel][1]


def split_target(target: str) -> Tuple[str, Optional[str]]:
    ent, _, part = target.partition(".")
    return ent, (part or None)


# ------------------------------------------------------------------ storyboard parsing
def _tables(text: str) -> List[List[Dict[str, str]]]:
    """Every markdown table of ``text`` -> rows {lower-cased header: cell}."""
    out, rows = [], []

    def flush():
        if len(rows) >= 2:
            head = [h.lower() for h in rows[0]]
            out.append([dict(zip(head, r + [""] * (len(head) - len(r)))) for r in rows[1:]])
        rows.clear()

    for ln in text.splitlines():
        s = ln.strip()
        if s.startswith("|"):
            cells = [c.strip() for c in s.strip("|").split("|")]
            if not all(set(c) <= set("-: ") for c in cells):
                rows.append(cells)
        else:
            flush()
    flush()
    return out


def _cell(row: Dict[str, str], *keys: str) -> str:
    for k in keys:
        for h, v in row.items():
            if k == h or h.startswith(k):
                return re.sub(r"[`*]", "", v).strip()
    return ""


def _empty(s: str) -> bool:
    return s.strip().lower() in ("", "-", "none", "n/a", "na", "—")


def _float(s: str) -> Optional[float]:
    m = re.search(_NUM, s or "")
    return float(m.group(0)) if m else None


def _range(s: str) -> Optional[List[float]]:
    m = re.search(rf"({_NUM})\s*(?:\.\.|–|—|~|to|-|,)\s*({_NUM})", s or "")
    return [float(m.group(1)), float(m.group(2))] if m else None


def _value(s: str):
    s = s.strip()
    if s.startswith("["):
        return [float(x) for x in re.findall(_NUM, s)]
    if s.startswith("#") and re.fullmatch(r"#[0-9a-fA-F]{6}", s):
        return [int(s[i:i + 2], 16) for i in (1, 3, 5)]
    return float(s)


def parse_pairs(s: str, rgb: bool = False) -> List[list]:
    """'0=80; 3.5=72' / 't=0:80, t=3.5:72' / '0s→80' / '0=[255,90,0]' -> [[0, 80], [3.5, 72], ...].

    rgb=True (a colour channel): each ';'-separated point may also be a bare triplet '0=0.25,0.15,0.15' /
    '0=(64,38,38)', and an output in 0..1 floats is scaled to 0..255 (rgb255)."""
    s = re.sub(r"\bt\s*=\s*", "", s or "")
    if rgb:
        trip = rf"\(?\s*({_NUM})\s*[,\s]\s*({_NUM})\s*[,\s]\s*({_NUM})\s*\)?"
        out = []
        for part in re.split(r"[;\n]+", s):
            m = re.match(rf"\s*({_NUM})\s*s?\s*(?:=|:|→|->)\s*(?:{trip}|(\[[^\]]*\]|#[0-9a-fA-F]{{6}}|{_NUM}))\s*$",
                         part)
            if not m:
                continue
            v = [float(x) for x in m.group(2, 3, 4)] if m.group(2) is not None else _value(m.group(5))
            out.append([float(m.group(1)), rgb255(v) if isinstance(v, list) else v])
        return out
    rx = rf"({_NUM})\s*s?\s*(?:=|:|→|->)\s*(\[[^\]]*\]|#[0-9a-fA-F]{{6}}|{_NUM})"
    return [[float(a), _value(b)] for a, b in re.findall(rx, s)]


def rgb255(c):
    """A colour written as 0..1 floats ([1.0, 0.1, 0.05]) -> 0..255 ints; 0..255 values unchanged. Only when every
    component is <= 1 and one is fractional (an integer triplet like [1, 0, 0] stays as written)."""
    if isinstance(c, list) and len(c) == 3 and all(0.0 <= float(x) <= 1.0 for x in c) \
            and any(float(x) != int(float(x)) for x in c):
        return [int(round(float(x) * 255)) for x in c]
    return c


def parse_color(s: str) -> Optional[List[int]]:
    s = (s or "").strip()
    m = re.search(r"#([0-9a-fA-F]{6})", s)
    if m:
        h = m.group(1)
        return [int(h[i:i + 2], 16) for i in (0, 2, 4)]
    nums = re.findall(r"\d+(?:\.\d+)?", s)
    if len(nums) >= 3:
        return [int(round(float(x))) for x in rgb255([float(x) for x in nums[:3]])]
    return None


def parse_rect(s: str) -> Optional[List[float]]:
    """'40,45,240,65' (x0,y0,x1,y1) or 'x=40–240, y=45–65' -> [x0, y0, x1, y1] pixels."""
    s = s or ""
    mx = re.search(rf"x\s*[=:]?\s*({_NUM})\s*(?:–|—|-|~|\.\.|to)\s*({_NUM})", s, re.I)
    my = re.search(rf"y\s*[=:]?\s*({_NUM})\s*(?:–|—|-|~|\.\.|to)\s*({_NUM})", s, re.I)
    if mx and my:
        return [float(mx.group(1)), float(my.group(1)), float(mx.group(2)), float(my.group(2))]
    nums = re.findall(r"\d+(?:\.\d+)?", s)
    return [float(x) for x in nums[:4]] if len(nums) >= 4 else None


def parse_affine(s: str) -> Optional[Dict[str, float]]:
    """'a=0,b=-40,c=-14,d=0,tx=1164,ty=145' (u = a*x + b*y + tx, v = c*x + d*y + ty) or 6 bare numbers
    a,b,c,d,tx,ty in that order -> {a,b,c,d,tx,ty}."""
    s = s or ""
    out = {}
    for k in AFFINE_KEYS:
        m = re.search(rf"\b{k}\s*[=:]\s*({_NUM})", s, re.I)
        if m:
            out[k] = float(m.group(1))
    if len(out) == len(AFFINE_KEYS):
        return out
    nums = re.findall(_NUM, s)
    return dict(zip(AFFINE_KEYS, (float(x) for x in nums))) if len(nums) >= len(AFFINE_KEYS) else None


def parse_poly(s: str) -> Optional[List[List[float]]]:
    """'[0,0];[10,0];[10,-4];[0,-4];[0,0]' -> [[0,0],[10,0],[10,-4],[0,-4],[0,0]] (>= 2 points); repeat the
    first point at the end to close a polygon, leave it open for a simple wall segment."""
    pts = [[float(x) for x in re.findall(_NUM, part)] for part in s.split(";") if part.strip()]
    pts = [p for p in pts if len(p) == 2]
    return pts if len(pts) >= 2 else None


def parse_layer_schedule(s: str) -> List[list]:
    """'0-4.5:deck;4.5-8.1:cabin' -> [[0, 4.5, 'deck'], [4.5, 8.1, 'cabin'], ...]."""
    out = []
    for part in re.split(r"[;\n]+", s or ""):
        m = re.match(rf"\s*({_NUM})\s*(?:-|~|to)\s*({_NUM})\s*[:=]\s*([A-Za-z_][A-Za-z0-9_]*)", part.strip())
        if m:
            out.append([float(m.group(1)), float(m.group(2)), m.group(3)])
    return out


def _section(sb: str) -> str:
    m = re.search(r"(?ims)^##\s*world\s*state\b[^\n]*\n(.*?)(?=^##\s|\Z)", sb or "")
    return m.group(1) if m else ""


def parse_storyboard(sb: str) -> Tuple[Optional[dict], List[str]]:
    """The storyboard's ``## World State`` section -> (declaration | None, parse errors).

    Tables are told apart by their headers: a ``keys`` column = states, a ``rect`` column (without
    ``affine``) = HUD elements, a ``channel`` column = world bindings, an ``affine`` column = minimap
    layers, ``poly`` = minimap structure (static wall/outline polylines), ``layer``+``pos`` = minimap
    markers, ``actor``+``schedule`` = the minimap player, ``t0``+``t1``+``color`` = the minimap trail
    (optional — the map shows only the current position + heading unless this table is given).
    ``ref_resolution: 1344x768`` anywhere in the section = the pixel space of the HUD rects and minimap
    layers (default: the production's target resolution). The minimap is always ONE fixed screen panel:
    every ``layers`` row must share the same ``rect``; only the active floor's structure/markers swap
    into it."""
    sec = _section(sb)
    if not sec.strip() or re.fullmatch(r"\s*(none|无|-)?\s*\.?\s*", sec, re.I):
        return None, []
    ws = {"ref_resolution": None, "states": [], "hud": [], "bindings": [], "source": "storyboard",
          "minimap": {"layers": [], "markers": [], "structure": [], "player": None, "trail": None}}
    mm = ws["minimap"]
    errs: List[str] = []
    m = re.search(r"(\d{3,5})\s*[x×]\s*(\d{3,5})", sec)
    if m:
        ws["ref_resolution"] = [int(m.group(1)), int(m.group(2))]
    for rows in _tables(sec):
        head = " ".join(rows[0].keys())
        kind = ("layers" if "affine" in head else "bindings" if "channel" in head else "states" if "keys" in head
                else "hud" if "rect" in head else "structure" if "poly" in head
                else "markers" if ("layer" in head and "pos" in head)
                else "player" if ("actor" in head and ("schedule" in head or "layer_schedule" in head))
                else "trail" if ("t0" in head and "t1" in head and "color" in head) else None)
        if kind is None:
            continue
        if kind == "player":
            r = rows[0]
            actor = _cell(r, "actor")
            sched = parse_layer_schedule(_cell(r, "schedule", "layer_schedule"))
            if actor and sched and mm["player"] is None:
                mm["player"] = {"actor": actor, "color": parse_color(_cell(r, "color", "colour")),
                                 "layer_schedule": sched}
            elif not (actor and sched):
                errs.append(f"World State player row: cannot parse (actor={actor!r}, schedule={_cell(r, 'schedule', 'layer_schedule')!r})")
            continue
        if kind == "trail":
            if mm["trail"] is None:
                mm["trail"] = {"sample_dt": 0.1, "segments": []}
            for r in rows:
                t0, t1 = _float(_cell(r, "t0")), _float(_cell(r, "t1"))
                layer = _cell(r, "layer")
                if t0 is None or t1 is None or _empty(layer):
                    errs.append(f"World State trail row: cannot parse (t0={_cell(r, 't0')!r}, t1={_cell(r, 't1')!r}, "
                               f"layer={layer!r})")
                    continue
                mm["trail"]["segments"].append({"t0": t0, "t1": t1, "layer": layer,
                                                 "color": parse_color(_cell(r, "color", "colour"))})
                dt = _float(_cell(r, "sample_dt", "dt"))
                if dt is not None:
                    mm["trail"]["sample_dt"] = dt
            continue
        for r in rows:
            rid = _cell(r, "id")
            if _empty(rid):
                continue
            try:
                if kind == "states":
                    st = {"id": rid, "label": _cell(r, "label", "name") or rid, "unit": _cell(r, "unit"),
                          "range": _range(_cell(r, "range")), "keys": parse_pairs(_cell(r, "keys")),
                          "interp": (_cell(r, "interp") or "linear").lower(),
                          "monotonic": (_cell(r, "monotonic", "mono") or "none").lower(),
                          "tol": _float(_cell(r, "tol")), "max_step": _float(_cell(r, "max_step", "max step"))}
                    if _empty(st["unit"]):
                        st["unit"] = ""
                    if st["monotonic"] in ("-", "", "no"):
                        st["monotonic"] = "none"
                    st["monotonic"] = {"increasing": "inc", "up": "inc", "decreasing": "dec", "down": "dec"}.get(
                        st["monotonic"], st["monotonic"])
                    ws["states"].append(st)
                elif kind == "hud":
                    el = {"id": rid, "state": _cell(r, "state"), "kind": (_cell(r, "kind", "type") or "bar").lower(),
                          "rect": parse_rect(_cell(r, "rect")), "label": _cell(r, "label"),
                          "color": parse_color(_cell(r, "color", "colour")), "format": _cell(r, "format")}
                    for k in ("label", "format"):
                        if _empty(el[k]):
                            el[k] = ""
                    ws["hud"].append(el)
                elif kind == "bindings":
                    b = {"id": rid, "state": _cell(r, "state"), "target": _cell(r, "target"),
                         "channel": _cell(r, "channel").lower(),
                         "map": parse_pairs(_cell(r, "map"), rgb=CHANNELS.get(_cell(r, "channel").lower(),
                                                                               ("",))[0] == "rgb"),
                         "color": parse_color(_cell(r, "color", "colour"))}
                    ws["bindings"].append(b)
                elif kind == "layers":
                    lay = {"id": rid, "label": _cell(r, "label") or rid, "rect": parse_rect(_cell(r, "rect")),
                           "affine": parse_affine(_cell(r, "affine"))}
                    mm["layers"].append(lay)
                elif kind == "structure":
                    st2 = {"id": rid, "layer": _cell(r, "layer"), "points": parse_poly(_cell(r, "poly")),
                           "color": parse_color(_cell(r, "color", "colour"))}
                    mm["structure"].append(st2)
                else:                                   # markers
                    mk = {"id": rid, "layer": _cell(r, "layer"), "pos": _value(_cell(r, "pos")),
                          "icon": _cell(r, "icon") or rid, "color": parse_color(_cell(r, "color", "colour"))}
                    mm["markers"].append(mk)
            except (ValueError, TypeError) as e:
                errs.append(f"World State {kind} row {rid!r}: cannot parse ({e})")
    if not (ws["states"] or ws["hud"] or ws["bindings"] or mm["layers"] or mm["markers"] or mm["structure"]
            or mm["player"] or mm["trail"]):
        return None, errs + (["World State section has no states / HUD / bindings / minimap table"] if sec.strip() else [])
    return normalize(ws), errs


# ------------------------------------------------------------------ normalise / validate
def normalize(ws: dict) -> dict:
    """Defaults: tol = 2 % of the range (or of the largest |key|), HUD colour, label, bar range."""
    ws = copy.deepcopy(ws)
    ws.setdefault("ref_resolution", None)
    for k in ("states", "hud", "bindings"):
        ws[k] = list(ws.get(k) or [])
    for st in ws["states"]:
        st.setdefault("label", st["id"])
        st.setdefault("unit", "")
        st.setdefault("range", None)
        st.setdefault("interp", "linear")
        st.setdefault("monotonic", "none")
        st["keys"] = sorted([[float(t), float(v)] for t, v in st.get("keys") or []], key=lambda k: k[0])
        if st.get("tol") is None:
            span = (st["range"][1] - st["range"][0]) if st["range"] else max([abs(v) for _, v in st["keys"]] or [1.0])
            st["tol"] = round(0.02 * abs(span), 6) or 1e-3
        st.setdefault("max_step", None)
    for i, el in enumerate(ws["hud"]):
        el.setdefault("kind", "bar")
        el["color"] = el.get("color") or DEFAULT_COLORS[i % len(DEFAULT_COLORS)]
        el.setdefault("label", "")
        el.setdefault("format", "")
    for b in ws["bindings"]:
        b["map"] = sorted([[float(v), o] for v, o in b.get("map") or []], key=lambda k: k[0])
        b.setdefault("color", None)
    mm = ws.get("minimap")
    ws["minimap"] = normalize_minimap(mm) if mm else None
    return ws


STRUCTURE_COLOR = [190, 190, 190]


def normalize_minimap(mm: dict) -> Optional[dict]:
    """Defaults for the minimap block (marker icon/colour, structure colour, player colour, trail
    sample_dt); None if empty."""
    mm = {"layers": list(mm.get("layers") or []), "markers": list(mm.get("markers") or []),
          "structure": list(mm.get("structure") or []),
          "player": copy.deepcopy(mm.get("player")), "trail": copy.deepcopy(mm.get("trail"))}
    if not (mm["layers"] or mm["markers"] or mm["structure"] or mm["player"] or mm["trail"]):
        return None
    for lay in mm["layers"]:
        lay.setdefault("label", lay.get("id"))
    for i, mk in enumerate(mm["markers"]):
        mk.setdefault("icon", mk.get("id"))
        mk["color"] = mk.get("color") or DEFAULT_COLORS[i % len(DEFAULT_COLORS)]
    for st in mm["structure"]:
        st["color"] = st.get("color") or STRUCTURE_COLOR
    if mm["player"]:
        mm["player"]["color"] = mm["player"].get("color") or [255, 230, 60]
        mm["player"]["layer_schedule"] = sorted(
            [[float(a), float(b), c] for a, b, c in mm["player"].get("layer_schedule") or []], key=lambda k: k[0])
    if mm["trail"]:
        mm["trail"].setdefault("sample_dt", 0.1)
        segs = sorted(mm["trail"].get("segments") or [], key=lambda s: s["t0"])
        for s in segs:
            s["color"] = s.get("color") or [180, 180, 180]
        mm["trail"]["segments"] = segs
    return mm


def validate(ws: dict, duration: Optional[float] = None, entity_ids: Optional[Sequence[str]] = None,
             resolution: Optional[Sequence[int]] = None, moving: Optional[Dict[str, str]] = None) -> List[str]:
    """Everything that can be judged from the declaration alone. entity_ids (IR / built scene) -> binding targets
    must exist; resolution -> HUD rects inside the frame; moving ({id: how}, from the lowered plan) -> no pos_*
    offset on an entity that moves (caught at plan time instead of failing every render)."""
    errs: List[str] = []
    ids = set()
    sts = {}
    for st in ws.get("states") or []:
        sid = st.get("id", "")
        if not _ID.match(sid) or sid in ids:
            errs.append(f"state {sid!r}: id must be unique [A-Za-z][A-Za-z0-9_]*")
        ids.add(sid)
        sts[sid] = st
        keys = st.get("keys") or []
        if not keys:
            errs.append(f"state {sid}: needs at least one key (t=value)")
            continue
        ts = [k[0] for k in keys]
        if len(set(ts)) != len(ts):
            errs.append(f"state {sid}: two keys at the same time {ts}")
        if duration and (ts[0] < -1e-6 or ts[-1] > duration + 1e-6):
            errs.append(f"state {sid}: key times {ts[0]:g}..{ts[-1]:g} s outside the clip 0..{duration:g} s")
        if st.get("interp") not in INTERPS:
            errs.append(f"state {sid}: interp must be one of {INTERPS}")
        mono = st.get("monotonic", "none")
        if mono not in MONOTONIC:
            errs.append(f"state {sid}: monotonic must be one of {MONOTONIC}")
        vs = [k[1] for k in keys]
        if mono == "inc" and any(b < a for a, b in zip(vs, vs[1:])):
            errs.append(f"state {sid}: declared increasing but keys go down: {vs}")
        if mono == "dec" and any(b > a for a, b in zip(vs, vs[1:])):
            errs.append(f"state {sid}: declared decreasing but keys go up: {vs}")
        rg = st.get("range")
        if rg:
            if rg[1] <= rg[0]:
                errs.append(f"state {sid}: range {rg} must be lo..hi with hi > lo")
            elif any(v < rg[0] - 1e-9 or v > rg[1] + 1e-9 for v in vs):
                errs.append(f"state {sid}: key values {vs} outside its range {rg}")
        if not (isinstance(st.get("tol"), (int, float)) and st["tol"] > 0):
            errs.append(f"state {sid}: tol must be > 0")
    hids = set()
    for el in ws.get("hud") or []:
        eid = el.get("id", "")
        if not _ID.match(eid) or eid in hids or eid in ids:
            errs.append(f"HUD {eid!r}: id must be unique [A-Za-z][A-Za-z0-9_]*")
        hids.add(eid)
        if el.get("kind") not in HUD_KINDS:
            errs.append(f"HUD {eid}: kind must be one of {HUD_KINDS}")
        if not all(32 <= ord(c) < 127 for c in (el.get("label") or "") + (el.get("format") or "")):
            errs.append(f"HUD {eid}: label / format must be plain ASCII (game-UI text; the HUD font has no CJK glyphs)")
        st = sts.get(el.get("state"))
        if st is None:
            errs.append(f"HUD {eid}: unknown state {el.get('state')!r}")
        elif el.get("kind") == "bar" and not st.get("range"):
            errs.append(f"HUD {eid}: a bar needs its state {st['id']} to have a range (fill = (v-lo)/(hi-lo))")
        r = el.get("rect")
        if not r or len(r) != 4 or r[2] <= r[0] or r[3] <= r[1]:
            errs.append(f"HUD {eid}: rect must be x0,y0,x1,y1 pixels with x1>x0, y1>y0 (got {r})")
        else:
            ref = ws.get("ref_resolution") or resolution
            if ref and (r[0] < 0 or r[1] < 0 or r[2] > ref[0] or r[3] > ref[1]):
                errs.append(f"HUD {eid}: rect {r} outside the {ref[0]}x{ref[1]} frame")
    bids = set()
    ents = set(entity_ids) if entity_ids is not None else None
    for b in ws.get("bindings") or []:
        bid = b.get("id", "")
        if not _ID.match(bid) or bid in bids or bid in ids or bid in hids:
            errs.append(f"binding {bid!r}: id must be unique [A-Za-z][A-Za-z0-9_]*")
        bids.add(bid)
        if b.get("state") not in sts:
            errs.append(f"binding {bid}: unknown state {b.get('state')!r}")
        ch = b.get("channel")
        if ch not in CHANNELS:
            errs.append(f"binding {bid}: channel must be one of {sorted(CHANNELS)}")
            continue
        tgt = b.get("target") or ""
        ent, part = split_target(tgt)
        if channel_kind(ch) == "world":
            if tgt != WORLD_TARGET:
                errs.append(f"binding {bid}: channel {ch} needs target 'world'")
        elif tgt == WORLD_TARGET:
            errs.append(f"binding {bid}: channel {ch} acts on an entity, not on 'world'")
        elif not _ID.match(ent) or (part is not None and not re.match(r"^[A-Za-z0-9_]+$", part)):
            errs.append(f"binding {bid}: target must be an entity id or entity.part (got {tgt!r})")
        elif ents is not None and ent not in ents:
            errs.append(f"binding {bid}: target entity {ent!r} is not in the plan / scene")
        if part is not None and ch == "visible":
            errs.append(f"binding {bid}: visible binds a whole entity, not a part")
        m = b.get("map") or []
        if len(m) < 2:
            errs.append(f"binding {bid}: map needs ≥ 2 points value=output")
            continue
        vs = [p[0] for p in m]
        if any(b2 <= a for a, b2 in zip(vs, vs[1:])):
            errs.append(f"binding {bid}: map state values must increase: {vs}")
        want = CHANNELS[ch][0]
        for _, o in m:
            if want == "rgb" and not (isinstance(o, list) and len(o) == 3):
                errs.append(f"binding {bid}: {ch} map outputs must be [r,g,b] 0..255")
                break
            if want == "scalar" and isinstance(o, list):
                errs.append(f"binding {bid}: {ch} map outputs must be numbers")
                break
            if ch.startswith("scale") and not isinstance(o, list) and o <= 0:
                errs.append(f"binding {bid}: scale outputs must be > 0")
                break
    if moving:
        errs.extend(msg for _, msg in moving_conflicts(ws, moving))
    errs.extend(validate_minimap(ws.get("minimap"), ids | hids | bids, duration, ws.get("ref_resolution") or resolution))
    return errs


def validate_minimap(mm: Optional[dict], other_ids: set, duration: Optional[float] = None,
                      resolution: Optional[Sequence[int]] = None) -> List[str]:
    """layers need a unique id + valid rect (inside ``resolution``) + 6-coefficient affine, and ALL layers
    of one minimap must share the exact same rect (the minimap is one fixed screen panel — only the
    active floor's content swaps into it, floors never get their own stacked panel); markers / structure /
    the player / trail segments must reference a layer id that exists; the player's layer_schedule (if
    duration is known) must cover 0..duration with no gap or overlap."""
    if not mm:
        return []
    errs: List[str] = []
    lids = set()
    rects = []
    for lay in mm.get("layers") or []:
        lid = lay.get("id", "")
        if not _ID.match(lid) or lid in lids or lid in other_ids:
            errs.append(f"minimap layer {lid!r}: id must be unique [A-Za-z][A-Za-z0-9_]*")
        lids.add(lid)
        r = lay.get("rect")
        if not r or len(r) != 4 or r[2] <= r[0] or r[3] <= r[1]:
            errs.append(f"minimap layer {lid}: rect must be x0,y0,x1,y1 pixels with x1>x0, y1>y0 (got {r})")
        elif resolution and (r[0] < 0 or r[1] < 0 or r[2] > resolution[0] or r[3] > resolution[1]):
            errs.append(f"minimap layer {lid}: rect {r} outside the {resolution[0]}x{resolution[1]} frame")
        else:
            rects.append((lid, r))
        aff = lay.get("affine")
        if not aff or any(k not in aff for k in AFFINE_KEYS):
            errs.append(f"minimap layer {lid}: affine needs all of {AFFINE_KEYS} (u=a*x+b*y+tx, v=c*x+d*y+ty)")
    if len(rects) > 1 and any(r != rects[0][1] for _, r in rects[1:]):
        errs.append("minimap layers: all layers must share the exact same rect (one shared screen panel — "
                     f"got {rects})")
    sids = set()
    for st in mm.get("structure") or []:
        sid = st.get("id", "")
        if not _ID.match(sid) or sid in sids or sid in lids or sid in other_ids:
            errs.append(f"minimap structure {sid!r}: id must be unique [A-Za-z][A-Za-z0-9_]*")
        sids.add(sid)
        if st.get("layer") not in lids:
            errs.append(f"minimap structure {sid}: unknown layer {st.get('layer')!r}")
        pts = st.get("points")
        if not (isinstance(pts, list) and len(pts) >= 2 and all(isinstance(p, list) and len(p) == 2 for p in pts)):
            errs.append(f"minimap structure {sid}: points must be >= 2 [x, y] pairs (got {pts})")
    mids = set()
    for mk in mm.get("markers") or []:
        mid = mk.get("id", "")
        if not _ID.match(mid) or mid in mids or mid in lids or mid in sids or mid in other_ids:
            errs.append(f"minimap marker {mid!r}: id must be unique [A-Za-z][A-Za-z0-9_]*")
        mids.add(mid)
        if mk.get("layer") not in lids:
            errs.append(f"minimap marker {mid}: unknown layer {mk.get('layer')!r}")
        pos = mk.get("pos")
        if not (isinstance(pos, list) and len(pos) == 2):
            errs.append(f"minimap marker {mid}: pos must be [x, y] (got {pos})")
    pl = mm.get("player")
    if pl:
        if not pl.get("actor"):
            errs.append("minimap player: needs an actor id")
        sched = pl.get("layer_schedule") or []
        if not sched:
            errs.append("minimap player: layer_schedule needs at least one [t0, t1, layer]")
        for t0, t1, lay in sched:
            if lay not in lids:
                errs.append(f"minimap player: layer_schedule references unknown layer {lay!r}")
            if t1 <= t0:
                errs.append(f"minimap player: layer_schedule segment [{t0:g},{t1:g}] must have t1>t0")
        if sched and duration:
            if abs(sched[0][0]) > 1e-6 or abs(sched[-1][1] - duration) > 1e-6:
                errs.append(f"minimap player: layer_schedule {sched[0][0]:g}..{sched[-1][1]:g}s must cover 0..{duration:g}s")
            gaps = [(a[1], b[0]) for a, b in zip(sched, sched[1:]) if abs(b[0] - a[1]) > 1e-6]
            if gaps:
                errs.append(f"minimap player: layer_schedule has gaps/overlaps at {gaps}")
    tr = mm.get("trail")
    if tr:
        if not (isinstance(tr.get("sample_dt"), (int, float)) and tr["sample_dt"] > 0):
            errs.append("minimap trail: sample_dt must be > 0")
        for s in tr.get("segments") or []:
            if s.get("layer") not in lids:
                errs.append(f"minimap trail: segment references unknown layer {s.get('layer')!r}")
            if s.get("t1", 0) <= s.get("t0", 0):
                errs.append(f"minimap trail: segment [{s.get('t0')},{s.get('t1')}] must have t1>t0")
    return errs


# ------------------------------------------------------------------ files / production sync
def load(code_dir) -> Optional[dict]:
    f = Path(code_dir) / FILE
    if not f.exists():
        return None
    ws = json.loads(f.read_text())
    return ws if (ws.get("states") or ws.get("hud") or ws.get("bindings") or ws.get("minimap")) else None


def write(code_dir, ws: Optional[dict]) -> bool:
    """Write (or remove) code_dir/world_state.json; True if the file changed."""
    f = Path(code_dir) / FILE
    if not ws:
        if f.exists():
            f.unlink()
            return True
        return False
    text = json.dumps(ws, indent=1, ensure_ascii=False)
    if f.exists() and f.read_text() == text:
        return False
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(text)
    return True


def default_resolution(prod) -> List[int]:
    res = (getattr(prod, "source", None) or {}).get("target_resolution") or []
    return [int(x) for x in res] if len(res) == 2 and all(res) else [1344, 768]


def effective(prod) -> Tuple[Optional[dict], List[str]]:
    """(declaration the render uses, problems): the Planner's validated copy in the IR when there is one,
    else the storyboard's tables."""
    if getattr(prod, "ir_enabled", False) and prod.ir_path.exists():
        try:
            ir_ws = json.loads(prod.ir_path.read_text()).get("world_state") or None
        except (OSError, ValueError):
            ir_ws = None
        newer = (ir_ws or {}).get("storyboard_version") is not None and prod.storyboard.exists() \
            and int(ir_ws["storyboard_version"]) < int(getattr(prod, "storyboard_version", 0) or 0)
        if newer:      # the Director revised World State after the plan copied it (plan kept): the board wins
            ir_ws = None
        if ir_ws and (ir_ws.get("states") or ir_ws.get("hud") or ir_ws.get("bindings") or ir_ws.get("minimap")):
            ws = normalize(ir_ws)
            ws.setdefault("source", "ir")
            if not ws.get("ref_resolution"):
                ws["ref_resolution"] = default_resolution(prod)
            return ws, validate(ws, prod.duration_sec or None)
    if not prod.storyboard.exists():
        return None, []
    ws, errs = parse_storyboard(prod.read(prod.storyboard))
    if ws is None:
        return None, errs
    ws["source"] = f"storyboard v{prod.storyboard_version}"
    if not ws.get("ref_resolution"):
        ws["ref_resolution"] = default_resolution(prod)
    return ws, errs + validate(ws, prod.duration_sec or None)


def role() -> str:
    """[world_state].role (PVG_WORLD_STATE_ROLE): "advice" (v2 default) | "contract" (old).

    contract: the Director's / Planner's declaration IS shot_code/world_state.json (harness-owned, rewritten every
    sync). advice: it is a SUGGESTION in shot_code/world_state_seed.json; shot_code/world_state.json belongs to the
    Coder (seeded from the suggestion while untouched, then kept) and is what renders and what the checks measure.
    Every difference from the suggestion is reported (test_scene_world_state_follows_storyboard__*, L1: the Coder
    gives its reason with report_spec_issue, the Verifier judges it against the brief)."""
    from . import config

    v = str(config.v2_setting("world_state", "role", "contract", "advice", "PVG_WORLD_STATE_ROLE")).strip().lower()
    return "advice" if v == "advice" else "contract"


_ITEM_MSG = re.compile(r"^(state|HUD|binding) (?:'([^']*)'|([^:\s]*)):")


def problem_items(errs: Sequence[str]) -> List[dict]:
    """validate() messages -> [{kind, id, msg}]; kind state / hud / binding / minimap / global."""
    out = []
    for msg in errs:
        m = _ITEM_MSG.match(msg)
        if m:
            out.append({"kind": {"state": "states", "HUD": "hud", "binding": "bindings"}[m.group(1)],
                        "id": m.group(2) if m.group(2) is not None else m.group(3), "msg": msg})
        elif msg.lower().startswith("minimap"):
            out.append({"kind": "minimap", "id": "minimap", "msg": msg})
        else:
            out.append({"kind": "global", "id": "", "msg": msg})
    return out


def prune(ws: Optional[dict], problems: Sequence[dict]) -> Tuple[Optional[dict], List[dict]]:
    """Drop the invalid items (and what depends on them: the HUD / bindings of a dropped state), keep the rest.
    A global problem (e.g. an unparsable section) drops everything. Returns (declaration | None, dropped)."""
    if not ws:
        return None, []
    if any(p["kind"] == "global" for p in problems):
        return None, [{"group": "all", "id": "", "why": "; ".join(p["msg"] for p in problems if p["kind"] == "global")}]
    bad: Dict[Tuple[str, str], List[str]] = {}
    for p in problems:
        bad.setdefault((p["kind"], p["id"]), []).append(p["msg"])
    ws = copy.deepcopy(ws)
    dropped = []
    keep_states = []
    for st in ws.get("states") or []:
        if ("states", st["id"]) in bad:
            dropped.append({"group": "states", "id": st["id"], "why": "; ".join(bad[("states", st["id"])])})
        else:
            keep_states.append(st)
    ws["states"] = keep_states
    alive = {st["id"] for st in keep_states}
    for g in ("hud", "bindings"):
        kept = []
        for it in ws.get(g) or []:
            why = bad.get((g, it["id"]))
            if why is None and it.get("state") not in alive:
                why = [f"its state {it.get('state')!r} was dropped"]
            if why:
                dropped.append({"group": g, "id": it["id"], "why": "; ".join(why)})
            else:
                kept.append(it)
        ws[g] = kept
    if ("minimap", "minimap") in bad and ws.get("minimap"):
        dropped.append({"group": "minimap", "id": "minimap", "why": "; ".join(bad[("minimap", "minimap")])})
        ws["minimap"] = None
    if not (ws["states"] or ws["hud"] or ws["bindings"] or ws.get("minimap")):
        return None, dropped
    return ws, dropped


def _strip(ws: Optional[dict]) -> Optional[dict]:
    """The declaration without the harness's bookkeeping (what the Coder's file starts as)."""
    if not ws:
        return None
    return {k: v for k, v in ws.items() if k != "dropped"}


def _dump(ws: Optional[dict]) -> str:
    return json.dumps(ws, indent=1, ensure_ascii=False) if ws else ""


def load_seed(code_dir) -> Optional[dict]:
    f = Path(code_dir) / SEED
    if not f.exists():
        return None
    try:
        return json.loads(f.read_text())
    except ValueError:
        return None


def item_hash(item) -> str:
    return hashlib.sha1(json.dumps(item, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def _items(ws: Optional[dict]) -> Dict[Tuple[str, str], dict]:
    out: Dict[Tuple[str, str], dict] = {}
    for g in GROUPS:
        for it in (ws or {}).get(g) or []:
            out[(g, it.get("id"))] = it
    if (ws or {}).get("minimap"):
        out[("minimap", "minimap")] = ws["minimap"]
    return out


_DIFF_IGNORE = {"tol", "max_step"}             # normalize() fills these: a default is not a change


def _norm_item(group: str, it):
    """One item as normalize() would leave it (floats, sorted keys / map), so 0 vs 0.0 is not a change."""
    if group not in GROUPS or not isinstance(it, dict):
        return it
    try:
        return normalize({group: [copy.deepcopy(it)]})[group][0]
    except (KeyError, TypeError, ValueError):
        return it


def _same(group: str, a, b) -> bool:
    a, b = _norm_item(group, a), _norm_item(group, b)
    def canon(x, top=True):
        if isinstance(x, dict):
            return {k: canon(v, False) for k, v in x.items() if not (top and k in _DIFF_IGNORE)}
        if isinstance(x, (list, tuple)):
            return [canon(v, False) for v in x]
        if isinstance(x, bool) or not isinstance(x, (int, float)):
            return x
        return round(float(x), 9)
    return json.dumps(canon(a), sort_keys=True) == json.dumps(canon(b), sort_keys=True)


def deviations(seed: Optional[dict], mine: Optional[dict]) -> List[dict]:
    """Items where the Coder's world_state.json differs from the storyboard's suggestion:
    [{group, id, change: changed | removed | added, seed, coder}]."""
    a, b = _items(seed), _items(mine)
    out = []
    for key in list(a) + [k for k in b if k not in a]:
        sa, sb_ = a.get(key), b.get(key)
        if sa is not None and sb_ is None:
            change = "removed"
        elif sa is None:
            change = "added"
        elif not _same(key[0], sa, sb_):
            change = "changed"
        else:
            continue
        out.append({"group": key[0], "id": key[1], "change": change, "seed": sa, "coder": sb_})
    return out


def follows_test_name(group: str, item_id: str) -> str:
    return f"test_scene_world_state_follows_storyboard__{group}_{item_id}"


_WS_TEST = re.compile(r"^test_scene_world_state_(follows_storyboard__(states|hud|bindings|minimap)_|binding__|hud__)(.+)$")


def test_hash(code_dir, name: str) -> Optional[str]:
    """Dispute-ledger hash of a per-item world-state test ("ws:<sha>"), None for any other test. It covers the
    item(s) the test judges, so a dispute closes when the Director's suggestion or the Coder's item changes."""
    m = _WS_TEST.match(name or "")
    if not m:
        return None
    mine, seed = load(code_dir) or {}, _strip(load_seed(code_dir)) or {}
    if m.group(1).startswith("follows"):
        key = (m.group(2), m.group(3))
        return "ws:" + item_hash([_items(seed).get(key), _items(mine).get(key)])
    group = "bindings" if m.group(1) == "binding__" else "hud"
    return "ws:" + item_hash(_items(mine).get((group, m.group(3))))


def _report_director(prod, dropped: List[dict]) -> None:
    """The storyboard's own invalid items go to the Director once per storyboard version (blocking: the
    declaration is wrong, not the take)."""
    if not dropped or getattr(prod, "world_state_reported", 0) >= prod.storyboard_version:
        return
    prod.world_state_reported = prod.storyboard_version
    prod.issues = list(prod.issues) + [{
        "owner": "director", "category": "storyboard", "shot": None,
        "description": "World State section has invalid items - dropped from the render: "
                       + ", ".join(f"{d['group']}:{d['id']}" if d["id"] else d["group"] for d in dropped),
        "evidence": "; ".join(d["why"] for d in dropped)[:2500]}]
    prod.save()


def sync(prod) -> Optional[dict]:
    """The storyboard's / Planner's declaration -> (contract) 03_code/current/world_state.json, or (advice)
    03_code/current/world_state_seed.json + the Coder's world_state.json seeded from it while untouched. Invalid
    items are dropped one by one (the rest still renders) and sent to the Director once per storyboard version.
    Returns the declaration the render uses."""
    ws, errs = effective(prod)
    sb_ws, _ = parse_storyboard(prod.read(prod.storyboard)) if prod.storyboard.exists() else (None, [])
    side = prod.storyboard_dir / FILE
    if sb_ws:
        side.write_text(json.dumps(sb_ws, indent=1, ensure_ascii=False))
    elif side.exists():
        side.unlink()
    problems = problem_items(errs)
    if ws and not any(p["kind"] == "global" for p in problems):
        # a pos_* binding on an entity the lowered plan moves cannot be rendered: one more invalid item
        moving: Dict[str, str] = {}
        plan = Path(prod.code_dir) / "ir_plan.json"
        if plan.exists():
            try:
                moving = moving_entities(json.loads(plan.read_text()).get("entities") or [])
            except (OSError, ValueError):
                moving = {}
        problems += [{"kind": "bindings", "id": bid, "msg": msg} for bid, msg in moving_conflicts(ws, moving)]
    seed, dropped = prune(ws, problems)
    if dropped:
        prod.log("producer", "world state items dropped", dropped=dropped[:20], source=(ws or {}).get("source"))
        _report_director(prod, dropped)
    if role() == "contract":
        out = dict(seed, dropped=dropped) if (seed and dropped) else seed
        if write(prod.code_dir, out):
            _log_synced(prod, out, "contract")
        return out
    # advice: the suggestion is the seed; the Coder's file is kept once it changed it
    seed_file = Path(prod.code_dir) / SEED
    old_seed = load_seed(prod.code_dir)
    new_text = _dump(dict(seed, dropped=dropped) if dropped else seed) if seed else ""
    if seed:
        if not seed_file.exists() or seed_file.read_text() != new_text:
            seed_file.parent.mkdir(parents=True, exist_ok=True)
            seed_file.write_text(new_text)
    elif seed_file.exists():
        seed_file.unlink()
    mine_f = Path(prod.code_dir) / FILE
    mine_text = mine_f.read_text() if mine_f.exists() else None
    untouched = mine_text is None or mine_text == _dump(_strip(old_seed)) or not mine_text.strip()
    if untouched:
        if write(prod.code_dir, _strip(seed)):
            _log_synced(prod, _strip(seed), "advice: seeded")
    elif _dump(_strip(old_seed)) != _dump(_strip(seed)):
        prod.log("producer", "world state suggestion changed - the Coder's version kept",
                 deviations=[f"{d['group']}:{d['id']} {d['change']}" for d in deviations(_strip(seed), load(prod.code_dir))][:20])
    return load(prod.code_dir)


def _log_synced(prod, ws: Optional[dict], how: str) -> None:
    prod.log("producer", "world state synced", how=how, source=(ws or {}).get("source"),
             states=[s["id"] for s in (ws or {}).get("states", [])],
             hud=[h["id"] for h in (ws or {}).get("hud", [])],
             bindings=[b["id"] for b in (ws or {}).get("bindings", [])])


def deviation_report(prod, disputes: Optional[Dict[str, str]] = None) -> str:
    """For the Verifier / Director: every difference between the Coder's world state and the suggestion, with the
    Coder's reason (its dispute of the follows test) when it gave one."""
    if role() != "advice":
        return ""
    seed = load_seed(prod.code_dir)
    devs = deviations(_strip(seed), load(prod.code_dir))
    dropped = (seed or {}).get("dropped") or []
    if not devs and not dropped:
        return ""
    disputes = disputes or {}
    lines = ["WORLD STATE - the storyboard's version is a suggestion; the Coder's shot_code/world_state.json renders:"]
    for d in devs:
        why = disputes.get(follows_test_name(d["group"], d["id"]))
        lines.append(f"- {d['group']}:{d['id']} {d['change']}: storyboard {json.dumps(d['seed'], ensure_ascii=False)[:300]}"
                     f" -> coder {json.dumps(d['coder'], ensure_ascii=False)[:300]}"
                     + (f" | Coder's reason: {why[:300]}" if why else " | no reason given"))
    for d in dropped:
        lines.append(f"- {d['group']}:{d['id']} is invalid in the storyboard ({d['why'][:200]}) - not the Coder's fault")
    return "\n".join(lines)


# ------------------------------------------------------------------ moving entities (plan time AND render time)
_PLAIN_KEY = {"t", "pos", "yaw", "ease"}
# the bake treats an entity with any of these as v2 (proxy_scene/world.py V2_ENTITY_KEYS): root quat + scale + visible
_V2_KEYS = ("rig", "parts", "preset", "attach", "rot", "scale", "visible", "pose", "plant")
_ROOT_CHANNELS = ("scale", "scale_x", "scale_y", "scale_z", "visible")      # fine on a moving entity
_OFFSET_CHANNELS = ("pos_x", "pos_y", "pos_z")                               # not: they would fight its path


def entity_moves(e: dict) -> Optional[str]:
    """How the entity moves in a lowered scene ("is held (attach)", "has a path (track)" ...), or None.

    The IR lowering writes one track key per frame for EVERY entity - the floor and a table included - so
    "has a track" is not "moves": only a track whose root changes, or that animates anything else, is."""
    if e.get("attach"):
        return "is held (attach)"
    tr = e.get("track") or []
    if not tr:
        return None
    p0, y0 = tr[0].get("pos"), float(tr[0].get("yaw", 0.0) or 0.0)
    for k in tr:
        extra = set(k) - _PLAIN_KEY
        if extra:
            return "has an animated track (" + ", ".join(sorted(extra)) + ")"
        p = k.get("pos")
        if p is not None and p0 is not None and max(abs(float(a) - float(b)) for a, b in zip(p, p0)) > 1e-6:
            return "has a path (track)"
        if abs(float(k.get("yaw", 0.0) or 0.0) - y0) > 1e-6:
            return "turns (track yaw)"
    return None


def moving_entities(entities: Sequence[dict]) -> Dict[str, str]:
    """{entity id: how it moves} over lowered scene entities (ir_plan.json / scene.json)."""
    out = {}
    for e in entities or []:
        how = entity_moves(e)
        if how:
            out[e.get("id")] = how
    return out


def moving_conflicts(ws: dict, moving: Dict[str, str]) -> List[Tuple[str, str]]:
    """(binding id, problem) for every entity-level pos_* binding on an entity that moves: the offset would be
    added on top of its path / its hand. scale / visible on a moving entity are fine (they do not touch the
    root position)."""
    out = []
    for b in ws.get("bindings") or []:
        ent, part = split_target(b.get("target") or "")
        if part is None and b.get("channel") in _OFFSET_CHANNELS and ent in moving:
            out.append((b["id"], f"binding {b['id']}: {b['channel']} on entity {ent!r}, which {moving[ent]} in the "
                                 f"plan - bind one of its parts ({ent}.<part>) or a separate static entity"))
    return out


def _rest(e: dict) -> Tuple[List[float], float]:
    """Root rest position / yaw of an entity (its pos, else the first key of its track)."""
    tr = e.get("track") or []
    pos = e.get("pos")
    if pos is None and tr:
        pos = tr[0].get("pos")
    yaw = tr[0]["yaw"] if tr and "yaw" in tr[0] else e.get("yaw", 0.0)
    return [float(x) for x in (pos if pos is not None else [0, 0, 0])], float(yaw or 0.0)


def _merge_keys(old: List[dict], new: List[dict]) -> List[dict]:
    """Merge per-frame binding keys into an existing track: same time = one key (fields added), else inserted."""
    by_t: Dict[float, dict] = {}
    for k in old:
        by_t.setdefault(round(float(k["t"]), 6), dict(k))
    for k in new:
        t = round(float(k["t"]), 6)
        if t in by_t:
            by_t[t].update({f: v for f, v in k.items() if f != "t"})
        else:
            by_t[t] = dict(k)
    out = [by_t[t] for t in sorted(by_t)]
    first = next((k for k in out if "pos" in k), None)
    for k in out:                              # keys before the first pos key carry it (the bake reads track[0])
        if first is None or k is first:
            break
        k["pos"] = first["pos"]
    return out


# ------------------------------------------------------------------ DSL injection (host, before the bake)
def _frames(fps: float, n: int) -> List[float]:
    return [f / fps for f in range(n)]


def _add_offset(pos, ch, v):
    p = [float(x) for x in pos]
    p["xyz".index(ch[-1])] += v
    return p


def _scale3(s) -> List[float]:
    if s is None:
        return [1.0, 1.0, 1.0]
    if isinstance(s, (int, float)):
        return [float(s)] * 3
    return [float(x) for x in s]


def _apply_scale(s3, ch, v):
    s3 = list(s3)
    if ch == "scale":
        return [x * v for x in s3]
    s3["xyz".index(ch[-1])] *= v
    return s3


def inject_dsl(scene: dict, ws: dict) -> Tuple[dict, List[str]]:
    """Turn the transform bindings into per-frame track keys of the scene dict (CWM DSL v2), so the bake —
    and therefore trace.json — carries them. Returns (scene, notes). Raises WorldStateError on a binding the
    scene cannot carry (unknown entity / part, a pos_* offset on an entity that moves, a channel its track already
    keys). scale* / visible work on a moving (held / tracked) entity too: they are merged into its track."""
    scene = copy.deepcopy(scene)
    fps, n = float(scene.get("fps", 24)), int(scene["nframes"])
    by_id = {e.get("id"): e for e in scene.get("entities", [])}
    trans = [b for b in ws.get("bindings") or [] if b.get("channel") in CHANNELS and channel_kind(b["channel"]) == "transform"]
    errs, notes = [], []
    groups: Dict[str, Dict[str, list]] = {}
    for b in trans:
        ent, part = split_target(b["target"])
        e = by_id.get(ent)
        if e is None:
            errs.append(f"binding {b['id']}: the scene has no entity {ent!r} (build it with exactly this id)")
            continue
        if part is not None:
            names = {p.get("name") for p in e.get("parts") or []}
            if names and part not in names:
                errs.append(f"binding {b['id']}: entity {ent!r} has no part {part!r} (parts: {sorted(names)})")
                continue
            if not e.get("parts"):
                errs.append(f"binding {b['id']}: entity {ent!r} has no parts — bind the entity, or build it from parts")
                continue
        groups.setdefault(ent, {"entity": [], "parts": []})["parts" if part else "entity"].append(b)
    if errs:
        raise WorldStateError("; ".join(errs))
    ts = _frames(fps, n)
    for ent, g in groups.items():
        e = by_id[ent]
        moving = entity_moves(e)
        if moving:
            off = [b["id"] for b in g["entity"] if b["channel"] in _OFFSET_CHANNELS]
            if off:
                errs.append(f"entity {ent!r} {moving}: {', '.join(off)} would add a pos offset to a moving entity "
                            f"- bind one of its parts, or a separate static entity")
                continue
            keyed = {f for k in e.get("track") or [] for f in k}
            clash = sorted({("scale" if b["channel"].startswith("scale") else "visible") for b in g["entity"]} & keyed)
            if clash:
                errs.append(f"entity {ent!r}: its track already keys {', '.join(clash)} - a bound channel must not "
                            f"also be keyed by hand")
                continue
        if g["parts"] and any("parts" in k for k in e.get("track") or []):
            errs.append(f"entity {ent!r}: its track already animates parts - a bound part must not be animated by hand")
            continue
        if any(b["channel"] in _ROOT_CHANNELS for b in g["entity"]) and not any(k in e for k in _V2_KEYS):
            # a v1 solid (box / ground / prop without parts) has no root scale / visible; the bake gives it one as
            # soon as it carries a v2 key, same geometry (dsl_bake: T R S x the v1 meshes)
            e["scale"] = 1.0
            notes.append(f"{ent}: promoted to a v2 root for {', '.join(b['id'] for b in g['entity'])}")
        rest_pos, rest_yaw = _rest(e)
        root_scale = any(b["channel"].startswith("scale") for b in g["entity"])
        root_vis = any(b["channel"] == "visible" for b in g["entity"])
        keys = []
        for t in ts:
            k: dict = {"t": round(t, 6)}
            pos, s3, vis = list(rest_pos), _scale3(e.get("scale")), bool(e.get("visible", True))
            for b in g["entity"]:
                v = binding_value(ws, b, t)
                ch = b["channel"]
                if ch.startswith("pos_"):
                    pos = _add_offset(pos, ch, v)
                elif ch.startswith("scale"):
                    s3 = _apply_scale(s3, ch, v)
                elif ch == "visible":
                    vis = v >= 0.5
            if not moving:                     # static -> per-frame keys carry the whole root state
                k["pos"] = [round(x, 6) for x in pos]
                if "rot" in e:
                    k["rot"] = e["rot"]
                else:
                    k["yaw"] = rest_yaw
                if "scale" in e or root_scale:
                    k["scale"] = [round(x, 6) for x in s3]
                if "visible" in e or root_vis:
                    k["visible"] = vis
            else:                              # moving -> only the bound channels; its path / hand stays its own
                if root_scale:
                    k["scale"] = [round(x, 6) for x in s3]
                if root_vis:
                    k["visible"] = vis
            if g["parts"]:
                pk: Dict[str, dict] = {}
                for b in g["parts"]:
                    _, part = split_target(b["target"])
                    d = pk.setdefault(part, {"pos": [0.0, 0.0, 0.0], "scale": [1.0, 1.0, 1.0]})
                    v = binding_value(ws, b, t)
                    ch = b["channel"]
                    if ch.startswith("pos_"):
                        d["pos"] = _add_offset(d["pos"], ch, v)
                    else:
                        d["scale"] = _apply_scale(d["scale"], ch, v)
                k["parts"] = {p: {"pos": [round(x, 6) for x in d["pos"]], "scale": [round(x, 6) for x in d["scale"]]}
                              for p, d in pk.items()}
            keys.append(k)
        if moving:
            old = e.get("track")
            if not old:                        # held only: its own track is its rest pose (the hand overrides it)
                key0 = {"t": 0.0, "pos": rest_pos}
                key0.update({"rot": e["rot"]} if "rot" in e else {"yaw": rest_yaw})
                old = [key0]
            e["track"] = _merge_keys(old, keys)
        else:
            e["track"] = keys
        notes.append(f"{ent}: {len(keys)} keys from " + ", ".join(b["id"] for b in g["entity"] + g["parts"]))
    if errs:
        raise WorldStateError("; ".join(errs))
    return scene, notes


# ------------------------------------------------------------------ trace annotation (host, both entries)
def annotate_trace(trace_path, ws: dict) -> dict:
    """trace.json["world_state"]: per-frame values the engine used (states + bindings), keeping a HUD
    measurement already written (render/hud.py). Frames 0..meta.frames-1."""
    trace_path = Path(trace_path)
    tr = json.loads(trace_path.read_text())
    meta = tr.get("meta", {})
    fps = float(meta.get("fps", 24))
    n = int(meta.get("frames") or (meta.get("frame_range", [0, 0])[1] + 1))
    ts = _frames(fps, n)
    old = tr.get("world_state") or {}
    out = {"source": ws.get("source", ""), "fps": fps, "frames": n,
           "ref_resolution": ws.get("ref_resolution"),
           "states": {s["id"]: {"label": s.get("label"), "unit": s.get("unit"), "range": s.get("range"),
                                "values": [round(sample(s, t), 6) for t in ts]} for s in ws.get("states") or []},
           "bindings": {b["id"]: {"state": b["state"], "target": b["target"], "channel": b["channel"],
                                  "applied": [_round(binding_value(ws, b, t)) for t in ts]}
                        for b in ws.get("bindings") or []}}
    if old.get("hud"):
        out["hud"] = old["hud"]
    tr["world_state"] = out
    trace_path.write_text(json.dumps(tr))
    return out


def _round(v):
    return [round(x, 5) for x in v] if isinstance(v, list) else round(v, 6)


# ------------------------------------------------------------------ text for the crew
def coder_brief(ws: Optional[dict], entry: str, code_dir=None) -> str:
    """What the Coder must build for the world state (bindings) and what the harness does itself (HUD)."""
    seed = load_seed(code_dir) if code_dir is not None and role() == "advice" else None
    if not ws and not seed:
        return ""
    if role() == "advice":
        lines = ["WORLD STATE (shot_code/world_state.json is YOURS - it is what renders, drives the HUD and is checked; "
                 "it starts as the storyboard's suggestion, shot_code/world_state_seed.json, which the harness keeps "
                 "up to date and you must not edit). Keep the suggestion unless it is wrong for this take (a target "
                 "that cannot show it, a channel the entity cannot carry, a number that contradicts the BRIEF, a HUD "
                 "rect over the subject). Each difference fails its L1 test test_scene_world_state_follows_storyboard__"
                 "<group>_<id>: give your reason with report_spec_issue on that test; the Verifier judges it against "
                 "the brief. Do NOT draw any HUD yourself."]
        devs = deviations(_strip(seed), ws)
        if devs:
            lines.append("Your current differences from the suggestion: "
                         + ", ".join(f"{d['group']}:{d['id']} ({d['change']})" for d in devs))
        for d in (seed or {}).get("dropped") or []:
            lines.append(f"- the storyboard's {d['group']}:{d['id']} is invalid ({d['why'][:240]}) and is NOT in the "
                         "suggestion: add a working version to your world_state.json if the brief needs it")
        if not ws:
            return "\n".join(lines + ["(your world_state.json is empty or missing: nothing renders for it)"])
    else:
        lines = ["WORLD STATE (harness-owned, shot_code/world_state.json — do NOT edit it, do NOT draw any HUD):"]
        for d in ws.get("dropped") or []:
            lines.append(f"- dropped by the harness (the storyboard's, not yours): {d['group']}:{d['id']} - {d['why'][:200]}")
    for s in ws.get("states") or []:
        keys = ", ".join(f"{t:g}s={v:g}" for t, v in s["keys"])
        lines.append(f"- state {s['id']} ({s.get('label')}, {s.get('unit') or '-'}): {keys} [{s.get('interp')}]")
    if ws.get("hud"):
        lines.append("- HUD " + ", ".join(f"{h['id']}({h['kind']} of {h['state']})" for h in ws["hud"])
                     + ": drawn by the harness over every frame at fixed pixels. Keep the subject out of those corners.")
    mm = ws.get("minimap")
    if mm:
        lines.append(f"- Minimap (layers: {', '.join(l['id'] for l in mm['layers'])}): drawn by the harness from the "
                     "actor's own root/yaw trace, no entity to build. Keep the minimap rect clear of the subject.")
    binds = ws.get("bindings") or []
    if binds:
        lines.append("Bindings — build these targets with EXACTLY these ids; the harness drives the bound channel "
                     "every frame (you only build the object in its rest state, value-0 look):")
        for b in binds:
            lines.append(f"  - {b['id']}: {b['target']} .{b['channel']} = map({b['state']}) {b['map']}")
        if entry == "make_spec.py":
            lines.append("  DSL rules: pos_* on a whole entity => keep that entity STATIC (no path, not held); "
                         "scale*/visible on a whole entity work whether it is static, tracked or held (do not key that "
                         "channel in its track yourself); on `entity.part` => the part exists in `parts` and "
                         "the entity's track does not animate parts. pos_* = metres ADDED to the rest position (part: "
                         "in its parent's frame); scale* multiplies about the entity origin. color/emissive recolour "
                         "every mesh of the target; sun_strength/env_intensity/background act on the world.")
        else:
            lines.append("  main.js rules: the target is a registered prop / actor name or any object name under W.root "
                         "(`entity.child` = a named child); pos_* adds metres to its position, scale* multiplies, "
                         "color/emissive recolour its meshes. Read a value yourself with pk.state(id)(t).")
    return "\n".join(lines)
