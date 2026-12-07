"""Shot contract: the Coder owns the camera ([ir].camera_owner = "coder"), the shot's DECLARATION is the gate.

With the default camera_owner = "plan" the IR gate compares the Coder's camera matrix with the planned one
(1e-5) and the Coder may not move it — a planned camera that cannot see the subject comes back as a plan
issue and blocks the take (9 of the 11 plan issues of paper_benchmark_v1_user). With "coder" the planned
camera is only a starting point and these builtin tests check what the Shot list DECLARES, on the actual
trace, with the shared rulers (checks.camera.measured_size, Trace.project):

  L0  test_camera_clear_of_set        camera not inside a set piece / prop box, not below the ground
      test_camera_smooth_within_shots no pop / jump inside a shot (skipped for a declared shake / whip)
  L1  test_shot_subjects_in_frame     every "must show" person on screen; the focus subject's head in frame
      test_shot_size_matches_declared shot size within one class of the declared size
      test_shot_angle_matches_declared high / low / level and the azimuth side (front / side / back)

The Shot list is free text, so parsing is conservative: a quantity the row does not state unambiguously is
not checked (shown as "—" by shot_table), never guessed. Focal stays with lens_tests.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from .base import CheckFailed
from .camera import measured_size
from .trace import Trace

ORDER = ["EWS", "WS", "FS", "MLS", "MS", "MCU", "CU", "ECU"]     # LS reads as FS
_ZH_SIZE = [("大特写", "ECU"), ("特写", "CU"), ("中近景", "MS"), ("近景", "MCU"), ("中景", "MLS"),
            ("大远景", "EWS"), ("远景", "WS"), ("全景", "FS")]
_SIZE_RX = re.compile(r"(?<![A-Za-z])(EWS|ECU|MCU|MLS|CU|MS|FS|LS|WS)(?![A-Za-z])")
_PART = re.compile(r"\b(?:calf|calves|legs?|feet|foot|hands?|fists?|arms?|shoulders?|back of (?:the )?head)\b"
                   r"|腿|脚|手|拳|肩", re.I)
_NEG = re.compile(r"不可见|不出现|not visible|hidden|off[- ]?screen|out of (?:the )?frame", re.I)
# a body deliberately PLACED in front of the lens (a reverse shot's back, an over-the-shoulder): it is staging, not
# the subject of the size ruler - measuring the declared size on it forced the Coder to pull a mark-4 reverse out to
# the room's far corner (d9_go_club_floorplan 2026-10-29: A1's back 1.9 m from the lens read CU against a declared MLS)
_FG = re.compile(r"foreground|\bfg\b|over[- ]the[- ]shoulder|\bots\b|over\s+\S{0,15}?shoulder|from behind"
                 r"|back to (?:the )?camera|back (?:of )?(?:frame|left|right|centre|center)|'s back\b|s' back\b"
                 r"|背影|前景|过肩|背对(?:镜头|相机)?", re.I)
_DYNAMIC = re.compile(r"shake|whip|snap|jolt|crash|震|抖|甩", re.I)
_MOVING = re.compile(r"crane|boom|\bdrop|orbit|\barc\b|tilt(?:s|ed)? (?:up|down) to|升|降|环绕|绕", re.I)
_TRANSITION = re.compile(r"→|->")

HIGH_MIN, LOW_MAX, LEVEL_MAX = 2.0, -2.0, 15.0      # deg, camera pitch above the subject's eye (+ = above)
FOCUS_SHARE, OTHER_SHARE, PART_SHARE, HEAD_SHARE = 0.6, 0.25, 0.1, 0.6
POP_STEP_M, POP_STEP_DEG, POP_RATIO = 0.3, 12.0, 5.0     # one-frame camera jump: absolute floor and x median step
BODY_IN = 0.3                                        # share of body points on screen that counts as "seen"


@dataclass
class ShotDecl:
    shot: str
    t0: float
    t1: float
    subject: Optional[str] = None                    # focus actor (trace id)
    ref: Optional[str] = None                        # actor the azimuth is relative to
    must: Dict[str, str] = field(default_factory=dict)        # actor -> "full" | "part"
    fg: Set[str] = field(default_factory=set)                # actor staged in front of the lens (composition column)
    sizes: List[str] = field(default_factory=list)
    size_end_only: bool = False
    size_tol: int = 1                                # classes; 2 for a two-shot / group / OTS
    elevation: Optional[str] = None                  # high | low | level
    azimuth: Optional[List[Tuple[float, float]]] = None       # [(centre deg, tol deg)], any of
    azimuth_label: str = ""
    dynamic: bool = False
    angle_moves: bool = False


# ----------------------------------------------------------------------------- parsing
def _norm(s: str) -> str:
    return (s or "").replace("−", "-").replace("–", "-").replace("—", "-")


def _actor_tokens(actors: Sequence[str], cast_recs: Sequence[dict]) -> Dict[str, str]:
    """name token (lower-case) -> trace actor id; ambiguous tokens are dropped."""
    seen: Dict[str, set] = {}

    def add(tok, a):
        tok = (tok or "").strip().lower()
        if len(tok) >= 2:
            seen.setdefault(tok, set()).add(a)

    by_id = {c["id"]: c for c in cast_recs}
    for a in actors:
        add(a, a)
        base = re.sub(r"^[A-Za-z]_", "", a)
        add(base, a)
        for part in re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])", base):
            add(part, a)
        rec = by_id.get(a)
        if rec and rec.get("name"):
            add(rec["name"], a)
            for part in re.split(r"[\s/、,，()（）]+", rec["name"]):
                add(part, a)
    return {k: next(iter(v)) for k, v in seen.items() if len(v) == 1}


def _find_actors(text: str, tokens: Dict[str, str]) -> List[Tuple[int, str]]:
    """[(position, actor)] for every actor named in text (ids, names, name parts), in text order."""
    best: Dict[str, int] = {}
    low = (text or "").lower()
    for tok, a in tokens.items():
        if re.search(r"[\u4e00-\u9fff]", tok):
            i = low.find(tok)
        else:
            m = re.search(r"(?<![A-Za-z0-9_])" + re.escape(tok) + r"(?![A-Za-z0-9_])", low)
            i = m.start() if m else -1
        if i >= 0:
            best[a] = min(i, best.get(a, i))
    return sorted((i, a) for a, i in best.items())


def _foreground(comp: str, tokens) -> list:
    """Actors the composition puts in FRONT of the lens ("A1's back foreground left", "over A2's shoulder").
    Only whole clauses count, so a clause about the subject ("A3 pushing in through the door") is left alone."""
    out = []
    for clause in re.split(r"[,;；。]|\band\b", comp or ""):
        if _FG.search(clause):
            out += _find_actors(clause, tokens)
    return sorted(out)


def parse_sizes(cell: str) -> Tuple[List[str], bool, bool]:
    """-> (sizes in order, transition, partial body)."""
    s = _norm(cell)
    toks = [("FS" if t == "LS" else t) for t in _SIZE_RX.findall(s.upper())]
    if not toks:
        for zh, en in _ZH_SIZE:
            if zh in s:
                toks.append(en)
                s = s.replace(zh, " ")
    return toks, bool(_TRANSITION.search(cell or "")), bool(_PART.search(cell or ""))


_ELEV_DECL = re.compile(r"(?:elevation|仰俯角|俯仰角)\s*(?:约|≈|=|~|:)?\s*([+-]?\d+(?:\.\d+)?)\s*°?\s*(?:[(（]([^)）]*)[)）])?", re.I)


def parse_elevation(text: str) -> Optional[str]:
    """high | low | level | None. The Director's own "elevation ±N° (label)" wins (label first, then the sign:
    + = camera above the eye = high); only without it do pitch / tilt numbers and keywords count — a lens
    description such as "lens tilted up ~17.7° to include the moon" must not turn an eye-level row into "low"."""
    s = _norm(text)
    m = _ELEV_DECL.search(s)
    if m:
        lab = (m.group(2) or "").lower()
        if re.search(r"eye[- ]?level|\blevel\b|平视", lab):
            return "level"
        if re.search(r"high|top[- ]?down|overhead|bird|俯", lab):
            return "high"
        if re.search(r"\blow\b|low[- ]?angle|worm|仰", lab):
            return "low"
        v = float(m.group(1))
        return "high" if v >= 3 else "low" if v <= -3 else "level"
    m = re.search(r"(?:pitch|tilt)\s*[≈=~:]?\s*([+-]?\d+(?:\.\d+)?)\s*°", s, re.I)
    if m:
        v = float(m.group(1))
        return "high" if v <= -3 else "low" if v >= 3 else "level"
    high = bool(re.search(r"high[- ]?angle|\bhigh\b|top[- ]?down|overhead|aerial|bird|look(?:ing|s)? down|\babove\b|俯",
                          s, re.I))
    low = bool(re.search(r"low[- ]?angle|\blow\b|look(?:ing|s)? up|up[- ]?angle|tilt(?:s|ed)? up|worm|仰", s, re.I))
    level = bool(re.search(r"eye[- ]?level|\blevel\b|平视", s, re.I))
    if high != low:
        return "high" if high else "low"
    return "level" if level and not (high or low) else None


_AZ_RULES = [
    (r"front[- ]right|right[- ]front|前右|右前", [(-45.0, 40.0)], "front-right"),
    (r"front[- ]left|left[- ]front|前左|左前", [(45.0, 40.0)], "front-left"),
    (r"(?:behind|back|rear)[- ]right|right[- ](?:rear|back)|右后", [(-135.0, 40.0)], "back-right"),
    (r"(?:behind|back|rear)[- ]left|left[- ](?:rear|back)|左后", [(135.0, 40.0)], "back-left"),
    (r"\bleft (?:profile|side)\b|(?:her|his|their) left(?=\s*(?:$|[,;.)，；]))|左侧", [(90.0, 45.0)], "left side"),
    (r"\bright (?:profile|side)\b|(?:her|his|their) right(?=\s*(?:$|[,;.)，；]))|右侧", [(-90.0, 45.0)], "right side"),
    (r"\bprofile\b|\bside[- ]?(?:on|view|angle|shot)\b|from (?:the|her|his|their) side\b|^\s*side\b|"
     r"\b(?:low|high|eye[- ]level) side\b|侧面|侧身", [(90.0, 45.0), (-90.0, 45.0)], "side"),
    (r"\bfrontal\b|\bfront\b|正面|正前方|迎面|head[- ]on", [(0.0, 50.0)], "front"),
    (r"\bbehind\b|from (?:the )?back\b|back view|\brear\b|(?:his|her|their) back\b|背后|正后方|背面|背影|身后",
     [(180.0, 50.0)], "back"),
]


def parse_azimuth(text: str) -> Tuple[Optional[List[Tuple[float, float]]], str]:
    s = _norm(text)
    if re.search(r"\bOTS\b|over[- ]the[- ]shoulder|过肩", s, re.I):
        return None, ""
    m = re.search(r"(?:azimuth|\baz\b|方位角?)\s*(?:约|≈|~|=|:)?\s*([+-]?\d+(?:\.\d+)?)", s, re.I)
    if m:
        v = float(m.group(1))
        # mirror-tolerant: the sign is the convention a Director most often gets wrong while its position is right
        # (paper_benchmark 2hmo79mo505c: "方位约 −35°" with a camera at +43°); a side word below is strict
        return [(v, 30.0), (-v, 30.0)], f"az ±{abs(v):g}°"
    for rx, val, label in _AZ_RULES:
        if re.search(rx, s, re.I):
            return val, label
    return None, ""


def declarations(sb: str, tr: Trace, cast_recs: Optional[Sequence[dict]] = None) -> List[ShotDecl]:
    """The Shot list rows that exist in the trace -> ShotDecl (actor names resolved to trace actor ids)."""
    from ..storyboard import _col, cast, shot_rows

    cast_recs = cast(sb) if cast_recs is None else cast_recs
    tokens = _actor_tokens(list(tr.actors), cast_recs)
    out = []
    rows = shot_rows(sb)
    for k, r in enumerate(rows):
        shot = re.sub(r"[`*]", "", r.get("shot", "")).strip()
        if shot not in tr.shots:         # "S1" on the board, "shot1" in the trace: same order, same count
            if len(rows) != len(tr.shot_list):
                continue
            shot = tr.shot_list[k]["name"]
        t0, t1 = tr.shot_span(shot)
        size_cell = _col(r, "size", "景别") or ""
        angle = _col(r, "angle", "position", "机位") or ""
        move = _col(r, "move", "运镜") or ""
        must_cell = _col(r, "must show", "must", "出镜") or ""
        focus = re.sub(r"[`*]", "", _col(r, "focus", "对焦") or "").strip()
        d = ShotDecl(shot, t0, t1)
        for item in re.split(r"[,，、;；+]", must_cell):
            if _NEG.search(item):
                continue
            for _, a in _find_actors(item, tokens):
                if d.must.get(a) != "full":
                    d.must[a] = "part" if _PART.search(item) else "full"
        comp = _col(r, "composition", "composition / notes", "构图", "画面") or ""
        fa = _find_actors(focus, tokens)
        d.subject = fa[0][1] if fa else next((a for a, k in d.must.items() if k == "full"), None)
        if d.subject and d.subject not in d.must:
            d.must[d.subject] = "full"
        fg = {a for _, a in _foreground(comp, tokens)}
        left = {a for a, k in d.must.items() if k == "full" and a not in fg}
        if fg and ((d.subject and d.subject not in fg) or (not d.subject and left)):
            d.fg = {a for a in fg if a in d.must}
            for a in d.fg:                  # still must be on screen (part), no longer the size ruler's subject
                d.must[a] = "part"
        sizes, trans, part = parse_sizes(size_cell)
        if d.subject and d.must.get(d.subject) == "part":
            part = True
        if sizes and not part:
            d.sizes, d.size_end_only = sizes, trans or len(sizes) > 1
            group = re.search(r"two[- ]?shot|group|\bOTS\b|over[- ]the[- ]shoulder|双人|群像|过肩", size_cell + " " + angle, re.I)
            d.size_tol = 2 if group or sum(k == "full" for k in d.must.values()) >= 2 else 1
        d.dynamic = bool(_DYNAMIC.search(move))
        d.angle_moves = bool(_TRANSITION.search(angle)) or bool(_MOVING.search(move))
        if not d.angle_moves:
            d.elevation = parse_elevation(angle + " " + size_cell)
            d.azimuth, d.azimuth_label = parse_azimuth(angle + " " + size_cell)
            named = [a for _, a in _find_actors(angle, tokens)]
            d.ref = named[0] if len(set(named)) == 1 else d.subject
        out.append(d)
    return out


# ----------------------------------------------------------------------------- measuring
def _samples(d: ShotDecl, tr: Trace, n: int = 12) -> List[float]:
    fs = list(tr.frames(d.t0, d.t1 - 0.5 / tr.fps))
    step = max(1, len(fs) // n)
    return [f / tr.fps for f in fs[::step]]


_AT = {"spread": (0.15, 0.5, 0.85), "start": (0.03, 0.1, 0.2), "end": (0.8, 0.9, 0.97)}


def _three(d: ShotDecl, end: bool = False, at: str = "") -> List[float]:
    return [d.t0 + (d.t1 - d.t0) * k for k in _AT[at or ("end" if end else "spread")]]


def _inside(x, y, depth) -> bool:
    return depth > 0 and bool(np.isfinite(x) and np.isfinite(y)) and 0 <= x <= 1 and 0 <= y <= 1


def _seen(tr: Trace, cam: str, actor: str, t: float) -> Tuple[bool, float]:
    """(head on screen, share of body points on screen)."""
    if not tr.visible(actor, t):
        return False, 0.0
    head = _inside(*tr.project(cam, tr.point(f"{actor}.head", t), t))
    pts = tr.body_points(actor, t)
    return head, sum(_inside(*tr.project(cam, p, t)) for p in pts) / max(len(pts), 1)


def elevation_deg(tr: Trace, cam: str, actor: str, t: float) -> float:
    """Camera pitch above the subject's eye (head point), + = camera above = looking down (shot_verify ruler)."""
    dd = np.asarray(tr.cam_pos(cam, t), float) - np.asarray(tr.point(f"{actor}.head", t), float)
    return math.degrees(math.atan2(dd[2], math.hypot(dd[0], dd[1])))


def azimuth_deg(tr: Trace, cam: str, actor: str, t: float) -> float:
    """Camera bearing relative to the actor's facing: 0 = front, +90 = its left, ±180 = behind (camhelp)."""
    pos, root = tr.cam_pos(cam, t), tr.root(actor, t)
    a = math.degrees(math.atan2(pos[1] - root[1], pos[0] - root[0])) - tr.yaw(actor, t)
    return (a + 180.0) % 360.0 - 180.0


def _az_ok(a: float, spec: List[Tuple[float, float]]) -> bool:
    return any(abs((a - c + 180.0) % 360.0 - 180.0) <= tol for c, tol in spec)


def _size_ok(label: Optional[str], want: str, tol: int = 1) -> bool:
    if label is None:
        return False
    return abs(ORDER.index("FS" if label == "LS" else label) - ORDER.index(want)) <= tol


def measure(tr: Trace, d: ShotDecl) -> dict:
    """Everything the tests and the dry-run table need for one shot."""
    cam = tr.shots[d.shot]["camera"]
    m: dict = {"camera": cam, "visible": {}, "head": None, "size": None, "elevation": None, "azimuth": None}
    if cam not in tr.cameras:
        return m
    ts = _samples(d, tr)
    for a, kind in d.must.items():
        if a not in tr.actors or not ts:
            continue
        rows = [_seen(tr, cam, a, t) for t in ts]
        seen = [h or (b > 0 if kind == "part" else b >= BODY_IN) for h, b in rows]
        m["visible"][a] = {"share": sum(seen) / len(seen), "kind": kind,
                           "min_share": PART_SHARE if kind == "part" else FOCUS_SHARE if a == d.subject
                           else OTHER_SHARE}
        if a == d.subject and kind == "full" and d.sizes and d.sizes[-1] in ("ECU", "CU", "MCU", "MS", "MLS"):
            m["head"] = sum(h for h, _ in rows) / len(rows)
    if d.subject in tr.actors and d.sizes:
        # a group / two-shot reads by its nearest member ("MS (group)": the foreground pair at MS)
        who = [a for a, k in d.must.items() if k == "full" and a in tr.actors] if d.size_tol > 1 else [d.subject]
        labels = []
        for t in _three(d, end=d.size_end_only):
            got = [lb for lb in (measured_size(tr, cam, a, t)[0] for a in who) if lb]
            labels.append(max(got, key=lambda lb: ORDER.index("FS" if lb == "LS" else lb)) if got else None)
        ok = [_size_ok(lb, d.sizes[-1], d.size_tol) for lb in labels]
        m["size"] = {"want": d.sizes[-1], "measured": labels, "tol": d.size_tol, "ok": sum(ok) >= 2}
    if d.subject in tr.actors and d.elevation:
        vals = [elevation_deg(tr, cam, d.subject, t) for t in _three(d)]
        good = [(v >= HIGH_MIN) if d.elevation == "high" else (v <= LOW_MAX) if d.elevation == "low"
                else abs(v) <= LEVEL_MAX for v in vals]
        m["elevation"] = {"want": d.elevation, "measured": [round(v, 1) for v in vals], "ok": sum(good) >= 2}
    ref = d.ref or d.subject
    if ref in tr.actors and d.azimuth:
        # the azimuth is relative to the subject's facing: when the subject turns inside the shot (a 270° turn,
        # a turn-to-camera, an entrance) samples spread over the shot measure facings the row does not mean — the
        # declared angle is the shot's opening OR its closing framing, so it passes when either end (or the usual
        # spread) holds it;
        # samples where the subject is not on set yet are dropped
        turn = _yaw_span(tr, ref, ts)
        turning = turn > TURN_DEG
        best = None
        for where in (("spread", "start", "end") if turning else ("spread",)):
            tz = [t for t in _three(d, at=where) if tr.visible(ref, t)] or _three(d, at=where)
            vals = [azimuth_deg(tr, cam, ref, t) for t in tz]
            ok = sum(_az_ok(v, d.azimuth) for v in vals) >= min(2, len(vals))
            if best is None or (ok and not best["ok"]):
                best = {"want": d.azimuth_label, "ref": ref, "measured": [round(v) for v in vals], "at": where,
                        "turn_deg": round(turn), "ok": ok}
        m["azimuth"] = best
    return m


TURN_DEG = 45.0     # subject yaw range inside a shot above which the azimuth is judged at its start or end


def _yaw_span(tr: Trace, actor: str, ts: Sequence[float]) -> float:
    """Range (deg) of the actor's facing over the samples, unwrapped (a 350°→10° step is 20°, not 340°)."""
    ys = [tr.yaw(actor, t) for t in ts if tr.visible(actor, t)]
    if len(ys) < 2:
        return 0.0
    u = np.degrees(np.unwrap(np.radians(np.asarray(ys, float))))
    return float(u.max() - u.min())


# ----------------------------------------------------------------------------- findings
def _solid(tr: Trace, name: str, t: float) -> bool:
    return tr.props[name].get("semantic") in ("building", "box", "prop") and tr.held_by_at(name, t) is None \
        and tr.visible(name, t)


def camera_clear_findings(tr: Trace, margin: float = 0.05) -> List[str]:
    out = []
    for s in tr.shot_list:
        cam = s["camera"]
        if cam not in tr.cameras:
            continue
        mats = tr.cam_mats(cam)
        for f in list(tr.frames(s["t"][0], s["t"][1] - 0.5 / tr.fps))[::2]:
            t, c = f / tr.fps, mats[f][:3, 3]
            if c[2] < 0.05:
                out.append(f"{s['name']}: camera {cam} below the ground at t={t:.2f}s (z={c[2]:.2f} m)")
                break
            hit = next((n for n in tr.props if _solid(tr, n, t) and any(
                np.all(c >= np.asarray(lo) - margin) and np.all(c <= np.asarray(hi) + margin)
                for lo, hi in tr.prop_part_boxes(n, t))), None)
            if hit:
                out.append(f"{s['name']}: camera {cam} inside '{hit}' at t={t:.2f}s (pos {np.round(c, 2).tolist()})")
                break
    return out


def camera_smooth_findings(tr: Trace, decls: Sequence[ShotDecl]) -> List[str]:
    """One-frame jumps inside a shot (a teleport / a key glitch), not fast moves: a declared whip pan or a
    5 m arc in 0.6 s is the storyboard's choice (assert_smooth's 8 m/s flagged two of those in the replay)."""
    skip = {d.shot for d in decls if d.dynamic}
    out = []
    for s in tr.shot_list:
        cam = s["camera"]
        if s["name"] in skip or cam not in tr.cameras:
            continue
        fs = list(tr.frames(s["t"][0], s["t"][1] - 0.5 / tr.fps))
        if len(fs) < 4:
            continue
        M = tr.cam_mats(cam)[fs]
        step = np.linalg.norm(np.diff(M[:, :3, 3], axis=0), axis=1)
        fw = -M[:, :3, 2]
        ang = np.degrees(np.arccos(np.clip(np.sum(fw[1:] * fw[:-1], axis=1), -1, 1)))
        for vals, floor, unit in ((step, POP_STEP_M, "m"), (ang, POP_STEP_DEG, "°")):
            for i in np.argsort(vals)[::-1][:3]:
                near = np.concatenate([vals[max(0, i - 3):i], vals[i + 1:i + 4]])    # an out-and-back glitch is
                ref = float(np.median(near)) if len(near) else 0.0                 # two big steps: median, not max
                if vals[i] > floor and vals[i] > POP_RATIO * max(ref, 1e-6):     # a spike, not a fast move
                    out.append(f"{s['name']}: camera {cam} jumps {vals[i]:.2f} {unit} in one frame at "
                               f"t={fs[i + 1] / tr.fps:.2f}s (neighbouring steps ~{ref:.3f} {unit})")
                    break
            else:
                continue
            break
    return out


def _az_note(a: dict) -> str:
    if a.get("at") not in ("start", "end"):
        return ""
    return f" (subject turns {a['turn_deg']}° in the shot: judged over the shot, its start or its end; shown: {a['at']})"


def _pct(x: Optional[float]) -> str:
    return "—" if x is None else f"{x * 100:.0f}%"


def frame_findings(decls: Sequence[ShotDecl], ms: Dict[str, dict]) -> List[str]:
    out = []
    for d in decls:
        m = ms[d.shot]
        for a, v in m["visible"].items():
            if v["share"] < v["min_share"]:
                out.append(f"{d.shot}: must-show {a} on screen in only {_pct(v['share'])} of the shot "
                           f"(needs ≥{v['min_share'] * 100:.0f}%{', focus subject' if a == d.subject else ''})")
        if m["head"] is not None and m["head"] < HEAD_SHARE:
            out.append(f"{d.shot}: focus {d.subject}'s head in frame in only {_pct(m['head'])} of the shot "
                       f"({d.sizes[-1]}: head cut, or the camera aims at the body)")
    return out


def size_findings(decls: Sequence[ShotDecl], ms: Dict[str, dict]) -> List[str]:
    out = []
    for d in decls:
        s = ms[d.shot]["size"]
        if not s or s["ok"]:
            continue
        who = d.subject if d.size_tol == 1 else "the nearest of " + ", ".join(a for a, k in d.must.items()
                                                                              if k == "full")
        out.append(f"{d.shot}: declared {s['want']} on {who}"
                   + (f" ({', '.join(sorted(d.fg))} is staged in front of the lens, not measured)" if d.fg else "")
                   + f"{' (at the end)' if d.size_end_only else ''}, measured {s['measured']} "
                     f"(±{d.size_tol} class allowed; None = head top not in frame)")
    return out


def angle_findings(decls: Sequence[ShotDecl], ms: Dict[str, dict]) -> List[str]:
    out = []
    rule = {"high": f"≥ +{HIGH_MIN:g}°", "low": f"≤ {LOW_MAX:g}°", "level": f"within ±{LEVEL_MAX:g}°"}
    for d in decls:
        e, a = ms[d.shot]["elevation"], ms[d.shot]["azimuth"]
        if e and not e["ok"]:
            out.append(f"{d.shot}: declared {e['want']} angle on {d.subject}; camera pitch above its eye "
                       f"{e['measured']}° (needs {rule[e['want']]})")
        if a and not a["ok"]:
            out.append(f"{d.shot}: declared {a['want']} of {a['ref']}; camera azimuth vs its facing "
                       f"{a['measured']}°{_az_note(a)} (0 = front, +90 = its left, 180 = behind)")
    return out


# ----------------------------------------------------------------------------- builtin tests / dry-run table
def shot_contract_tests(sb: str) -> list:
    """Builtin tests (each takes the trace) for the Shot list of sb; [] when it has none."""
    from ..storyboard import cast, shot_rows

    if not shot_rows(sb):
        return []
    cast_recs = cast(sb)
    cache: dict = {}

    def ctx(tr):
        if cache.get("tr") is not tr:
            decls = declarations(sb, tr, cast_recs)
            cache.update(tr=tr, decls=decls, ms={d.shot: measure(tr, d) for d in decls})
        return cache["decls"], cache["ms"]

    def _raise(found, what):
        if found:
            raise CheckFailed(f"{what}:\n  " + "\n  ".join(found[:12])
                              + ("" if len(found) <= 12 else f"\n  … {len(found) - 12} more"))

    def test_camera_clear_of_set(tr):
        _raise(camera_clear_findings(tr), "camera inside geometry / below the ground")
        return {"shots": len(tr.shot_list)}

    def test_camera_smooth_within_shots(tr):
        decls, _ = ctx(tr)
        _raise(camera_smooth_findings(tr, decls), "camera pops inside a shot")
        return {"shots": len(tr.shot_list)}

    def test_shot_subjects_in_frame(tr):
        decls, ms = ctx(tr)
        _raise(frame_findings(decls, ms), "Shot list 'must show' subjects not framed")
        return {d.shot: {a: round(v["share"], 2) for a, v in ms[d.shot]["visible"].items()} for d in decls}

    def test_shot_size_matches_declared(tr):
        decls, ms = ctx(tr)
        _raise(size_findings(decls, ms), "shot size differs from the Shot list")
        return {d.shot: ms[d.shot]["size"]["measured"] for d in decls if ms[d.shot]["size"]}

    def test_shot_angle_matches_declared(tr):
        decls, ms = ctx(tr)
        _raise(angle_findings(decls, ms), "camera angle differs from the Shot list")
        return {d.shot: {"elevation": (ms[d.shot]["elevation"] or {}).get("measured"),
                         "azimuth": (ms[d.shot]["azimuth"] or {}).get("measured")} for d in decls}

    tests = [(test_camera_clear_of_set, "no camera inside a set piece / prop box or below the ground"),
             (test_camera_smooth_within_shots, "no one-frame camera jump inside a shot (declared shake / whip exempt)"),
             (test_shot_subjects_in_frame, "every 'must show' person on screen; the focus subject's head in frame"),
             (test_shot_size_matches_declared, "shot size within one class of the Shot list"),
             (test_shot_angle_matches_declared, "high / low / level and front / side / back as the Shot list says")]
    for fn, doc in tests:
        fn.__doc__ = "[harness/shot contract] " + doc
    return [fn for fn, _ in tests]


def shot_table(tr: Trace, sb: str) -> str:
    """SHOT CHECK block for dry_run: per shot, declared -> measured (✓ / ✗; — = not declared, not checked)."""
    decls = declarations(sb, tr)
    if not decls:
        return ""
    lines = ["SHOT CHECK (the camera is yours; declared -> measured, ✗ = a failing builtin test):"]
    for d in decls:
        m = measure(tr, d)
        s, e, a = m["size"], m["elevation"], m["azimuth"]
        vis = [f"{k}{'(fg)' if k in d.fg else '(part)' if v['kind'] == 'part' else ''} {_pct(v['share'])}"
               f"{'' if v['share'] >= v['min_share'] else ' ✗'}" for k, v in m["visible"].items()]
        if m["head"] is not None:
            vis.append(f"head {_pct(m['head'])}{'' if m['head'] >= HEAD_SHARE else ' ✗'}")
        lines.append("- " + " | ".join([
            f"{d.shot} [{d.t0:g}-{d.t1:g}s] {m['camera']} focus={d.subject or '—'}",
            f"size {s['want']}->{'/'.join(x or '?' for x in s['measured'])} {'✓' if s['ok'] else '✗'}" if s else "size —",
            f"angle {e['want']}->{e['measured']}° {'✓' if e['ok'] else '✗'}" if e else "angle —",
            f"az {a['want']}->{a['measured']}°{_az_note(a)} {'✓' if a['ok'] else '✗'}" if a else "az —",
            "on screen: " + (", ".join(vis) or "—")
            + (f" | staged in front of the lens: {', '.join(sorted(d.fg))} (not the size subject)" if d.fg else "")
        ]))
    lines.append("Place / re-aim cameras with pvgdsl.camhelp (frame / two_shot / over_shoulder take size, azimuth, "
                 "elevation, focal) — the same size ruler these checks use.")
    return "\n".join(lines)
