"""Stage -> control IR, deterministically (the Lite Planner's compiler).

A *stage* (schema "pvg-stage/1") is the Director's staging as data -- cast, set, blocking, props, cameras, shots,
grounding dispositions -- written once instead of re-typed as ~100 Planner tool calls. compile_stage() replays it
through the Planner's own validated tools (agents.planner.PlannerTools), so the IR it produces has exactly the format,
ids and checks of a hand-built plan; router / HY / motion prior / intent coverage read it unchanged.

What the code decides (never an LLM):
  * each blocking segment starts where the actor's previous one ended (cast position / yaw first); a segment gives
    only its end ("to", "yaw") unless it overrides the start ("from") or spells out every key ("path")
  * the root action from the geometry: a free word ("slide back", "crouch lunge") becomes walk / run / turn / hold
    and goes into the segment's body text; a walk that does not move becomes stand, a hold that turns becomes turn
  * speed changes (keys at different speeds, or "ease": in | out | inout) are split into constant-speed segments
    that meet exactly; a strike's beat_s goes to the piece that contains it
  * a camera without a position is seeded with pvgdsl.camhelp from its shot's declaration (subject, size,
    azimuth, elevation, focal) -- a starting point for the Coder ([ir].camera_owner = coder)
  * carries become one attachment list per object; bound grounding intents regenerate their constraints

stage_from_ir() is the inverse (IR -> the most compact stage that compiles back to it): the offline round-trip
test of this compiler over finished runs, and the Lite Planner's view of a legacy plan.
"""
from __future__ import annotations

import copy
import math
from typing import Dict, List, Optional, Tuple

SCHEMA = "pvg-stage/1"
EPS = 1e-6
ACTIONS = ("walk", "run", "turn", "hold", "stand")
RUN_MPS = 2.2                       # a free-word moving segment faster than this is a run
EASE = {"in": lambda u: u * u, "out": lambda u: 1 - (1 - u) ** 2,
        "inout": lambda u: 2 * u * u if u < 0.5 else 1 - 2 * (1 - u) ** 2}
EASE_PIECES = 3
DRIFT_M = 0.15                      # a non-locomotion row moving less than this stays put (set_motion has no valid
                                    # action for 0.02-0.05 m, and a gesture's drift is not a walk)


# ----------------------------------------------------------------------------- small curve helpers
def _f(x) -> float:
    return float(x)


def _p3(p, z: float = 0.0) -> List[float]:
    p = [float(v) for v in p]
    return p + [float(z)] if len(p) == 2 else p[:3]


def _close(a, b, tol=EPS) -> bool:
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_close(x, y, tol) for x, y in zip(a, b))
    return abs(float(a) - float(b)) <= tol


def _is_keys(v) -> bool:
    return isinstance(v, list) and bool(v) and isinstance(v[0], list)


def _lerp_keys(keys: List[list], t: float) -> list:
    """keys [[t, v...], ...] -> value list at t (clamped, linear)."""
    if t <= keys[0][0]:
        return list(keys[0][1:])
    for a, b in zip(keys, keys[1:]):
        if t <= b[0]:
            w = 0.0 if b[0] - a[0] <= 0 else (t - a[0]) / (b[0] - a[0])
            return [x + (y - x) * w for x, y in zip(a[1:], b[1:])]
    return list(keys[-1][1:])


def _slice_keys(keys: List[list], t0: float, t1: float) -> List[list]:
    """The piecewise-linear keys restricted to [t0, t1] (end keys interpolated)."""
    out = [[t0] + _lerp_keys(keys, t0)]
    out += [list(k) for k in keys if t0 + EPS < k[0] < t1 - EPS]
    out.append([t1] + _lerp_keys(keys, t1))
    return out


def _wrap(d: float) -> float:
    return (d + 180.0) % 360.0 - 180.0


def _arc(path: List[list]) -> List[float]:
    arc = [0.0]
    for a, b in zip(path, path[1:]):
        arc.append(arc[-1] + math.dist(a[1:3], b[1:3]))
    return arc


# ----------------------------------------------------------------------------- blocking -> set_motion calls
def resolve_action(word: str, dist: float, dur: float, dyaw: float) -> str:
    """The IR root action for a segment that moves dist metres and turns dyaw degrees in dur seconds."""
    w = (word or "").strip().lower()
    moving, fast = dist >= 0.05, dist / max(dur, EPS) > RUN_MPS
    if w in ("walk", "run"):
        return w if moving else ("turn" if dyaw >= 1.0 else "stand")
    if w in ("hold", "stand", "turn") or w not in ACTIONS:
        if dist > 0.02 and (moving or w not in ("hold", "stand")):
            return "run" if fast else "walk"
        if dist > 0.02:
            return "walk"
        return "turn" if dyaw >= 1.0 else (w if w in ("hold", "stand") else "hold")
    return w


def _speed_breaks(path: List[list], ease: Optional[str]) -> List[Tuple[float, float]]:
    """-> [(t, arc)] where the speed may change (both ends included)."""
    arc = _arc(path)
    t0, t1, L = path[0][0], path[-1][0], arc[-1]
    if ease in EASE and L > 0:
        f = EASE[ease]
        return [(t0 + (t1 - t0) * k / EASE_PIECES, L * f(k / EASE_PIECES)) for k in range(EASE_PIECES + 1)]
    return [(k[0], s) for k, s in zip(path, arc)]


def _retime(path: List[list], breaks: List[Tuple[float, float]]) -> List[list]:
    """Keys along the polyline 'path' timed by the (t, arc) breaks; corners kept (uniform speed between breaks)."""
    arc = _arc(path)

    def at_arc(s):
        for i in range(1, len(arc)):
            if s <= arc[i] + EPS or i == len(arc) - 1:
                span = arc[i] - arc[i - 1]
                w = 0.0 if span <= 0 else min(1.0, max(0.0, (s - arc[i - 1]) / span))
                return [x + (y - x) * w for x, y in zip(path[i - 1][1:], path[i][1:])]
        return list(path[-1][1:])

    def t_of(s):
        for (ta, sa), (tb, sb) in zip(breaks, breaks[1:]):
            if s <= sb + EPS:
                return ta if sb - sa <= 0 else ta + (tb - ta) * (s - sa) / (sb - sa)
        return breaks[-1][0]

    if breaks == [(k[0], s) for k, s in zip(path, arc)]:
        return [list(k) for k in path]
    pts = {round(t, 9): [t] + at_arc(s) for t, s in breaks}
    for s in arc[1:-1]:
        t = t_of(s)
        pts.setdefault(round(t, 9), [t] + at_arc(s))
    return [pts[k] for k in sorted(pts)]


def _uniform(keys: List[list], fps: float) -> bool:
    """set_motion's own test: every key within 1 frame of a uniform pace along the keys."""
    arc = _arc(keys)
    t0, t1, L = keys[0][0], keys[-1][0], arc[-1]
    if L <= 0 or t1 <= t0:
        return True
    return max(abs(a / L - (k[0] - t0) / (t1 - t0)) for a, k in zip(arc, keys)) * (t1 - t0) * fps <= 1.0


def _speed_windows(keys: List[list], fps: float) -> List[Tuple[float, float]]:
    """Greedy split of the keys into windows that each pass the uniform-pace test."""
    out, start = [], 0
    for j in range(2, len(keys)):
        if not _uniform(keys[start:j + 1], fps):
            out.append((keys[start][0], keys[j - 1][0]))
            start = j - 1
    out.append((keys[start][0], keys[-1][0]))
    return out


def motion_calls(stage: dict, fps: float, notes: Optional[List[str]] = None) -> Tuple[List[dict], Dict[str, dict]]:
    """blocking -> ([PlannerTools.set_motion kwargs], per-actor {"path": keys, "yaw": keys} tracks)."""
    notes = notes if notes is not None else []
    state = {c["id"]: {"pos": _p3(c.get("pos", [0, 0, 0])), "yaw": _f(c.get("yaw", 0.0))} for c in stage.get("cast", [])}
    tracks: Dict[str, dict] = {}
    calls: List[dict] = []
    by_actor: Dict[str, List[dict]] = {}
    for seg in stage.get("blocking", []):
        by_actor.setdefault(seg["actor"], []).append(seg)
    for actor, segs in by_actor.items():
        st = state.setdefault(actor, {"pos": [0.0, 0.0, 0.0], "yaw": 0.0})
        tr = tracks.setdefault(actor, {"path": [], "yaw": []})
        for k, seg in enumerate(sorted(segs, key=lambda s: _f(s["t0"]))):
            t0, t1 = _f(seg["t0"]), _f(seg["t1"])
            sid = seg.get("id") or f"{actor}_{k + 1:02d}"
            frm = seg.get("from") or {}
            p0 = _p3(frm["pos"], st["pos"][2]) if frm.get("pos") is not None else list(st["pos"])
            y0 = _f(frm["yaw"]) if frm.get("yaw") is not None else st["yaw"]
            if _is_keys(seg.get("path")):
                path = [[_f(r[0])] + _p3(r[1:], p0[2]) for r in seg["path"]]
            else:
                via = [[_f(r[0])] + _p3(r[1:], p0[2]) for r in (seg.get("via") or [])]
                end = _p3(seg["to"], p0[2]) if seg.get("to") is not None else list(p0)
                path = [[t0] + p0] + via + [[t1] + end]
            dist = _arc(path)[-1]
            wl = (seg.get("action") or "").strip().lower()
            lim = 0.0501 if wl in ("walk", "run") else (0.0 if wl == "turn" else DRIFT_M)
            if 0.02 < dist < lim and not _is_keys(seg.get("path")):
                notes.append(f"{sid}: {dist:.2f} m root drift dropped (a {wl or 'hold'} row stays in place)")
                path, dist = [[t0] + p0, [t1] + p0], 0.0
            yv = seg.get("yaw")
            if _is_keys(yv):
                yaw = [[_f(r[0]), _f(r[1])] for r in yv]
            elif yv is None and dist >= 0.05:          # no heading given: face the way the root travels
                h = math.degrees(math.atan2(path[-1][2] - path[0][2], path[-1][1] - path[0][1]))
                h = y0 + _wrap(h - y0)
                tau = min(0.5, 0.25 * (t1 - t0))
                yaw = [[t0, y0], [t1, y0]] if abs(h - y0) < 1.0 else [[t0, y0], [t0 + tau, h], [t1, h]]
            elif yv is None:
                yaw = [[t0, y0], [t1, y0]]
            else:
                y1 = _f(yv)
                if (seg.get("action") or "").lower() != "turn" and abs(y1 - y0) > 180.0:
                    y1 = y0 + _wrap(y1 - y0)            # a walk / hold does not spin: shortest way round
                yaw = [[t0, y0], [t1, y1]]
            dyaw = max(r[1] for r in yaw) - min(r[1] for r in yaw)
            word = (seg.get("action") or "").strip()
            action = resolve_action(word, dist, t1 - t0, dyaw)
            body = (seg.get("body") or "").strip()
            if word and word.lower() not in ACTIONS and word.lower() not in body.lower():
                body = f"{word}: {body}" if body else word
            if action in ("walk", "run"):
                keys = _retime(path, _speed_breaks(path, seg.get("ease")))
                windows = _speed_windows(keys, fps)
            else:
                keys, windows = path, [(t0, t1)]
            beat, beat_done = seg.get("beat_s"), False
            for j, (a, b) in enumerate(windows):
                pk = _slice_keys(keys, a, b) if len(windows) > 1 else keys
                yk = _slice_keys(yaw, a, b) if len(windows) > 1 else yaw
                moved = len(pk) > 2 or not _close(pk[0][1:], pk[-1][1:])
                turned = not all(_close(r[1], yk[0][1]) for r in yk)
                piece_action = action
                if len(windows) > 1:
                    piece_action = resolve_action(action, _arc(pk)[-1], b - a, max(r[1] for r in yk) - min(r[1] for r in yk))
                call = {"motion_id": sid if len(windows) == 1 else f"{sid}_{j + 1}", "actor_id": actor, "t0": a,
                        "t1": b, "action": piece_action, "path": pk if moved else list(pk[0][1:]),
                        "yaw": yk if turned else [yk[0][1]], "intent": body}
                if beat is not None and not beat_done and a - EPS <= _f(beat) <= b + EPS:
                    call["beat_s"], beat_done = min(max(_f(beat), a), b), True
                if seg.get("speed") and len(windows) == 1:
                    lo, hi = (list(seg["speed"]) + [None, None])[:2]
                    call["speed_min"], call["speed_max"] = lo, hi
                calls.append(call)
            if len(windows) > 1:
                notes.append(f"{sid}: split into {len(windows)} constant-speed segments"
                             + (" (declared speed range dropped)" if seg.get("speed") else ""))
            st["pos"], st["yaw"] = list(path[-1][1:]), yaw[-1][1]
            tr["path"] += keys
            tr["yaw"] += yaw
    return calls, tracks


# ----------------------------------------------------------------------------- camera seeds
def _actor_at(stage: dict, tracks: Dict[str, dict], actor: str, t: float) -> Tuple[List[float], float, float]:
    c = next((c for c in stage.get("cast", []) if c["id"] == actor), None)
    if c is None:
        raise KeyError(f"shot subject {actor!r} is not in the cast")
    tr = tracks.get(actor) or {}
    pos = _lerp_keys(sorted(tr["path"]), t) if tr.get("path") else _p3(c.get("pos", [0, 0, 0]))
    yaw = _lerp_keys(sorted(tr["yaw"]), t)[0] if tr.get("yaw") else _f(c.get("yaw", 0.0))
    return pos, yaw, _f(c.get("height") or 1.75)


def _aim_at(stage: dict, tracks: Dict[str, dict], eid: str, t: float) -> List[float]:
    """An entity id as an aim point: a person's chest (0.75 x height) where it is at t, a set piece's centre."""
    if any(c["id"] == eid for c in stage.get("cast", [])):
        pos, _, h = _actor_at(stage, tracks, eid, t)
        return [round(pos[0], 3), round(pos[1], 3), round(0.75 * h, 3)]
    e = next((e for e in stage.get("set", []) if e.get("id") == eid), None)
    if e is None:
        raise KeyError(f"{eid!r} is neither a cast nor a set id")
    p = _p3(e.get("pos", [0, 0, 0]))
    return [p[0], p[1], p[2] + 0.5 * _f((e.get("size") or [0, 0, 0])[2])]


def _seed_camera(stage: dict, cam: dict, tracks: Dict[str, dict]) -> Tuple[list, list, str]:
    """Position / look_at for a camera the stage leaves unplaced, from the first shot that uses it."""
    from ..render.scene_dsl.pvgdsl import camhelp

    shot = next((s for s in stage.get("shots", []) if s.get("camera") == cam["id"]), None)
    if shot is None:
        raise ValueError(f"camera {cam['id']} has no position and no shot to seed it from")
    subj = shot.get("subject") or next(iter(shot.get("must_show") or []), None)
    t = (_f(shot["t0"]) + _f(shot["t1"])) / 2
    pos, yaw, h = _actor_at(stage, tracks, subj, t)
    focal = cam.get("focal_mm", 35.0)
    focal = _f(focal[0][1] if _is_keys(focal) else (focal[0] if isinstance(focal, list) else focal))
    size = shot.get("size") or "MS"
    p, look, _ = camhelp.frame(pos, size=size, azimuth=_f(shot.get("azimuth", 0.0)),
                               elevation=_f(shot.get("elevation", 0.0)), focal=focal, height=h, subject_yaw=yaw)
    look = [round(v, 3) for v in look]
    c0, c1 = _f(cam["t0"]), _f(cam["t1"])
    track = [(tk, _actor_at(stage, tracks, subj, tk)[0]) for tk in
             [c0 + (c1 - c0) * k / max(1, round((c1 - c0) / 0.5)) for k in range(max(1, round((c1 - c0) / 0.5)) + 1)]]
    if max(math.dist(q[:2], pos[:2]) for _, q in track) > 0.3:      # a moving subject: pan with it
        off = [lv - pv for lv, pv in zip(look, pos)]
        look = [[round(tk, 6)] + [round(q[i] + off[i], 3) for i in range(3)] for tk, q in track]
    return [round(v, 3) for v in p], look, \
        (f"{cam['id']} seeded by camhelp.frame({subj}, {size}, az {shot.get('azimuth', 0)}, "
         f"el {shot.get('elevation', 0)}, {focal:g} mm) at t={t:g}")


# ----------------------------------------------------------------------------- normalize (Director form -> compile form)
def _num(v) -> Optional[float]:
    """35 / "35" / "f/4" / "1/50s"-free numbers -> float; "-" / "" / None -> None."""
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    import re

    m = re.search(r"-?\d+(?:\.\d+)?", str(v))
    return float(m.group(0)) if m else None


def _focal_keys(f, t0: float, t1: float) -> Optional[List[list]]:
    """A zoom in any written form -> keys [[t, mm], ...] spanning exactly [t0, t1]; None for a constant focal.
    [24, 35] = a zoom over the shot; keys may start / end inside the shot (the focal holds outside them)."""
    if _is_keys(f):
        keys = sorted([[min(max(_f(k[0]), t0), t1), _num(k[1])] for k in f if len(k) >= 2 and _num(k[1])],
                      key=lambda k: k[0])
    elif isinstance(f, list) and len(f) >= 2 and all(_num(x) for x in f):
        keys = [[t0, _num(f[0])], [t1, _num(f[-1])]]
    else:
        return None
    if not keys:
        return None
    if keys[0][0] > t0 + 1e-9:
        keys.insert(0, [t0, keys[0][1]])
    if keys[-1][0] < t1 - 1e-9:
        keys.append([t1, keys[-1][1]])
    out = []
    for k in keys:                       # drop duplicate times (keep the later value)
        if out and abs(out[-1][0] - k[0]) < 1e-9:
            out[-1] = k
        else:
            out.append(k)
    return out if len(out) >= 2 else None


def _shot_focals(shots: List[dict]) -> None:
    """In place: zoom cells to keys; a shot that "continues" the previous one starts at the previous shot's END focal
    and reaches its own focal within 0.5 s (a different constant focal at the boundary is a punch-in cut - 2gju,
    2026-11-01: a written one-take with 24 / 35 / 35 / 20 mm windows jumped at every boundary). Idempotent."""
    prev_end = None
    for s in sorted(shots, key=lambda x: _f(x.get("t0", 0))):
        t0, t1 = _f(s["t0"]), _f(s["t1"])
        f = s.get("focal_mm")
        keys = _focal_keys(f, t0, t1)
        if keys:
            s["focal_mm"] = keys
        start = keys[0][1] if keys else _num(f[0] if isinstance(f, list) and f else f)
        if s.get("continues") and prev_end is not None and start is not None and abs(start - prev_end) > 0.5:
            if keys:
                s["focal_mm"] = [[t0, prev_end]] + [k for k in keys if k[0] > t0 + 1e-9]
            else:
                tz = min(t1, t0 + min(0.5, (t1 - t0) / 2))
                s["focal_mm"] = [[t0, prev_end], [tz, start]] + ([[t1, start]] if t1 - tz > 1e-9 else [])
            s.setdefault("move", "")
            if "zoom" not in str(s["move"]):
                s["move"] = (f"zoom {prev_end:g}->{start:g} mm over the first {min(0.5, (t1 - t0) / 2):g} s; "
                             + str(s["move"])).rstrip("; ")
        f = s.get("focal_mm")
        prev_end = f[-1][1] if _is_keys(f) else (start if start is not None else prev_end)


def _start_at(v, p, t0: float, t1: float):
    """A camera curve (const [x, y, z] or keys [[t, x, y, z], ...]) that starts exactly at p (the previous shot's end):
    a constant becomes a glide from p to it over the shot; keys get p as their first key."""
    if v is None or p is None:
        return v
    if _is_keys(v):
        if math.dist(v[0][1:4], p) <= 0.05:
            return v
        rest = [k for k in v if k[0] > t0 + 1e-9]
        return [[t0] + list(p)] + (rest or [[t1] + list(v[-1][1:4])])
    if math.dist(v, p) <= 0.05:
        return v
    return [[t0] + list(p), [t1] + list(v)]


def _end_of(v):
    return None if v is None else (list(v[-1][1:4]) if _is_keys(v) else list(v))


def shot_cameras(stage: dict) -> List[dict]:
    """One camera per Shot list camera id, over the union of its shots, from the shots' camera fields
    (position / look_at may be absent: compile seeds them with camhelp from the shot's declaration)."""
    cams: Dict[str, dict] = {}
    for s in stage.get("shots", []):
        cid = s.get("camera") or f"cam_{s['id']}"
        c = cams.get(cid)
        if c is None:
            c = cams[cid] = {"id": cid, "t0": _f(s["t0"]), "t1": _f(s["t1"])}
            for k in ("position", "look_at", "roll", "smooth"):
                if s.get(k) is not None:
                    c[k] = copy.deepcopy(s[k])
            f = s.get("focal_mm")
            c["focal_mm"] = f if _is_keys(f) else [_num(f[0] if isinstance(f, list) else f) or 35.0]
            if _num(s.get("fstop")):
                c["fstop"] = _num(s.get("fstop"))
        else:
            c["t0"], c["t1"] = min(c["t0"], _f(s["t0"])), max(c["t1"], _f(s["t1"]))
    for c in cams.values():              # a zoom of the first shot holds over the camera's other shots
        if _is_keys(c["focal_mm"]):
            c["focal_mm"] = _focal_keys(c["focal_mm"], c["t0"], c["t1"]) or c["focal_mm"]
    return list(cams.values())


def normalize(stage: dict) -> dict:
    """The Director's stage in compile form (a copy): every blocking row has an id ("<actor>_<NN>" in time order per
    actor, as motion_calls names them), every shot a camera id, and cameras come from the shots when the stage
    lists none. Idempotent."""
    st = copy.deepcopy(stage)
    st.setdefault("schema", SCHEMA)
    per: Dict[str, List[dict]] = {}
    for seg in st.get("blocking", []):
        per.setdefault(seg.get("actor"), []).append(seg)
    for actor, segs in per.items():
        for k, seg in enumerate(sorted(segs, key=lambda x: _f(x.get("t0", 0)))):
            seg.setdefault("id", f"{actor}_{k + 1:02d}")
    for s in st.get("shots", []):
        s.setdefault("camera", f"cam_{s.get('id')}")
    _shot_focals(st.get("shots", []))
    if not st.get("cameras"):
        st["cameras"] = shot_cameras(st)
    return st


# ----------------------------------------------------------------------------- compile
def _ok(res: str) -> bool:
    return res.startswith("ok") or res.startswith("recorded")


def compile_stage(stage: dict, tools) -> dict:
    """Replay 'stage' through 'tools' (a PlannerTools on an EMPTY plan). -> report
    {"ok", "errors": [[op, id, message]], "notes": [...], "ops": n, "check": check_plan text}."""
    errors: List[list] = []
    notes: List[str] = []
    ops = 0

    def run(op, oid, fn, *a, **kw):
        nonlocal ops
        ops += 1
        try:
            res = str(fn(*a, **kw))
        except Exception as e:  # noqa: BLE001 — a malformed stage row is an error row, never a crash
            res = f"ERROR: {type(e).__name__}: {e}"
        if not _ok(res):
            errors.append([op, str(oid), res[:600]])
        return res

    def done(check=""):
        return {"ok": not errors and check.startswith("PLAN GATE PASS"), "errors": errors, "notes": notes,
                "ops": ops, "check": check}

    if stage.get("schema", SCHEMA) != SCHEMA:
        errors.append(["schema", "", f"unknown stage schema {stage.get('schema')!r} (expected {SCHEMA})"])
        return done()
    try:
        stage = normalize(stage)
    except (KeyError, TypeError, ValueError, IndexError) as e:
        errors.append(["stage", "", f"ERROR: malformed stage: {type(e).__name__}: {e}"])
        return done()
    if tools.ir_tools is None:
        dur = stage.get("duration") or max((_f(s["t1"]) for s in stage.get("shots", [])), default=0.0)
        if not dur:
            errors.append(["timeline", "", "no target length, no stage duration and no shots"])
            return done()
        run("set_timeline", "", tools.set_timeline, _f(dur))
        if tools.ir_tools is None:
            return done()
    elif tools.ir_tools.ir.entities or tools.ir_tools.ir.motions or tools.ir_tools.ir.shots:
        errors.append(["timeline", "", "compile_stage needs an empty plan"])
        return done()
    elif stage.get("duration") and abs(_f(stage["duration"]) - tools.ir_tools.ir.world_duration) > 1e-3:
        notes.append(f"stage duration {stage['duration']} s ignored: the harness fixes "
                     f"{tools.ir_tools.ir.world_duration:g} s")
    fps = tools.ir_tools.ir.fps
    for c in stage.get("cast", []):
        run("add_entity", c.get("id"), tools.add_entity, c["id"], "person", _p3(c.get("pos", [0, 0, 0])),
            _f(c.get("yaw", 0.0)), _f(c.get("height") or 0.0), None, c.get("note") or c.get("name") or "")
    for e in stage.get("set", []):
        run("add_entity", e.get("id"), tools.add_entity, e["id"], e.get("category", "prop"),
            _p3(e.get("pos", [0, 0, 0])), _f(e.get("yaw", 0.0)), 0.0, e.get("size"), e.get("note", ""))
    try:
        calls, tracks = motion_calls(stage, fps, notes)
    except (KeyError, TypeError, ValueError, IndexError) as e:
        errors.append(["blocking", "", f"ERROR: malformed blocking: {type(e).__name__}: {e}"])
        calls, tracks = [], {}
    for c in calls:
        run("set_motion", c["motion_id"], tools.set_motion, **c)
    for o in stage.get("object_paths", []):
        run("set_object_path", o.get("id"), tools.set_object_path, o["id"], o["path"], o.get("yaw"))
    carries: Dict[str, List[dict]] = {}
    for c in stage.get("carry", []):
        try:
            t1 = c.get("t1")
            carries.setdefault(c["object"], []).append(
                {"to": f"{c['actor']}.{c.get('joint', 'r_hand')}",
                 "interval": [_f(c["t0"]), None if t1 is None or _f(t1) < 0 else _f(t1)],
                 "offset": [float(v) for v in c.get("offset", [0.0, 0.0, 0.0])], "after": c.get("after", "track")})
        except (KeyError, TypeError, ValueError) as e:
            errors.append(["carry", str(c.get("object")), f"ERROR: malformed carry: {e}"])
    for obj, att in carries.items():
        run("carry", obj, tools._call, "set_attachment", obj, sorted(att, key=lambda a: a["interval"][0]))
    shots_sorted = sorted(stage.get("shots", []), key=lambda s: _f(s["t0"]))
    first_shot = {}
    for s in shots_sorted:
        first_shot.setdefault(s["camera"], s)
    prev_cam = {s["camera"]: shots_sorted[i - 1]["camera"] for i, s in enumerate(shots_sorted)
                if i and s.get("continues") and first_shot.get(s["camera"]) is s}
    cam_end: Dict[str, tuple] = {}
    for cam in stage.get("cameras", []):
        cam = dict(cam)
        if isinstance(cam.get("look_at"), str):          # "look_at": "A1" -> where A1 is, mid camera window
            try:
                cam["look_at"] = _aim_at(stage, tracks, cam["look_at"], (_f(cam["t0"]) + _f(cam["t1"])) / 2)
                notes.append(f"{cam['id']} aims at {cam['look_at']}")
            except KeyError as e:
                errors.append(["set_camera", str(cam.get("id")), f"ERROR: look_at {e}"])
                continue
        if cam.get("position") is None or cam.get("look_at") is None:
            try:
                pos, look, why = _seed_camera(stage, cam, tracks)
            except (KeyError, ValueError, TypeError) as e:
                errors.append(["set_camera", str(cam.get("id")), f"ERROR: cannot seed: {e}"])
                continue
            cam.setdefault("position", pos)
            cam.setdefault("look_at", look)
            if cam["position"] is None:
                cam["position"] = pos
            if cam["look_at"] is None:
                cam["look_at"] = look
            notes.append(why)
        pc = prev_cam.get(cam.get("id"))
        if pc in cam_end:              # "continues": no cut - the take starts where the previous shot's camera ends
            pos0, look0 = cam_end[pc]
            cam["position"] = _start_at(cam["position"], pos0, _f(cam["t0"]), _f(cam["t1"]))
            cam["look_at"] = _start_at(cam["look_at"], look0, _f(cam["t0"]), _f(cam["t1"]))
            notes.append(f"{cam['id']} continues {pc} (no cut): starts at its last position {pos0} / aim {look0}")
        cam_end[cam.get("id")] = (_end_of(cam.get("position")), _end_of(cam.get("look_at")))
        run("set_camera", cam.get("id"), tools.set_camera, cam["id"], _f(cam["t0"]), _f(cam["t1"]), cam["position"],
            cam["look_at"], cam.get("focal_mm", [35.0]), bool(cam.get("smooth")), cam.get("fstop"), cam.get("roll"))
    for s in stage.get("shots", []):
        run("add_shot", s.get("id"), tools.add_shot, s["id"], _f(s["t0"]), _f(s["t1"]), s["camera"],
            list(s.get("must_show") or []))
    for c in stage.get("constraints", []):
        run("add_constraint", c.get("id"), tools.add_constraint, c["id"], c["kind"], c["params"], _f(c["t0"]),
            _f(c["t1"]))
    if stage.get("world_state"):
        run("world_state", "", tools._put_ws, copy.deepcopy(stage["world_state"]))
        tools.ws_on = True
    else:
        note = tools.preload_world_state()
        if note:
            tools.ws_on = True
            notes.append(note.split(". Validate")[0])
    for b in stage.get("intent_bindings", []):
        if tools.intent_doc:
            run("bind_intent", b.get("intent_id"), tools.bind_intent, b["intent_id"], b["target"],
                _f(b.get("theta_deg", 0.0)), b.get("translation"))
    g = stage.get("grounding") or {}
    if tools.binder:
        for fm in g.get("frame_maps", []):
            run("set_frame_map", fm.get("picture_n"), tools.set_frame_map, int(fm["picture_n"]), fm["kind"],
                _f(fm.get("theta_deg", 0.0)), fm.get("translation"), fm.get("scale"))
        for sym, iid in (g.get("symbols") or {}).items():
            run("bind_symbol", sym, tools.bind_symbol, sym, iid)
        for iid, d in (g.get("intents") or {}).items():
            if d.get("disposition") == "bound":
                run("bind_grounding_intent", iid, tools.bind_grounding_intent, iid, d.get("t0"), d.get("t1"),
                    d.get("targets"))
            else:
                run("declare_intent", iid, tools.declare_intent, iid, d.get("disposition", ""), d.get("note", ""),
                    d.get("applies_to"), d.get("covered_by"), d.get("unobservable"))
    elif g:
        notes.append("stage grounding ignored: this run has no valid grounding document")
    for a in stage.get("assumptions", []):
        run("note_assumption", a.get("topic"), tools.note_assumption, a["topic"], str(a["value"]),
            a.get("source", "planner_assumption"))
    if tools.intent_doc:
        for iid, why in (stage.get("intent_unplannable") or {}).items():
            run("report_intent_unplannable", iid, tools.report_intent_unplannable, iid, why)
    for x in stage.get("intended", []):
        run("declare_intended", x.get("finding"), tools.declare_intended, x["finding"], x["reason"])
    return done(tools.check_plan())


# ----------------------------------------------------------------------------- inverse: IR -> stage
def _kv(curve: dict) -> List[list]:
    return [[k["t"]] + (list(k["value"]) if isinstance(k["value"], list) else [k["value"]]) for k in curve["keys"]]


def _const_or_keys(curve: dict):
    ks = _kv(curve)
    if len(ks) == 2 and _close(ks[0][1:], ks[1][1:]) and curve.get("interpolation", "linear") == "linear":
        return list(ks[0][1:])
    return ks


def stage_from_ir(ir: dict) -> dict:
    """The most compact stage that compile_stage() turns back into 'ir' (ids, keys, attachments, cameras, shots,
    hand-written constraints, grounding dispositions, assumptions)."""
    st: dict = {"schema": SCHEMA, "duration": ir["world_duration"], "cast": [], "set": [], "blocking": [],
                "object_paths": [], "carry": [], "cameras": [], "shots": [], "constraints": []}
    state: Dict[str, dict] = {}
    for e in ir.get("entities", []):
        it = e["initial_transform"]
        row = {"id": e["id"], "pos": list(it["position"]), "yaw": it.get("orientation", 0.0)}
        if e["category"] == "person":
            row["height"] = e.get("height")
            st["cast"].append(row)
            state[e["id"]] = {"pos": _p3(it["position"]), "yaw": float(it.get("orientation", 0.0))}
        else:
            row["category"] = e["category"]
            if e.get("size"):
                row["size"] = list(e["size"])
            st["set"].append(row)
        if e.get("note"):
            row["note"] = e["note"]
        if e.get("transform"):
            tf = e["transform"]
            ori = tf.get("orientation", 0.0)
            st["object_paths"].append({"id": e["id"], "path": _kv(tf["position"]),
                                       "yaw": _kv(ori) if isinstance(ori, dict) else [ori]})
        for a in e.get("attachment") or []:
            actor, joint = a["to"].split(".", 1)
            row = {"object": e["id"], "actor": actor, "joint": joint, "t0": a["interval"][0],
                   "t1": -1 if a["interval"][1] is None else a["interval"][1]}
            if any(abs(v) > 0 for v in a.get("offset") or []):
                row["offset"] = list(a["offset"])
            if a.get("after", "track") != "track":
                row["after"] = a["after"]
            st["carry"].append(row)
    for m in sorted(ir.get("motions", []), key=lambda m: (m["actor_id"], m["interval"][0])):
        s = state.setdefault(m["actor_id"], {"pos": [0.0, 0.0, 0.0], "yaw": 0.0})
        t0, t1 = m["interval"]
        P, Y = _kv(m["root_path"]), _kv(m["root_orientation"])
        row = {"id": m["id"], "actor": m["actor_id"], "t0": t0, "t1": t1, "action": m["action"]}
        frm = {}
        if not _close(P[0][1:], s["pos"]):
            frm["pos"] = P[0][1:]
        if not _close(Y[0][1], s["yaw"]):
            frm["yaw"] = Y[0][1]
        if frm:
            row["from"] = frm
        if len(P) != 2:
            row["path"] = P
        elif not _close(P[0][1:], P[1][1:]):
            row["to"] = P[1][1:]
        if len(Y) == 2 and (m["action"] == "turn" or abs(Y[1][1] - Y[0][1]) <= 180.0):
            row["yaw"] = Y[1][1]
        else:
            row["yaw"] = Y
        if m.get("intent"):
            row["body"] = m["intent"]
        if m.get("beat_s") is not None:
            row["beat_s"] = m["beat_s"]
        sr = m.get("speed_range")
        if sr:
            row["speed"] = [sr.get("min"), sr.get("max")]
        st["blocking"].append(row)
        s["pos"], s["yaw"] = P[-1][1:], Y[-1][1]
    for c in ir.get("cameras", []):
        ext, intr = c["extrinsics"], c["intrinsics"]
        smooth = ext["position"].get("interpolation") == "smoothstep"
        conv = _kv if smooth else _const_or_keys
        row = {"id": c["id"], "t0": c["interval"][0], "t1": c["interval"][1], "position": conv(ext["position"]),
               "look_at": conv(ext["look_at"]), "focal_mm": _const_or_keys(intr["focal"])}
        if smooth:
            row["smooth"] = True
        if ext.get("roll"):
            row["roll"] = conv(ext["roll"])
        if (c.get("optics") or {}).get("fstop"):
            row["fstop"] = c["optics"]["fstop"]
        st["cameras"].append(row)
    for s in ir.get("shots", []):
        st["shots"].append({"id": s["id"], "t0": s["output_interval"][0], "t1": s["output_interval"][1],
                            "camera": s["camera_id"], "must_show": list(s.get("visible_entities") or [])})
    for c in ir.get("constraints", []):
        if c.get("source_intent"):
            continue                     # regenerated by the grounding binding
        st["constraints"].append({"id": c["id"], "kind": c["predicate"], "params": c["params"],
                                  "t0": c["interval"][0], "t1": c["interval"][1]})
    if ir.get("world_state"):
        st["world_state"] = copy.deepcopy(ir["world_state"])
    prov = ir.get("provenance") or {}
    rg = prov.get("reference_grounding") or {}
    if rg:
        st["grounding"] = grounding_from_state(rg)
    if prov.get("assumptions"):
        st["assumptions"] = copy.deepcopy(prov["assumptions"])
    if prov.get("kinematics_intended"):
        st["intended"] = copy.deepcopy(prov["kinematics_intended"])
    return st


def _frame_map_row(n, fm: dict) -> dict:
    """Binder frame map -> stage row. The binder keeps translation_m / scale_m: filtering on "translation" /
    "scale" dropped the Planner's translation on every capture -> recompile (it came back as [0, 0, 0]). A fitted
    translation is left out, so the next compile fits it again; scale is fixed by the grounding anyway."""
    row = {"picture_n": int(n), "kind": fm.get("kind"), "theta_deg": fm.get("theta_deg", 0.0)}
    if not fm.get("translation_auto"):
        tr = fm.get("translation_m", fm.get("translation"))
        if tr is not None:
            row["translation"] = list(tr)
    return row


def grounding_from_state(rg: dict) -> dict:
    """GroundingBinder.state() (IR provenance.reference_grounding) -> the stage's "grounding" block."""
    intents = {}
    for iid, d in (rg.get("dispositions") or {}).items():
        row = {"disposition": d.get("disposition")}
        if d.get("disposition") == "bound":
            if d.get("window_by") == "planner" and d.get("window"):
                row["t0"], row["t1"] = d["window"]
            if d.get("targets") is not None:
                row["targets"] = d["targets"]
        else:
            for k in ("note", "applies_to", "covered_by", "unobservable"):
                if d.get(k):
                    row[k] = d[k]
        intents[iid] = row
    fms = [_frame_map_row(n, fm) for n, fm in (rg.get("frame_maps") or {}).items()]
    return {"frame_maps": fms, "symbols": dict(rg.get("symbols") or {}), "intents": intents}
