"""Measured facts of a delivered white-model take, for the PE fixer (06_pe/facts.json).

Everything here is read from the run's own artifacts (final/trace.json, 01_ir/control_ir.json, final/cast.json,
final/review.json, inputs/source.json) - never from task_caption. Per shot: exact cut times, camera angle /
movement / shot size, and per person whether they are in frame, where on screen, which way they face the camera and
what they do (planned motions + body events measured on the trace).

A [Shot k] here is one uninterrupted camera take: the trace's shot WINDOWS are merged wherever the camera simply carries
on across the window boundary (checks.camera.boundary_jump). Writing every window as its own shot told the video model
to cut where the white model does not ("通过硬切进入…", 13 of 34 one-take briefs split into 3-7 cut shots, 2026-11-01).
A merged shot lists its windows as "segments" (the camera move of each part, in order).
"""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

ANGLE_DOWN_DEG = -12.0     # camera pitch below this: 俯视; above +10: 仰视
HIGH_DOWN_DEG = -45.0      # below this: 高空俯拍 / 顶视
MOVE_M = 0.3               # camera translation (m) that counts as a move
TURN_DEG = 6.0             # camera pan / tilt that counts
ORBIT_DEG = 25.0           # swept horizontal angle around the subject that counts as 环绕
VISIBLE_MIN = 0.25         # share of a shot's frames with the person's body centre on screen = "appears in" it


def ts(t: float) -> str:
    """00:06.917"""
    t = max(0.0, float(t))
    m = int(t // 60)
    return f"{m:02d}:{t - 60 * m:06.3f}"


def _load(p: Path):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return None


def _angle_label(tilt: float) -> str:
    if tilt <= HIGH_DOWN_DEG:
        return "高空俯视"
    if tilt <= ANGLE_DOWN_DEG:
        return "俯视"
    if tilt >= 10.0:
        return "仰视"
    return "平视"


def _camera_motion(tr, cam: str, t0: float, t1: float, subject: Optional[str]) -> dict:
    from ..checks.camera import orbit_angle

    a, b = t0, max(t0, t1 - 1.0 / tr.fps)
    p0, p1 = tr.cam_pos(cam, a), tr.cam_pos(cam, b)
    h0, k0 = tr.cam_heading_tilt(cam, a)
    h1, k1 = tr.cam_heading_tilt(cam, b)
    M = tr.cam_matrix(cam, a)
    R = M[:3, :3]
    d = R.T @ (p1 - p0)                       # camera frame: +x right, +y up, -z forward
    fwd, right, up = -float(d[2]), float(d[0]), float(d[1])
    dh = (h1 - h0 + 180.0) % 360.0 - 180.0
    moves = []
    if subject:
        try:
            orb = orbit_angle(tr, cam, f"{subject}.root", a, b)
        except Exception:  # noqa: BLE001
            orb = 0.0
        if abs(orb) >= ORBIT_DEG:
            moves.append(f"{'逆' if orb > 0 else '顺'}时针环绕 {abs(orb):.0f}°")
    else:
        orb = 0.0
    if not any("环绕" in m for m in moves):
        if fwd >= MOVE_M:
            moves.append(f"前推 {fwd:.1f} m")
        elif fwd <= -MOVE_M:
            moves.append(f"后拉 {-fwd:.1f} m")
        if right >= MOVE_M:
            moves.append(f"右移 {right:.1f} m")
        elif right <= -MOVE_M:
            moves.append(f"左移 {-right:.1f} m")
        if dh >= TURN_DEG:
            moves.append(f"左摇 {dh:.0f}°")
        elif dh <= -TURN_DEG:
            moves.append(f"右摇 {-dh:.0f}°")
    if up >= MOVE_M:
        moves.append(f"上升 {up:.1f} m")
    elif up <= -MOVE_M:
        moves.append(f"下降 {-up:.1f} m")
    if k1 - k0 >= TURN_DEG:
        moves.append(f"上仰 {k1 - k0:.0f}°")
    elif k1 - k0 <= -TURN_DEG:
        moves.append(f"下俯 {k0 - k1:.0f}°")
    l0, l1 = tr.lens(cam, a), tr.lens(cam, b)
    if abs(l1 - l0) >= 3:
        moves.append(f"变焦 {l0:.0f}→{l1:.0f} mm")
    return {"moves": moves or ["固定"], "pitch_deg": [round(k0, 1), round(k1, 1)], "orbit_deg": round(orb, 1),
            "angle": _angle_label((k0 + k1) / 2), "lens_mm": [round(l0, 1), round(l1, 1)]}


def _merge_camera(segs: List[dict]) -> dict:
    """The camera row of a take from its windows' rows: moves in order, pitch / lens from the first to the last frame."""
    if len(segs) == 1:
        c = dict(segs[0])
        for k in ("window", "t0", "t1", "t0_ts", "t1_ts"):
            c.pop(k)
        return c
    moves = [m for s in segs for m in s["moves"] if m != "固定"] or ["固定"]
    sizes = [s["size"] for s in segs if s.get("size")]
    sizes = [x for i, x in enumerate(sizes) if i == 0 or x != sizes[i - 1]]
    pitch = [segs[0]["pitch_deg"][0], segs[-1]["pitch_deg"][1]]
    mean = sum(sum(s["pitch_deg"]) / 2 * (s["t1"] - s["t0"]) for s in segs) / max(sum(s["t1"] - s["t0"] for s in segs), 1e-6)
    return {"size": "→".join(sizes) or None, "moves": moves, "pitch_deg": pitch,
            "orbit_deg": round(sum(s.get("orbit_deg") or 0.0 for s in segs), 1), "angle": _angle_label(mean),
            "lens_mm": [segs[0]["lens_mm"][0], segs[-1]["lens_mm"][1]]}


def _person_in_shot(tr, cam, actor: str, frames: List[int]) -> dict:
    """cam: one camera for every frame, or a {frame: camera} map (a merged take spans several windows)."""
    vis, xs, ys, faces = 0, [], [], []
    for f in frames:
        c = cam.get(f) if isinstance(cam, dict) else cam
        if c is None:
            continue
        cam_f = c
        t = f / tr.fps
        try:
            x, y, dep = tr.project(cam_f, tr.point(f"{actor}.root", t) + np.array([0, 0, 0.9 * tr.height(actor) / 1.75]), t)
        except Exception:  # noqa: BLE001
            continue
        if dep > 0 and 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0:
            vis += 1
            xs.append(x)
            ys.append(y)
            yaw = math.radians(tr.yaw(actor, t))
            to_cam = tr.cam_pos(cam_f, t)[:2] - tr.root(actor, t)[:2]
            n = float(np.linalg.norm(to_cam))
            if n > 1e-6:
                c = (math.cos(yaw) * to_cam[0] + math.sin(yaw) * to_cam[1]) / n
                faces.append(math.degrees(math.acos(max(-1.0, min(1.0, c)))))
    share = vis / max(len(frames), 1)
    out = {"on_screen_share": round(share, 2), "appears": share >= VISIBLE_MIN}
    if xs:
        mx, my = float(np.median(xs)), float(np.median(ys))
        out["screen"] = ("左" if mx < 0.36 else "右" if mx > 0.64 else "中") + "·" + (
            "上" if my < 0.36 else "下" if my > 0.64 else "中")
        out["screen_xy"] = [round(mx, 2), round(my, 2)]
    if faces:
        a = float(np.median(faces))
        out["facing_camera"] = "正面" if a < 50 else "背面" if a > 130 else "侧面"
        out["facing_deg"] = round(a)
    return out


def build_facts(root: Path) -> dict:
    """facts.json for one run directory (needs final/trace.json)."""
    from ..checks.camera import SIZE_ZH, boundary_jump, measured_size
    from ..checks.trace import Trace

    root = Path(root)
    tr = Trace(root / "final" / "trace.json")
    src = _load(root / "inputs" / "source.json") or {}
    ir = _load(root / "01_ir" / "control_ir.json") or {}
    cast = _load(root / "final" / "cast.json") or []
    review = _load(root / "final" / "review.json") or {}
    dur = float(src.get("duration_sec") or tr.duration)
    names = {c["id"]: c.get("name") or c["id"] for c in cast}
    pics = {c["id"]: c.get("picture") for c in cast}
    people = [a for a in tr.actors if a in names] or list(tr.actors)
    try:
        from ..checks.motion_prior import trace_events
        events = {a: trace_events(tr, a) for a in people}
    except Exception:  # noqa: BLE001
        events = {a: [] for a in people}
    motions = [{"id": m["id"], "actor": m.get("actor_id"), "interval_s": m.get("interval"), "action": m.get("action"),
                "intent": (m.get("intent") or "")[:400]} for m in ir.get("motions") or []]
    try:                              # does the body really do the technique the motion names (a roll: upside down)?
        from ..checks.motion_prior import EDGE_S
        from ..motion.reference import expected_events
    except ImportError:
        expected_events, EDGE_S = None, 0.15
    for m in motions:
        if expected_events is None or not m["interval_s"]:
            continue
        want = sorted({e["kind"] for e in expected_events({**m, "prior_class": "technique"}) if e.get("kind")})
        if want:
            t0, t1 = m["interval_s"]
            got = {e["kind"] for e in events.get(m["actor"], []) if t0 - EDGE_S <= e["t"] < t1 + EDGE_S}
            m["technique_measured"] = {k: k in got for k in want}
    shots, bounds = [], []
    win = tr.shot_list
    for a, b in zip(win, win[1:]):
        try:
            bounds.append(boundary_jump(tr, a["name"], b["name"]))
        except Exception:  # noqa: BLE001 - an unreadable boundary counts as a cut (the old behaviour)
            bounds.append({"t": round(float(b["t"][0]), 3), "from": a["name"], "to": b["name"], "kind": "cut"})
    takes, cur = [], [0]
    for i, bd in enumerate(bounds):
        if bd["kind"] == "continuous":
            cur.append(i + 1)
        else:
            takes.append(cur)
            cur = [i + 1]
    takes.append(cur)
    for k, idx in enumerate(takes):
        ws = [win[i] for i in idx]
        t0, t1 = float(ws[0]["t"][0]), float(ws[-1]["t"][1])
        if k == len(takes) - 1:
            t1 = dur
        f0, f1 = ws[0]["frames"][0], ws[-1]["frames"][1]
        frames = list(range(f0, f1 + 1, 2)) or [f0]
        cam_of = {}
        for w in ws:
            for fr in range(w["frames"][0], w["frames"][1] + 1):
                cam_of[fr] = w["camera"]
        per = {a: _person_in_shot(tr, cam_of, a, frames) for a in people}
        main = max(per, key=lambda a: per[a]["on_screen_share"]) if per else None
        segs = []
        for j, w in enumerate(ws):
            w0, w1 = float(w["t"][0]), (t1 if j == len(ws) - 1 else float(w["t"][1]))
            size = None
            if main and per[main]["appears"]:
                try:
                    code, _ = measured_size(tr, w["camera"], main, ((w["frames"][0] + w["frames"][1]) // 2) / tr.fps)
                    size = SIZE_ZH.get(code) if code else None
                except Exception:  # noqa: BLE001
                    size = None
            segs.append({"window": w["name"], "t0": round(w0, 3), "t1": round(w1, 3), "t0_ts": ts(w0), "t1_ts": ts(w1),
                         "size": size, **_camera_motion(tr, w["camera"], w0, w1, main)})
        for a in people:
            per[a]["name"], per[a]["picture"] = names.get(a, a), pics.get(a)
            per[a]["motions"] = [{k: m[k] for k in ("id", "interval_s", "action", "intent", "technique_measured")
                                  if k in m} for m in motions if m["actor"] == a and m["interval_s"]
                                 and m["interval_s"][0] < t1 and m["interval_s"][1] > t0]
            per[a]["body_events"] = [e for e in events.get(a, []) if t0 <= e["t"] < t1]
        row = {"k": k + 1, "name": "+".join(w["name"] for w in ws), "t0": round(t0, 3), "t1": round(t1, 3),
               "t0_ts": ts(t0), "t1_ts": ts(t1), "camera": _merge_camera(segs), "main_subject": main, "people": per}
        if len(segs) > 1:
            row["segments"] = segs           # one continuous take: the camera move of each part, in order
        shots.append(row)
    failed = [{"test": r.get("name"), "doc": r.get("doc"), "detail": str(r.get("detail"))[:200]}
              for r in ((review.get("spec") or {}).get("results") or []) if r.get("status") not in ("pass", None)]
    issues = [{"shot": i.get("shot"), "owner": i.get("owner"), "description": (i.get("description") or "")[:300]}
              for i in review.get("issues") or []]
    ents = [{"id": e["id"], "kind": e.get("kind"), "semantic": e.get("semantic") or e.get("name")}
            for e in ir.get("entities") or []]
    return {"schema": "pvg-pe-facts/1.0", "duration_s": dur, "duration_ts": ts(dur), "fps": tr.fps,
            "resolution": tr.meta.get("resolution"), "user_prompt": src.get("user_prompt"),
            "people": {a: {"name": names.get(a, a), "picture": pics.get(a)} for a in people},
            "entities": ents, "shots": shots, "windows": len(win),
            "boundaries": bounds,      # every window boundary of the trace: "cut" (a [Shot] starts) or "continuous"
            "motions": motions,
            "review": {"approved": bool(review.get("approved")), "failed_tests": failed, "issues": issues[:20]}}


def shot_sheets(root: Path, facts: dict, out_dir: Path, n: int = 4) -> Dict[int, Path]:
    """One contact sheet per shot (n frames of final/video.mp4, labelled with the time)."""
    from ..runtime.media import contact_sheet, ffmpeg_exe

    out_dir.mkdir(parents=True, exist_ok=True)
    video = Path(root) / "final" / "video.mp4"
    res = {}
    for s in facts["shots"]:
        t0, t1 = s["t0"], s["t1"]
        m = min(8, n + 2 * (len(s.get("segments") or [0]) - 1))     # a long merged take gets a few more frames
        times = [t0 + (t1 - t0) * (i + 0.5) / m for i in range(m)]
        imgs = []
        for i, t in enumerate(times):
            p = out_dir / f"shot{s['k']}_{i}.jpg"
            subprocess.run([ffmpeg_exe(), "-nostdin", "-y", "-loglevel", "error", "-ss", f"{t:.3f}", "-i", str(video),
                            "-frames:v", "1", "-vf", "scale=360:-2", str(p)], check=False, stdin=subprocess.DEVNULL)
            if p.is_file():
                imgs.append(p)
        if imgs:
            res[s["k"]] = contact_sheet(imgs, [f"[Shot {s['k']}] {ts(t)}" for t in times[:len(imgs)]],
                                        out_dir / f"shot{s['k']}.png", cols=len(imgs), width=360 * len(imgs))
    return res
