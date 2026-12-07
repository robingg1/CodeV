"""Compact, LLM-readable summary of a trace (what the engine actually did)."""

from __future__ import annotations

import math

import numpy as np

from .camera import classify_size, screen_height_ratio
from .trace import Trace


def _times(tr: Trace, step: float = 1.0):
    ts = set(round(k * step, 3) for k in range(int(tr.duration / step) + 1))
    for s in tr.shot_list:
        ts.update((round(s["t"][0], 3), round(min(s["t"][1], tr.duration), 3)))
    return sorted(t for t in ts if t <= tr.duration + 1e-6)


def prop_motion_lines(tr: Trace, limit: int = 30) -> str:
    """Measured motion of the props in the render: which free props move (how far / how much they turn), which
    stay still on screen, and how many ride on a person (clothes, carried things). Compare with the storyboard:
    a door / wheel / vehicle it moves that is listed STILL did not make it to the screen."""
    moving, still, carried = [], [], 0
    for n, p in tr.props.items():
        if n.startswith("floor_"):
            continue
        if p.get("held_by"):
            carried += 1
            if not any(h.get("t0", 0) > 0 or h.get("t1") is not None for h in p["held_by"]):
                continue                       # worn for the whole clip: clothes / a bag on the body
        m = tr.prop_motion(n)
        if m["moves"]:
            sz = m.get("size_m")
            moving.append(f"{n}: path {m['path_m']:.2f} m, turns {m['turn_deg']:.0f} deg "
                          f"(yaw {m['yaw_sweep_deg']:+.0f})"
                          + (f", size {sz[0]:.2f} m" if sz and sz[1] - sz[0] < 0.05 else
                             f", size {sz[0]:.2f}-{sz[1]:.2f} m" if sz else ""))
        else:
            still.append(n)
    more = lambda xs: "; ".join(xs[:limit]) + (f"; ... {len(xs) - limit} more" if len(xs) > limit else "")  # noqa: E731
    rows = ["prop motion (measured in the render): MOVING " + (more(moving) or "none")]
    rows.append("  STILL on screen (0 m, 0 deg): " + (more(still) or "none")
                + (f"; {carried} worn / carried by people" if carried else ""))
    return "\n".join(rows)


def _shake_track(tr: Trace, cam: str, f0: int, f1: int, k: int = 5) -> np.ndarray:
    """Per frame of [f0, f1): the camera's high-frequency image motion as a share of the frame width - the
    residual of the aim and the roll from their k-frame moving average (a pan / tilt / push keeps it ~0; a shake,
    a jolt or a step in the camera keys shows)."""
    M = tr.cam_mats(cam)[f0:f1, :3, :3]
    if len(M) < k + 2:
        return np.zeros(len(M))
    fwd, up = -M[:, :, 2], M[:, :, 1]

    def resid(v):
        pad = np.pad(v, ((k // 2, k // 2), (0, 0)), mode="edge")
        sm = np.stack([pad[i:i + len(v)] for i in range(k)]).mean(0)
        sm /= np.linalg.norm(sm, axis=1, keepdims=True)
        return np.arccos(np.clip((v * sm).sum(1), -1.0, 1.0))

    fx = np.array([tr.fx(cam, f / tr.fps) for f in range(f0, f1)])
    return np.maximum(resid(fwd) * fx / tr.W, resid(up) * 0.5)   # aim: px / W; roll: the frame edge, / W


def camera_shake_lines(tr: Trace) -> str:
    """Measured camera shake per shot (a still contact sheet cannot show it): the peak high-frequency image motion
    in % of the frame width, when, and how long it stays above 1 %. Compare with the shake / jolt / judder the brief
    and the storyboard ask for."""
    rows = []
    for s in tr.shot_list:
        cam = s["camera"]
        if cam not in tr.cameras:
            continue
        f0, f1 = tr.frame(s["t"][0]), min(tr.frame(s["t"][1]), tr.n_frames)
        sh = _shake_track(tr, cam, f0, f1)
        if not len(sh) or sh.max() < 0.003:
            rows.append(f"{s['name']} steady")
            continue
        i = int(sh.argmax())
        rows.append(f"{s['name']} peak {sh[i] * 100:.1f}% of the width at {(f0 + i) / tr.fps:.2f}s, "
                    f">1% for {(sh > 0.01).sum() / tr.fps:.2f}s")
    return ("camera shake (measured, high-frequency image motion): " + "; ".join(rows)) if rows else ""


def _project_many(tr: Trace, cam: str, pts: np.ndarray, t: float) -> np.ndarray:
    """World points (n, 3) -> (n, 3) of (x, y, depth); x, y normalised (y down), depth <= 0 behind the camera."""
    M = tr.cam_matrix(cam, t)
    pc = (np.asarray(pts, float) - M[:3, 3]) @ M[:3, :3]
    depth = -pc[:, 2]
    fx = tr.fx(cam, t)
    with np.errstate(divide="ignore", invalid="ignore"):
        x = 0.5 + fx * pc[:, 0] / depth / tr.W
        y = 0.5 - fx * pc[:, 1] / depth / tr.H
    return np.stack([x, y, depth], 1)


FX_REPORT = 0.15       # a person whose peak cover stays below this is not listed (reporting cut, not a verdict)


def _quat_R(q) -> np.ndarray:
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _fx_boxes(tr: Trace, fx: list, t: float) -> list:
    """[(name, centre, half sizes, R)] of the visible effect geometry at t: one box per part when the trace has
    part boxes (rings, tongues: the gaps stay open), else the oriented box of the whole effect."""
    f, out = tr.frame(t), []
    for n in fx:
        if not tr.visible(n, t):
            continue
        p = tr.props[n]
        pb = p.get("part_bbox")
        if pb:
            for v in pb.values():
                box = np.asarray(v, float)
                box = box if box.ndim == 2 else box[min(f, len(box) - 1)]
                out.append((n, (box[0] + box[1]) / 2, (box[1] - box[0]) / 2, None))
            continue
        lo, hi = tr.prop_bbox(n, t)
        size = tr.prop_size(n, t)
        q = p.get("quat_t")
        if size is not None and q:
            out.append((n, (lo + hi) / 2, np.asarray(size, float) / 2, _quat_R(q[min(f, len(q) - 1)])))
        else:
            out.append((n, (lo + hi) / 2, (hi - lo) / 2, None))
    return [b for b in out if np.all(np.isfinite(b[1])) and b[2].max() > 0.005]


def _body_samples(tr: Trace, actor: str, t: float) -> np.ndarray:
    """Joints, the head top and the midpoints of consecutive joints (a denser body than the joints alone)."""
    pts = tr.body_points(actor, t)
    return np.concatenate([pts, (pts[1:] + pts[:-1]) / 2])


def fx_cover(tr: Trace, cam: str, actor: str, t: float, boxes: list) -> tuple:
    """Share of the actor's on-screen body samples whose line of sight from the camera passes through effect
    geometry before reaching the body -> (share, [effect names, most samples first])."""
    if not boxes:
        return 0.0, []
    pts = _body_samples(tr, actor, t)
    pr = _project_many(tr, cam, pts, t)
    on = (pr[:, 2] > 0) & (pr[:, 0] >= 0) & (pr[:, 0] <= 1) & (pr[:, 1] >= 0) & (pr[:, 1] <= 1)
    if on.sum() < max(3, 0.3 * len(pts)):
        return 0.0, []
    C = tr.cam_pos(cam, t)
    seg = pts[on] - C                                  # camera -> body sample, t in [0, 1]
    hidden = np.zeros(len(seg), bool)
    who = {}
    for n, c, h, R in boxes:
        o, d = C - c, seg
        if R is not None:
            o, d = o @ R, d @ R
        with np.errstate(divide="ignore", invalid="ignore"):
            t1, t2 = (-h - o) / d, (h - o) / d
        t1 = np.where(np.isnan(t1), -np.inf, t1)
        t2 = np.where(np.isnan(t2), np.inf, t2)
        lo, hi = np.minimum(t1, t2).max(1), np.maximum(t1, t2).min(1)
        hit = (lo <= hi) & (hi > 0) & (lo < 0.98)       # enters the box before the body sample
        if hit.any():
            who[n] = who.get(n, 0) + int((hit & ~hidden).sum())
            hidden |= hit
    return float(hidden.mean()), [n for n, k in sorted(who.items(), key=lambda kv: -kv[1]) if k]


def fx_occlusion_lines(tr: Trace, step: int = 2) -> str:
    """Effect props (semantic "effect": trails, auras, rings, bursts) drawn between the camera and a person, per
    shot: the peak share of the person's on-screen body they hide, when, how long it stays above a third, and which
    effects. Proxy effects render as opaque solids: whatever they cover is gone from the picture."""
    fx = [n for n, p in tr.props.items() if p.get("semantic") == "effect"]
    if not fx or not tr.actors:
        return ""
    rows, boxes = [], {}
    for s in tr.shot_list:
        cam = s["camera"]
        if cam not in tr.cameras:
            continue
        f0, f1 = tr.frame(s["t"][0]), min(tr.frame(s["t"][1]), tr.n_frames)
        for a in tr.actors:
            best, when, names, over = 0.0, None, [], 0
            for f in range(f0, f1, step):
                t = f / tr.fps
                if not tr.visible(a, t):
                    continue
                share, who = fx_cover(tr, cam, a, t, boxes.setdefault(f, _fx_boxes(tr, fx, t)))
                over += step if share >= 1 / 3 else 0
                if share > best:
                    best, when, names = share, t, who
            if best >= FX_REPORT:
                rows.append(f"{s['name']} {a}: peak {best * 100:.0f}% of the body hidden at {when:.2f}s, >1/3 for "
                            f"{over / tr.fps:.2f}s, by {', '.join(names[:4])}")
    return ("effects in front of people (share of the on-screen body whose line of sight from the camera crosses "
            "effect geometry - part / oriented boxes, a little generous on round shapes; effects render opaque): "
            + ("; ".join(rows) if rows else "none"))


def scene_lints(scene_path) -> str:
    """Scene-JSON constructs that do not do what they look like (measured on the evaluated scene, not judged):
    a compound part scaled per frame while its child parts are not (part scale does not propagate in CWM, so a
    'needle' built that way renders full size)."""
    import json
    from pathlib import Path

    try:
        spec = json.loads(Path(scene_path).read_text())
    except (OSError, ValueError):
        return ""
    rows = []
    for e in spec.get("entities") or []:
        kids = {}
        for p in e.get("parts") or []:
            if p.get("parent"):
                kids.setdefault(p["parent"], []).append(p.get("name"))
        if not kids:
            continue
        scaled = {}
        for k in e.get("track") or []:
            for nm, st in (k.get("parts") or {}).items():
                sc = st.get("scale") if isinstance(st, dict) else None
                if sc is None or nm not in kids:
                    continue
                v = min(sc) if isinstance(sc, (list, tuple)) else float(sc)
                if abs(v - 1.0) > 1e-3:
                    scaled[nm] = min(scaled.get(nm, v), v)
        for nm, v in scaled.items():
            rows.append(f"{e.get('id')}: part '{nm}' is scaled (down to {v:.3g}) but its child parts "
                        f"{', '.join(map(str, kids[nm][:6]))} are NOT - a part's scale does not propagate, they "
                        "render full size; scale the whole entity (track \"scale\") or each part")
    return ("scene lint: " + "; ".join(rows[:8])) if rows else ""


def summarize(tr: Trace, step: float = 1.0, max_rows: int = 40, compact: bool = False) -> str:
    """compact=True: ~1-2 KB for agent tool loops (no props, ≤10 actor samples, shot start/end only)."""
    if compact:
        max_rows = 10
    out = [f"duration {tr.duration:.3f}s = {tr.n_frames} frames @ {tr.fps}fps, render {tr.W}x{tr.H}"]
    out.append("shots: " + ", ".join(f"{s['name']}[{s['camera']} {s['t'][0]:.2f}-{s['t'][1]:.2f}s]"
                                     for s in tr.shot_list))
    if tr.props and not compact:
        rows = []
        for n, p in tr.props.items():
            if n.startswith("floor_") or "bbox_min" not in p:     # (Trace fills bbox_min for both trace kinds)
                continue
            rows.append(f"{n}({p.get('semantic', 'prop')}){' moving' if p.get('bbox_min_t') else ''} "
                        f"min{tuple(round(v, 2) for v in p['bbox_min'])} max{tuple(round(v, 2) for v in p['bbox_max'])}")
        out.append("props: " + "; ".join(rows[:60]) + (f"; … {len(rows) - 60} more" if len(rows) > 60 else ""))
    pm = prop_motion_lines(tr, 15 if compact else 30)
    if pm:
        out.append(pm)
    try:
        from .held_prop import held_lines

        hl = held_lines(tr, 8 if compact else 16)
    except Exception as e:  # noqa: BLE001 — a measurement line must never break the summary
        hl = f"held props: measurement failed ({type(e).__name__}: {e})"
    if hl:
        out.append(hl)
    try:
        cs = camera_shake_lines(tr)
    except Exception as e:  # noqa: BLE001 — a measurement line must never break the summary
        cs = f"camera shake: measurement failed ({type(e).__name__}: {e})"
    if cs:
        out.append(cs)
    try:
        fo = fx_occlusion_lines(tr)
    except Exception as e:  # noqa: BLE001
        fo = f"effects in front of people: measurement failed ({type(e).__name__}: {e})"
    if fo:
        out.append(fo)
    ts = _times(tr, step)
    if len(ts) > max_rows:
        ts = ts[:: math.ceil(len(ts) / max_rows)]
    for a in tr.actors:
        out.append(f"actor {a} (h={tr.height(a)} m): t -> (x, y) yaw")
        out.append("  " + " | ".join(
            f"{t:.2f}:({tr.root(a, t)[0]:.2f},{tr.root(a, t)[1]:.2f}) {tr.yaw(a, t):.1f}°" for t in ts))
    for name, sw in tr.swarms.items():
        idx = sorted({tr.frame(t) for t in ts})
        out.append(f"swarm {name} ({sw['count']} agents): t -> alive, centroid, radius")
        out.append("  " + " | ".join(
            f"{i / tr.fps:.2f}:{sw['visible'][i]} "
            + (f"({sw['centroid'][i][0]:.1f},{sw['centroid'][i][1]:.1f},{sw['centroid'][i][2]:.1f}) r={sw['radius'][i]:.1f}"
               if sw["centroid"][i] else "-") for i in idx))
    for s in tr.shot_list:
        cam = s["camera"]
        a, b = s["t"]
        out.append(f"shot {s['name']} camera {cam}:")
        ts_shot = (a, min(b, tr.duration) - 1.0 / tr.fps) if compact else (a, (a + b) / 2, min(b, tr.duration) - 1.0 / tr.fps)
        for t in ts_shot:
            p = tr.cam_pos(cam, t)
            h, e = tr.cam_heading_tilt(cam, t)
            row = f"  t={t:.2f} pos=({p[0]:.2f},{p[1]:.2f},{p[2]:.2f}) heading={h:.1f}° tilt={e:.1f}° f={tr.lens(cam, t):.1f}mm"
            for act in tr.actors:
                x, y = tr.screen(cam, f"{act}.head", t)
                r = screen_height_ratio(tr, cam, act, t)
                vis = "off-screen" if not (np.isfinite(x) and 0 <= x <= 1 and 0 <= y <= 1) else f"head@({x:.2f},{y:.2f})"
                size = classify_size(r) if np.isfinite(r) and r > 0 else "?"
                row += f" | {act}: {vis} size≈{size}"
            for name in tr.swarms:
                c = tr.point(name, t)
                if np.all(np.isfinite(c)):
                    x, y, d = tr.project(cam, c, t)
                    where = f"@({x:.2f},{y:.2f})" if d > 0 else "behind"
                    row += f" | {name}: {where} {np.linalg.norm(c - p):.1f}m"
            out.append(row)
    return "\n".join(out)
