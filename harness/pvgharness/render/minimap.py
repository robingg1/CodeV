"""Minimap: a fixed screen-space top-down panel (the ``minimap`` block of pvgharness/worldstate.py), drawn by
the harness on the host from the actor's own root/yaw trace (render/*/dsl_bake.py already writes it) — no new
geometry is baked, nothing for the Coder to build. Same pattern as render/hud.py:

* burned in: the shaded PNG is overwritten with the minimap composited on top (after HUD, if any);
* separate layer: aux/minimap.mp4 (colour, premultiplied on black) + aux/minimap_mask.mp4 (alpha).

Design: this is always ONE shared screen panel, not one-panel-per-floor:
  * every ``layer`` shares the same pixel ``rect`` (enforced by worldstate.validate_minimap); each has its own
    ``affine`` ``u = a*x + b*y + tx, v = c*x + d*y + ty`` turning the actor's world (x, y) into panel pixels —
    Director copies the coefficients, the harness never invents a projection.
  * ``player.layer_schedule`` says which layer is "active" at each time — not inferred from height/pose, which
    is unreliable (a crouch changes z without changing deck). Only the active layer's label/structure/markers
    are drawn into the shared rect each frame; nothing from an inactive layer is shown.
  * ``structure`` (optional, per layer) is a static wall/outline polyline — drawn as a plain line through the
    same affine projection, closed automatically if the first and last points coincide.
  * the trail is opt-in (``mm["trail"]`` is ``None`` unless the storyboard gives a trail table) — by default the
    map shows only the current position + heading, no dragging footprint. When present it's a prefix of one
    point per rendered frame (``build_trail``), restricted to the active layer's own segments.
  * the player triangle (heading = the same affine's linear part applied to the actor's forward vector,
    normalised) is drawn unconditionally at the current position.
"""

from __future__ import annotations

import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw

from . import hud as hudm

TRI_PX = 8          # player triangle half-length, px
MARKER_PX = 4
TRAIL_W = 2
BG, BORDER, TEXT, STROKE = hudm.BG, hudm.BORDER, hudm.TEXT, hudm.STROKE


def has_minimap(ws: Optional[dict]) -> bool:
    return bool(ws and (ws.get("minimap") or {}).get("layers") and (ws.get("minimap") or {}).get("player"))


def project(layer: dict, x: float, y: float) -> Tuple[float, float]:
    a = layer["affine"]
    return a["a"] * x + a["b"] * y + a["tx"], a["c"] * x + a["d"] * y + a["ty"]


def heading_px(layer: dict, yaw_deg: float) -> Tuple[float, float]:
    """Panel-space unit heading: the affine's linear part applied to the world forward vector (deg CCW from
    +X, pvgharness/checks/trace.py's convention), normalised."""
    a = layer["affine"]
    fx, fy = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    dx, dy = a["a"] * fx + a["b"] * fy, a["c"] * fx + a["d"] * fy
    n = math.hypot(dx, dy) or 1.0
    return dx / n, dy / n


def _layer_at(sched: Sequence[list], t: float) -> Optional[str]:
    for t0, t1, lay in sched:
        if t0 - 1e-9 <= t <= t1 + 1e-9:
            return lay
    return sched[-1][2] if sched else None


def _trail_color_at(segments: Sequence[dict], t: float) -> Optional[list]:
    for s in segments:
        if s["t0"] - 1e-9 <= t <= s["t1"] + 1e-9:
            return s["color"]
    return None


def _current(mm: dict, t: float, xy: Tuple[float, float], yaw: float) -> Optional[dict]:
    """The player's position/heading this frame: {t, layer, px:[u,v], yaw} — computed directly from the
    schedule + active layer's affine, independent of whether a trail is declared."""
    sched = (mm.get("player") or {}).get("layer_schedule") or []
    by_id = {lay["id"]: lay for lay in mm["layers"]}
    lay_id = _layer_at(sched, t)
    lay = by_id.get(lay_id)
    if lay is None:
        return None
    u, v = project(lay, *xy)
    return {"t": t, "layer": lay_id, "px": [u, v], "yaw": float(yaw)}


def build_trail(mm: dict, ts: Sequence[float], xy: Sequence[Tuple[float, float]],
                 yaws: Sequence[float]) -> List[dict]:
    """One record per time sample: {t, layer, px:[u,v], yaw, color}. The full history up to frame f is just
    ``trail[:f + 1]`` — a prefix of this list — so "never erase / never jump ahead" is automatic. Only called
    when the storyboard declared a trail table (rare, opt-in — by default the map shows no footprint)."""
    segs = (mm.get("trail") or {}).get("segments") or []
    out = []
    for t, pos, yaw in zip(ts, xy, yaws):
        cur = _current(mm, t, pos, yaw)
        if cur is None:
            continue
        out.append(dict(cur, color=_trail_color_at(segs, t) or [180, 180, 180]))
    return out


def _triangle(center: Tuple[float, float], heading: Tuple[float, float], size: float) -> List[Tuple[float, float]]:
    cx, cy = center
    dx, dy = heading
    px, py = -dy, dx                                    # perpendicular
    tip = (cx + size * dx, cy + size * dy)
    left = (cx - 0.6 * size * dx + 0.6 * size * px, cy - 0.6 * size * dy + 0.6 * size * py)
    right = (cx - 0.6 * size * dx - 0.6 * size * px, cy - 0.6 * size * dy - 0.6 * size * py)
    return [tip, left, right]


def draw(mm: dict, cur: Optional[dict], trail_prefix: Sequence[dict], w: int, h: int, sx: float,
         sy: float) -> Tuple[Image.Image, dict]:
    """One frame of the minimap (RGBA, w x h) + {"layer": active layer id, "px": [u, v] of the player}.
    ``cur`` ({t, layer, px, yaw}, from ``_current``) picks the active layer; only that layer's background,
    label, structure and markers are drawn into the one shared panel rect. ``trail_prefix`` is the (usually
    empty) opt-in footprint history."""
    layer_img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer_img)
    by_id = {lay["id"]: lay for lay in mm["layers"]}
    active = cur["layer"] if cur else mm["layers"][0]["id"]
    lay = by_id[active]

    x0, y0, x1, y1 = hudm.rect_px(lay, sx, sy)
    d.rectangle([x0, y0, x1 - 1, y1 - 1], fill=BG, outline=BORDER, width=1)
    fs = max(10, int(round((y1 - y0) * 0.09)))
    d.text((x0 + 4, y0 + 2), lay.get("label", lay["id"]), font=hudm.font(fs), fill=TEXT,
           stroke_width=max(1, fs // 10), stroke_fill=STROKE)

    for st in mm.get("structure") or []:                  # static walls/outline, active layer only
        if st["layer"] != active:
            continue
        pts = [(u * sx, v * sy) for u, v in (project(lay, x, y) for x, y in st["points"])]
        if len(pts) >= 2:
            col = tuple(st["color"]) + (255,)
            d.line(pts, fill=col, width=1)

    for mk in mm.get("markers") or []:                     # active layer only
        if mk["layer"] != active:
            continue
        u, v = project(lay, *mk["pos"])
        u, v = u * sx, v * sy
        col = tuple(mk["color"]) + (255,)
        d.ellipse([u - MARKER_PX, v - MARKER_PX, u + MARKER_PX, v + MARKER_PX], fill=col, outline=STROKE)

    for i in range(1, len(trail_prefix)):                  # opt-in footprint, active layer's own segments only
        a, b = trail_prefix[i - 1], trail_prefix[i]
        if a["layer"] != b["layer"] or a["layer"] != active:
            continue
        col = tuple(b["color"]) + (255,)
        d.line([(a["px"][0] * sx, a["px"][1] * sy), (b["px"][0] * sx, b["px"][1] * sy)], fill=col, width=TRAIL_W)

    player_px = None
    if cur:
        u, v = cur["px"][0] * sx, cur["px"][1] * sy
        player_px = [u, v]
        tri = _triangle((u, v), heading_px(lay, cur["yaw"]), TRI_PX)
        col = tuple((mm.get("player") or {}).get("color") or [255, 230, 60]) + (255,)
        d.polygon(tri, fill=col, outline=STROKE)
    return layer_img, {"layer": active, "px": player_px}


def composite(items: Sequence[Tuple[int, Path]], ws: dict, trace: dict, fps: float,
              aux_dir: Optional[Path] = None) -> dict:
    """items: [(global frame, png path)]. Overwrites each PNG with the minimap on top; with aux_dir writes
    minimap.mp4 / minimap_mask.mp4 there. Returns {"frames": [...], "layer": [...], "px": [...]}."""
    from .proxy_post import FF

    mm = ws["minimap"]
    actor = mm["player"]["actor"]
    tr_actor = trace["actors"][actor]
    n = len(tr_actor["root"])
    xy_all = [(p[0], p[1]) for p in tr_actor["root"]]
    yaw_all = tr_actor["yaw"]
    has_trail = bool(mm.get("trail"))
    trail_all = build_trail(mm, [f / fps for f in range(n)], xy_all, yaw_all) if has_trail else []
    sx, sy = hudm.scale_of(ws, *Image.open(items[0][1]).size)

    def one(item):
        f, png = item
        im = Image.open(png).convert("RGB")
        cur = _current(mm, f / fps, xy_all[f], yaw_all[f])
        prefix = trail_all[:f + 1] if has_trail else []
        layer_img, geo = draw(mm, cur, prefix, im.width, im.height, sx, sy)
        out = Image.alpha_composite(im.convert("RGBA"), layer_img).convert("RGB")
        out.save(png, compress_level=1)
        a = np.asarray(layer_img)
        alpha = a[..., 3:4].astype(np.float32) / 255.0
        rgb = (a[..., :3].astype(np.float32) * alpha).astype(np.uint8)
        mask = np.repeat(a[..., 3:4], 3, axis=2)
        return f, geo, rgb, mask

    res = {"frames": [], "layer": [], "px": []}
    writers: Dict[str, FF] = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        for b in range(0, len(items), 16):
            for f, geo, rgb, mask in ex.map(one, items[b:b + 16]):
                res["frames"].append(int(f))
                res["layer"].append(geo["layer"])
                res["px"].append(geo["px"])
                if aux_dir is not None:
                    h, w = rgb.shape[:2]
                    for name, img in (("minimap", rgb), ("minimap_mask", mask)):
                        if name not in writers:
                            Path(aux_dir).mkdir(parents=True, exist_ok=True)
                            writers[name] = FF(Path(aux_dir) / f"{name}.mp4", w // 2 * 2, h // 2 * 2, fps)
                        writers[name].write(np.ascontiguousarray(img[:h // 2 * 2, :w // 2 * 2]))
    for wr in writers.values():
        wr.close()
    return res


def apply(out_dir: Path, items: Sequence[Tuple[int, Path]], ws: dict, aux: bool = True) -> Optional[dict]:
    """Composite + record the measurement into out_dir/trace.json["world_state"]["minimap"]."""
    if not has_minimap(ws) or not items:
        return None
    out_dir = Path(out_dir)
    tp = out_dir / "trace.json"
    tr = json.loads(tp.read_text())
    fps = float(tr["meta"]["fps"])
    meas = composite(items, ws, tr, fps, out_dir / "aux" if aux else None)
    wst = tr.setdefault("world_state", {})
    wst["minimap"] = meas
    wst["minimap_layers"] = ["aux/minimap.mp4", "aux/minimap_mask.mp4"] if aux else []
    tp.write_text(json.dumps(tr))
    return meas
