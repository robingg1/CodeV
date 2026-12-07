"""Game HUD of the world state (pvgharness/worldstate.py), drawn by the harness on the host over rendered
frames — the same code for both three.js entries, at fixed screen pixels, never part of the 3D world (so
instance / depth / semantic stay world-only).

Two deliveries (user decision 2026-10-16: both):
  * burned in: every shaded PNG is overwritten with the HUD composited on top -> shots/, reel, aux/shaded.mp4
    and the review sheets all show it;
  * separate layer: aux/shaded_clean.mp4 (frames before the HUD), aux/hud.mp4 (HUD colour, premultiplied on
    black) and aux/hud_mask.mp4 (HUD alpha) in the same frame order as the other aux channels.

Measurement: after compositing, each bar's fill is MEASURED from the composited pixels (centre row, pixels of
the fill colour) and written to trace.json["world_state"]["hud"] with the expected fill — checks compare them.
"""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .. import worldstate as wsm

FONT_FILES = ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
_FONTS: Dict[int, ImageFont.FreeTypeFont] = {}
BG = (12, 14, 18, 150)
BORDER = (235, 235, 235, 230)
TEXT = (255, 255, 255, 255)
STROKE = (0, 0, 0, 255)


def font(size: int):
    size = max(8, int(size))
    if size not in _FONTS:
        f = None
        for p in FONT_FILES:
            if Path(p).exists():
                f = ImageFont.truetype(p, size)
                break
        _FONTS[size] = f or ImageFont.load_default(size=size)
    return _FONTS[size]


def scale_of(ws: dict, w: int, h: int) -> Tuple[float, float]:
    ref = ws.get("ref_resolution") or [w, h]
    return w / float(ref[0]), h / float(ref[1])


def rect_px(el: dict, sx: float, sy: float) -> List[int]:
    x0, y0, x1, y1 = el["rect"]
    return [int(round(x0 * sx)), int(round(y0 * sy)), int(round(x1 * sx)), int(round(y1 * sy))]


def bar_geometry(el: dict, st: dict, v: float, sx: float, sy: float) -> dict:
    """Pixel layout of a bar: outer rect, 1-px border, inner fill area and the expected fill width."""
    x0, y0, x1, y1 = rect_px(el, sx, sy)
    lo, hi = st["range"]
    frac = min(max((v - lo) / (hi - lo), 0.0), 1.0)
    ix0, iy0, ix1, iy1 = x0 + 1, y0 + 1, x1 - 1, y1 - 1
    fill = int(round((ix1 - ix0) * frac))
    return {"rect": [x0, y0, x1, y1], "inner": [ix0, iy0, ix1, iy1], "fill_px": fill, "frac": frac}


_FMT = re.compile(r"\{(v|label|unit|t)(?::([^{}]*))?\}")


def format_text(fmt: str, v: float, label: str, unit: str, t: float) -> str:
    """Only {v[:spec]} {label} {unit} {t[:spec]} are substituted (no str.format on model text); spec 'clock' =
    hours -> HH:MM."""
    def sub(m):
        key, spec = m.group(1), m.group(2) or ""
        if key in ("label", "unit"):
            return label if key == "label" else unit
        x = v if key == "v" else t
        if spec == "clock":
            hh = int(x) % 24
            mm = int(round((x - int(x)) * 60)) % 60
            return f"{hh:02d}:{mm:02d}"
        try:
            return format(x, spec)
        except (ValueError, TypeError):
            return format(x, "g")
    return _FMT.sub(sub, fmt or "{label} {v:.0f}{unit}")


def draw(ws: dict, t: float, w: int, h: int) -> Tuple[Image.Image, Dict[str, dict]]:
    """HUD layer (RGBA, w x h) at time t + per-element layout {id: geometry}."""
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    sx, sy = scale_of(ws, w, h)
    sts = wsm.states_by_id(ws)
    geo = {}
    for el in ws.get("hud") or []:
        st = sts[el["state"]]
        v = wsm.sample(st, t)
        col = tuple(int(c) for c in el["color"]) + (255,)
        if el["kind"] == "bar":
            g = bar_geometry(el, st, v, sx, sy)
            x0, y0, x1, y1 = g["rect"]
            ix0, iy0, ix1, iy1 = g["inner"]
            d.rectangle([x0, y0, x1 - 1, y1 - 1], fill=BG, outline=BORDER, width=1)
            if g["fill_px"] > 0:
                d.rectangle([ix0, iy0, ix0 + g["fill_px"] - 1, iy1 - 1], fill=col)
            label = el.get("label") or ""
            if label:
                fs = max(10, int(round((y1 - y0) * 0.85)))
                f = font(fs)
                d.text((x0, y0 - 3), label, font=f, fill=TEXT, anchor="ls", stroke_width=max(1, fs // 10),
                       stroke_fill=STROKE)
            geo[el["id"]] = {**g, "value": v}
        else:
            x0, y0, x1, y1 = rect_px(el, sx, sy)
            fs = max(10, int(round((y1 - y0) * 0.8)))
            txt = format_text(el.get("format"), v, el.get("label") or st.get("label") or "", st.get("unit") or "", t)
            d.text((x0, y0), txt, font=font(fs), fill=col, anchor="lt", stroke_width=max(1, fs // 10),
                   stroke_fill=STROKE)
            geo[el["id"]] = {"rect": [x0, y0, x1, y1], "value": v, "text": txt}
    return layer, geo


def measure_fill(rgb: np.ndarray, g: dict, color: Sequence[int], tol: int = 40) -> int:
    """Fill width measured from the composited frame: pixels of the fill colour on the bar's centre row."""
    ix0, iy0, ix1, iy1 = g["inner"]
    y = (iy0 + iy1) // 2
    if not (0 <= y < rgb.shape[0]):
        return 0
    row = rgb[y, max(ix0, 0):min(ix1, rgb.shape[1]), :3].astype(np.int32)
    return int((np.abs(row - np.asarray(color, np.int32)[None, :]).sum(1) <= tol).sum())


def has_hud(ws: Optional[dict]) -> bool:
    return bool(ws and ws.get("hud"))


def composite(items: Sequence[Tuple[int, Path]], ws: dict, fps: float, aux_dir: Optional[Path] = None) -> dict:
    """items: [(global frame, png path)] in output order. Overwrites each PNG with the HUD on top; with aux_dir
    writes shaded_clean.mp4 / hud.mp4 / hud_mask.mp4 there. Returns the measurement {element id: {...}}."""
    from .proxy_post import FF

    def one(item):
        f, png = item
        im = Image.open(png).convert("RGB")
        clean = np.asarray(im)
        layer, geo = draw(ws, f / fps, im.width, im.height)
        out = Image.alpha_composite(im.convert("RGBA"), layer).convert("RGB")
        out.save(png, compress_level=1)
        rgb = np.asarray(out)
        meas = {}
        for el in ws.get("hud") or []:
            g = geo[el["id"]]
            if el["kind"] == "bar":
                meas[el["id"]] = (g["fill_px"], measure_fill(rgb, g, el["color"]), g["rect"])
            else:
                meas[el["id"]] = (None, None, g["rect"])
        a = np.asarray(layer)
        alpha = a[..., 3:4].astype(np.float32) / 255.0
        hud_rgb = (a[..., :3].astype(np.float32) * alpha).astype(np.uint8)
        mask = np.repeat(a[..., 3:4], 3, axis=2)
        return f, meas, clean, hud_rgb, mask

    writers: Dict[str, FF] = {}
    res: Dict[str, dict] = {el["id"]: {"kind": el["kind"], "state": el["state"], "frames": [], "expected_px": [],
                                        "fill_px": [], "rect_px": None} for el in ws.get("hud") or []}
    with ThreadPoolExecutor(max_workers=8) as ex:
        for b in range(0, len(items), 16):
            for f, meas, clean, hud_rgb, mask in ex.map(one, items[b:b + 16]):
                for k, (exp, got, rect) in meas.items():
                    r = res[k]
                    r["frames"].append(int(f))
                    r["rect_px"] = rect
                    if exp is not None:
                        r["expected_px"].append(exp)
                        r["fill_px"].append(got)
                if aux_dir is not None:
                    h, w = clean.shape[:2]
                    for name, img in (("shaded_clean", clean), ("hud", hud_rgb), ("hud_mask", mask)):
                        if name not in writers:
                            Path(aux_dir).mkdir(parents=True, exist_ok=True)
                            writers[name] = FF(Path(aux_dir) / f"{name}.mp4", w // 2 * 2, h // 2 * 2, fps)
                        writers[name].write(np.ascontiguousarray(img[:h // 2 * 2, :w // 2 * 2]))
    for wr in writers.values():
        wr.close()
    return res


def apply(out_dir: Path, items: Sequence[Tuple[int, Path]], ws: dict, aux: bool = True) -> Optional[dict]:
    """Composite + record the measurement into out_dir/trace.json["world_state"]["hud"]."""
    if not has_hud(ws) or not items:
        return None
    out_dir = Path(out_dir)
    tp = out_dir / "trace.json"
    tr = json.loads(tp.read_text())
    fps = float(tr["meta"]["fps"])
    meas = composite(items, ws, fps, out_dir / "aux" if aux else None)
    wst = tr.setdefault("world_state", {})
    wst["hud"] = meas
    wst["hud_layers"] = ["aux/shaded_clean.mp4", "aux/hud.mp4", "aux/hud_mask.mp4"] if aux else []
    tp.write_text(json.dumps(tr))
    return meas
