"""Signed circle of confusion (sCoC) — the defocus channel (U17), computed on the host from the CWM-format
log-depth label pass plus the per-frame lens parameters in trace.json.

Why a channel at all: three.js renders the proxy with a pinhole camera. ``fstop`` / ``focus_distance`` /
``shutter_angle`` / ``white_balance_k`` are recorded in the trace but never reach the rasteriser, so shaded,
depth, semantic and instance come out *bit-identical* for f/1.4 and f/16. Aperture is information the proxy
carries nowhere; sCoC is the cheapest lossless place to put it, and unlike baked bokeh it leaves shaded
(sharp, geometry-readable white model) untouched.

Physics (thin lens; f and s in the same unit, D and s along the view axis):

    k    = f^2 / (N * (s - f))          # blur diameter at infinity, mm;  N = f-number
    sCoC = k * (D - s) / D              # signed: < 0 in front of the focus plane, > 0 behind

``D`` is what the CWM/Cycles Z pass and the three.js label pass (``depth_mode = planar``) both store. Pixels
are converted with the 36 mm sensor spanning the frame width: ``px = mm * width / sensor_width``.

    aux/scoc.mp4                full-resolution visualisation (white = in focus, red = far, blue = near)
    aux/scoc_<w>x<h>.npz        {scoc float16 [n,h,w] in px of that grid}
    aux/labels.json["scoc"]     encoding, per-frame lens parameters, display range

Enabled by putting ``scoc`` in ``[render.threejs].channels`` (or ``PVG_THREEJS_CHANNELS=…,scoc``); it implies
``labels``. Not part of ``auto``: it is a d1-condition channel, not something every run needs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from . import proxy_post
from .conditions import timeline
from ..checks.trace import Trace

DEPTH_NEAR, DEPTH_FAR = proxy_post.DEPTH_NEAR, proxy_post.DEPTH_FAR
SENSOR_WIDTH_MM = 36.0                 # CWM / pvgkit convention, horizontal fit
NO_HIT = 65535                         # log-depth code for "nothing hit" or "clipped at the far plane"


def log_depth_m(d16: np.ndarray, near: float = DEPTH_NEAR, far: float = DEPTH_FAR) -> np.ndarray:
    """uint16 log-depth -> metres along the view axis; +inf where nothing was hit (65535)."""
    u = np.asarray(d16, dtype=np.float32) / float(NO_HIT)
    d = np.exp(np.log(near) + u * (np.log(far) - np.log(near)))
    return np.where(np.asarray(d16) >= NO_HIT, np.inf, d).astype(np.float32)


def coc_k_mm(focal_mm: float, fstop: float, focus_m: float) -> float:
    """Blur diameter at infinity (mm on the sensor). 0 when the aperture is unset (fstop 0 = pinhole)."""
    if not fstop or fstop <= 0 or not np.isfinite(focus_m) or focus_m <= 0:
        return 0.0
    s_mm = float(focus_m) * 1000.0
    den = float(fstop) * max(s_mm - float(focal_mm), 1.0)
    return float(focal_mm) ** 2 / den if den > 0 else 0.0


def scoc_mm(D_m: np.ndarray, focal_mm: float, fstop: float, focus_m: float) -> np.ndarray:
    """Signed circle of confusion (mm on the sensor); < 0 = nearer than the focus plane, > 0 = farther."""
    k = coc_k_mm(focal_mm, fstop, focus_m)
    D = np.asarray(D_m, dtype=np.float32)
    if k == 0.0:
        return np.zeros_like(D)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (k * (D - float(focus_m)) / D).astype(np.float32)


def scoc_frame(d16: np.ndarray, valid: np.ndarray, focal_mm: float, fstop: float, focus_m: float,
               width_px: int, sensor_mm: float = SENSOR_WIDTH_MM) -> Tuple[np.ndarray, np.ndarray]:
    """-> (sCoC in pixels of a ``width_px``-wide grid, valid). Pixels that hit nothing or are clipped at the
    200 m far plane get the far-plane value and valid=False — "at least this defocused", not 0."""
    px_per_mm = float(width_px) / float(sensor_mm)
    hit = np.asarray(valid, dtype=bool) & (np.asarray(d16) < NO_HIT)
    D = log_depth_m(d16)
    k = coc_k_mm(focal_mm, fstop, focus_m)
    if k == 0.0:
        return np.zeros(D.shape, np.float32), hit
    s = float(focus_m)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(hit, k * (D - s) / D, 0.0)
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32) * px_per_mm
    far_val = k * (DEPTH_FAR - s) / DEPTH_FAR * px_per_mm
    return np.where(hit, out, np.float32(far_val)).astype(np.float32), hit


def scoc_vis(s: np.ndarray, valid: np.ndarray, vmax: float = 8.0) -> np.ndarray:
    """White = in focus, red = defocused behind the focus plane, blue = in front, black = invalid."""
    vmax = max(float(vmax), 1e-3)
    t = np.clip(np.abs(s) / vmax, 0, 1)[..., None]
    near = np.concatenate([255 * (1 - t), 255 * (1 - t), 255 * np.ones_like(t)], -1)     # -> blue
    far = np.concatenate([255 * np.ones_like(t), 255 * (1 - t), 255 * (1 - t)], -1)      # -> red
    return (np.where((s < 0)[..., None], near, far).astype(np.uint8) * valid[..., None])


def lens_params(tr: Trace, labels: Optional[dict] = None, n: Optional[int] = None) -> Dict[str, np.ndarray]:
    """Per-frame lens scalars in proxy output order (the order of conditions.npz and of the label frames):
    focal_mm / fstop / focus_distance / focus_target_id / shutter_angle / white_balance_k."""
    tl = timeline(tr, labels)
    n = int(n if n is not None else len(tl))
    tl = list(tl)[:n] + [tl[-1]] * max(0, n - len(tl)) if tl else []
    ids = {str(k): int(v) for k, v in ((labels or {}).get("instances") or {}).items()}
    out = {k: np.zeros(n, np.float32) for k in ("focal_mm", "fstop", "focus_distance", "focus_target_id",
                                                "shutter_angle", "white_balance_k")}
    for i, (cam, g) in enumerate(tl):
        f = g - tr.f0                       # same index conditions.export_conditions uses
        out["focal_mm"][i] = _at(tr, cam, "lens", f, 0.0)
        for k, dflt in (("fstop", 0.0), ("shutter_angle", 180.0), ("white_balance_k", 0.0)):
            out[k][i] = _at(tr, cam, k, f, dflt)
        out["focus_distance"][i] = _at(tr, cam, "focus_distance", f, float("nan"))
        tgt = _at(tr, cam, "focus_target", f, None)
        out["focus_target_id"][i] = ids.get(str(tgt), 0) if tgt else 0
    return out


def _at(tr: Trace, cam: str, key: str, f: int, default):
    v = tr.cameras[cam].get(key)
    try:
        return v[f] if v and f < len(v) else default
    except TypeError:
        return default


def _display_range(aux: Path, tr: Trace, labels: Optional[dict], proxy_res: Sequence[int], n: int) -> float:
    """Robust |sCoC| range (px) for the mp4, read from the proxy-resolution depth proxy_post just wrote."""
    p = aux / f"proxy_{int(proxy_res[0])}x{int(proxy_res[1])}.npz"
    if not p.exists():
        return 8.0
    z = np.load(p)
    lp = lens_params(tr, labels, n)
    step = max(1, n // 12)
    vals = []
    for i in range(0, n, step):
        s, v = scoc_frame(z["depth_log"][i], z["valid"][i], float(lp["focal_mm"][i]), float(lp["fstop"][i]),
                          float(lp["focus_distance"][i]), int(proxy_res[0]))
        if v.any():
            vals.append(np.abs(s[v]))
    return max(float(np.percentile(np.concatenate(vals), 99)) if vals else 1.0, 1.0)


def export_scoc(out_dir: Path, label_files: Sequence[Path], size: Tuple[int, int], fps: float,
                proxy_res: Sequence[int] = (336, 192), sensor_mm: float = SENSOR_WIDTH_MM) -> dict:
    """Write aux/scoc.mp4 (render resolution) + aux/scoc_<w>x<h>.npz (proxy resolution, nearest resampling —
    the same as every other proxy channel). ``label_files`` must be in proxy output order (timeline order)."""
    out_dir = Path(out_dir)
    aux = out_dir / "aux"
    aux.mkdir(parents=True, exist_ok=True)
    W, H = int(size[0]), int(size[1])
    pw, ph = int(proxy_res[0]), int(proxy_res[1])
    tr = Trace(out_dir / "trace.json")
    labels = json.loads((aux / "labels.json").read_text()) if (aux / "labels.json").exists() else None
    lp = lens_params(tr, labels, len(label_files))
    vmax = _display_range(aux, tr, labels, (pw, ph), len(label_files))

    small, ff = [], None
    for i, p in enumerate(label_files):
        inst, d16 = proxy_post.read_label(Path(p), W, H)
        # expressed in px of the proxy grid (the grid the npz lives on) so the mp4 colour map and the npz agree;
        # full-resolution px = value * W / pw
        s_full, valid = scoc_frame(d16, inst > 0, float(lp["focal_mm"][i]), float(lp["fstop"][i]),
                                   float(lp["focus_distance"][i]), pw, sensor_mm)
        ff = ff or proxy_post.FF(aux / "scoc.mp4", W, H, fps)
        ff.write(scoc_vis(s_full, valid, vmax))
        small.append(proxy_post.nearest(s_full, pw, ph))
    if ff is not None:
        ff.close()
    np.savez_compressed(aux / f"scoc_{pw}x{ph}.npz",
                        scoc=np.stack(small).astype(np.float16) if small else np.zeros((0, ph, pw), np.float16))
    lab_p = aux / "labels.json"
    lab = json.loads(lab_p.read_text()) if lab_p.exists() else {}
    lab["scoc"] = {                   "encoding": "signed circle of confusion in px of the scoc_<w>x<h> grid (full-resolution px = "
                               "value * render_width / proxy_width); <0 nearer than the focus plane, >0 farther, "
                               "0 in focus. mm = px * sensor_width_mm / proxy_width",
                   "formula": "k = f^2/(N*(s-f)); sCoC = k*(D-s)/D; D = planar depth (view-axis z)",
                   "sensor_width_mm": sensor_mm, "depth_near": DEPTH_NEAR, "depth_far": DEPTH_FAR,
                   "invalid": "no-hit / far-clipped pixels take the far-plane value and are flagged invalid",
                   "display_range_px": vmax,
                   "display": "mp4 only: white = in focus, red = far, blue = near, black = invalid",
                   "proxy_res": [pw, ph], "frames": len(label_files),
                   "note": "derived on the host from the label depth + trace lens parameters; the renderer is "
                           "unchanged and shaded stays a fully sharp white model"}
    lab_p.write_text(json.dumps(lab, indent=1))
    return lab["scoc"]
