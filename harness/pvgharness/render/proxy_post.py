"""Proxy-channel post-processing on the host (numpy), in CWM's exact output format.

Port of code_world_model ``cwm/post.py`` (``process``): same log-depth encoding, semantic ids/palette,
instance ids, nearest-neighbour downsampling, display range, grid layout, file names and npz keys,
so a three.js run and a CWM (Cycles) run of the same scene produce interchangeable ``aux/`` folders:

  shaded.mp4 semantic.mp4 depth.mp4 grid.mp4 proxy_<w>x<h>_{semantic,depth}.mp4
  proxy_<w>x<h>.npz  {depth_log uint16 [n,h,w], instance uint16, semantic uint8, valid bool}
  labels.json

Input per frame: the shaded PNG and a label file from the three.js label pass (labels.js): deflated
uint16 [2][H][W] = instance id plane + log-depth plane (D*65535, 65535 where nothing was hit).
The only difference to cwm/post.py is where the numbers come from (a rasterised float target instead of
Cycles' EXR passes): log-depth arrives already quantised, so the display range / depth.mp4 use
D = u16/65535 (visualisation only — the stored encoding is identical).
"""

from __future__ import annotations

import json
import subprocess
import tempfile
import zlib
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

# proxy_scene/world.py
DEPTH_NEAR, DEPTH_FAR = 0.1, 200.0
SEMANTIC = {"background": 0, "ground": 1, "person": 2, "car": 3, "tree": 4, "building": 5, "other": 6,
            "animal": 7, "effect": 8, "prop": 9}
PALETTE = {0: (0, 0, 0), 1: (200, 180, 60), 2: (230, 40, 40), 3: (40, 90, 230),
           4: (40, 170, 60), 5: (140, 140, 140), 6: (160, 60, 200),
           7: (230, 140, 40), 8: (255, 80, 200), 9: (60, 200, 220)}
SEM_LUT = np.zeros((256, 3), np.uint8)
for _k, _v in PALETTE.items():
    SEM_LUT[_k] = _v

# pvgkit's 12 semantic classes (kit/set.js SEMANTICS, Blender pvgkit) -> CWM's 10
PVG_TO_CWM = {"void_unknown": 6, "sky": 0, "water": 1, "terrain": 1, "road_paved": 1, "vegetation": 4,
              "building_structure": 5, "infrastructure": 5, "human": 2, "animal": 7, "vehicle": 3, "prop": 9}


def read_label(path: Path, w: int, h: int) -> Tuple[np.ndarray, np.ndarray]:
    """-> instance uint16 [h,w], log-depth uint16 [h,w] (65535 = no hit)."""
    a = np.frombuffer(zlib.decompress(Path(path).read_bytes()), dtype="<u2")
    if a.size != 2 * w * h:
        raise ValueError(f"{path}: {a.size} values, expected 2x{w}x{h}")
    return a[: w * h].reshape(h, w), a[w * h:].reshape(h, w)


def read_png(path: Path) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(path).convert("RGB"))


def depth_vis(D, valid, rng=(0.0, 1.0)):
    """Near = bright, far = dim (never black), sky/invalid = black."""
    lo, hi = rng
    u = np.clip((D - lo) / (hi - lo), 0, 1)
    g = ((1.0 - u) * 215 + 40).astype(np.uint8) * valid
    return np.repeat(g[..., None], 3, axis=2)


def instance_vis(inst):
    h = (inst.astype(np.uint32) * np.uint32(2654435761)) & np.uint32(0xFFFFFF)
    rgb = np.stack([(h >> 16) & 255, (h >> 8) & 255, h & 255], -1).astype(np.uint8)
    rgb[inst == 0] = 0
    return rgb


def nearest(arr, w, h):
    H, W = arr.shape[:2]
    ys = ((np.arange(h) + 0.5) * H / h).astype(int)
    xs = ((np.arange(w) + 0.5) * W / w).astype(int)
    return arr[ys][:, xs]


def display_range(Ds: Sequence[np.ndarray], valids: Sequence[np.ndarray], step: Optional[int] = None):
    """cwm/post.display_range on already-decoded log-depth frames (every len//12-th frame, every 7th pixel)."""
    step = step or max(1, len(Ds) // 12)
    vals = [D[v][::7] for D, v in zip(Ds[::step], valids[::step])]
    v = np.concatenate(vals) if vals else np.zeros(1)
    if v.size == 0:
        return 0.0, 1.0
    lo, hi = np.percentile(v, 1), np.percentile(v, 99)
    if hi - lo < 0.05:
        lo, hi = lo - 0.025, hi + 0.025
    return float(lo), float(hi)


class FF:
    def __init__(self, path, w, h, fps):
        from ..runtime.media import ffmpeg_exe

        self.path, self.w, self.h = path, w, h
        self.err = tempfile.NamedTemporaryFile("w+", suffix=".log", delete=False)   # ffmpeg's own message
        self.p = subprocess.Popen(
            [ffmpeg_exe(), "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
             "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", str(path)],
            stdin=subprocess.PIPE, stderr=self.err)

    def _why(self) -> str:
        try:
            self.err.flush()
            return Path(self.err.name).read_text().strip()[:500] or "(no ffmpeg message)"
        except OSError:
            return "(no ffmpeg message)"

    def write(self, rgb):
        want = self.w * self.h * 3
        buf = np.ascontiguousarray(rgb)
        if buf.shape != (self.h, self.w, 3):
            raise RuntimeError(f"{self.path}: frame is {buf.shape[1]}x{buf.shape[0]}, the writer was opened for "
                               f"{self.w}x{self.h} — the label pass and the shaded pass disagree on the resolution")
        try:
            self.p.stdin.write(buf.tobytes())
        except BrokenPipeError:
            raise RuntimeError(f"ffmpeg died while writing {self.w}x{self.h} -> {self.path} "
                               f"(it needs exactly {want} bytes/frame). ffmpeg said: {self._why()}") from None

    def close(self):
        try:
            self.p.stdin.close()
        except BrokenPipeError:
            pass
        rc = self.p.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed (rc={rc}) writing {self.path}: {self._why()}")


def process(out_dir: Path, frames: List[Tuple[Path, Path]], size: Tuple[int, int], fps: float,
            inst2sem: Dict[int, int], proxy_res=(336, 192), rgb_name: str = "shaded",
            meta: Optional[dict] = None, source: str = "three.js label pass") -> dict:
    """frames: [(shaded png | None, label file)] in output order; size: label resolution (w, h)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    W, H = size
    lut = np.full(65536, 6, np.uint8)            # untagged geometry -> "other"
    for i, s in inst2sem.items():
        lut[int(i)] = s
    pw, ph = proxy_res
    step = max(1, len(frames) // 12)              # display range from the sampled frames (cwm/post.py)
    sample = [read_label(lab, W, H) for _, lab in frames[::step]]
    rng = display_range([d.astype(np.float32) / 65535.0 for _, d in sample], [i > 0 for i, _ in sample], step=1)
    del sample
    def prep(item):
        png, lab = item
        inst, d16 = read_label(lab, W, H)
        valid = inst > 0                          # every drawn mesh has an id >= 1; nothing hit = sky
        D = d16.astype(np.float32) / 65535.0
        sem = np.where(valid, lut[inst], 0).astype(np.uint8)
        rgb = read_png(png) if png else np.zeros((H, W, 3), np.uint8)
        if rgb.shape[:2] != (H, W):
            rgb = nearest(rgb, W, H)
        sem_rgb, dep_rgb, ins_rgb = SEM_LUT[sem], depth_vis(D, valid, rng), instance_vis(inst * valid)
        gw, gh = W // 2 // 2 * 2, H // 2 // 2 * 2
        grid = np.concatenate([
            np.concatenate([nearest(rgb, gw, gh), nearest(sem_rgb, gw, gh)], 1),
            np.concatenate([nearest(dep_rgb, gw, gh), nearest(ins_rgb, gw, gh)], 1)], 0)
        p_sem, p_D16, p_valid, p_inst, p_D = (nearest(a, pw, ph) for a in (sem, d16, valid, inst, D))
        outs = {rgb_name: rgb, "semantic": sem_rgb, "depth": dep_rgb, "grid": grid,
                f"proxy_{pw}x{ph}_semantic": SEM_LUT[p_sem], f"proxy_{pw}x{ph}_depth": depth_vis(p_D, p_valid, rng)}
        return outs, (p_D16.astype(np.uint16), p_inst.astype(np.uint16), p_sem, p_valid)

    from concurrent.futures import ThreadPoolExecutor

    writers: Dict[str, FF] = {}
    raw = {"depth_log": [], "instance": [], "semantic": [], "valid": []}
    with ThreadPoolExecutor(max_workers=8) as ex:     # zlib / PIL / numpy release the GIL; order is kept
        for b in range(0, len(frames), 16):
            for outs, (d, i, sm, v) in ex.map(prep, frames[b:b + 16]):
                raw["depth_log"].append(d)
                raw["instance"].append(i)
                raw["semantic"].append(sm)
                raw["valid"].append(v)
                for k, img in outs.items():
                    if k not in writers:
                        writers[k] = FF(out_dir / f"{k}.mp4", img.shape[1], img.shape[0], fps)
                    writers[k].write(img)
    for w in writers.values():
        w.close()
    np.savez_compressed(out_dir / f"proxy_{pw}x{ph}.npz", **{k: np.stack(v) for k, v in raw.items()})
    labels = {"depth": {"encoding": "D=(log(clip(d,near,far))-log(near))/(log(far)-log(near)), uint16 = D*65535, "
                                    "invalid(sky)=65535 & valid=False", "near": DEPTH_NEAR, "far": DEPTH_FAR,
                        "source": f"{source} (camera-space z, single sample, no AA)",
                        "display_range_log": list(rng),
                        "display": "mp4 only: gray=40+215*(1-clip((D-lo)/(hi-lo))), sky=0"},
              "semantic_palette": {str(k): list(v) for k, v in PALETTE.items()},
              "instance_to_semantic": {str(k): int(v) for k, v in inst2sem.items()},
              "proxy_res": [pw, ph], "fps": fps, "frames": len(frames),
              "note": "near/far, palette and ID encoding are CWM's conventions (cwm/post.py), reproduced by pvg"}
    labels.update(meta or {})
    (out_dir / "labels.json").write_text(json.dumps(labels, indent=1))
    return labels


def process_orient(out_dir: Path, files: List[Path], size: Tuple[int, int], fps: float,
                   proxy_res=(336, 192)) -> None:
    """Orient channel (three.js OrientPass, deflated uint8 [h][w][3] per frame) -> orient.mp4 (render res) and
    orient_<w>x<h>.npz {orient: uint8 [n,h,w,3]} (nearest-neighbour, like the label channels)."""
    W, H = size
    pw, ph = proxy_res
    ff, small = None, []
    for p in files:
        a = np.frombuffer(zlib.decompress(Path(p).read_bytes()), np.uint8)
        if a.size != W * H * 3:
            raise ValueError(f"{p}: {a.size} bytes, expected {W}x{H}x3")
        img = a.reshape(H, W, 3)
        ff = ff or FF(Path(out_dir) / "orient.mp4", W, H, fps)
        ff.write(img)
        small.append(nearest(img, pw, ph))
    if ff:
        ff.close()
    np.savez_compressed(Path(out_dir) / f"orient_{pw}x{ph}.npz", orient=np.stack(small) if small else np.zeros((0, ph, pw, 3), np.uint8))


def aux_files(out_dir: Path, proxy_res=(336, 192)) -> List[str]:
    pw, ph = proxy_res
    names = ["shaded.mp4", "semantic.mp4", "depth.mp4", "grid.mp4", f"proxy_{pw}x{ph}_semantic.mp4",
             f"proxy_{pw}x{ph}_depth.mp4", f"proxy_{pw}x{ph}.npz", "labels.json",
             f"conditions_{pw}x{ph}.npz", "conditions.json", "orient.mp4", f"orient_{pw}x{ph}.npz",
             "scoc.mp4", f"scoc_{pw}x{ph}.npz", "shaded_clean.mp4", "hud.mp4", "hud_mask.mp4"]
    return [n for n in names if (Path(out_dir) / n).exists()]
