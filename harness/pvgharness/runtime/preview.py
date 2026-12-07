"""Coder preview mosaic: a few rendered frames (shaded, optional semantic / depth) labelled with frame, time,
shot and per-subject visibility — what the CWM author agent looked at every iteration.

Frame selection (``spec``) — always on the Verifier's grid: the review contact sheets show
media.SHEET_FRAMES frames per shot (media.sample_shot_frames), and the coder previews those same frames:
  "keyframes"            first / middle / last of every shot's review frames (default)
  "shot2" | "S1,S3"      first / middle / last of those shots' review frames
  "review:shot4"         ALL review frames of shot4 (exactly what the Verifier's sheet shows; "review:S1,S3" ok)
  "0,40,128" / "t=3.5"   timeline frames, or times in seconds ("t=" prefix)
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
from PIL import Image, ImageDraw

from ..checks import Trace
from ..checks.visibility import frame_visibility
from .media import SHEET_FRAMES, sample_shot_frames

MAX_FRAMES = 12
TILE_W = 360


def review_frames(shot: dict, n: int = SHEET_FRAMES) -> List[int]:
    """The frames of this shot the Verifier's contact sheet shows (same sampler as agents.artist)."""
    f0, f1 = shot["frames"]
    return sample_shot_frames(Path("."), f0, f1, n)


def _shots_named(tr: Trace, names: Sequence[str]) -> List[dict]:
    bad = [n for n in names if n not in tr.shots]
    if bad:
        raise ValueError(f"preview frames: unknown shot(s) {bad}; shots: {list(tr.shots)}")
    return [tr.shots[n] for n in names]


def select_frames(tr: Trace, spec: str = "keyframes", max_frames: int = MAX_FRAMES) -> List[int]:
    spec = (spec or "keyframes").strip()
    shots = tr.shot_list
    m = re.fullmatch(r"review\s*:\s*(.+)", spec, re.I)
    names = [x.strip() for x in (m.group(1) if m else spec).split(",") if x.strip()]
    if m:                                           # every review frame of the named shots
        out = [f for s in _shots_named(tr, names) for f in review_frames(s)]
    elif spec.lower() in ("keyframes", "key", "all", "") or all(n in tr.shots for n in names):
        pick = shots if spec.lower() in ("keyframes", "key", "all", "") else [tr.shots[n] for n in names]
        out: List[int] = []
        for s in pick:                              # first / middle / last of the Verifier's frames
            rf = review_frames(s)
            out += [rf[0], rf[len(rf) // 2], rf[-1]]
    else:
        out = []
        for tok in names:
            m = re.fullmatch(r"t\s*=\s*([\d.]+)|([\d.]+)\s*s", tok)
            if m:
                out.append(int(round(float(m.group(1) or m.group(2)) * tr.fps)))
            elif re.fullmatch(r"\d+", tok):
                out.append(int(tok))
            else:
                raise ValueError(f"preview frames: cannot parse {tok!r} (use 'keyframes', shot names, frame "
                                 f"numbers or t=<seconds>); shots: {list(tr.shots)}")
    last = tr.n_frames - 1
    out = sorted({min(max(f, 0), last) for f in out})
    if len(out) > max_frames:                       # thin evenly, keep first and last
        idx = np.linspace(0, len(out) - 1, max_frames).round().astype(int)
        out = [out[i] for i in sorted(set(idx))]
    return out


def review_note(tr: Trace, frames: Sequence[int]) -> str:
    """"Verifier reviews shotN f.., ..." for the shots these frames fall in."""
    seen = []
    for s in tr.shot_list:
        f0, f1 = s["frames"]
        if any(f0 <= f <= f1 for f in frames):
            seen.append(f"{s['name']} f{','.join(map(str, review_frames(s)))}")
    return "Verifier's contact-sheet frames: " + "; ".join(seen) + " (preview(\"review:<shot>\") shows them all)" \
        if seen else ""


def _semantic_rgb(inst: np.ndarray, sem_of: Dict[int, int]) -> np.ndarray:
    from ..render.proxy_post import SEM_LUT

    lut = np.zeros(int(inst.max()) + 1 if inst.size else 1, np.uint8)
    for i, s in sem_of.items():
        if i < len(lut):
            lut[i] = s
    return SEM_LUT[lut[inst]]


def _depth_rgb(dep: np.ndarray) -> np.ndarray:
    valid = dep < 65535
    D = dep.astype(np.float32) / 65535.0
    if valid.any():
        lo, hi = np.percentile(D[valid], 1), np.percentile(D[valid], 99)
    else:
        lo, hi = 0.0, 1.0
    g = (40 + 215 * (1 - np.clip((D - lo) / max(hi - lo, 1e-6), 0, 1))).astype(np.uint8) * valid
    return np.repeat(g[..., None], 3, axis=2)


def build_mosaic(tr: Trace, frames: Sequence, out: Path, channels: Sequence[str] = ("shaded", "semantic"),
                 subjects: Optional[Sequence[str]] = None) -> tuple:
    """frames: PreviewFrame list. Each frame = one row cell of [shaded | semantic | depth] tiles.
    Returns (path, text lines with per-frame visibility)."""
    chans = [c for c in ("shaded", "semantic", "depth") if c in channels] or ["shaded"]
    tw = TILE_W if len(chans) > 1 else 384
    per_row = max(1, 1536 // (tw * len(chans)))
    lines, cells = [], []
    for pf in frames:
        cam = tr.shots[pf.shot]["camera"] if pf.shot in tr.shots else None
        tiles = []
        for c in chans:
            if c == "shaded" and pf.shaded is not None:
                im = Image.open(pf.shaded).convert("RGB")
            elif c == "semantic" and pf.instance is not None:
                im = Image.fromarray(_semantic_rgb(pf.instance, pf.semantic_of))
            elif c == "depth" and pf.depth is not None:
                im = Image.fromarray(_depth_rgb(pf.depth))
            else:
                continue
            tiles.append(im.resize((tw, round(tw * im.height / im.width))))
        if not tiles:
            continue
        th = tiles[0].height
        cell = Image.new("RGB", (tw * len(chans), th + 20), (28, 28, 28))
        for k, im in enumerate(tiles):
            cell.paste(im, (k * tw, 20))
        vis_txt = ""
        if pf.instance is not None and cam is not None:
            vis = frame_visibility(tr, cam, pf.frame / tr.fps, pf.instance, pf.instances,
                                   subjects if subjects is not None else list(tr.actors))
            vis_txt = " ".join(f"{a}:{v['frac'] * 100:.1f}%" for a, v in vis.items()
                               if v["frac"] > 0 or v["expected"] > 0)
            lines.append(f"f{pf.frame} t={pf.frame / tr.fps:.2f}s {pf.shot}: visible px " +
                         (", ".join(f"{a} {v['frac'] * 100:.2f}% (body {v['ratio']:.2f})" for a, v in vis.items()
                                    if v["expected"] > 0 or v["frac"] > 0) or "no actor in frame"))
        ImageDraw.Draw(cell).text((4, 4), f"{pf.shot}  f{pf.frame}  t={pf.frame / tr.fps:.2f}s  {vis_txt}",
                                  fill=(255, 255, 90))
        cells.append(cell)
    if not cells:
        raise RuntimeError("preview produced no images")
    cw, ch = cells[0].width, max(c.height for c in cells)
    rows = (len(cells) + per_row - 1) // per_row
    sheet = Image.new("RGB", (cw * min(per_row, len(cells)), ch * rows), (16, 16, 16))
    for i, c in enumerate(cells):
        sheet.paste(c, ((i % per_row) * cw, (i // per_row) * ch))
    if sheet.height > 2400:                          # keep it one readable image (~2k tokens)
        sheet = sheet.resize((round(sheet.width * 2400 / sheet.height), 2400))
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    if len(chans) > 1:
        lines.insert(0, "tiles per frame: " + " | ".join(chans) +
                     (" (semantic: red person, cyan prop, grey building, yellow ground, green tree, purple other)"
                      if "semantic" in chans else "") + (" (depth: bright = near)" if "depth" in chans else ""))
    return out, lines
