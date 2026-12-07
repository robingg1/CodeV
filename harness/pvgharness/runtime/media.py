"""Frame sequences → mp4, edited cut, and labelled contact sheets for visual review."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import List, Optional, Sequence

from PIL import Image, ImageDraw


def ffmpeg_exe() -> str:
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def frames_to_mp4(frame_dir: Path, mp4: Path, fps: int, start_number: int) -> Path:
    cmd = [ffmpeg_exe(), "-y", "-loglevel", "error", "-framerate", str(fps), "-start_number", str(start_number),
           "-i", str(Path(frame_dir) / "%04d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p",
           "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-crf", "18", str(mp4)]
    subprocess.run(cmd, check=True)
    return mp4


def concat(mp4s: Sequence[Path], out: Path) -> Path:
    lst = out.with_suffix(".txt")
    lst.write_text("".join(f"file '{Path(p).resolve()}'\n" for p in mp4s))
    subprocess.run([ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
                    "-c", "copy", str(out)], check=True)
    lst.unlink()
    return out


def contact_sheet(images: List[Path], labels: List[str], out: Path, cols: int = 4, width: int = 1600) -> Path:
    ims = [Image.open(p).convert("RGB") for p in images]
    if not ims:
        raise ValueError("no frames for contact sheet")
    cw = width // cols
    ch = int(cw * ims[0].height / ims[0].width)
    rows = (len(ims) + cols - 1) // cols
    sheet = Image.new("RGB", (cw * cols, (ch + 18) * rows), (30, 30, 30))
    d = ImageDraw.Draw(sheet)
    for i, (im, lab) in enumerate(zip(ims, labels)):
        x, y = (i % cols) * cw, (i // cols) * (ch + 18)
        sheet.paste(im.resize((cw, ch)), (x, y + 18))
        d.text((x + 4, y + 3), lab, fill=(255, 255, 255))
    sheet.save(out)
    return out


SHEET_FRAMES = 8      # frames per shot on a review contact sheet (agents.artist); the coder preview samples the same grid


def sample_shot_frames(shot_dir: Path, f0: int, f1: int, n: int) -> List[int]:
    if n <= 1 or f1 <= f0:
        return [f0]
    return sorted({round(f0 + (f1 - f0) * k / (n - 1)) for k in range(n)})


def frame_path(shot_dir: Path, f: int) -> Optional[Path]:
    p = Path(shot_dir) / f"{f:04d}.png"
    return p if p.exists() else None


def stack_images(images: List[Path], out: Path) -> Path:
    """Stack images vertically (one contact sheet per shot → one sheet for the whole take)."""
    from PIL import Image

    ims = [Image.open(i).convert("RGB") for i in images]
    w = max(i.width for i in ims)
    canvas = Image.new("RGB", (w, sum(i.height for i in ims)), (24, 24, 24))
    y = 0
    for i in ims:
        canvas.paste(i, (0, y))
        y += i.height
    canvas.save(out)
    return out
