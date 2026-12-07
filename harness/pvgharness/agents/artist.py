"""Artist: renders the dailies. Deterministic (no LLM): runs the production's render backend on the
scene code, then builds per-shot mp4, the edited reel and labelled contact sheets for review.

Dailies folder (04_dailies/r<N>/): video.mp4, shots/<S>.mp4 (+ shots/<S>/####.png frames from the
backend until retention removes them), contact_sheet.png, review_sheets/<S>.png, trace.json,
status.json, render.log, dailies.json."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List

from ..render import RenderBackend
from ..runtime import media


@dataclass
class Dailies:
    ok: bool
    out_dir: str
    error: str = ""
    trace: str = ""
    videos: Dict[str, str] = field(default_factory=dict)
    reel: str = ""
    sheets: Dict[str, str] = field(default_factory=dict)
    sheet_frames: Dict[str, List[int]] = field(default_factory=dict)
    elapsed: float = 0.0
    unverified: bool = False
    ir_report: dict = field(default_factory=dict)


class Artist:
    name = "Artist"

    def __init__(self, renderer: RenderBackend, mode: str = "preview", frames_per_sheet: int = media.SHEET_FRAMES,
                 *, prod=None, ir_enabled=None, ir_allow_unverified=None):
        from .. import config

        self.renderer = renderer
        self.mode = mode
        self.frames_per_sheet = frames_per_sheet
        self.prod = prod
        self.ir_enabled = config.ir_enabled() if ir_enabled is None else ir_enabled
        self.ir_allow_unverified = config.ir_allow_unverified() if ir_allow_unverified is None else ir_allow_unverified

    def render(self, code_dir: Path, out_dir: Path) -> Dailies:
        if self.ir_enabled:
            from ..ir.pipeline import render_ir

            # A folder that carries its own control_ir.json is an IR-only scene (its lowering is the code);
            # otherwise the production's plan gates the Coder's code (v2).
            own = (Path(code_dir) / "control_ir.json").exists()
            r = render_ir(self.renderer, code_dir, out_dir, prod=self.prod, mode=self.mode,
                          allow_unverified=self.ir_allow_unverified,
                          ir_path=None if own else getattr(self.prod, "ir_path", None))
        else:
            r = self.renderer.run(code_dir, out_dir, mode=self.mode, render=True)
        for log in ("blender.log",):              # backend-specific log name → render.log
            if (out_dir / log).exists() and not (out_dir / "render.log").exists():
                (out_dir / log).replace(out_dir / "render.log")
        if not r.ok:
            return Dailies(ok=False, out_dir=str(out_dir), error=r.error_report, elapsed=r.elapsed,
                           ir_report=r.status.get("ir", {}))
        trace = json.loads((out_dir / "trace.json").read_text())
        fps = trace["meta"]["fps"]
        d = Dailies(ok=True, out_dir=str(out_dir), trace=str(out_dir / "trace.json"), elapsed=r.elapsed,
                    unverified=r.status.get("ir", {}).get("unverified", False), ir_report=r.status.get("ir", {}))
        review = out_dir / "review_sheets"
        review.mkdir(exist_ok=True)
        mp4s = []
        for s in trace["shots"]:
            name, (f0, f1) = s["name"], s["frames"]
            sd = out_dir / "shots" / name
            mp4 = out_dir / "shots" / f"{name}.mp4"
            media.frames_to_mp4(sd, mp4, fps, f0)
            d.videos[name] = str(mp4)
            mp4s.append(mp4)
            fr = media.sample_shot_frames(sd, f0, f1, self.frames_per_sheet)
            keep = [(f, p) for f in fr if (p := media.frame_path(sd, f))]
            sheet = review / f"{name}.png"
            media.contact_sheet([p for _, p in keep], [f"{name} f{f} t={f / fps:.2f}s" for f, _ in keep], sheet)
            d.sheets[name] = str(sheet)
            d.sheet_frames[name] = [f for f, _ in keep]
        if mp4s:
            d.reel = str(media.concat(mp4s, out_dir / "video.mp4"))
        if d.sheets:
            media.stack_images(list(d.sheets.values()), out_dir / "contact_sheet.png")
        (out_dir / "dailies.json").write_text(json.dumps(asdict(d), indent=2))
        return d
