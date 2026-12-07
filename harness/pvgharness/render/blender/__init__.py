"""Blender backend: headless Blender 4.2, Workbench clay render, scene code = bpy + pvgkit."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from ... import config
from ..base import RenderBackend, RunResult, register_render_backend
from .runner import run_scene

HERE = Path(__file__).resolve().parent


@register_render_backend("blender")
class BlenderBackend(RenderBackend):
    entry_file = "main.py"
    language = "python"

    def run(self, code_dir: Path, out_dir: Path, mode: str = "preview", render: bool = True,
            timeout: Optional[int] = None) -> RunResult:
        return run_scene(code_dir, out_dir, mode=mode, render=render, timeout=timeout)

    def api_doc(self) -> str:
        return (HERE / "api.md").read_text()

    def available(self) -> bool:
        return config.BLENDER.exists()
