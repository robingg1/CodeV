"""Render backend interface. The rest of the harness (Coder tools, Artist, Verifier, checks)
is engine-agnostic: it only depends on what a backend writes into ``out_dir``.

Output contract of ``RenderBackend.run(code_dir, out_dir, mode, render)``:

  out_dir/status.json   {"ok": bool, "stage": str, "error": str|null, "traceback": str|null,
                         "shots": [...], "timing": {...}}
  out_dir/trace.json    engine-evaluated world state, schema below (always, when ok)
  out_dir/shots/<shot>/<frame:04d>.png   rendered frames per shot (when render=True); frame
                         numbers are global timeline frames (shot "frames" range, inclusive)
  out_dir/<anything else>  backend-specific extras (scene.blend, scene.glb, logs …)

trace.json schema (shared conventions: metres, Z up, yaw deg CCW from +X, camera looks along
local -Z with +Y up, i.e. Blender/OpenGL camera convention — convert in the backend if the
engine differs, e.g. three.js is Y-up):
  meta:    fps, units, up, resolution [w,h], frame_range [f0,f1], ...
  actors:  {id: {height, root: [[x,y,z]…per frame], yaw: [deg…], joints: {name: [[x,y,z]…]}}}
           joint names: hips spine chest neck head shoulder.{L,R} elbow.{L,R} wrist.{L,R}
           hip.{L,R} knee.{L,R} ankle.{L,R}
  cameras: {id: {matrix_world: [4x4 per frame], lens: [mm per frame], sensor_width, sensor_fit}}
  props:   {name: {semantic, bbox_min, bbox_max, animated, loc?}}
  shots:   [{name, camera, t: [t0,t1], frames: [f0,f1], note}]
  optional (DSL path: cwm and three.js; checks.Trace falls back when absent, e.g. pvgkit main.js):
  actors[id].quat [[w,x,y,z]…] body (pelvis) orientation; .rot_cum {sag,lat,long: [deg…]} unwrapped rotation
           about body X/Y/Z; .visible [bool…]; props[id].visible [bool…] (only when it ever turns false)
  cameras[id].fstop / focus_distance / focus_target / shutter_angle / ev / white_balance_k [per frame];
           .actor_extent {frames: [f0,f1], actors: {id: {h_px, long_px, bbox, in_frame}}} (shot frames only)
  contact_events: [{frame, frame_end, t, t_end, a, b, part_a, part_b, point, source}]

A backend also provides the scene-authoring API the Coder writes against:
  entry_file   name of the entry module in shot_code/ (e.g. "main.py", "main.js")
  api_doc()    markdown reference injected into the Coder's system prompt
  language     "python" | "javascript" … (for prompts / file globs)

Built-in: "blender" (bpy + pvgkit, Python) and "threejs" (three.js + JS pvgkit in headless Chromium).
New backends: subclass RenderBackend, implement ``run``/``api_doc``, decorate
with ``@register_render_backend("threejs")``, and make sure the trace follows the schema
above — then every check, the Verifier and the workflow work unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Optional, Type


@dataclass
class RunResult:
    ok: bool
    returncode: int
    out_dir: Path
    status: dict = field(default_factory=dict)
    stdout_tail: str = ""
    stderr_tail: str = ""
    elapsed: float = 0.0

    @property
    def error_report(self) -> str:
        if self.ok:
            return ""
        tb = self.status.get("traceback") or self.stderr_tail or self.stdout_tail
        return f"stage={self.status.get('stage')} error={self.status.get('error')}\n{tb}"


class RenderBackend:
    name: str = ""
    entry_file: str = "main.py"
    language: str = "python"

    def run(self, code_dir: Path, out_dir: Path, mode: str = "preview", render: bool = True,
            timeout: Optional[int] = None) -> RunResult:
        raise NotImplementedError

    def api_doc(self) -> str:
        raise NotImplementedError

    def available(self) -> bool:
        return True

    # optional ------------------------------------------------------------------------------------
    supports_preview: bool = False

    def preview(self, code_dir: Path, out_dir: Path, frames, timeout: Optional[int] = None):
        """Render only ``frames`` (timeline frame numbers) at preview size for the Coder's look-see.
        -> (RunResult, [PreviewFrame…]) — see threejs backend."""
        raise NotImplementedError

    def trace_naming(self) -> str:
        """How the scene code's names appear in trace.json (shots / cameras / actors), for the prompts of
        the Director and the Verifier. Empty = the names the Coder writes are kept verbatim."""
        return ""


@dataclass
class PreviewFrame:
    frame: int
    shot: str
    shaded: Optional[Path] = None          # PNG
    instance: object = None                # uint16 [h, w] (numpy) or None
    depth: object = None                   # uint16 log-depth [h, w] or None (65535 = sky)
    instances: Dict[str, int] = field(default_factory=dict)       # object / entity name -> instance id
    semantic_of: Dict[int, int] = field(default_factory=dict)     # instance id -> CWM semantic class


SECRET_SUFFIXES = ("_API_KEY", "_TOKEN", "_SECRET")


def scrubbed_env(environ=None) -> dict:
    """Environment for scene-code subprocesses: credentials removed (*_API_KEY, *_TOKEN, *_SECRET)."""
    import os

    src = os.environ if environ is None else environ
    return {k: v for k, v in src.items() if not k.upper().endswith(SECRET_SUFFIXES)}


_REGISTRY: Dict[str, Callable[[], RenderBackend]] = {}


def register_render_backend(name: str):
    def deco(cls: Type[RenderBackend]):
        cls.name = name
        _REGISTRY[name] = cls
        return cls

    return deco


def _load_builtins() -> None:
    # import built-in backends for their registration side effect (add new engines here)
    from . import blender  # noqa: F401
    from . import threejs  # noqa: F401
    try:
        from . import scene_dsl  # noqa: F401
    except Exception:  # noqa: BLE001 — optional backend: rendering needs a code_world_model checkout (Cycles)
        pass


def get_render_backend(name: str) -> RenderBackend:
    _load_builtins()

    if name not in _REGISTRY:
        raise ValueError(f"unknown render backend {name!r}; registered: {sorted(_REGISTRY)}")
    return _REGISTRY[name]()


def render_backends() -> list:
    _load_builtins()

    return sorted(_REGISTRY)
