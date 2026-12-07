"""cwm backend: render through code_world_model's route A (coarse proxy world model).

Scene code is ``shot_code/make_spec.py`` — a Python script that builds the CWM scene DSL
(entities, per-frame camera keys, humanoid pose tracks) and writes it to
``$PVG_CWM_SCENE_OUT``. CWM then renders: shaded + log depth + semantic + instance
channels, and the numeric spec asserts on the baked per-frame world state.

Unlike the Blender/three.js backends there is no pvgkit here: this backend exposes CWM's
own geometry vocabulary (compound ``parts``, ``attach``, presets, per-entity colour), which
is what large set dressing (a lab with 88 plants, shelves, a robot arm) is written in.
The pvg side contributes the thing CWM lacks: numeric acceptance tests on the trace.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import List, Optional

from ... import config
from ..base import RenderBackend, RunResult, register_render_backend
from . import runner
from .trace_map import JOINT_MAP, SENSOR_WIDTH

HERE = Path(__file__).resolve().parent


def _cwm_doc(name: str) -> str:
    return (HERE / "astra" / name).read_text(encoding="utf-8")     # vendored CWM docs (proxy_scene/VENDORED.md)


def _pose_names() -> List[str]:
    from proxy_scene import motion

    src = Path(motion.__file__)
    return re.findall(r'^\s+P\["(\w+)"\]', src.read_text(encoding="utf-8"), re.M)


@register_render_backend("cwm")
class CWMBackend(RenderBackend):
    entry_file = "make_spec.py"
    language = "python (CWM route-A proxy DSL v2)"

    def run(self, code_dir: Path, out_dir: Path, mode: str = "preview", render: bool = True,
            timeout: Optional[int] = None) -> RunResult:
        return runner.run_cwm(code_dir, out_dir, mode=mode, render=render, timeout=timeout)

    def trace_naming(self) -> str:
        return ("TRACE NAMES (CWM DSL): shot k of the scene's `shots` list is named `shot<k>` and its camera "
                "`cam_shot<k>`; actors and props are the entity ids. Use exactly these names.")

    def api_doc(self) -> str:
        contract = _cwm_doc("CONTRACT.md")
        v2 = _cwm_doc("PROXY_V2_SPEC.md")
        poses = _pose_names()
        joints = ", ".join(JOINT_MAP)
        return "\n\n".join(filter(None, [
            contract,
            v2,
            "## Authoring contract for this backend (pvg-specific)\n\n"
            f"* Entry file: `make_spec.py`. It must end by writing the scene dict to\n"
            f"  `os.environ['PVG_CWM_SCENE_OUT']` — never to a path inside the CWM repo.\n"
            f"* `import proxy_scene.world / proxy_scene.rig / proxy_scene.motion` are available (vendored, always on\n"
            f"  `sys.path`); `world.bake(spec)` is what the acceptance tests see, so anything you\n"
            f"  can compute in Python you can verify without rendering.\n"
            f"* Humanoid joint names (as they appear in the trace): {joints}.\n"
            f"  `pelvis` is the actor's ground point; `height` is read from the entity.\n"
            f"* Pose library (proxy_scene.motion.POSES): {', '.join(poses) if poses else 'see proxy_scene/motion.py'}.\n"
            f"  Attach points: `l_hand`, `r_hand`.\n"
            f"* Camera: per-frame `{{t, pos, look_at, lens}}` keys; `look_at` may be an entity id.\n"
            f"  Sensor width is {SENSOR_WIDTH} mm. `shots` are `{{shot, start_frame, end_frame}}`.\n"
            f"* Coordinate system: metres, Z up, yaw in degrees CCW from +X (forward = +X at\n"
            f"  yaw 0) — same as pvg. (`world.bake` reports yaw in radians; the trace converts back.)\n",
        ]))

    def available(self) -> bool:
        root = runner.cwm_root()
        return all((root / p).exists() for p in (
            "bin/cwm-render-par", "vendor/blender/blender"))       # Cycles only: the bake is vendored
