"""Rebuild a showcase scene from its authored code and exported motion priors."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def build_scene(example, output):
    code = example / "shot_code"
    if (example / "scene.json").is_file():
        # Some homepage proxies carry post-production pose edits in the final scene.
        shutil.copyfile(example / "scene.json", output)
        return
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (
        ROOT, ROOT / "pvgharness/render/scene_dsl"))), PVG_CWM_SCENE_OUT=str(output.resolve()))
    subprocess.run([sys.executable, "make_spec.py"], cwd=code, env=env, check=True)
    if (code / "motion_prior").is_dir():
        from pvgharness.motion import reference

        scene = json.loads(output.read_text())
        reference.compose_scene(scene, code)
        scene["motion_pose_trace"] = True
        reference.mark_rig(scene, code)
        reference.grip_hands(scene)
        reference.repair_elbows(scene)
        output.write_text(json.dumps(scene))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("pool", "soccer", "go"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build_scene(ROOT / "examples" / args.case, args.output)
