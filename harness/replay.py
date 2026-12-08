"""Build a proxy from its editable scene and encode its full shot sequence."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from build_scene import build_scene

ROOT = Path(__file__).resolve().parent
ENGINE = ROOT / "pvgharness/render/threejs"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("pool", "soccer", "go"))
    parser.add_argument("--output", type=Path, help="Destination MP4 (default: <case>.mp4)")
    args = parser.parse_args()
    target = (args.output or Path(args.case + ".mp4")).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    example = ROOT / "examples" / args.case
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    with tempfile.TemporaryDirectory(prefix=".codev-", dir=target.parent) as tmp:
        work = Path(tmp)
        scene = work / "scene.json"
        build_scene(example, scene)
        subprocess.run([sys.executable, str(ENGINE / "dsl_bake.py"), "--scene",
                        str(scene), "--out", tmp], env=env, check=True)
        gl = os.environ.get("PVG_THREEJS_GL", "auto").strip() or "auto"
        workers = os.environ.get("PVG_THREEJS_WORKERS", "1").strip() or "1"
        subprocess.run(["node", str(ENGINE / "runner.mjs"), "--code", str(example),
                        "--out", tmp, "--dsl", str(work / "dsl"), "--gl", gl,
                        "--workers", workers], check=True)
        meta = json.loads((work / "dsl/meta.json").read_text())
        if len(list((work / "frames").glob("*.png"))) != meta["nframes"]:
            raise RuntimeError("Renderer returned an incomplete frame sequence")
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-framerate",
                        str(meta["fps"]), "-i", str(work / "frames/%04d.png"), "-c:v",
                        "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                        str(work / "proxy.mp4")], check=True)
        (work / "proxy.mp4").replace(target)
    print(target)


if __name__ == "__main__":
    main()
