"""Runs inside Blender:  blender -b --factory-startup -P entry.py -- --code DIR --out DIR

Pipeline: clean scene → run shot_code/main.py → bake (pvgkit) → probe trace.json →
[--save-blend: save scene.blend] → [render every shot to out/shots/<name>/####.png] → status.json.
--dry: dry run for the Coder — skips per-object keyframes that only matter for pixels (swarm agents).
The runner normally builds with --no-render --save-blend and renders frame chunks of scene.blend in
parallel processes (render_chunk.py).
"""

import argparse
import json
import os
import runpy
import sys
import time
import traceback
from pathlib import Path

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
ap = argparse.ArgumentParser()
ap.add_argument("--code", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--mode", default="preview", choices=["preview", "final"])
ap.add_argument("--no-render", action="store_true")
ap.add_argument("--dry", action="store_true", help="trace only; skip render-only baking")
ap.add_argument("--save-blend", action="store_true")
ap.add_argument("--pkg", required=True, help="directory containing the pvgkit package")
args = ap.parse_args(argv)

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
code = Path(args.code).resolve()
status = {"ok": False, "stage": "init", "error": None, "traceback": None, "shots": [], "timing": {}}


def dump():
    (out / "status.json").write_text(json.dumps(status, indent=2))


def stage(name):
    status["stage"] = name
    status["timing"][name] = time.time()
    print(f"[pvg] stage: {name}", flush=True)


try:
    sys.path.insert(0, args.pkg)
    sys.path.insert(0, str(code))
    import bpy

    import pvgkit as pk
    from pvgkit import core, probe

    stage("setup")
    core.clear_scene()
    core.reset_world()

    stage("scene_code")
    main = code / "main.py"
    if not main.exists():
        raise FileNotFoundError(f"{main} not found — shot_code must contain main.py")
    runpy.run_path(str(main), run_name="__main__")

    stage("bake")
    W = pk.world()
    if not W.cameras:
        raise RuntimeError("scene defines no camera (use pk.camera(...)) ")
    W.finalize(render_objects=not args.dry)
    core.configure_render(args.mode)

    stage("probe")
    trace = probe.export(str(out / "trace.json"))
    status["shots"] = trace["shots"]
    if args.save_blend:
        stage("save")
        bpy.ops.wm.save_as_mainfile(filepath=str(out / "scene.blend"), compress=False)

    if not args.no_render:
        stage("render")
        scene = bpy.context.scene
        fs, fe = scene.frame_start, scene.frame_end
        for s in trace["shots"]:
            scene.camera = W.cameras[s["camera"]].obj
            scene.frame_start, scene.frame_end = s["frames"]
            d = out / "shots" / s["name"]
            d.mkdir(parents=True, exist_ok=True)
            scene.render.filepath = str(d) + "/"
            bpy.ops.render.render(animation=True)
            print(f"[pvg] rendered {s['name']} frames {s['frames']}", flush=True)
        scene.frame_start, scene.frame_end = fs, fe
    stage("done")
    status["ok"] = True
except BaseException as e:  # noqa: BLE001 — report everything to the caller
    status["error"] = f"{type(e).__name__}: {e}"
    status["traceback"] = traceback.format_exc()
    print(status["traceback"], file=sys.stderr, flush=True)
finally:
    t = status["timing"]
    keys = list(t)
    status["timing"] = {k: round((t[keys[i + 1]] if i + 1 < len(keys) else time.time()) - t[k], 3)
                        for i, k in enumerate(keys)}
    dump()
    sys.stdout.flush()
    os._exit(0 if status["ok"] else 1)
