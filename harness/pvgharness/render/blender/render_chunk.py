"""Runs inside Blender: blender -b scene.blend -P render_chunk.py -- --jobs JSON
JSON = [[shot_name, camera_object_name, f0, f1, out_dir], ...] — render each frame range to out_dir/####.png."""

import json
import os
import sys
import traceback

argv = sys.argv[sys.argv.index("--") + 1:]
jobs = json.loads(argv[argv.index("--jobs") + 1])
try:
    import bpy

    scene = bpy.context.scene
    for shot, cam, f0, f1, out in jobs:
        scene.camera = bpy.data.objects[cam]
        scene.frame_start, scene.frame_end = f0, f1
        os.makedirs(out, exist_ok=True)
        scene.render.filepath = out.rstrip("/") + "/"
        bpy.ops.render.render(animation=True)
    rc = 0
except BaseException:  # noqa: BLE001
    traceback.print_exc()
    rc = 1
sys.stdout.flush()
os._exit(rc)
