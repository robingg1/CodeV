"""State probe: after the scene is built and baked, step the Blender depsgraph frame by frame
and record the *evaluated* world state into trace.json. Verification reads only this file —
it measures what the engine actually does, never what the scene code claims."""

from __future__ import annotations

import json
import math
from pathlib import Path

import bpy
from mathutils import Vector

from .core import world
from .mannequin import JOINTS

R = 5  # decimals


def _v(v) -> list:
    return [round(float(x), R) for x in v]


def _aabb(obj):
    pts = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    return _v([min(p[i] for p in pts) for i in range(3)]), _v([max(p[i] for p in pts) for i in range(3)])


def export(path: str) -> dict:
    W = world()
    scene = bpy.context.scene
    frames = list(range(scene.frame_start, scene.frame_end + 1))
    rx = scene.render.resolution_x * scene.render.resolution_percentage // 100
    ry = scene.render.resolution_y * scene.render.resolution_percentage // 100
    actors = {n: {"height": a.H, "root": [], "yaw": [], "joints": {j: [] for j in JOINTS}}
              for n, a in W.actors.items()}
    cams = {n: {"matrix_world": [], "lens": [], "sensor_width": c.obj.data.sensor_width,
                "sensor_fit": c.obj.data.sensor_fit} for n, c in W.cameras.items()}
    # anything that can move: keyframed, constrained, parented, or driven
    animated_props = [o for o in W.props.values()
                      if (o.animation_data and (o.animation_data.action or o.animation_data.drivers))
                      or len(o.constraints) or o.parent is not None]
    props = {}
    scene.frame_set(frames[0])
    for name, o in W.props.items():
        lo, hi = _aabb(o)
        props[name] = {"semantic": o.get("pvg_semantic", "prop"), "bbox_min": lo, "bbox_max": hi,
                       "animated": o in animated_props}
        if o in animated_props:
            props[name]["loc"] = []
            props[name]["bbox_min_t"], props[name]["bbox_max_t"] = [], []
    # swarm agents are summarised analytically (Swarm.stats); keep thousands of animated agents out of
    # the depsgraph while stepping frames
    lcs = {c.name: c for c in bpy.context.view_layer.layer_collection.children}
    hidden = [lcs[sw.coll.name] for sw in W.swarms.values() if sw.coll.name in lcs]
    for lc in hidden:
        lc.exclude = True
    prev_yaw = {}
    for f in frames:
        scene.frame_set(f)
        for n, a in W.actors.items():
            mw = a.root.matrix_world
            fwd = mw.to_3x3() @ Vector((0, 1, 0))
            yaw = math.degrees(math.atan2(fwd.y, fwd.x))
            if n in prev_yaw:
                yaw = prev_yaw[n] + ((yaw - prev_yaw[n] + 180) % 360 - 180)
            prev_yaw[n] = yaw
            actors[n]["root"].append(_v(mw.translation))
            actors[n]["yaw"].append(round(yaw, 4))
            for j, obj in a.joints.items():
                actors[n]["joints"][j].append(_v(obj.matrix_world.translation))
        for n, c in W.cameras.items():
            cams[n]["matrix_world"].append([_v(row) for row in c.obj.matrix_world])
            cams[n]["lens"].append(round(c.obj.data.lens, 4))
        for o in animated_props:
            props[o.name]["loc"].append(_v(o.matrix_world.translation))
            lo, hi = _aabb(o)
            props[o.name]["bbox_min_t"].append(lo)
            props[o.name]["bbox_max_t"].append(hi)
    for lc in hidden:
        lc.exclude = False
    shots = []
    for s in W.shots:
        a, b = s["t"]
        f0, f1 = W.t2f(a), max(W.t2f(b) - 1, W.t2f(a))
        shots.append({"name": s["name"], "camera": s["camera"], "t": [a, b], "frames": [f0, f1],
                      "note": s.get("note", "")})
    data = {
        "meta": {"fps": W.fps, "units": "m", "up": "Z", "yaw": "deg CCW from +X, actor forward=+Y local",
                 "screen": "x right, y down, [0,1], origin top-left",
                 "resolution": [rx, ry], "frame_range": [frames[0], frames[-1]],
                 "camera_convention": "Blender: looks along local -Z, up local +Y"},
        "actors": actors, "cameras": cams, "props": props, "shots": shots,
        "swarms": {n: sw.stats for n, sw in W.swarms.items()},
    }
    Path(path).write_text(json.dumps(data))
    return data
