"""World singleton, easing, target resolution and fast keyframe baking."""

from __future__ import annotations

import math
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import bpy
from mathutils import Vector

# ----------------------------------------------------------------------------- easing


def ease(u: float, kind: str = "in_out") -> float:
    u = 0.0 if u < 0 else 1.0 if u > 1 else u
    if kind == "linear":
        return u
    if kind == "in":
        return u * u * u
    if kind == "out":
        return 1 - (1 - u) ** 3
    if kind == "in_out":
        return u * u * (3 - 2 * u)
    if kind == "in_out_cubic":
        return 4 * u**3 if u < 0.5 else 1 - (-2 * u + 2) ** 3 / 2
    raise ValueError(f"unknown ease {kind!r}; use linear|in|out|in_out|in_out_cubic")


def lerp(a, b, u):
    return a + (b - a) * u


def wrap180(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


# ----------------------------------------------------------------------------- world


class World:
    """Global scene registry. Scene code obtains it with ``pk.world()``."""

    _inst: Optional["World"] = None

    def __init__(self) -> None:
        self.fps = 24
        self.resolution = (1280, 720)
        self.duration: Optional[float] = None
        self.actors: Dict[str, "Actor"] = {}  # noqa: F821
        self.cameras: Dict[str, "Camera"] = {}  # noqa: F821
        self.swarms: Dict[str, "Swarm"] = {}  # noqa: F821
        self.shots: List[dict] = []
        self.props: Dict[str, bpy.types.Object] = {}
        self.background = (0.62, 0.64, 0.68)
        self._finalized = False

    # -- time
    def t2f(self, t: float) -> int:
        return int(round(t * self.fps))

    def f2t(self, f: int) -> float:
        return f / self.fps

    @property
    def end_time(self) -> float:
        if self.duration is not None:
            return self.duration
        ends = [0.0]
        ends += [a.t for a in self.actors.values()]
        ends += [a.pose_end for a in self.actors.values()]
        ends += [c.t for c in self.cameras.values()]
        ends += [sw.t[1] for sw in self.swarms.values()]
        ends += [s["t"][1] for s in self.shots]
        return max(ends)

    @property
    def last_frame(self) -> int:
        return self.t2f(self.end_time)

    # -- registry helpers
    def register_prop(self, obj: bpy.types.Object, semantic: str) -> bpy.types.Object:
        obj["pvg_semantic"] = semantic
        self.props[obj.name] = obj
        return obj

    def get(self, name: str):
        if name in self.actors:
            return self.actors[name]
        if name in self.cameras:
            return self.cameras[name]
        if name in self.props:
            return self.props[name]
        raise KeyError(f"no actor/camera/prop named {name!r}")

    # -- finalize (called by the harness after scene code ran)
    def finalize(self, render_objects: bool = True) -> None:
        """Bake everything to keyframes. render_objects=False (dry run) skips keyframes that only
        matter for pixels (per-agent swarm animation); the trace is unaffected."""
        if self._finalized:
            return
        scene = bpy.context.scene
        scene.render.fps = self.fps
        scene.frame_start = 0
        scene.frame_end = max(self.last_frame, 1)
        for a in self.actors.values():
            a.bake(scene.frame_end)
        for c in self.cameras.values():
            c.bake(scene.frame_end)
        for sw in self.swarms.values():
            sw.bake(scene.frame_end, objects=render_objects)
        if not self.shots and self.cameras:
            first = next(iter(self.cameras.values()))
            self.shots.append({"name": "S1", "camera": first.name, "t": (0.0, self.end_time)})
        self._finalized = True


def world(fps: Optional[int] = None, resolution: Optional[Tuple[int, int]] = None,
          duration: Optional[float] = None, background: Optional[Sequence[float]] = None) -> World:
    """Get (and optionally configure) the global World."""
    if World._inst is None:
        World._inst = World()
    w = World._inst
    if fps is not None:
        w.fps = int(fps)
    if resolution is not None:
        w.resolution = (int(resolution[0]), int(resolution[1]))
    if duration is not None:
        w.duration = float(duration)
    if background is not None:
        w.background = tuple(background)
    return w


def reset_world() -> World:
    World._inst = None
    return world()


# ----------------------------------------------------------------------------- targets

TargetFn = Callable[[float], Vector]
TargetLike = Union[str, Sequence[float], Vector, "Actor", Callable[[float], Vector]]  # noqa: F821


def resolve_target(target: TargetLike) -> TargetFn:
    """Turn a target spec into ``f(t) -> world Vector``.

    Accepted: (x, y, z) tuple/Vector; an Actor (body centre); "A" / "A.head" / "A.root" /
    "A.chest" … (actor point); a prop name (its bbox centre); a callable t -> xyz.
    """
    from .mannequin import Actor  # local import to avoid cycle

    if isinstance(target, Actor):
        return target.point("center")
    if callable(target):
        return lambda t: Vector(target(t))
    if isinstance(target, str):
        w = world()
        name, _, part = target.partition(".")
        if name in w.actors:
            return w.actors[name].point(part or "center")
        if target in w.swarms:
            sw = w.swarms[target]
            return lambda t: Vector(sw.leader(t))
        if target in w.props:
            obj = w.props[target]
            c = bbox_center(obj)
            return lambda t: c.copy()
        raise KeyError(f"unknown target {target!r} (actors: {list(w.actors)}, props: {list(w.props)})")
    v = Vector(target)
    if len(v) == 2:
        v = Vector((v[0], v[1], 0.0))
    return lambda t: v.copy()


def bbox_center(obj: bpy.types.Object) -> Vector:
    bpy.context.view_layer.update()  # matrix_world is stale right after setting location
    pts = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    return sum(pts, Vector()) / 8.0


# ----------------------------------------------------------------------------- baking


def bake_channel(id_data, data_path: str, index: int, values: Sequence[float], frame0: int = 0) -> None:
    """Write one keyframe per frame (linear) — far faster than keyframe_insert in loops."""
    if id_data.animation_data is None:
        id_data.animation_data_create()
    ad = id_data.animation_data
    if ad.action is None:
        ad.action = bpy.data.actions.new(name=f"{id_data.name}_act")
    fc = ad.action.fcurves.find(data_path, index=index)
    if fc is None:
        fc = ad.action.fcurves.new(data_path, index=index)
    fc.keyframe_points.clear()
    n = len(values)
    fc.keyframe_points.add(n)
    co = [0.0] * (2 * n)
    for i, v in enumerate(values):
        co[2 * i] = frame0 + i
        co[2 * i + 1] = float(v)
    fc.keyframe_points.foreach_set("co", co)
    fc.keyframe_points.foreach_set("interpolation", [1] * n)  # LINEAR
    fc.update()


def bake_vector(id_data, data_path: str, rows: Sequence[Sequence[float]], frame0: int = 0) -> None:
    if not rows:
        return
    for i in range(len(rows[0])):
        bake_channel(id_data, data_path, i, [r[i] for r in rows], frame0)


# ----------------------------------------------------------------------------- scene setup


def clear_scene() -> None:
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for c in list(bpy.data.collections):
        bpy.data.collections.remove(c)
    for coll in (bpy.data.meshes, bpy.data.cameras, bpy.data.lights, bpy.data.actions, bpy.data.materials):
        for item in list(coll):
            coll.remove(item)


def configure_render(mode: str = "preview") -> None:
    """Workbench clay look. mode: preview (half res, fast AA) | final."""
    w = world()
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"
    rx, ry = w.resolution
    scale = 50 if mode == "preview" else 100
    scene.render.resolution_x, scene.render.resolution_y = rx, ry
    scene.render.resolution_percentage = scale
    scene.render.fps = w.fps
    scene.display.render_aa = "5" if mode == "preview" else "16"
    sh = scene.display.shading
    sh.light = "STUDIO"
    sh.color_type = "OBJECT"
    sh.show_shadows = True
    sh.shadow_intensity = 0.35
    sh.show_cavity = True
    sh.cavity_type = "WORLD"
    sh.show_object_outline = True
    sh.object_outline_color = (0.15, 0.15, 0.15)
    scene.display.light_direction = (0.35, -0.45, 0.82)
    if scene.world is None:
        scene.world = bpy.data.worlds.new("World")
    scene.world.color = w.background
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.film_transparent = False
