"""Set dressing primitives (white-model geometry). All sizes in metres.

``pos`` is the BOTTOM-CENTRE of the object (it sits on z = pos.z), ``yaw`` in degrees CCW.
Every helper registers the object with a semantic class used for proxy/semantic export:
void_unknown sky water terrain road_paved vegetation building_structure infrastructure
human animal vehicle prop
"""

from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

import bmesh
import bpy
from mathutils import Matrix, Vector

from .core import world

SEMANTICS = (
    "void_unknown", "sky", "water", "terrain", "road_paved", "vegetation",
    "building_structure", "infrastructure", "human", "animal", "vehicle", "prop",
)

GREY = (0.80, 0.80, 0.80, 1.0)


def _link(obj: bpy.types.Object) -> bpy.types.Object:
    bpy.context.scene.collection.objects.link(obj)
    return obj


def _mesh_obj(name: str, build, color, semantic: str) -> bpy.types.Object:
    if semantic not in SEMANTICS:
        raise ValueError(f"semantic must be one of {SEMANTICS}")
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    build(bm)
    bm.to_mesh(me)
    bm.free()
    obj = _link(bpy.data.objects.new(name, me))
    obj.color = tuple(color) if len(color) == 4 else (*color, 1.0)
    return world().register_prop(obj, semantic)


def _place(obj, pos, yaw):
    p = Vector(pos) if len(pos) == 3 else Vector((pos[0], pos[1], 0.0))
    obj.location = p
    obj.rotation_euler = (0.0, 0.0, math.radians(yaw))
    return obj


def box(name: str, size: Sequence[float], pos: Sequence[float] = (0, 0, 0), yaw: float = 0.0,
        color=GREY, semantic: str = "prop") -> bpy.types.Object:
    sx, sy, sz = size

    def build(bm):
        bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((0, 0, 0.5)))
        bmesh.ops.scale(bm, vec=(sx, sy, sz), verts=bm.verts)

    return _place(_mesh_obj(name, build, color, semantic), pos, yaw)


def cylinder(name: str, radius: float, height: float, pos=(0, 0, 0), yaw: float = 0.0,
             color=GREY, semantic: str = "prop", segments: int = 24) -> bpy.types.Object:
    def build(bm):
        bmesh.ops.create_cone(bm, cap_ends=True, segments=segments, radius1=radius, radius2=radius,
                              depth=height, matrix=Matrix.Translation((0, 0, height / 2)))

    return _place(_mesh_obj(name, build, color, semantic), pos, yaw)


def sphere(name: str, radius: float, pos=(0, 0, 0), color=GREY, semantic: str = "prop") -> bpy.types.Object:
    def build(bm):
        bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=12, radius=radius,
                                  matrix=Matrix.Translation((0, 0, radius)))

    return _place(_mesh_obj(name, build, color, semantic), pos, 0.0)


def wall(name: str, p0: Sequence[float], p1: Sequence[float], height: float = 3.0, thickness: float = 0.15,
         color=(0.85, 0.85, 0.85, 1), semantic: str = "building_structure") -> bpy.types.Object:
    """Wall from floor point p0 to p1 (centre line)."""
    a, b = Vector((p0[0], p0[1], 0)), Vector((p1[0], p1[1], 0))
    d = b - a
    yaw = math.degrees(math.atan2(d.y, d.x))
    mid = (a + b) / 2
    return box(name, (d.length, thickness, height), (mid.x, mid.y, 0), yaw, color, semantic)


def room(name: str, width: float, depth: float, height: float = 3.0, center=(0, 0),
         open_sides: Sequence[str] = ("-y",), thickness: float = 0.15) -> list:
    """Four walls around a width(x) x depth(y) floor. open_sides ⊂ {+x,-x,+y,-y}."""
    cx, cy = center
    hx, hy = width / 2, depth / 2
    spec = {
        "+x": ((cx + hx, cy - hy), (cx + hx, cy + hy)),
        "-x": ((cx - hx, cy - hy), (cx - hx, cy + hy)),
        "+y": ((cx - hx, cy + hy), (cx + hx, cy + hy)),
        "-y": ((cx - hx, cy - hy), (cx + hx, cy - hy)),
    }
    return [wall(f"{name}_wall{k}", *v, height=height, thickness=thickness)
            for k, v in spec.items() if k not in open_sides]


def floor(size: Tuple[float, float] = (160.0, 160.0), tile: float = 1.0, center=(0, 0),
          colors=((0.74, 0.74, 0.74, 1), (0.60, 0.60, 0.60, 1)), semantic: str = "terrain") -> list:
    """Checker floor (tile metres) — makes travelled distance readable on screen."""
    nx, ny = int(round(size[0] / tile)), int(round(size[1] / tile))
    x0, y0 = center[0] - nx * tile / 2, center[1] - ny * tile / 2
    objs = []
    for parity in (0, 1):
        def build(bm, parity=parity):
            for i in range(nx):
                for j in range(ny):
                    if (i + j) % 2 != parity:
                        continue
                    xa, ya = x0 + i * tile, y0 + j * tile
                    vs = [bm.verts.new((xa, ya, 0)), bm.verts.new((xa + tile, ya, 0)),
                          bm.verts.new((xa + tile, ya + tile, 0)), bm.verts.new((xa, ya + tile, 0))]
                    bm.faces.new(vs)
        objs.append(_mesh_obj(f"floor_{parity}", build, colors[parity], semantic))
    return objs


def marker(name: str, pos: Sequence[float], radius: float = 0.12, color=(0.9, 0.35, 0.3, 1)) -> bpy.types.Object:
    """Flat disc on the floor marking a blocking mark (actor's 'mark')."""
    def build(bm):
        bmesh.ops.create_circle(bm, cap_ends=True, segments=24, radius=radius,
                                matrix=Matrix.Translation((0, 0, 0.003)))

    return _place(_mesh_obj(name, build, color, "prop"), pos, 0.0)
