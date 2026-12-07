"""Swarms / flocks (bats, birds, insects, debris): many small agents streaming along a leader
trajectory, e.g. "a dense swarm of bats bursts out of the tower and keeps chasing the camera".

Model: every agent i follows the leader trajectory L with its own delay d_i ∈ [0, stream]
(agents later in the stream are where the leader was d_i seconds ago — a continuous
"前仆后继" ribbon), plus smooth per-agent wander noise of size ``spread``. With ``depth``
(metres) the ribbon length is metric instead: agent i sits depth_i ∈ [0, depth] metres back
along the leader's trail, so a swarm chasing a fast camera stays tight behind the leader
whatever the speed (use this for "chasing the camera"). Agents are born
staggered over ``emerge`` at ``source`` and fly from the source into their stream slot within
``travel`` seconds. Before birth / after ``t[1]`` they are hidden (scale 0).

    L = pk.chase(C1, distance=3.0)            # a point 3 m in front of camera C1, every frame
    pk.swarm("bats", count=300, leader=L, t=(0, 20), depth=8.0, spread=(1.6, 1.6, 1.0),
             source=(0, 0, 2), emerge=(0, 3), travel=1.2, size=0.28)

Leaders: callable t -> (x,y,z); ``pk.chase(camera, distance, lag, offset)``;
``pk.path_leader([(t, (x,y,z)), …])`` (time-keyed spline); or any target string ("A.head").
trace.json records per-frame centroid, radius (90th percentile distance to centroid), alive
count and the positions of an evenly spaced sample of 48 agents for each swarm (key "swarms");
checks can target the swarm name as a point.
"""

from __future__ import annotations

import bisect
import math
import random
from typing import Callable, List, Optional, Sequence, Tuple, Union

import bmesh
import bpy
from mathutils import Matrix, Vector

from .core import bake_vector, resolve_target, world
from .mannequin import _catmull_rom

LeaderFn = Callable[[float], Vector]
SAMPLE = 48          # agents whose per-frame positions are exported to trace.json


# ----------------------------------------------------------------------------- leaders


def chase(camera, distance: float = 3.0, lag: float = 0.0, offset: Sequence[float] = (0.0, 0.0, 0.0)) -> LeaderFn:
    """Point ``distance`` m in front of the camera (along its view axis), evaluated ``lag`` s
    late; ``offset`` is in camera space (x right, y up, z back)."""
    from .camera import basis

    cam = world().cameras[camera] if isinstance(camera, str) else camera
    ox, oy, oz = offset

    def fn(t: float) -> Vector:
        pos, h, e, r, _ = cam.pose(max(t - lag, 0.0))
        fwd, right, up = basis(h, e, r)
        return pos + fwd * (distance - oz) + right * ox + up * oy

    return fn


def path_leader(keys: Sequence[Tuple[float, Sequence[float]]]) -> LeaderFn:
    """Time-keyed spline: [(t0, (x,y,z)), (t1, (x,y,z)), …] (Catmull-Rom through the points)."""
    keys = sorted(keys, key=lambda k: k[0])
    ts = [float(k[0]) for k in keys]
    pts = [Vector(k[1]) for k in keys]
    if len(pts) == 1:
        return lambda t: pts[0].copy()
    n = 16
    dense = _catmull_rom(pts, n)
    dense_t = [ts[0]] + [ts[i] + (ts[i + 1] - ts[i]) * k / n for i in range(len(ts) - 1) for k in range(1, n + 1)]

    def fn(t: float) -> Vector:
        if t <= dense_t[0]:
            return dense[0].copy()
        if t >= dense_t[-1]:
            return dense[-1].copy()
        i = bisect.bisect_right(dense_t, t) - 1
        u = (t - dense_t[i]) / max(dense_t[i + 1] - dense_t[i], 1e-9)
        return dense[i].lerp(dense[i + 1], u)

    return fn


# ----------------------------------------------------------------------------- geometry

_MESHES = {}


def _bat_mesh(kind: str) -> bpy.types.Mesh:
    """Unit-size agent pointing +Y, wings along ±X tilted up (flap = animated scale.z sign)."""
    if kind in _MESHES and _MESHES[kind].name in bpy.data.meshes:
        return _MESHES[kind]
    me = bpy.data.meshes.new(f"pvg_swarm_{kind}")
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=8, v_segments=6, radius=0.5,
                              matrix=Matrix.Diagonal((0.16, 0.42, 0.16, 1.0)))
    if kind == "bat":
        for sx in (1, -1):        # wing: root at body, tip outwards and up, scalloped trailing edge
            v = [bm.verts.new(p) for p in ((0.04 * sx, 0.14, 0.0), (0.52 * sx, 0.05, 0.22),
                                           (0.5 * sx, -0.10, 0.20), (0.30 * sx, -0.06, 0.10),
                                           (0.04 * sx, -0.14, 0.0))]
            bm.faces.new(v if sx > 0 else list(reversed(v)))
    else:                          # "bird": broader straight wings
        for sx in (1, -1):
            v = [bm.verts.new(p) for p in ((0.04 * sx, 0.12, 0.0), (0.55 * sx, 0.02, 0.12),
                                           (0.55 * sx, -0.08, 0.12), (0.04 * sx, -0.10, 0.0))]
            bm.faces.new(v if sx > 0 else list(reversed(v)))
    bm.to_mesh(me)
    bm.free()
    _MESHES[kind] = me
    return me


# ----------------------------------------------------------------------------- swarm


class Swarm:
    def __init__(self, name: str, count: int, leader, t: Tuple[float, float], stream: float, depth, spread,
                 source: Optional[Sequence[float]], emerge: Optional[Tuple[float, float]], travel: float,
                 size: float, flap_hz: float, kind: str, seed: int, color, semantic: str):
        w = world()
        if name in w.swarms:
            raise ValueError(f"swarm {name!r} already exists")
        self.name, self.count = name, int(count)
        self.leader = leader if callable(leader) else resolve_target(leader)
        self.t = (float(t[0]), float(t[1]))
        self.stream = float(stream)
        self.depth = float(depth) if depth is not None else None
        sp = spread if isinstance(spread, (tuple, list)) else (spread, spread, spread)
        self.spread = Vector(sp)
        self.source = Vector(source) if source is not None else None
        self.emerge = tuple(emerge) if emerge is not None else (self.t[0], self.t[0])
        self.travel = float(travel)
        self.size, self.flap_hz = float(size), float(flap_hz)
        rng = random.Random(seed)
        self.agents = []
        for i in range(self.count):
            u = (i + rng.random() * 0.5) / max(self.count, 1)
            self.agents.append({
                "delay": rng.random() * self.stream,
                "back": rng.random() * (self.depth or 0.0),
                "birth": self.emerge[0] + (self.emerge[1] - self.emerge[0]) * u,
                "noise": [[(rng.uniform(0.15, 0.6), rng.uniform(0, 6.283), rng.uniform(0.4, 1.0)) for _ in range(3)]
                          for _ in range(3)],
                "src": Vector((rng.gauss(0, 0.3), rng.gauss(0, 0.3), rng.gauss(0, 0.3))),
                "phase": rng.random(), "scale": size * rng.uniform(0.75, 1.25),
                "flap": flap_hz * rng.uniform(0.8, 1.25),
            })
        mesh = _bat_mesh(kind)
        coll = self.coll = bpy.data.collections.new(f"swarm_{name}")
        bpy.context.scene.collection.children.link(coll)
        self.objs = []
        col = tuple(color) if len(color) == 4 else (*color, 1.0)
        for i in range(self.count):
            o = bpy.data.objects.new(f"{name}.{i:04d}", mesh)
            o.color = col
            o["pvg_semantic"] = semantic
            o["pvg_swarm"] = name
            o.rotation_mode = "XYZ"
            coll.objects.link(o)
            self.objs.append(o)
        self.semantic = semantic
        self.stats = {}
        w.swarms[name] = self

    # ------------------------------------------------------------------ evaluation
    def _leader_table(self, t0: float, t1: float, dt: float):
        n = max(int(math.ceil((t1 - t0) / dt)), 1)
        ts = [t0 + k * dt for k in range(n + 1)]
        return ts, [Vector(self.leader(t)) for t in ts]

    def positions(self, last_frame: int):
        """Per-frame list of (pos or None) for every agent."""
        fps = world().fps
        dt = 1.0 / (2 * fps)
        lt0 = self.t[0] - self.stream - 0.1
        ts, ls = self._leader_table(lt0, max(self.t[1], last_frame / fps) + 0.1, dt)

        def L(t: float) -> Vector:
            k = (t - lt0) / dt
            i = min(max(int(k), 0), len(ls) - 2)
            u = min(max(k - i, 0.0), 1.0)
            return ls[i].lerp(ls[i + 1], u)

        cum = [0.0]
        for q0, q1 in zip(ls, ls[1:]):
            cum.append(cum[-1] + (q1 - q0).length)

        def S(t: float) -> float:          # leader arc length travelled at time t
            k = (t - lt0) / dt
            i = min(max(int(k), 0), len(cum) - 2)
            return cum[i] + (cum[i + 1] - cum[i]) * min(max(k - i, 0.0), 1.0)

        def trail(t: float, back: float) -> Vector:   # point `back` metres behind the leader on its trail
            target = S(t) - back
            if target <= 0.0:
                d0 = ls[1] - ls[0]
                return ls[0] + (d0.normalized() * target if d0.length > 1e-9 else Vector())
            j = min(max(bisect.bisect_right(cum, target) - 1, 0), len(cum) - 2)
            seg = cum[j + 1] - cum[j]
            return ls[j].lerp(ls[j + 1], (target - cum[j]) / seg if seg > 1e-9 else 0.0)

        out = []
        for f in range(last_frame + 1):
            t = f / fps
            row = []
            for a in self.agents:
                if t < a["birth"] or t > self.t[1]:
                    row.append(None)
                    continue
                n = Vector([sum(w * math.sin(6.283 * fr * t + ph) for fr, ph, w in a["noise"][ax]) / 1.6
                            for ax in range(3)])
                base = trail(t, a["back"]) if self.depth is not None else L(t - a["delay"])
                p = base + Vector((n.x * self.spread.x, n.y * self.spread.y, n.z * self.spread.z))
                if self.source is not None and self.travel > 0:
                    u = (t - a["birth"]) / self.travel
                    if u < 1.0:
                        s = u * u * (3 - 2 * u)
                        p = (self.source + a["src"]).lerp(p, s)
                row.append(p)
            out.append(row)
        return out

    def bake(self, last_frame: int, objects: bool = True) -> None:
        fps = world().fps
        P = self.positions(last_frame)
        nf = last_frame + 1
        cent, rad, vis = [], [], []
        for f in range(nf):
            pts = [p for p in P[f] if p is not None]
            vis.append(len(pts))
            if pts:
                c = sum(pts, Vector()) / len(pts)
                ds = sorted((p - c).length for p in pts)
                cent.append([round(v, 4) for v in c])
                rad.append(round(ds[int(0.9 * (len(ds) - 1))], 4))
            else:
                cent.append(None)
                rad.append(0.0)
        # per-agent positions for an evenly spaced sample of agents (for "never passes the camera",
        # "stays above ground", speed checks …) — [frame][k] -> [x,y,z] or None (not alive)
        idx = sorted({round(k * (self.count - 1) / max(SAMPLE - 1, 1)) for k in range(min(SAMPLE, self.count))})
        sample = [[[round(v, 3) for v in P[f][i]] if P[f][i] is not None else None for i in idx] for f in range(nf)]
        self.stats = {"count": self.count, "centroid": cent, "radius": rad, "visible": vis,
                      "semantic": self.semantic, "sample_ids": idx, "sample": sample}
        if not objects:
            return
        for i, (o, a) in enumerate(zip(self.objs, self.agents)):
            locs, rots, scales = [], [], []
            last_p, last_rot = None, (0.0, 0.0, 0.0)
            for f in range(nf):
                p = P[f][i]
                if p is None:
                    locs.append(tuple(last_p) if last_p is not None else (0.0, 0.0, -50.0))
                    rots.append(last_rot)
                    scales.append((0.0, 0.0, 0.0))
                    continue
                q = P[f + 1][i] if f + 1 < nf and P[f + 1][i] is not None else None
                v = (q - p) if q is not None else ((p - last_p) if last_p is not None else Vector((0, 1, 0)))
                if v.length > 1e-6:
                    yaw = math.atan2(v.y, v.x) - math.pi / 2
                    pitch = math.atan2(v.z, math.hypot(v.x, v.y))
                    last_rot = (pitch, 0.0, yaw)
                flap = math.sin(6.283 * (a["flap"] * f / fps + a["phase"]))
                s = a["scale"]
                locs.append(tuple(p))
                rots.append(last_rot)
                scales.append((s, s, s * flap))
                last_p = p
            bake_vector(o, "location", locs)
            bake_vector(o, "rotation_euler", rots)
            bake_vector(o, "scale", scales)


def swarm(name: str, count: int = 200, leader=None, t: Tuple[float, float] = (0.0, 10.0), stream: float = 2.0,
          depth: Optional[float] = None, spread: Union[float, Sequence[float]] = 1.5, source: Optional[Sequence[float]] = None,
          emerge: Optional[Tuple[float, float]] = None, travel: float = 1.0, size: float = 0.3,
          flap_hz: float = 7.0, kind: str = "bat", seed: int = 0, color=(0.30, 0.30, 0.33, 1.0),
          semantic: str = "animal") -> Swarm:
    """Create a swarm (see module docstring). count ≲ 600 keeps baking/rendering fast."""
    if leader is None:
        raise ValueError("swarm needs a leader (callable, pk.chase(cam), pk.path_leader(keys) or target)")
    return Swarm(name, count, leader, t, stream, depth, spread, source, emerge, travel, size, flap_hz, kind, seed,
                 color, semantic)
