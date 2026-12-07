"""Procedural white mannequin + exact root-motion blocking + layered poses / gestures.

Rig = hierarchy of Empty joints (all rest axes aligned with the actor root, which faces +Y);
clay ellipsoids are parented to the joints. ``trace.json`` records every joint's world
position per frame, so the rig doubles as a skeleton for checks / downstream control.

Root motion (walk / run / turn / arc / walk_to / walk_path / wait) is analytic and exact:
distances and turn angles are hit to float precision; the gait layer (leg / arm swing) is
derived from the travelled distance so step length matches ground speed (no foot skating
at nominal speeds).

Pose channels are semantic and mirrored for .L / .R:
  flex   — forward flexion (shoulder/hip: limb forward; elbow: bend; knee: bend back;
           spine/neck/head: bend forward; ankle/wrist: toe/hand up)
  side   — limbs: abduction (away from body); spine/neck/head: lean to actor's right
  twist  — axial rotation; spine/neck/head: turn LEFT (+)
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import bmesh
import bpy
from mathutils import Matrix, Vector

from .core import ease, resolve_target, world, wrap180

# ----------------------------------------------------------------------------- rig spec
# joint: (parent, rest offset in parent frame as fraction of height)
JOINTS: Dict[str, Tuple[Optional[str], Tuple[float, float, float]]] = {
    "hips": (None, (0.0, 0.0, 0.530)),
    "spine": ("hips", (0.0, 0.0, 0.070)),
    "chest": ("spine", (0.0, 0.0, 0.120)),
    "neck": ("chest", (0.0, 0.0, 0.120)),
    "head": ("neck", (0.0, 0.0, 0.050)),
    "shoulder.R": ("chest", (0.130, 0.0, 0.098)),
    "elbow.R": ("shoulder.R", (0.0, 0.0, -0.188)),
    "wrist.R": ("elbow.R", (0.0, 0.0, -0.145)),
    "shoulder.L": ("chest", (-0.130, 0.0, 0.098)),
    "elbow.L": ("shoulder.L", (0.0, 0.0, -0.188)),
    "wrist.L": ("elbow.L", (0.0, 0.0, -0.145)),
    "hip.R": ("hips", (0.052, 0.0, 0.0)),
    "knee.R": ("hip.R", (0.0, 0.0, -0.245)),
    "ankle.R": ("knee.R", (0.0, 0.0, -0.246)),
    "hip.L": ("hips", (-0.052, 0.0, 0.0)),
    "knee.L": ("hip.L", (0.0, 0.0, -0.245)),
    "ankle.L": ("knee.L", (0.0, 0.0, -0.246)),
}

# joint: list of (part name, centre, radii) in joint frame (fraction of height)
PARTS = {
    "hips": [("pelvis", (0, 0, 0.0), (0.095, 0.060, 0.055))],
    "spine": [("abdomen", (0, 0, 0.055), (0.085, 0.055, 0.070))],
    "chest": [("torso", (0, 0, 0.050), (0.110, 0.066, 0.088))],
    "neck": [("neckp", (0, 0, 0.025), (0.030, 0.030, 0.036))],
    "head": [("skull", (0, 0.004, 0.050), (0.054, 0.064, 0.068)),
             ("nose", (0, 0.062, 0.040), (0.012, 0.016, 0.014))],
    "shoulder": [("deltoid", (0, 0, 0.0), (0.036, 0.036, 0.036)),
                 ("upperarm", (0, 0, -0.094), (0.031, 0.031, 0.100))],
    "elbow": [("forearm", (0, 0, -0.072), (0.026, 0.026, 0.080))],
    "wrist": [("hand", (0, 0, -0.048), (0.022, 0.012, 0.050))],
    "hip": [("thigh", (0, 0, -0.122), (0.050, 0.050, 0.132))],
    "knee": [("shin", (0, 0, -0.122), (0.037, 0.037, 0.132))],
    "ankle": [("foot", (0, 0.038, -0.020), (0.030, 0.070, 0.022))],
}
VISOR_COLOR = (0.25, 0.27, 0.32, 1.0)

# (joint kind) -> channel -> (euler index, sign) ; side sign is mirrored for .L
_UP = {"flex": (0, -1), "side": (1, 1), "twist": (2, 1)}
_LIMB = {"flex": (0, 1), "side": (1, -1), "twist": (2, 1)}
AXES = {
    "hips": _UP, "spine": _UP, "chest": _UP, "neck": _UP, "head": _UP,
    "shoulder": _LIMB, "elbow": _LIMB, "wrist": _LIMB, "hip": _LIMB,
    "knee": {"flex": (0, -1), "side": (1, -1), "twist": (2, 1)},
    "ankle": {"flex": (0, 1), "side": (1, -1), "twist": (2, 1)},
}
CHANNELS = ("flex", "side", "twist")

L_THIGH, L_SHIN, ANKLE_H, HIP_H = 0.245, 0.246, 0.039, 0.530

# actor body points (fraction of height, actor-local, before posture drop)
POINTS = {
    "root": (0, 0, 0.0), "feet": (0, 0, 0.0), "hips": (0, 0, 0.53), "center": (0, 0, 0.55),
    "waist": (0, 0, 0.60), "chest": (0, 0, 0.72), "shoulders": (0, 0, 0.82), "neck": (0, 0, 0.86),
    "head": (0, 0, 0.935), "eyes": (0, 0.05, 0.94), "top": (0, 0, 1.0),
}

_UNIT_SPHERE = None


def _unit_sphere() -> bpy.types.Mesh:
    global _UNIT_SPHERE
    if _UNIT_SPHERE is None or _UNIT_SPHERE.name not in bpy.data.meshes:
        me = bpy.data.meshes.new("pvg_unit_sphere")
        bm = bmesh.new()
        bmesh.ops.create_uvsphere(bm, u_segments=20, v_segments=12, radius=1.0)
        for f in bm.faces:
            f.smooth = True
        bm.to_mesh(me)
        bm.free()
        _UNIT_SPHERE = me
    return _UNIT_SPHERE


def _kind(joint: str) -> str:
    return joint.split(".")[0]


def _side_sign(joint: str) -> int:
    return -1 if joint.endswith(".L") else 1


# ----------------------------------------------------------------------------- root segments


class _Seg:
    __slots__ = ("t0", "t1", "fn", "gait", "kind")

    def __init__(self, t0, t1, fn, gait, kind):
        self.t0, self.t1, self.fn, self.gait, self.kind = t0, t1, fn, gait, kind


def _trapezoid(distance: float, T: float, ramp: float):
    """Arc-length s(tau) with accel/decel ramps; s(T) == distance exactly."""
    r = min(ramp, T / 2.0)
    if T <= 0:
        return lambda tau: distance
    if r <= 1e-9:
        return lambda tau: distance * min(max(tau / T, 0.0), 1.0)
    vc = distance / (T - r)

    def s(tau):
        tau = min(max(tau, 0.0), T)
        if tau < r:
            return vc * tau * tau / (2 * r)
        if tau <= T - r:
            return vc * (tau - r / 2)
        return distance - vc * (T - tau) ** 2 / (2 * r)

    return s


def _catmull_rom(pts: List[Vector], samples: int = 24) -> List[Vector]:
    """Centripetal Catmull-Rom through pts (2D Vectors), densely sampled."""
    if len(pts) < 2:
        return list(pts)
    P = [pts[0] + (pts[0] - pts[1])] + list(pts) + [pts[-1] + (pts[-1] - pts[-2])]
    out = [pts[0].copy()]
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]

        def tj(ti, a, b):
            return ti + max((b - a).length, 1e-6) ** 0.5

        t0 = 0.0
        t1 = tj(t0, p0, p1)
        t2 = tj(t1, p1, p2)
        t3 = tj(t2, p2, p3)
        for k in range(1, samples + 1):
            t = t1 + (t2 - t1) * k / samples
            a1 = p0 * ((t1 - t) / (t1 - t0)) + p1 * ((t - t0) / (t1 - t0))
            a2 = p1 * ((t2 - t) / (t2 - t1)) + p2 * ((t - t1) / (t2 - t1))
            a3 = p2 * ((t3 - t) / (t3 - t2)) + p3 * ((t - t2) / (t3 - t2))
            b1 = a1 * ((t2 - t) / (t2 - t0)) + a2 * ((t - t0) / (t2 - t0))
            b2 = a2 * ((t3 - t) / (t3 - t1)) + a3 * ((t - t1) / (t3 - t1))
            out.append(b1 * ((t2 - t) / (t2 - t1)) + b2 * ((t - t1) / (t2 - t1)))
    return out


# ----------------------------------------------------------------------------- actor


class Actor:
    """A rigged white mannequin with a blocking timeline.

    Every motion method appends to the actor's timeline starting at ``t0`` (default: the
    end of the previous motion, ``actor.t``) and returns its end time, so calls chain::

        t = A.walk(5)          # 5 m forward at 1.3 m/s
        t = A.turn(30)         # left 30 deg  (A.turn(30, side="right") or A.turn(-30) = right)
        A.wave("R", t=t)       # gesture layered on top, does not move the root
    """

    WALK_SPEED = 1.3
    RUN_SPEED = 3.5

    def __init__(self, name: str, height: float = 1.75, pos=(0.0, 0.0), yaw: float = 0.0,
                 color=(0.93, 0.92, 0.90, 1.0), ref_image: Optional[str] = None):
        w = world()
        if name in w.actors:
            raise ValueError(f"actor {name!r} already exists")
        self.name, self.H = name, float(height)
        self.ref_image = ref_image
        self.color = tuple(color) if len(color) == 4 else (*color, 1.0)
        self._pos0 = Vector((pos[0], pos[1]))
        self._yaw0 = float(yaw)
        self._pos, self._yaw, self.t = self._pos0.copy(), self._yaw0, 0.0
        self.segs: List[_Seg] = []
        self.keys: Dict[Tuple[str, str], List[Tuple[float, float]]] = {}
        self.pose_end = 0.0
        self._build()
        w.actors[name] = self

    # ------------------------------------------------------------------ build
    def _build(self):
        H = self.H
        scene = bpy.context.scene
        self.root = bpy.data.objects.new(self.name, None)
        self.root.empty_display_type = "ARROWS"
        self.root.empty_display_size = 0.3
        self.root["pvg_semantic"] = "human"
        self.root["pvg_actor"] = self.name
        self.root["pvg_height"] = H
        scene.collection.objects.link(self.root)
        self.joints: Dict[str, bpy.types.Object] = {}
        for jn, (parent, off) in JOINTS.items():
            e = bpy.data.objects.new(f"{self.name}.{jn}", None)
            e.empty_display_size = 0.04
            e.parent = self.joints[parent] if parent else self.root
            e.location = Vector(off) * H
            e.rotation_mode = "XYZ"
            scene.collection.objects.link(e)
            self.joints[jn] = e
            for pname, c, r in PARTS.get(_kind(jn), []):
                suffix = "." + jn.split(".")[1] if "." in jn else ""
                p = bpy.data.objects.new(f"{self.name}.{pname}{suffix}", _unit_sphere())
                p.parent = e
                p.location = Vector(c) * H
                p.scale = Vector(r) * H
                p.color = self.color
                p["pvg_semantic"] = "human"
                p["pvg_actor"] = self.name
                scene.collection.objects.link(p)
        # dark visor so facing direction reads clearly on a white model
        v = bpy.data.objects.new(f"{self.name}.visor", _unit_sphere())
        v.parent = self.joints["head"]
        v.location = Vector((0, 0.052, 0.058)) * H
        v.scale = Vector((0.042, 0.016, 0.013)) * H
        v.color = VISOR_COLOR
        v["pvg_semantic"] = "human"
        v["pvg_actor"] = self.name
        scene.collection.objects.link(v)

    # ------------------------------------------------------------------ state queries
    @property
    def pos(self) -> Vector:
        """Root position (x, y) at the end of the current timeline."""
        return self._pos.copy()

    @property
    def yaw(self) -> float:
        return self._yaw

    def state(self, t: float) -> Tuple[float, float, float]:
        """(x, y, yaw_deg) of the root at time t."""
        cur = (self._pos0.x, self._pos0.y, self._yaw0)
        for s in self.segs:
            if t < s.t0:
                break
            cur = s.fn(min(t, s.t1))
        return cur

    def forward(self, t: float) -> Vector:
        y = math.radians(self.state(t)[2])
        return Vector((math.cos(y), math.sin(y), 0.0))

    def point(self, name: str = "center"):
        """Analytic world-space body point f(t). Names: root feet hips center waist chest
        shoulders neck head eyes top, or a joint name (rest pose, e.g. 'wrist.R')."""
        if name in POINTS:
            local = Vector(POINTS[name]) * self.H
        elif name in self.joints:
            jn = name
            chain = []
            while jn:
                chain.append(jn)
                jn = JOINTS[jn][0]
            local = sum((Vector(JOINTS[j][1]) for j in chain), Vector()) * self.H
        else:
            raise KeyError(f"unknown body point {name!r}; use {list(POINTS)} or a joint name")
        scale_drop = 0.0 if name in ("root", "feet") else 1.0

        def fn(t, local=local):
            x, y, yaw = self.state(t)
            a = math.radians(yaw - 90.0)
            ca, sa = math.cos(a), math.sin(a)
            drop = self._eval(("hips", "drop"), t) * scale_drop
            return Vector((x + ca * local.x - sa * local.y, y + sa * local.x + ca * local.y, local.z - drop))

        return fn

    # ------------------------------------------------------------------ timeline core
    def _start(self, t0: Optional[float]) -> float:
        t0 = self.t if t0 is None else float(t0)
        if t0 < self.t - 1e-6:
            raise ValueError(f"{self.name}: root motion at t={t0:.3f}s overlaps previous motion "
                             f"(ends {self.t:.3f}s). Root moves are sequential; gestures/poses may overlap.")
        return t0

    def _push(self, t0, t1, fn, gait, kind):
        self.segs.append(_Seg(t0, t1, fn, gait, kind))
        x, y, yaw = fn(t1)
        self._pos, self._yaw, self.t = Vector((x, y)), yaw, t1
        return t1

    # ------------------------------------------------------------------ locomotion
    def walk(self, distance: Optional[float] = None, duration: Optional[float] = None,
             speed: Optional[float] = None, direction: float = 0.0, t0: Optional[float] = None,
             ramp: float = 0.35, gait: str = "walk") -> float:
        """Translate along (facing + direction) — direction 0 forward, 180 backward, 90 strafe left.

        Give any two of distance / duration / speed (speed defaults to 1.3 m/s walk).
        Facing is unchanged. Returns end time.
        """
        t0 = self._start(t0)
        default_v = self.RUN_SPEED if gait == "run" else self.WALK_SPEED
        if distance is not None and duration is not None:
            T, d = float(duration), float(distance)
        elif distance is not None:
            v = float(speed or default_v)
            T, d = distance / v + min(ramp, distance / v), float(distance)
        elif duration is not None:
            v = float(speed or default_v)
            T = float(duration)
            d = v * (T - min(ramp, T / 2))
        else:
            raise ValueError("walk: give distance and/or duration")
        if d < 0:
            d, direction = -d, direction + 180.0
        s = _trapezoid(d, T, ramp)
        p0, yaw = self._pos.copy(), self._yaw
        a = math.radians(yaw + direction)
        dx, dy = math.cos(a), math.sin(a)

        def fn(t):
            k = s(t - t0)
            return (p0.x + dx * k, p0.y + dy * k, yaw)

        return self._push(t0, t0 + T, fn, gait, "walk")

    def run(self, distance: Optional[float] = None, duration: Optional[float] = None,
            speed: Optional[float] = None, **kw) -> float:
        kw.setdefault("ramp", 0.5)
        return self.walk(distance, duration, speed, gait="run", **kw)

    def turn(self, deg: float, duration: Optional[float] = None, t0: Optional[float] = None,
             side: Optional[str] = None, curve: str = "in_out") -> float:
        """Turn in place. +deg = left (CCW). Or ``turn(30, side="right")``."""
        if side is not None:
            if side not in ("left", "right"):
                raise ValueError("side must be 'left' or 'right'")
            deg = abs(deg) * (1 if side == "left" else -1)
        t0 = self._start(t0)
        T = float(duration) if duration is not None else 0.35 + abs(deg) / 180.0 * 0.9
        p0, y0 = self._pos.copy(), self._yaw

        def fn(t):
            return (p0.x, p0.y, y0 + deg * ease((t - t0) / T if T > 0 else 1.0, curve))

        return self._push(t0, t0 + T, fn, "turn", "turn")

    def face(self, target, duration: Optional[float] = None, t0: Optional[float] = None) -> float:
        """Turn in place to face a target (point/actor/prop name) or an absolute yaw (number)."""
        if isinstance(target, (int, float)):
            want = float(target)
        else:
            p = resolve_target(target)(self.t if t0 is None else t0)
            want = math.degrees(math.atan2(p.y - self._pos.y, p.x - self._pos.x))
        d = wrap180(want - self._yaw)
        if abs(d) < 1e-6:
            return self._start(t0)
        return self.turn(d, duration, t0)

    def arc(self, deg: float, radius: float, speed: Optional[float] = None,
            duration: Optional[float] = None, t0: Optional[float] = None, ramp: float = 0.35,
            gait: str = "walk") -> float:
        """Walk along a circular arc while turning by deg (+ left) with the given radius."""
        t0 = self._start(t0)
        L = abs(math.radians(deg)) * radius
        v = float(speed or (self.RUN_SPEED if gait == "run" else self.WALK_SPEED))
        T = float(duration) if duration is not None else L / v + min(ramp, L / v)
        s = _trapezoid(L, T, ramp)
        p0, y0 = self._pos.copy(), self._yaw
        sgn = 1.0 if deg >= 0 else -1.0
        n = math.radians(y0 + 90.0 * sgn)
        c = Vector((p0.x + radius * math.cos(n), p0.y + radius * math.sin(n)))
        a0 = math.atan2(p0.y - c.y, p0.x - c.x)

        def fn(t):
            phi = s(t - t0) / radius * sgn
            return (c.x + radius * math.cos(a0 + phi), c.y + radius * math.sin(a0 + phi),
                    y0 + math.degrees(phi))

        return self._push(t0, t0 + T, fn, gait, "arc")

    def walk_to(self, point, speed: Optional[float] = None, t0: Optional[float] = None,
                face_first: bool = True, gait: str = "walk", stop_short: float = 0.0) -> float:
        """Turn to face the point (if needed) then walk straight to it (minus stop_short metres)."""
        p = resolve_target(point)(self.t if t0 is None else t0)
        d = Vector((p.x, p.y)) - self._pos
        if d.length < 1e-6:
            return self._start(t0)
        t = self.t if t0 is None else t0
        if face_first:
            t = self.face(math.degrees(math.atan2(d.y, d.x)), t0=t)
        return self.walk(max(d.length - stop_short, 0.0), speed=speed, t0=t, gait=gait)

    def walk_path(self, points: Sequence[Sequence[float]], speed: Optional[float] = None,
                  t0: Optional[float] = None, smooth: bool = True, gait: str = "walk",
                  ramp: float = 0.35) -> float:
        """Walk through way-points. smooth=True follows a Catmull-Rom spline with heading =
        path tangent; smooth=False does turn-in-place + straight walk per leg."""
        pts = [Vector((p[0], p[1])) for p in points]
        if not smooth:
            t = self.t if t0 is None else t0
            for p in pts:
                t = self.walk_to((p.x, p.y, 0), speed=speed, t0=t, gait=gait)
            return t
        curve = _catmull_rom([self._pos.copy()] + pts)
        cum = [0.0]
        for a, b in zip(curve, curve[1:]):
            cum.append(cum[-1] + (b - a).length)
        L = cum[-1]
        first = curve[1] - curve[0]
        t = self.face(math.degrees(math.atan2(first.y, first.x)), t0=t0)
        v = float(speed or (self.RUN_SPEED if gait == "run" else self.WALK_SPEED))
        T = L / v + min(ramp, L / v)
        s = _trapezoid(L, T, ramp)
        ts = t
        import bisect

        unwrapped = [math.degrees(math.atan2(first.y, first.x))]
        for a, b in zip(curve[1:], curve[2:]):
            d = b - a
            h = math.degrees(math.atan2(d.y, d.x))
            unwrapped.append(unwrapped[-1] + wrap180(h - unwrapped[-1]))
        unwrapped.append(unwrapped[-1])
        yaw_offset = self._yaw - unwrapped[0]

        def fn(tt):
            k = s(tt - ts)
            i = min(max(bisect.bisect_right(cum, k) - 1, 0), len(curve) - 2)
            seg = cum[i + 1] - cum[i]
            u = (k - cum[i]) / seg if seg > 1e-9 else 0.0
            p = curve[i].lerp(curve[i + 1], u)
            yaw = unwrapped[i] + (unwrapped[min(i + 1, len(unwrapped) - 1)] - unwrapped[i]) * u
            return (p.x, p.y, yaw + yaw_offset)

        return self._push(ts, ts + T, fn, gait, "path")

    def wait(self, duration: float, t0: Optional[float] = None) -> float:
        """Stand still (advance the timeline)."""
        t0 = self._start(t0)
        p0, y0 = self._pos.copy(), self._yaw
        return self._push(t0, t0 + duration, lambda t: (p0.x, p0.y, y0), None, "wait")

    idle = wait

    def teleport(self, pos, yaw: Optional[float] = None, t0: Optional[float] = None) -> float:
        """Hard cut of position (use only between shots)."""
        t0 = self._start(t0)
        p, y = Vector((pos[0], pos[1])), self._yaw if yaw is None else float(yaw)
        return self._push(t0, t0, lambda t: (p.x, p.y, y), None, "teleport")

    # ------------------------------------------------------------------ pose layer
    def _eval(self, ch: Tuple[str, str], t: float) -> float:
        ks = self.keys.get(ch)
        if not ks:
            return 0.0
        if t <= ks[0][0]:
            return ks[0][1]
        for (ta, va), (tb, vb) in zip(ks, ks[1:]):
            if ta <= t <= tb:
                return va if tb - ta < 1e-9 else va + (vb - va) * ease((t - ta) / (tb - ta))
        return ks[-1][1]

    def _key(self, ch, t, v):
        ks = self.keys.setdefault(ch, [])
        ks.append((float(t), float(v)))
        ks.sort(key=lambda k: k[0])
        self.pose_end = max(self.pose_end, t)

    def pose(self, joint: str, t: Optional[float] = None, dur: float = 0.4,
             flex: Optional[float] = None, side: Optional[float] = None, twist: Optional[float] = None,
             hold: Optional[float] = None) -> float:
        """Blend a joint to new channel values (degrees) over ``dur`` starting at t.

        Added on top of the procedural gait. If ``hold`` is given, the joint returns to its
        previous value after holding for ``hold`` seconds. Returns end time.
        """
        if joint not in JOINTS:
            raise KeyError(f"unknown joint {joint!r}; joints: {list(JOINTS)}")
        t = self.t if t is None else float(t)
        end = t + dur
        for ch, v in (("flex", flex), ("side", side), ("twist", twist)):
            if v is None:
                continue
            prev = self._eval((joint, ch), t)
            self._key((joint, ch), t, prev)
            self._key((joint, ch), t + dur, v)
            if hold is not None:
                self._key((joint, ch), t + dur + hold, v)
                self._key((joint, ch), t + dur + hold + dur, prev)
                end = t + 2 * dur + hold
        self.pose_end = max(self.pose_end, end)
        return end

    def _set_drop(self, t, dur, drop):
        prev = self._eval(("hips", "drop"), t)
        self._key(("hips", "drop"), t, prev)
        self._key(("hips", "drop"), t + dur, drop)

    def _leg_drop(self, hip_flex: float, knee_flex: float) -> float:
        a, b = math.radians(hip_flex), math.radians(knee_flex)
        h = L_THIGH * math.cos(a) + L_SHIN * math.cos(b - a) + ANKLE_H
        return (HIP_H - h) * self.H

    # ------------------------------------------------------------------ gestures / postures
    def sit(self, t: Optional[float] = None, dur: float = 1.0) -> float:
        """Sit down in place (pelvis joint ends ~0.29*H above ground — put a seat under it)."""
        t = self.t if t is None else t
        for s in "LR":
            self.pose(f"hip.{s}", t, dur, flex=90)
            self.pose(f"knee.{s}", t, dur, flex=90)
        self.pose("spine", t, dur, flex=-5)
        self._set_drop(t, dur, self._leg_drop(90, 90))
        return t + dur

    def crouch(self, t: Optional[float] = None, dur: float = 0.6) -> float:
        t = self.t if t is None else t
        for s in "LR":
            self.pose(f"hip.{s}", t, dur, flex=100)
            self.pose(f"knee.{s}", t, dur, flex=130)
            self.pose(f"ankle.{s}", t, dur, flex=25)
        self.pose("spine", t, dur, flex=25)
        self._set_drop(t, dur, self._leg_drop(100, 130))
        return t + dur

    def stand(self, t: Optional[float] = None, dur: float = 1.0) -> float:
        """Return every posture channel to neutral."""
        t = self.t if t is None else t
        for (j, ch) in list(self.keys):
            if j == "hips" and ch == "drop":
                continue
            self.pose(j, t, dur, **{ch: 0.0})
        self._set_drop(t, dur, 0.0)
        return t + dur

    def wave(self, side: str = "R", t: Optional[float] = None, duration: float = 2.0, cycles: int = 3) -> float:
        t = self.t if t is None else t
        sh, el = f"shoulder.{side}", f"elbow.{side}"
        self.pose(sh, t, 0.4, side=95, flex=10)
        self.pose(el, t, 0.4, side=80)
        n = cycles * 2
        dt = max(duration - 0.8, 0.2) / n
        for i in range(n):
            self.pose(el, t + 0.4 + i * dt, dt, side=55 if i % 2 == 0 else 105)
        end = t + 0.4 + n * dt
        self.pose(sh, end, 0.4, side=0, flex=0)
        self.pose(el, end, 0.4, side=0)
        return end + 0.4

    def raise_hand(self, side: str = "R", t: Optional[float] = None, hold: float = 1.0) -> float:
        t = self.t if t is None else t
        self.pose(f"elbow.{side}", t, 0.4, flex=20, hold=hold)
        return self.pose(f"shoulder.{side}", t, 0.4, side=165, hold=hold)

    def point_at(self, target, side: str = "R", t: Optional[float] = None, hold: float = 1.5) -> float:
        """Raise an arm toward a target (approx: shoulder flex/abduct from target bearing)."""
        t = self.t if t is None else t
        p = resolve_target(target)(t)
        x, y, yaw = self.state(t)
        bearing = wrap180(math.degrees(math.atan2(p.y - y, p.x - x)) - yaw)  # + = to actor's left
        sgn = 1 if side == "R" else -1
        abduct = max(-30.0, min(110.0, -bearing * sgn))
        flex = max(0.0, 90.0 - abs(abduct))
        self.pose(f"shoulder.{side}", t, 0.5, flex=flex + 0.0, side=abduct, hold=hold)
        return self.look(target, t=t, dur=0.4, hold=hold)

    def look(self, target=None, yaw: Optional[float] = None, t: Optional[float] = None, dur: float = 0.5,
             hold: Optional[float] = None) -> float:
        """Turn head (+30% chest) toward a target or by a relative yaw (deg, + left)."""
        t = self.t if t is None else t
        if target is not None:
            p = resolve_target(target)(t)
            x, y, ay = self.state(t)
            yaw = wrap180(math.degrees(math.atan2(p.y - y, p.x - x)) - ay)
        yaw = max(-100.0, min(100.0, float(yaw or 0.0)))
        self.pose("chest", t, dur, twist=yaw * 0.3, hold=hold)
        return self.pose("head", t, dur, twist=yaw * 0.7, hold=hold)

    def nod(self, t: Optional[float] = None, times: int = 2) -> float:
        t = self.t if t is None else t
        for i in range(times):
            self.pose("head", t + i * 0.5, 0.25, flex=18)
            self.pose("head", t + i * 0.5 + 0.25, 0.25, flex=0)
        return t + times * 0.5

    def shake_head(self, t: Optional[float] = None, times: int = 2) -> float:
        t = self.t if t is None else t
        for i in range(times):
            self.pose("head", t + i * 0.5, 0.25, twist=25)
            self.pose("head", t + i * 0.5 + 0.25, 0.25, twist=-25)
        return self.pose("head", t + times * 0.5, 0.2, twist=0)

    # ------------------------------------------------------------------ bake
    def _gait(self, n_frames: int):
        """Per-frame gait channels derived from root motion."""
        fps = world().fps
        H = self.H
        states = [self.state(f / fps) for f in range(n_frames + 1)]
        v = [0.0] * (n_frames + 1)
        w = [0.0] * (n_frames + 1)
        for f in range(1, n_frames + 1):
            (x0, y0, a0), (x1, y1, a1) = states[f - 1], states[f]
            v[f] = math.hypot(x1 - x0, y1 - y0) * fps
            w[f] = abs(a1 - a0) * fps
        v[0], w[0] = v[min(1, n_frames)], w[min(1, n_frames)]

        def step_len(sp):
            if sp <= self.WALK_SPEED:
                return H * (0.25 + 0.15 * sp / self.WALK_SPEED)
            return H * 0.40 * (1 + 0.6 * min(1.0, (sp - self.WALK_SPEED) / 2.2))

        amp_t = []
        for f in range(n_frames + 1):
            a = min(v[f] / 0.9, 1.0) if v[f] > 0.03 else 0.0
            if w[f] > 15.0:
                a = max(a, 0.45)
            amp_t.append(a)
        # zero-phase smoothing of amplitude
        k = math.exp(-1.0 / (0.12 * fps))
        amp = amp_t[:]
        for f in range(1, len(amp)):
            amp[f] = k * amp[f - 1] + (1 - k) * amp[f]
        for f in range(len(amp) - 2, -1, -1):
            amp[f] = k * amp[f + 1] + (1 - k) * amp[f]
        # gait cycle phase: one cycle = two steps = 2 * step_len of travel (zero-slip stance)
        phase, ph = [], 0.0
        for f in range(n_frames + 1):
            sp = v[f]
            turning = w[f] > 15 and sp < 0.3
            if turning:
                ph += (w[f] / fps) / 120.0          # ~one cycle per 120 deg of turning
            elif sp > 0.03:
                ph += (sp / fps) / (2 * step_len(sp))
            phase.append(ph)
        L1, L2 = L_THIGH * H, L_SHIN * H
        Lmax, ank = L1 + L2, ANKLE_H * H
        z_rest = HIP_H * H
        out = []
        for f in range(n_frames + 1):
            a, sp = amp[f], v[f]
            run = min(max((sp - 2.0) / 1.2, 0.0), 1.0)
            turning = w[f] > 15 and sp < 0.3
            duty = 0.62 - 0.24 * run                 # stance fraction of the cycle
            step = 0.0 if turning else step_len(max(sp, 0.3))
            # stance excursion of each foot (m); full while moving => planted foot has zero slip
            E = 2 * duty * step * (1.0 if sp > 0.03 else a)
            lift = H * (0.035 if turning else 0.045 + 0.09 * run) * a
            feet = {}
            for side, off in (("R", 0.0), ("L", 0.5)):
                u = (phase[f] + off) % 1.0
                if u < duty:                          # stance: foot slides back linearly == ground speed
                    x, z, stance = E / 2 - E * u / duty, 0.0, True
                else:                                 # swing: eased return + clearance arc
                    s = (u - duty) / (1 - duty)
                    x, z, stance = -E / 2 + E * ease(s), lift * math.sin(math.pi * s), False
                feet[side] = (x, z, stance)
            # pelvis height: lowest that keeps every stance leg reachable (slightly bent)
            rf = (1.0 - 0.015 * a) * Lmax            # standing still == exact rest pose
            reach = [math.sqrt(max(rf ** 2 - x * x, 0.0)) for (x, z, st) in feet.values() if st]
            hz = ank + (min(reach) if reach else rf * math.cos(math.radians(14)))
            hz -= a * run * 0.02 * H
            ch = {}
            for side, (x, z, _) in feet.items():
                dx, dz = x, -(hz - (ank + z))
                D = min(max(math.hypot(dx, dz), abs(L1 - L2) + 1e-4), Lmax * 0.9999)
                k = math.acos(max(-1.0, min(1.0, (D * D - L1 * L1 - L2 * L2) / (2 * L1 * L2))))
                th = math.atan2(dx, -dz) + math.atan2(L2 * math.sin(k), L1 + L2 * math.cos(k))
                ch[(f"hip.{side}", "flex")] = math.degrees(th)
                ch[(f"knee.{side}", "flex")] = math.degrees(k)
                ch[(f"ankle.{side}", "flex")] = -math.degrees(th - k)   # keep foot flat
            xr = feet["R"][0] / (E / 2) if E > 1e-6 else 0.0
            xl = feet["L"][0] / (E / 2) if E > 1e-6 else 0.0
            for side, opp in (("R", xl), ("L", xr)):   # arms swing with the opposite leg
                ch[(f"shoulder.{side}", "flex")] = a * (16 + 24 * run) * opp
                ch[(f"shoulder.{side}", "side")] = a * 4
                ch[(f"elbow.{side}", "flex")] = a * (14 + 70 * run) + a * 8 * max(0.0, opp)
            ch[("chest", "twist")] = a * (5 + 4 * run) * xl
            ch[("hips", "twist")] = -a * 4 * xl
            ch[("spine", "flex")] = a * 8 * run
            out.append((ch, hz - z_rest))
        return states, out

    def bake(self, last_frame: int) -> None:
        from .core import bake_vector

        fps = world().fps
        states, gait = self._gait(last_frame)
        yaw_unwrapped, prev = [], None
        for (_, _, yw) in states:
            if prev is not None:
                yw = prev + wrap180(yw - prev)
            yaw_unwrapped.append(yw)
            prev = yw
        bake_vector(self.root, "location", [(x, y, 0.0) for (x, y, _) in states])
        bake_vector(self.root, "rotation_euler", [(0.0, 0.0, math.radians(yw - 90.0)) for yw in yaw_unwrapped])
        for jn, obj in self.joints.items():
            kind, sgn = _kind(jn), _side_sign(jn)
            rows = []
            for f in range(last_frame + 1):
                t = f / fps
                ch_g = gait[f][0]
                e = [0.0, 0.0, 0.0]
                for ch in CHANNELS:
                    val = ch_g.get((jn, ch), 0.0) + self._eval((jn, ch), t)
                    idx, s = AXES[kind][ch]
                    if ch == "side" and kind not in ("hips", "spine", "chest", "neck", "head"):
                        s *= sgn
                    e[idx] += math.radians(val) * s
                rows.append(e)
            bake_vector(obj, "rotation_euler", rows)
        hips = self.joints["hips"]
        z0 = JOINTS["hips"][1][2] * self.H
        bake_vector(hips, "location",
                    [(0.0, 0.0, z0 + gait[f][1] - self._eval(("hips", "drop"), f / fps))
                     for f in range(last_frame + 1)])


def actor(name: str, height: float = 1.75, pos=(0.0, 0.0), yaw: float = 0.0, **kw) -> Actor:
    """Create a mannequin actor. yaw: deg CCW from +X (0 = facing +X)."""
    return Actor(name, height=height, pos=pos, yaw=yaw, **kw)
