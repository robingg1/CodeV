"""Cinematography helpers: shot-size framing, follow, orbit, dolly/truck/pedestal/crane,
pan/tilt/roll, zoom, dolly-zoom, spline paths, handheld noise, aim-with-screen-placement.

Camera orientation is (heading, tilt, roll) in degrees: heading CCW from +X (same as actor
yaw), tilt + = looking up, roll + = CCW about the view axis. A camera may *aim* at a target:
its orientation is then solved every frame so the target lands at ``screen`` (x, y in [0,1],
origin top-left). Sensor: 36 mm wide, horizontal fit.

Every move takes ``t=(start, end)`` (or ``t=start, duration=…``); start defaults to the end of
the camera's previous move (``cam.t``). Between / after moves the camera holds position, and
keeps aiming if it was aiming. Moves compose: each one starts from the camera state at its
start time, so ``frame → follow → orbit → push_in`` chains naturally.
"""

from __future__ import annotations

import bisect
import math
from typing import List, Optional, Sequence, Tuple, Union

import bpy
from mathutils import Matrix, Vector

from .core import bake_channel, bake_vector, ease, resolve_target, world, wrap180
from .mannequin import Actor, _catmull_rom

SENSOR_W = 36.0

# shot sizes: (bottom, top) of the frame as fractions of subject height (frame height covers it)
SIZES = {
    "ECU": (0.895, 0.985), "CU": (0.80, 1.03), "MCU": (0.70, 1.04), "MS": (0.52, 1.06),
    "MLS": (0.33, 1.07), "FS": (-0.06, 1.08), "LS": (-0.06, 1.08),
    "WS": (0.5 - 1.25, 0.5 + 1.25), "EWS": (0.5 - 3.5, 0.5 + 3.5),
}
SIZE_ALIASES = {"CLOSEUP": "CU", "CLOSE": "CU", "MEDIUM": "MS", "FULL": "FS", "WIDE": "WS",
                "LONG": "LS", "COWBOY": "MLS", "EXTREME_CLOSEUP": "ECU", "EXTREME_WIDE": "EWS"}

TimeSpec = Union[None, float, Tuple[float, float]]


class CamState:
    __slots__ = ("pos", "h", "e", "r", "f", "aim", "screen", "aim_w")

    def __init__(self, pos, h=90.0, e=0.0, r=0.0, f=35.0, aim=None, screen=(0.5, 0.5), aim_w=1.0):
        self.pos, self.h, self.e, self.r, self.f = Vector(pos), h, e, r, f
        self.aim, self.screen, self.aim_w = aim, tuple(screen), aim_w

    def copy(self, **kw) -> "CamState":
        s = CamState(self.pos.copy(), self.h, self.e, self.r, self.f, self.aim, self.screen, self.aim_w)
        for k, v in kw.items():
            setattr(s, k, v)
        return s


# ----------------------------------------------------------------------------- geometry


def tan_half(f: float) -> Tuple[float, float]:
    w, h = world().resolution
    th = SENSOR_W / 2.0 / f
    return th, th * h / w


def basis(h: float, e: float, r: float = 0.0):
    hr, er, rr = math.radians(h), math.radians(e), math.radians(r)
    fwd = Vector((math.cos(er) * math.cos(hr), math.cos(er) * math.sin(hr), math.sin(er)))
    right = Vector((math.sin(hr), -math.cos(hr), 0.0))
    up = Vector((-math.cos(hr) * math.sin(er), -math.sin(hr) * math.sin(er), math.cos(er)))
    if rr:
        right, up = right * math.cos(rr) + up * math.sin(rr), -right * math.sin(rr) + up * math.cos(rr)
    return fwd, right, up


def direction_angles(d: Vector) -> Tuple[float, float]:
    return math.degrees(math.atan2(d.y, d.x)), math.degrees(math.atan2(d.z, math.hypot(d.x, d.y)))


def solve_aim(C: Vector, P: Vector, screen=(0.5, 0.5), f: float = 35.0, r: float = 0.0) -> Tuple[float, float]:
    """(heading, tilt) so that world point P projects to ``screen`` from camera position C."""
    th, tv = tan_half(f)
    cx, cy = (2 * screen[0] - 1) * th, (1 - 2 * screen[1]) * tv
    rr = math.radians(r)
    ux, uy = cx * math.cos(rr) - cy * math.sin(rr), cx * math.sin(rr) + cy * math.cos(rr)
    az_d, el_d = math.atan2(ux, 1.0), math.atan2(uy, math.hypot(ux, 1.0))
    w = P - C
    if w.length < 1e-6:
        return 90.0, 0.0
    h, e = direction_angles(w)
    for _ in range(12):
        fwd, right, up = basis(h, e)
        x, y, z = w.dot(right), w.dot(up), w.dot(fwd)
        az, el = math.atan2(x, z), math.atan2(y, math.hypot(x, z))
        dh, de = math.degrees(az - az_d), math.degrees(el - el_d)
        h -= dh
        e += de
        if abs(dh) < 1e-5 and abs(de) < 1e-5:
            break
    return h, e


def _lerp_angle(a, b, u):
    return a + wrap180(b - a) * u


def _actor_point(A: Actor, zfrac: float):
    def fn(t):
        x, y, _ = A.state(t)
        return Vector((x, y, zfrac * A.H - A._eval(("hips", "drop"), t)))

    return fn


def _blend_aim(old, new, a: float, dur: float = 0.6):
    """Switching aim targets mid-move would pop the orientation; slide the aim point instead."""
    if old is None or old is new:
        return new

    def fn(t):
        u = ease((t - a) / dur) if dur > 0 else 1.0
        return new(t) if u >= 1.0 else old(t).lerp(new(t), u)

    return fn


def _size_band(size) -> Tuple[float, float]:
    key = str(size).upper()
    key = SIZE_ALIASES.get(key, key)
    if key not in SIZES:
        raise ValueError(f"unknown shot size {size!r}; use {list(SIZES)}")
    return SIZES[key]


# ----------------------------------------------------------------------------- camera


class _Seg:
    __slots__ = ("t0", "t1", "fn", "kind")

    def __init__(self, t0, t1, fn, kind):
        self.t0, self.t1, self.fn, self.kind = t0, t1, fn, kind


class Camera:
    def __init__(self, name: str, focal: float = 35.0, pos: Sequence[float] = (0.0, -8.0, 1.6),
                 look_at=None, heading: Optional[float] = None, tilt: float = 0.0):
        w = world()
        if name in w.cameras:
            raise ValueError(f"camera {name!r} already exists")
        self.name = name
        data = bpy.data.cameras.new(name)
        data.sensor_fit = "HORIZONTAL"
        data.sensor_width = SENSOR_W
        data.clip_start, data.clip_end = 0.05, 1000.0
        data.lens = focal
        self.obj = bpy.data.objects.new(name, data)
        self.obj.rotation_mode = "XYZ"
        bpy.context.scene.collection.objects.link(self.obj)
        p = Vector(pos)
        if look_at is not None:
            init = CamState(p, f=focal, aim=resolve_target(look_at))
        else:
            init = CamState(p, h=90.0 if heading is None else heading, e=tilt, f=focal)
        self.init = init
        self.segs: List[_Seg] = []
        # additive layers on top of the base move: (t0, t1, fn(t) -> (dpos, dh, de, dr, df), hold_after)
        self.layers: List[Tuple[float, float, callable, bool]] = []
        self.t = 0.0
        w.cameras[name] = self

    # ------------------------------------------------------------------ evaluation
    def state_at(self, t: float) -> CamState:
        cur = None
        for s in self.segs:
            if t < s.t0:
                break
            cur = s
        if cur is None:
            return self.segs[0].fn(self.segs[0].t0) if self.segs else self.init
        return cur.fn(min(t, cur.t1))

    def orient(self, st: CamState, t: float) -> Tuple[float, float, float]:
        h, e = st.h, st.e
        if st.aim is not None:
            ha, ea = solve_aim(st.pos, st.aim(t), st.screen, st.f, st.r)
            h, e = _lerp_angle(h, ha, st.aim_w), e + (ea - e) * st.aim_w
        return h, e, st.r

    def pose(self, t: float):
        """Final (pos, heading, tilt, roll, focal) at time t, including additive layers
        (handheld, and roll/pan/tilt/zoom with over=True)."""
        st = self.state_at(t)
        f = st.f
        for (a, b, fn, hold) in self.layers:     # focal first: aiming depends on it
            if t >= a and (t <= b or hold):
                f += fn(min(t, b))[4]
        h, e, r = self.orient(st.copy(f=f), t)
        pos = st.pos.copy()
        for (a, b, fn, hold) in self.layers:
            if t >= a and (t <= b or hold):
                dp, dh, de, dr, _ = fn(min(t, b))
                pos += dp
                h, e, r = h + dh, e + de, r + dr
        return pos, h, e, r, f

    def _layer(self, a: float, b: float, dh: float = 0.0, de: float = 0.0, dr: float = 0.0, df: float = 0.0,
               curve: str = "in_out") -> float:
        zero = Vector((0.0, 0.0, 0.0))

        def fn(tt):
            u = ease((tt - a) / (b - a), curve) if b > a else 1.0
            return zero, dh * u, de * u, dr * u, df * u

        self.layers.append((a, b, fn, True))
        return b

    def _span(self, t: TimeSpec, duration: Optional[float], default: float) -> Tuple[float, float]:
        if isinstance(t, (tuple, list)):
            a, b = float(t[0]), float(t[1])
        else:
            a = self.t if t is None else float(t)
            b = a + (default if duration is None else float(duration))
        if b < a:
            raise ValueError(f"{self.name}: move end {b} before start {a}")
        return a, b

    def _push(self, a, b, fn, kind) -> float:
        self.segs.append(_Seg(a, b, fn, kind))
        self.segs.sort(key=lambda s: s.t0)
        self.t = max(self.t, b)
        return b

    def _start_state(self, a: float) -> Tuple[CamState, float, float, float]:
        s0 = self.state_at(a)
        h, e, r = self.orient(s0, a)
        return s0, h, e, r

    # ------------------------------------------------------------------ static setups
    def place(self, pos: Sequence[float], look_at=None, heading: Optional[float] = None, tilt: float = 0.0,
              roll: float = 0.0, focal: Optional[float] = None, screen=(0.5, 0.5), t: Optional[float] = None) -> float:
        """Put the camera at pos (cut). Aim at look_at (tracks it) or use heading/tilt."""
        a = self.t if t is None else float(t)
        f = focal if focal is not None else self.state_at(a).f
        if look_at is not None:
            st = CamState(pos, r=roll, f=f, aim=resolve_target(look_at), screen=screen)
        else:
            st = CamState(pos, h=90.0 if heading is None else heading, e=tilt, r=roll, f=f)
        return self._push(a, a, lambda tt, st=st: st, "place")

    def frame(self, subject, size="MS", azimuth: float = 0.0, elevation: Optional[float] = None,
              height: Optional[float] = None, focal: Optional[float] = None, screen=None,
              distance: Optional[float] = None, track: bool = True, world_azimuth: bool = False,
              t: Optional[float] = None) -> float:
        """Cut to a framing of subject.

        size: ECU CU MCU MS MLS FS/LS WS EWS (relative to actor height; for non-actors give
        ``distance``). azimuth: camera bearing around the subject, deg, relative to the actor's
        facing (0 = in front facing them, 90 = actor's left, 180 = behind) or world if
        world_azimuth. elevation: + = high angle. height: absolute camera z (alternative to
        elevation). track: keep aiming at the subject as it moves (else locked-off).
        """
        a = self.t if t is None else float(t)
        f = focal if focal is not None else self.state_at(a).f
        if isinstance(subject, str) and subject in world().actors:
            subject = world().actors[subject]
        if isinstance(subject, Actor):
            lo, hi = _size_band(size)
            aim_fn = _actor_point(subject, max((lo + hi) / 2, 0.05))
            cover = (hi - lo) * subject.H
            base_yaw = 0.0 if world_azimuth else subject.state(a)[2]
        else:
            aim_fn = resolve_target(subject)
            cover = None
            base_yaw = 0.0
        scr = tuple(screen) if screen else (0.5, 0.5)
        _, tv = tan_half(f)
        d = distance if distance is not None else (cover / (2 * tv) if cover else 5.0)
        P = aim_fn(a)
        az = math.radians(base_yaw + azimuth)
        if height is not None:
            dz = height - P.z
            dh = math.sqrt(max(d * d - dz * dz, 0.04))
            C = Vector((P.x + dh * math.cos(az), P.y + dh * math.sin(az), height))
        else:
            el = math.radians(elevation or 0.0)
            C = P + d * Vector((math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)))
        if track:
            st = CamState(C, f=f, aim=aim_fn, screen=scr)
        else:
            h, e = solve_aim(C, P, scr, f)
            st = CamState(C, h=h, e=e, f=f)
        return self._push(a, a, lambda tt, st=st: st, "frame")

    # ------------------------------------------------------------------ moves
    def follow(self, subject, t: TimeSpec = None, duration: Optional[float] = None, size=None,
               azimuth: Optional[float] = None, elevation: Optional[float] = None,
               height: Optional[float] = None, relative: str = "actor", lag: float = 0.4,
               screen=None) -> float:
        """Travel with the subject keeping the offset at the start (or a new framing if size
        is given). relative='actor' rotates the offset with the actor's (smoothed) facing —
        a tracking/steadicam follow; 'world' keeps a fixed world offset (side-tracking dolly)."""
        a, b = self._span(t, duration, 4.0)
        if isinstance(subject, str) and subject in world().actors:
            subject = world().actors[subject]
        if size is not None:
            self.frame(subject, size, azimuth=azimuth or 0.0, elevation=elevation, height=height,
                       screen=screen, t=a)
        s0, h0, e0, r0 = self._start_state(a)
        if isinstance(subject, Actor):
            aim_fn = s0.aim if s0.aim is not None else subject.point("center")
            yaw_fn = lambda tt: subject.state(tt)[2]  # noqa: E731
        else:
            aim_fn = s0.aim if s0.aim is not None else resolve_target(subject)
            yaw_fn = lambda tt: 0.0  # noqa: E731
        P0 = aim_fn(a)
        off0 = s0.pos - P0
        scr = tuple(screen) if screen else s0.screen

        def smooth_yaw(tt):
            n = 9
            ys = [yaw_fn(max(a, tt - lag * k / (n - 1))) for k in range(n)]
            ref = ys[0]
            return sum(ref + wrap180(y - ref) for y in ys) / n

        y_a = smooth_yaw(a)

        def fn(tt):
            dyaw = math.radians(smooth_yaw(tt) - y_a) if relative == "actor" else 0.0
            c, s = math.cos(dyaw), math.sin(dyaw)
            off = Vector((off0.x * c - off0.y * s, off0.x * s + off0.y * c, off0.z))
            return s0.copy(pos=aim_fn(tt) + off, aim=aim_fn, screen=scr, aim_w=1.0)

        return self._push(a, b, fn, "follow")

    def orbit(self, target=None, deg: float = 90.0, t: TimeSpec = None, duration: Optional[float] = None,
              curve: str = "in_out", radius: Optional[float] = None, height: Optional[float] = None,
              screen=None) -> float:
        """Arc around target by deg (+ = counter-clockwise seen from above), aiming at it.
        target=None orbits the point the camera is currently aiming at (no re-aim pop)."""
        a, b = self._span(t, duration, 3.0)
        s0, *_ = self._start_state(a)
        if target is None and s0.aim is None:
            raise ValueError("orbit needs a target (or a camera that is already aiming)")
        P = s0.aim if target is None else resolve_target(target)
        aim = _blend_aim(s0.aim, P, a, min(0.6, (b - a) / 2))
        v0 = s0.pos - P(a)
        hv = Vector((v0.x, v0.y, 0.0))
        if radius is not None and hv.length > 1e-6:
            hv = hv.normalized() * radius
        z0 = s0.pos.z
        scr = tuple(screen) if screen else s0.screen

        def fn(tt):
            u = ease((tt - a) / (b - a), curve) if b > a else 1.0
            ang = math.radians(deg * u)
            c, s = math.cos(ang), math.sin(ang)
            p = P(tt)
            z = z0 if height is None else z0 + (height - z0) * u
            pos = Vector((p.x + hv.x * c - hv.y * s, p.y + hv.x * s + hv.y * c, z))
            return s0.copy(pos=pos, aim=aim, screen=scr, aim_w=1.0)

        return self._push(a, b, fn, "orbit")

    def _translate(self, vec_fn, a, b, curve, kind):
        s0, h0, e0, r0 = self._start_state(a)
        fixed = s0.copy(h=h0, e=e0) if s0.aim is None else s0
        delta = vec_fn(h0, e0, r0)

        def fn(tt):
            u = ease((tt - a) / (b - a), curve) if b > a else 1.0
            return fixed.copy(pos=s0.pos + delta * u)

        return self._push(a, b, fn, kind)

    def dolly(self, dist: float, t: TimeSpec = None, duration: Optional[float] = None, curve: str = "in_out") -> float:
        """Move along the (horizontal) view direction; + = forward / in."""
        a, b = self._span(t, duration, 2.0)

        def v(h, e, r):
            hr = math.radians(h)
            return Vector((math.cos(hr), math.sin(hr), 0.0)) * dist

        return self._translate(v, a, b, curve, "dolly")

    def truck(self, dist: float, t: TimeSpec = None, duration: Optional[float] = None, curve: str = "in_out") -> float:
        """Move sideways; + = camera right."""
        a, b = self._span(t, duration, 2.0)
        return self._translate(lambda h, e, r: basis(h, 0.0)[1] * dist, a, b, curve, "truck")

    def pedestal(self, dz: float, t: TimeSpec = None, duration: Optional[float] = None, curve: str = "in_out") -> float:
        """Move vertically; + = up."""
        a, b = self._span(t, duration, 2.0)
        return self._translate(lambda h, e, r: Vector((0, 0, dz)), a, b, curve, "pedestal")

    def crane(self, dz: float, dist: float = 0.0, t: TimeSpec = None, duration: Optional[float] = None,
              curve: str = "in_out") -> float:
        """Boom up/down (dz) while optionally moving forward (dist)."""
        a, b = self._span(t, duration, 3.0)

        def v(h, e, r):
            hr = math.radians(h)
            return Vector((math.cos(hr) * dist, math.sin(hr) * dist, dz))

        return self._translate(v, a, b, curve, "crane")

    def move_to(self, pos: Sequence[float], t: TimeSpec = None, duration: Optional[float] = None,
                curve: str = "in_out", look_at=None, screen=None) -> float:
        a, b = self._span(t, duration, 2.0)
        s0, h0, e0, r0 = self._start_state(a)
        base = s0.copy(h=h0, e=e0) if s0.aim is None else s0
        if look_at is not None:
            base = base.copy(aim=resolve_target(look_at), aim_w=1.0, screen=screen or base.screen)
        p0, p1 = s0.pos.copy(), Vector(pos)

        def fn(tt):
            u = ease((tt - a) / (b - a), curve) if b > a else 1.0
            return base.copy(pos=p0.lerp(p1, u))

        return self._push(a, b, fn, "move_to")

    def path(self, points: Sequence[Sequence[float]], t: TimeSpec = None, duration: Optional[float] = None,
             curve: str = "in_out", look_at=None, screen=None) -> float:
        """Fly through 3D way-points (centripetal Catmull-Rom, constant speed in arc length)."""
        a, b = self._span(t, duration, 4.0)
        s0, h0, e0, r0 = self._start_state(a)
        base = s0.copy(h=h0, e=e0) if s0.aim is None else s0
        if look_at is not None:
            base = base.copy(aim=resolve_target(look_at), aim_w=1.0, screen=screen or base.screen)
        pts = [s0.pos.copy()] + [Vector(p) for p in points]
        dense = _catmull_rom(pts, 32)
        cum = [0.0]
        for p, q in zip(dense, dense[1:]):
            cum.append(cum[-1] + (q - p).length)
        L = cum[-1] or 1.0

        def fn(tt):
            u = ease((tt - a) / (b - a), curve) if b > a else 1.0
            k = u * L
            i = min(max(bisect.bisect_right(cum, k) - 1, 0), len(dense) - 2)
            seg = cum[i + 1] - cum[i]
            w = (k - cum[i]) / seg if seg > 1e-9 else 0.0
            return base.copy(pos=dense[i].lerp(dense[i + 1], w))

        return self._push(a, b, fn, "path")

    def push_in(self, target=None, dist: Optional[float] = None, to_size=None, t: TimeSpec = None,
                duration: Optional[float] = None, curve: str = "in_out") -> float:
        """Move straight toward the target (dist metres, or until it reaches shot size to_size).
        Negative dist = pull out."""
        a, b = self._span(t, duration, 2.5)
        s0, h0, e0, r0 = self._start_state(a)
        if target is None and s0.aim is None:
            raise ValueError("push_in needs a target (or a camera that is already aiming)")
        if isinstance(target, str) and target in world().actors:
            target = world().actors[target]
        aim = s0.aim if target is None else (
            _actor_point(target, max(sum(_size_band(to_size)) / 2, 0.05)) if isinstance(target, Actor) and to_size
            else resolve_target(target))
        aim = _blend_aim(s0.aim, aim, a, min(0.6, (b - a) / 2))
        P0 = aim(a)
        d0 = (s0.pos - P0).length
        if to_size is not None:
            if not isinstance(target, Actor):
                raise ValueError("to_size needs an Actor target")
            lo, hi = _size_band(to_size)
            d1 = (hi - lo) * target.H / (2 * tan_half(s0.f)[1])
        else:
            d1 = d0 - float(dist or 0.0)
        dirv = (s0.pos - P0).normalized()

        def fn(tt):
            u = ease((tt - a) / (b - a), curve) if b > a else 1.0
            return s0.copy(pos=aim(a) + dirv * (d0 + (d1 - d0) * u), aim=aim, aim_w=1.0)

        return self._push(a, b, fn, "push_in")

    def pull_out(self, target=None, dist: float = 2.0, **kw) -> float:
        return self.push_in(target, dist=-abs(dist), **kw)

    def _rotate(self, a, b, dh, de, dr, curve, kind):
        s0, h0, e0, r0 = self._start_state(a)

        def fn(tt):
            u = ease((tt - a) / (b - a), curve) if b > a else 1.0
            return s0.copy(h=h0 + dh * u, e=e0 + de * u, r=r0 + dr * u, aim=None)

        return self._push(a, b, fn, kind)

    def pan(self, deg: float, t: TimeSpec = None, duration: Optional[float] = None, curve: str = "in_out",
            over: bool = False) -> float:
        """Rotate horizontally; + = pan left (CCW). Stops aiming — unless over=True: then the pan is
        ADDED on top of whatever the camera is doing (e.g. pan while it travels a path / aims)."""
        a, b = self._span(t, duration, 2.0)
        if over:
            return self._layer(a, b, dh=deg, curve=curve)
        return self._rotate(a, b, deg, 0.0, 0.0, curve, "pan")

    def tilt(self, deg: float, t: TimeSpec = None, duration: Optional[float] = None, curve: str = "in_out",
             over: bool = False) -> float:
        """Rotate vertically; + = tilt up. Stops aiming — unless over=True (added on top of the current move)."""
        a, b = self._span(t, duration, 2.0)
        if over:
            return self._layer(a, b, de=deg, curve=curve)
        return self._rotate(a, b, 0.0, deg, 0.0, curve, "tilt")

    def roll(self, deg: float, t: TimeSpec = None, duration: Optional[float] = None, curve: str = "in_out",
             over: bool = False) -> float:
        """Dutch / barrel roll about the view axis (+ = CCW). Keeps aiming if aiming.
        over=True: added on top of the current move (e.g. a 360° roll WHILE pulling back)."""
        a, b = self._span(t, duration, 1.5)
        if over:
            return self._layer(a, b, dr=deg, curve=curve)
        s0, *_ = self._start_state(a)
        r0 = s0.r

        def fn(tt):
            u = ease((tt - a) / (b - a), curve) if b > a else 1.0
            return s0.copy(r=r0 + deg * u)

        return self._push(a, b, fn, "roll")

    def zoom(self, focal: float, t: TimeSpec = None, duration: Optional[float] = None, curve: str = "in_out",
             over: bool = False) -> float:
        """Change focal length (mm) — optical zoom, camera does not move. over=True: change the focal
        length while another move (path, follow, orbit …) keeps running."""
        a, b = self._span(t, duration, 2.0)
        if over:
            return self._layer(a, b, df=focal - self.state_at(a).f, curve=curve)
        s0, h0, e0, r0 = self._start_state(a)
        base = s0 if s0.aim is not None else s0.copy(h=h0, e=e0)
        f0 = s0.f

        def fn(tt):
            u = ease((tt - a) / (b - a), curve) if b > a else 1.0
            return base.copy(f=f0 + (focal - f0) * u)

        return self._push(a, b, fn, "zoom")

    def dolly_zoom(self, target, focal: float, t: TimeSpec = None, duration: Optional[float] = None,
                   curve: str = "in_out") -> float:
        """Vertigo effect: zoom to ``focal`` while moving so the target keeps its on-screen size."""
        a, b = self._span(t, duration, 3.0)
        s0, *_ = self._start_state(a)
        if isinstance(target, str) and target in world().actors:
            target = world().actors[target]
        aim = _blend_aim(s0.aim, resolve_target(target), a, min(0.6, (b - a) / 2))
        P0 = aim(a)
        d0, f0 = (s0.pos - P0).length, s0.f
        dirv = (s0.pos - P0).normalized()

        def fn(tt):
            u = ease((tt - a) / (b - a), curve) if b > a else 1.0
            f = f0 + (focal - f0) * u
            return s0.copy(pos=aim(tt) + dirv * d0 * f / f0, f=f, aim=aim, aim_w=1.0)

        return self._push(a, b, fn, "dolly_zoom")

    def look_at(self, target, t: TimeSpec = None, duration: Optional[float] = None, screen=(0.5, 0.5),
                curve: str = "in_out") -> float:
        """Re-aim (rack the pan/tilt) from the current orientation onto target over the duration."""
        a, b = self._span(t, duration, 1.0)
        s0, h0, e0, r0 = self._start_state(a)
        aim = resolve_target(target)

        def fn(tt):
            u = ease((tt - a) / (b - a), curve) if b > a else 1.0
            return s0.copy(h=h0, e=e0, aim=aim, aim_w=u, screen=tuple(screen))

        return self._push(a, b, fn, "look_at")

    def hold(self, duration: float, t: Optional[float] = None) -> float:
        a = self.t if t is None else float(t)
        b = a + duration
        s0 = self.state_at(a)
        return self._push(a, b, lambda tt: s0, "hold")

    def handheld(self, t: TimeSpec = None, duration: Optional[float] = None, amp: float = 0.6,
                 freq: float = 0.8, pos_amp: float = 0.01, seed: int = 0) -> float:
        """Additive handheld wobble (deg / metres) layered over whatever the camera is doing.
        Default span: the whole take."""
        if isinstance(t, (tuple, list)):
            a, b = float(t[0]), float(t[1])
        else:
            a = 0.0 if t is None else float(t)
            b = a + duration if duration is not None else float("inf")
        import random

        rng = random.Random(seed)
        comps = [[(rng.uniform(0.6, 1.6) * freq, rng.uniform(0, 6.283), rng.uniform(0.5, 1.0)) for _ in range(3)]
                 for _ in range(7)]

        def noise(i, tt):
            return sum(w * math.sin(6.283 * fr * tt + ph) for fr, ph, w in comps[i]) / 2.0

        def fn(tt):
            env = min(1.0, (tt - a) / 0.3, (b - tt) / 0.3)
            dp = Vector((noise(0, tt), noise(1, tt), noise(2, tt))) * pos_amp * env
            return dp, noise(3, tt) * amp * env, noise(4, tt) * amp * env, noise(5, tt) * amp * 0.5 * env, 0.0

        self.layers.append((a, b, fn, False))
        return b

    # ------------------------------------------------------------------ bake
    def bake(self, last_frame: int) -> None:
        fps = world().fps
        locs, rots, lens = [], [], []
        prev = None
        for f in range(last_frame + 1):
            pos, h, e, r, foc = self.pose(f / fps)
            fwd, right, up = basis(h, e, r)
            m = Matrix((right, up, -fwd)).transposed()
            eul = m.to_euler("XYZ", prev) if prev is not None else m.to_euler("XYZ")
            prev = eul
            locs.append(tuple(pos))
            rots.append(tuple(eul))
            lens.append(foc)
        bake_vector(self.obj, "location", locs)
        bake_vector(self.obj, "rotation_euler", rots)
        bake_channel(self.obj.data, "lens", 0, lens)


def camera(name: str, focal: float = 35.0, pos=(0.0, -8.0, 1.6), look_at=None, **kw) -> Camera:
    return Camera(name, focal=focal, pos=pos, look_at=look_at, **kw)
