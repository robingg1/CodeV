"""Camera / framing checks (capability b)."""

from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

import numpy as np

from .base import CheckFailed, expect, expect_range, fail_if
from .trace import Trace

# nominal on-screen actor height / frame height for each shot size (= 1 / covered fraction)
SIZE_RATIO = {"ECU": 11.1, "CU": 4.35, "MCU": 2.94, "MS": 1.85, "MLS": 1.35, "FS": 0.877, "LS": 0.877,
              "WS": 0.40, "EWS": 0.143}
CLOSE_SIZES = ("ECU", "CU", "MCU")      # head-and-shoulders framings: most joints are out of frame by definition


def _wrap(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def assert_on_screen(tr: Trace, cam: str, target, t: float, xy: Tuple[float, float] = (0.5, 0.5), tol: float = 0.05):
    """Target projects to screen position xy (x right, y down, [0,1]) within tol."""
    x, y = tr.screen(cam, target, t)
    fail_if(not np.isfinite(x), f"{target} is behind camera {cam} at t={t:.2f}s")
    err = math.hypot(x - xy[0], y - xy[1])
    return expect(f"{target} on {cam} at {t:.2f}s: screen ({x:.3f},{y:.3f}) dist to {tuple(xy)}", err, 0.0, tol)


def assert_in_frame(tr: Trace, cam: str, target, t0: float, t1: float, margin: float = 0.0, every: int = 2):
    """Target point stays inside the frame (shrunk by margin) for the whole interval."""
    for f in list(tr.frames(t0, t1))[::every]:
        t = f / tr.fps
        x, y = tr.screen(cam, target, t)
        fail_if(not (np.isfinite(x) and margin <= x <= 1 - margin and margin <= y <= 1 - margin),
                f"{target} leaves frame of {cam} at t={t:.2f}s (screen {x:.3f},{y:.3f})")
    return True


def assert_actor_in_frame(tr: Trace, cam: str, actor: str, t0: float, t1: float, min_visible: float = 0.5,
                          every: int = 2):
    """At least min_visible of the actor's joints are on screen every sampled frame. In a close shot (measured
    ECU / CU / MCU) only head and shoulders can be in frame by definition, so there the head must be on screen."""
    for f in list(tr.frames(t0, t1))[::every]:
        t = f / tr.fps
        if measured_size(tr, cam, actor, t)[0] in CLOSE_SIZES:
            x, y, d = tr.project(cam, tr.point(f"{actor}.head", t), t)
            fail_if(not (d > 0 and 0 <= x <= 1 and 0 <= y <= 1),
                    f"{actor}'s head out of frame in a close shot on {cam} at t={t:.2f}s")
            continue
        pts = tr.body_points(actor, t)
        vis = 0
        for p in pts:
            x, y, d = tr.project(cam, p, t)
            vis += int(d > 0 and 0 <= x <= 1 and 0 <= y <= 1)
        fail_if(vis / len(pts) < min_visible,
                f"{actor} mostly out of frame on {cam} at t={t:.2f}s ({vis}/{len(pts)} joints visible)")
    return True


def frame_coverage(tr: Trace, cam: str, actor: str, t: float):
    """Heights (z_bottom, z_top) on the actor's vertical axis where the frame's bottom / top
    edges cut it — i.e. what slice of the body the frame shows (perspective-correct)."""
    root = tr.point(f"{actor}.root", t)
    H = tr.height(actor)

    def y_at(z):
        x, y, d = tr.project(cam, root + np.array([0, 0, z]), t)
        return y if d > 0 else float("nan")

    def solve(target):
        lo, hi = -40 * H, 40 * H
        ylo, yhi = y_at(lo), y_at(hi)
        if not (np.isfinite(ylo) and np.isfinite(yhi)):
            # clamp the search to the in-front part of the axis
            zs = np.linspace(-40 * H, 40 * H, 801)
            ys = [y_at(z) for z in zs]
            ok = [i for i, y in enumerate(ys) if np.isfinite(y)]
            if not ok:
                return float("nan")
            lo, hi = zs[ok[0]], zs[ok[-1]]
            ylo, yhi = ys[ok[0]], ys[ok[-1]]
        if (ylo - target) * (yhi - target) > 0:
            return float("nan")
        for _ in range(60):
            mid = (lo + hi) / 2
            ym = y_at(mid)
            if (ylo - target) * (ym - target) <= 0:
                hi, yhi = mid, ym
            else:
                lo, ylo = mid, ym
        return (lo + hi) / 2

    return solve(1.0), solve(0.0)


def screen_height_ratio(tr: Trace, cam: str, actor: str, t: float) -> float:
    """Actor height / height of the body slice the frame covers (MS ≈ 1.85, FS ≈ 0.88 …)."""
    zb, zt = frame_coverage(tr, cam, actor, t)
    if not (np.isfinite(zb) and np.isfinite(zt)) or zt <= zb:
        _, y_top, d1 = tr.project(cam, tr.point(f"{actor}.top", t), t)
        _, y_feet, d2 = tr.project(cam, tr.point(f"{actor}.root", t), t)
        return float(y_feet - y_top) if d1 > 0 and d2 > 0 else float("nan")
    return float(tr.height(actor) / (zt - zb))


def classify_size(ratio: float) -> str:
    return min(SIZE_RATIO, key=lambda k: abs(math.log(max(ratio, 1e-6)) - math.log(SIZE_RATIO[k])))


SIZE_ZH = {"ECU": "大特写", "CU": "特写", "MCU": "近景", "MS": "中近景", "MLS": "中景", "FS": "全景", "LS": "全景",
           "WS": "全景", "EWS": "大远景"}


def head_anchored_size(project, top, z_root, height, full_ratio=None) -> Tuple[Optional[str], float]:
    """The head-top-anchored shot size, as a **pure function** — this is the one ruler.

    ``project(world_xyz) -> (screen_y in [0,1], depth m)``; anything that can project can use it (Trace, the
    camera solver's own camera model, a spec test). Returns (size label, shown fraction of the body): where the
    frame's bottom edge cuts the vertical line under the head top, as a fraction of the actor's height — the cut
    is on the body actually seen, so a seated / bent actor reads right (``screen_height_ratio`` measures along
    the standing axis from the root and reads a seated MCU 1–2 sizes too loose).

    When the feet are still in frame the whole body is visible and the plain height ratio takes over (FS / WS /
    EWS); pass ``full_ratio`` to supply it. (None, nan) when the head top is not in front of the camera or is
    below the frame. The declared side (camhelp / camera_objectives) and the evaluated side (this) must both
    call this, or they are measuring with two different rulers."""
    def in_frame(z):
        y, d = project(np.asarray([float(top[0]), float(top[1]), float(z)], float))
        return d > 0 and np.isfinite(y) and y < 1.0

    if not in_frame(top[2]):
        return None, float("nan")
    if in_frame(z_root):
        r = full_ratio() if full_ratio else None
        return (classify_size(r), 1.0 / r) if r and np.isfinite(r) and r > 0 else (None, float("nan"))
    lo, hi = float(z_root), float(top[2])          # lo: below the frame, hi: in frame
    for _ in range(50):
        m = (lo + hi) / 2
        lo, hi = (lo, m) if in_frame(m) else (m, hi)
    frac = (float(top[2]) - hi) / float(height)
    return classify_size(1.0 / max(frac, 1e-6)), frac


def measured_size(tr: Trace, cam: str, actor: str, t: float) -> Tuple[Optional[str], float]:
    """(size label, shown fraction of the body) for a trace camera — ``head_anchored_size`` with the trace's
    projection. Prefer this to ``screen_height_ratio``: v5's shot 2 read one size too loose with the old ruler."""
    top = tr.point(f"{actor}.top", t)
    z_root = float(tr.point(f"{actor}.root", t)[2])
    return head_anchored_size(lambda p: tr.project(cam, p, t)[1:], top, z_root, tr.height(actor),
                              full_ratio=lambda: screen_height_ratio(tr, cam, actor, t))


def assert_shot_size(tr: Trace, cam: str, actor: str, t: float, size: str, tol: float = 0.25):
    """Actor screen-height ratio within ±tol (relative) of the nominal for the shot size."""
    size = size.upper()
    r = screen_height_ratio(tr, cam, actor, t)
    nominal = SIZE_RATIO[size]
    rel = r / nominal - 1
    if not abs(rel) <= tol:
        raise CheckFailed(f"{cam} shot size on {actor} at {t:.2f}s: ratio {r:.3f} looks like "
                          f"{classify_size(r)}, expected {size} (nominal {nominal}, ±{tol:.0%})", r, nominal, tol)
    return r


def assert_size_constant(tr: Trace, cam: str, actor: str, t0: float, t1: float, tol: float = 0.08):
    """Actor screen size stays constant (relative tol) — e.g. dolly-zoom."""
    rs = [screen_height_ratio(tr, cam, actor, f / tr.fps) for f in tr.frames(t0, t1)]
    spread = (max(rs) - min(rs)) / np.mean(rs)
    return expect(f"{cam} relative size variation of {actor} {t0:.2f}-{t1:.2f}s", spread, 0.0, tol)


def orbit_angle(tr: Trace, cam: str, target, t0: float, t1: float) -> float:
    """Signed horizontal angle (deg, + = CCW from above) swept by the camera around target."""
    total, prev = 0.0, None
    for f in tr.frames(t0, t1):
        t = f / tr.fps
        v = tr.cam_pos(cam, t) - tr.point(target, t)
        a = math.degrees(math.atan2(v[1], v[0]))
        if prev is not None:
            total += _wrap(a - prev)
        prev = a
    return total


def assert_orbit(tr, cam, target, t0, t1, deg, tol=2.0):
    return expect(f"{cam} orbit around {target} {t0:.2f}-{t1:.2f}s [deg, +CCW]", orbit_angle(tr, cam, target, t0, t1),
                  deg, tol)


def assert_cam_travel(tr, cam, t0, t1, meters, tol=0.05):
    d = float(np.linalg.norm(tr.cam_pos(cam, t1) - tr.cam_pos(cam, t0)))
    return expect(f"{cam} travel {t0:.2f}-{t1:.2f}s [m]", d, meters, tol)


def assert_cam_static(tr, cam, t0, t1, tol=0.01):
    return assert_cam_travel(tr, cam, t0, t1, 0.0, tol)


def assert_cam_distance(tr, cam, target, t, meters, tol=0.1):
    d = float(np.linalg.norm(tr.cam_pos(cam, t) - tr.point(target, t)))
    return expect(f"{cam} distance to {target} at {t:.2f}s [m]", d, meters, tol)


def assert_cam_height(tr, cam, t, z, tol=0.05):
    return expect(f"{cam} height at {t:.2f}s [m]", tr.cam_pos(cam, t)[2], z, tol)


def pan_angle(tr, cam, t0, t1) -> float:
    total, prev = 0.0, None
    for f in tr.frames(t0, t1):
        h, _ = tr.cam_heading_tilt(cam, f / tr.fps)
        if prev is not None:
            total += _wrap(h - prev)
        prev = h
    return total


def assert_pan(tr, cam, t0, t1, deg, tol=1.5):
    """Heading change, + = pan left."""
    return expect(f"{cam} pan {t0:.2f}-{t1:.2f}s [deg, +left]", pan_angle(tr, cam, t0, t1), deg, tol)


def assert_tilt(tr, cam, t0, t1, deg, tol=1.5):
    d = tr.cam_heading_tilt(cam, t1)[1] - tr.cam_heading_tilt(cam, t0)[1]
    return expect(f"{cam} tilt change {t0:.2f}-{t1:.2f}s [deg, +up]", d, deg, tol)


def assert_camera_angle(tr, cam, t, tilt_deg, tol=3.0):
    """Absolute tilt: negative = looking down (high angle)."""
    return expect(f"{cam} tilt at {t:.2f}s [deg]", tr.cam_heading_tilt(cam, t)[1], tilt_deg, tol)


def assert_focal(tr, cam, t, mm, tol=0.5):
    return expect(f"{cam} focal at {t:.2f}s [mm]", tr.lens(cam, t), mm, tol)


def assert_smooth(tr: Trace, cam: str, t0: float, t1: float, max_speed: float = 8.0, max_ang_speed: float = 150.0,
                  max_accel: float = 25.0):
    """No pops: bounded linear speed (m/s), angular speed (deg/s) and acceleration (m/s²)."""
    fs = list(tr.frames(t0, t1))
    if len(fs) < 3:
        return True
    P = tr.cam_mats(cam)[fs][:, :3, 3]
    Fw = -tr.cam_mats(cam)[fs][:, :3, 2]
    v = np.linalg.norm(np.diff(P, axis=0), axis=1) * tr.fps
    acc = np.abs(np.diff(v)) * tr.fps
    cosang = np.clip(np.sum(Fw[1:] * Fw[:-1], axis=1), -1, 1)
    w = np.degrees(np.arccos(cosang)) * tr.fps
    i = int(np.argmax(v))
    fail_if(v[i] > max_speed, f"{cam} speed {v[i]:.2f} m/s at t={fs[i] / tr.fps:.2f}s exceeds {max_speed}")
    i = int(np.argmax(w))
    fail_if(w[i] > max_ang_speed, f"{cam} angular speed {w[i]:.1f} deg/s at t={fs[i] / tr.fps:.2f}s exceeds "
                                  f"{max_ang_speed}")
    i = int(np.argmax(acc))
    fail_if(acc[i] > max_accel, f"{cam} acceleration {acc[i]:.1f} m/s² at t={fs[i] / tr.fps:.2f}s exceeds {max_accel}")
    return True


def assert_camera_clear(tr: Trace, cam: str, t0: float, t1: float, margin: float = 0.05,
                        ignore_semantic=("terrain", "road_paved", "effect")):
    """Camera never inside a prop / wall bounding box, never below ground (effects - fire, smoke - have no body).
    ``ignore_semantic`` skips props by semantic tag (e.g. actor-attached dressing like
    clothing/accessories that shouldn't count as set geometry)."""
    for f in tr.frames(t0, t1):
        c = tr.cam_mats(cam)[f][:3, 3]
        fail_if(c[2] < 0.05, f"{cam} below ground at t={f / tr.fps:.2f}s (z={c[2]:.2f})")
        for n, p in tr.props.items():
            if p["semantic"] in ignore_semantic or not tr.visible(n, f / tr.fps):
                continue
            lo, hi = tr.prop_bbox(n, f / tr.fps)
            lo, hi = lo - margin, hi + margin
            fail_if(bool(np.all(c >= lo) and np.all(c <= hi)), f"{cam} inside {n} at t={f / tr.fps:.2f}s")
    return True


# ----------------------------------------------------------------------------- dolly direction / roll / pan rate


def _cam_velocity_dot_forward(tr: Trace, cam: str, t0: float, t1: float):
    fs = list(tr.frames(t0, t1))
    M = tr.cam_mats(cam)[fs]
    P, F = M[:, :3, 3], -M[:, :3, 2]
    v = np.diff(P, axis=0) * tr.fps
    return np.sum(v * F[:-1], axis=1), np.linalg.norm(v, axis=1), fs


def assert_pull_back(tr: Trace, cam: str, t0: float, t1: float, min_fraction: float = 0.95, min_speed: float = 0.2):
    """Camera keeps moving BACKWARD (away from where it looks): velocity·forward < 0 with speed ≥ min_speed
    on at least min_fraction of the frames. Use for 'only pull-back, never push in'."""
    vf, speed, fs = _cam_velocity_dot_forward(tr, cam, t0, t1)
    ok = (vf < 0) & (speed >= min_speed)
    frac = float(np.mean(ok)) if len(ok) else 0.0
    if frac < min_fraction:
        bad = int(np.argmin(np.where(ok, np.inf, vf)))
        raise CheckFailed(f"{cam} pull-back {t0:.2f}-{t1:.2f}s holds on {frac:.0%} of frames (< {min_fraction:.0%}); "
                          f"e.g. t={fs[bad] / tr.fps:.2f}s speed {speed[bad]:.2f} m/s, forward component "
                          f"{vf[bad]:+.2f} m/s", frac, min_fraction)
    return frac


def assert_no_push_in(tr: Trace, cam: str, t0: float, t1: float, tol_mps: float = 0.05):
    """Camera never moves forward along its view axis faster than tol_mps."""
    vf, _, fs = _cam_velocity_dot_forward(tr, cam, t0, t1)
    i = int(np.argmax(vf)) if len(vf) else 0
    fail_if(len(vf) and vf[i] > tol_mps, f"{cam} pushes in at t={fs[i] / tr.fps:.2f}s ({vf[i]:+.2f} m/s forward)")
    return float(vf.max()) if len(vf) else 0.0


def roll_angle(tr: Trace, cam: str, t0: float, t1: float) -> float:
    """Accumulated roll (deg, + = CCW as seen by the camera) about the view axis."""
    total, prev = 0.0, None
    for f in tr.frames(t0, t1):
        M = tr.cam_mats(cam)[f]
        fwd, up = -M[:3, 2], M[:3, 1]
        world_up = np.array([0.0, 0.0, 1.0]) if abs(fwd[2]) < 0.95 else np.array([0.0, 1.0, 0.0])
        ref_right = np.cross(fwd, world_up)
        ref_right /= np.linalg.norm(ref_right)
        ref_up = np.cross(ref_right, fwd)
        a = math.degrees(math.atan2(-np.dot(up, ref_right), np.dot(up, ref_up)))
        if prev is not None:
            total += _wrap(a - prev)
        prev = a
    return total


def assert_roll(tr, cam, t0, t1, deg, tol=5.0):
    """Barrel roll / dutch change about the view axis, e.g. deg=360 for a full rotation."""
    return expect(f"{cam} roll {t0:.2f}-{t1:.2f}s [deg, +CCW]", abs(roll_angle(tr, cam, t0, t1)), abs(deg), tol)


def assert_max_pan_rate(tr: Trace, cam: str, t0: float, t1: float, max_deg_per_s: float = 10.0):
    """Heading (pan) changes no faster than max_deg_per_s — 'no panning' when small."""
    fs = list(tr.frames(t0, t1))
    hs = [tr.cam_heading_tilt(cam, f / tr.fps)[0] for f in fs]
    rates = [abs(_wrap(b - a)) * tr.fps for a, b in zip(hs, hs[1:])]
    i = int(np.argmax(rates)) if rates else 0
    fail_if(rates and rates[i] > max_deg_per_s,
            f"{cam} pans {rates[i]:.1f} deg/s at t={fs[i] / tr.fps:.2f}s (max {max_deg_per_s})")
    return max(rates) if rates else 0.0


# ----------------------------------------------------------------------------- cut vs continuous window boundary
CUT_JUMP_M = 0.3         # camera position change across a window boundary beyond its own per-frame step: a cut
CUT_JUMP_DEG = 8.0       # view-direction change beyond its own per-frame turn: a cut
CUT_LENS_REL = 0.08      # focal change beyond its own per-frame zoom (relative): a cut (24 -> 35 mm is a punch-in)


def boundary_jump(tr: Trace, shot_a: str, shot_b: str) -> dict:
    """How the picture changes where shot window shot_b follows shot_a: the last frame of A (its camera) against the
    first frame of B (its camera), measured against the camera's own motion in the frames around the boundary - a
    fast dolly moves 0.4 m a frame without cutting. -> {"t", "kind": "cut" | "continuous", "jump_m", "turn_deg",
    "lens_mm": [a, b]}. A shot list is a list of WINDOWS: two windows of one uninterrupted camera take are not a cut,
    and nothing downstream (PE text, jump-cut tests) may treat them as one."""
    sa, sb = tr.shots[shot_a], tr.shots[shot_b]
    ib = tr.frame(float(sb["t"][0]))
    ia = max(ib - 1, tr.frame(float(sa["t"][0])))
    Ma, Mb = tr.cam_mats(sa["camera"]), tr.cam_mats(sb["camera"])
    La = tr.cameras[sa["camera"]].get("lens") or [35.0]
    Lb = tr.cameras[sb["camera"]].get("lens") or [35.0]

    def at(M, L, i):
        i = int(min(max(i, 0), len(M) - 1))
        lens = L if isinstance(L, (int, float)) else L[min(i, len(L) - 1)]
        return M[i][:3, 3], -M[i][:3, 2], float(lens)

    def turn(u, v):
        return math.degrees(math.acos(float(np.clip(np.dot(u, v) / max(np.linalg.norm(u) * np.linalg.norm(v), 1e-9),
                                                    -1.0, 1.0))))
    pa, fa, la = at(Ma, La, ia)
    pb, fb, lb = at(Mb, Lb, ib)
    pa0, fa0, la0 = at(Ma, La, ia - 1)                 # the camera's own step into / out of the boundary
    pb1, fb1, lb1 = at(Mb, Lb, ib + 1)
    step = max(float(np.linalg.norm(pa - pa0)), float(np.linalg.norm(pb1 - pb)))
    astep = max(turn(fa0, fa), turn(fb, fb1))
    lstep = max(abs(la - la0) / max(la, 1e-6), abs(lb1 - lb) / max(lb, 1e-6))
    jump, ang, lrel = float(np.linalg.norm(pb - pa)), turn(fa, fb), abs(lb - la) / max(min(la, lb), 1e-6)
    cont = jump <= CUT_JUMP_M + 2 * step and ang <= CUT_JUMP_DEG + 2 * astep and lrel <= CUT_LENS_REL + 2 * lstep
    return {"t": round(float(sb["t"][0]), 3), "from": shot_a, "to": shot_b, "kind": "continuous" if cont else "cut",
            "jump_m": round(jump, 2), "turn_deg": round(ang, 1), "lens_mm": [round(la, 1), round(lb, 1)]}


def assert_camera_continuous(tr: Trace, shot_a: str, shot_b: str) -> dict:
    """shot_b continues shot_a's camera take: no cut at the boundary (position, view direction and focal carry on,
    within the camera's own per-frame motion)."""
    b = boundary_jump(tr, shot_a, shot_b)
    fail_if(b["kind"] == "cut",
            f"{shot_a}->{shot_b} at {b['t']:.2f}s should be one continuous camera take but the picture jumps: camera "
            f"moves {b['jump_m']} m, turns {b['turn_deg']}°, focal {b['lens_mm'][0]:g}->{b['lens_mm'][1]:g} mm in one "
            f"frame - start {shot_b}'s camera exactly at {shot_a}'s last pose and focal (zoom later inside the shot)")
    return b
