"""Camera helpers for DSL scene code (U04) — build ``scene["camera"]["keys"]`` without doing the trigonometry
by hand, and without touching the renderer.

    from pvgdsl import camhelp
    pos, look = camhelp.frame([0, 1.2, 0], size="MCU", azimuth=0, focal=85, height=1.3)
    keys = camhelp.shot_keys(3.667, 7.0, pos, look, lens=85, fstop=2.8, focus_target="pang",
                             shutter_s=1 / 50, wb_k=5600)

Conventions (AGENTS.md / render/base.py): metres, Z up, ground z = 0, yaw in degrees CCW from +X,
a character with yaw = 0 faces +X. ``azimuth`` is relative to the subject's facing: 0 = front, 90 = the
subject's left, 180 = behind. The sensor is 36 mm wide, fitted horizontally (Blender/CWM AUTO), so the
sensor height is 36 * h_px / w_px — 20.571 mm at 1344x768, which is what the rally camera audit uses.

Shot sizes are the same numbers as ``pvgharness/checks/camera.py::SIZE_RATIO`` (body height / covered
height), so what this module *asks for* is measured with the same ruler the checks *verify* with. Use
``measured_size`` (head-top anchored) for seated / bent subjects — ``screen_height_ratio`` reads 1-2 sizes
too loose there.

Pure stdlib: runs in make_spec.py and is also importable by the host.
"""

from __future__ import annotations

import math

SENSOR_WIDTH_MM = 36.0
DEFAULT_RES = (1344, 768)            # rally_lab4 target; sensor height = 36 * 768/1344 = 20.571 mm

# body height / height of the frame's covered slice — identical to checks/camera.py::SIZE_RATIO
SIZE_RATIO = {"ECU": 11.1, "CU": 4.35, "MCU": 2.94, "MS": 1.85, "MLS": 1.35, "FS": 0.877, "LS": 0.877,
              "WS": 0.40, "EWS": 0.143}
# where the camera aims on the body, by shot size (fraction of height above the root)
LOOK_FRAC = {"ECU": 0.93, "CU": 0.90, "MCU": 0.85, "MS": 0.78, "MLS": 0.65, "FS": 0.55, "LS": 0.55,
             "WS": 0.55, "EWS": 0.55}


def sensor_height_mm(res=DEFAULT_RES, sensor_width=SENSOR_WIDTH_MM) -> float:
    """Sensor height in mm with the sensor fitted horizontally (Blender/CWM AUTO): 20.571 at 1344x768."""
    return sensor_width * float(res[1]) / float(res[0])


def coverage_height(size: str, height: float) -> float:
    """World height (m) the frame covers for this shot size on a body of ``height``."""
    return float(height) / SIZE_RATIO[str(size).upper()]


def distance_for_size(size: str, height: float, focal: float, res=DEFAULT_RES,
                      sensor_width=SENSOR_WIDTH_MM) -> float:
    """Camera-to-subject distance (m) that makes a body of ``height`` read as ``size`` at ``focal`` mm.
    D = covered_height * f / sensor_height — the camera audit's 85 mm MCU @1.83 m comes out of this."""
    return coverage_height(size, height) * float(focal) / sensor_height_mm(res, sensor_width)


def look_height(subject, height: float, size: str = "MS", look_frac=None) -> float:
    z = float(subject[2]) if len(subject) > 2 else 0.0
    f = LOOK_FRAC[str(size).upper()] if look_frac is None else float(look_frac)
    return z + f * float(height)


def frame(subject, size="MS", azimuth=0.0, elevation=0.0, focal=35.0, height=1.75, subject_yaw=0.0,
          look_frac=None, res=DEFAULT_RES, sensor_width=SENSOR_WIDTH_MM):
    """-> (pos, look_at, distance). Camera that makes the subject at ``subject`` read as ``size``.
    ``elevation`` is the pitch in degrees (0 = level: the camera sits at the look height, which is what a
    caption's 平视 means). ``azimuth`` is relative to ``subject_yaw``."""
    D = distance_for_size(size, height, focal, res, sensor_width)
    lz = look_height(subject, height, size, look_frac)
    a = math.radians(float(subject_yaw) + float(azimuth))
    el = math.radians(float(elevation))
    h = D * math.cos(el)
    pos = [float(subject[0]) + h * math.cos(a), float(subject[1]) + h * math.sin(a), lz + D * math.sin(el)]
    return pos, [float(subject[0]), float(subject[1]), lz], D


def two_shot(a, b, size="MLS", focal=35.0, height=1.75, azimuth=0.0, elevation=0.0, margin=1.15,
             res=DEFAULT_RES, sensor_width=SENSOR_WIDTH_MM):
    """-> (pos, look_at). Both subjects in frame: the camera sits on the perpendicular bisector of a-b (offset
    to the ``azimuth`` side) and pulls back until the pair's span fits the frame."""
    ax, ay, az = float(a[0]), float(a[1]), float(a[2])
    bx, by, bz = float(b[0]), float(b[1]), float(b[2])
    mx, my, mz = (ax + bx) / 2, (ay + by) / 2, (az + bz) / 2
    span = math.hypot(bx - ax, by - ay) + float(height) * 0.6          # gap + shoulder width
    need = span * margin                                              # world width the frame must cover
    D = need * float(focal) / float(sensor_width)                     # horizontal fit: 36 mm spans the width
    ang = math.atan2(by - ay, bx - ax) + math.radians(90.0 + float(azimuth))
    lz = mz + 0.6 * float(height)
    el = math.radians(float(elevation))
    h = D * math.cos(el)
    return ([mx + h * math.cos(ang), my + h * math.sin(ang), lz + D * math.sin(el)], [mx, my, lz])


def over_shoulder(near, far, size="MCU", focal=50.0, height=1.75, side=1.0, lateral=0.45,
                  elevation=0.0, res=DEFAULT_RES, sensor_width=SENSOR_WIDTH_MM):
    """-> (pos, look_at, distance to ``near``). Classic OTS: the camera sits on the near->far line, ``D`` behind
    ``far`` (so ``far`` reads as ``size``) and offset laterally, which puts ``near``'s shoulder in the
    foreground. ``side`` +1/-1 picks which shoulder. The audit's rule of thumb: a 50 mm MCU OTS wants the two
    people 1.9-2.2 m apart, with the foreground head ~0.5 m from the camera."""
    D = distance_for_size(size, height, focal, res, sensor_width)
    fx, fy, fz = float(far[0]), float(far[1]), float(far[2])
    lz = fz + LOOK_FRAC[str(size).upper()] * float(height)
    dx, dy = fx - float(near[0]), fy - float(near[1])
    n = math.hypot(dx, dy) or 1.0
    ux, uy = dx / n, dy / n
    el = math.radians(float(elevation))
    h = D * math.cos(el)
    px = fx - h * ux - uy * lateral * side
    py = fy - h * uy + ux * lateral * side
    d_near = math.hypot(px - float(near[0]), py - float(near[1]))
    return [px, py, lz + D * math.sin(el)], [fx, fy, lz], d_near


def orbit(target, deg, t0, t1, radius, azimuth0=0.0, elevation=0.0, focal=35.0, keys=8, look_frac=0.6,
          **lens_kw):
    """-> list of camera keys sweeping ``deg`` around ``target`` between t0 and t1."""
    out = []
    for i in range(int(keys)):
        u = i / max(int(keys) - 1, 1)
        t = float(t0) + (float(t1) - float(t0)) * u
        a = math.radians(float(azimuth0) + float(deg) * u)
        el = math.radians(float(elevation))
        r, lz = float(radius) * math.cos(el), float(target[2]) + look_frac
        pos = [float(target[0]) + r * math.cos(a), float(target[1]) + r * math.sin(a), lz + float(radius) * math.sin(el)]
        out.append(shot_key(t, pos, [float(target[0]), float(target[1]), lz], focal, **lens_kw))
    return out


def dolly(target, dist0, dist1, t0, t1, azimuth=0.0, elevation=0.0, focal=35.0, keys=2, look_frac=0.6, **lens_kw):
    """push_in (dist1 < dist0) / pull_back, on a fixed bearing."""
    out = []
    for i in range(int(keys)):
        u = i / max(int(keys) - 1, 1)
        t = float(t0) + (float(t1) - float(t0)) * u
        d = float(dist0) + (float(dist1) - float(dist0)) * u
        a, el = math.radians(float(azimuth)), math.radians(float(elevation))
        lz = float(target[2]) + look_frac
        pos = [float(target[0]) + d * math.cos(el) * math.cos(a),
               float(target[1]) + d * math.cos(el) * math.sin(a), lz + d * math.sin(el)]
        out.append(shot_key(t, pos, [float(target[0]), float(target[1]), lz], focal, **lens_kw))
    return out


def dolly_zoom(target, size0, size1, focal0, focal1, t0, t1, height=1.75, azimuth=0.0, elevation=0.0,
               keys=2, res=DEFAULT_RES, sensor_width=SENSOR_WIDTH_MM, **lens_kw):
    """Keep ``target`` the same on screen while the focal length changes (the Vertigo move)."""
    out = []
    for i in range(int(keys)):
        u = i / max(int(keys) - 1, 1)
        t = float(t0) + (float(t1) - float(t0)) * u
        f = float(focal0) + (float(focal1) - float(focal0)) * u
        d = distance_for_size(size0 if u < 0.5 else size1, height, f, res, sensor_width)
        a, el = math.radians(float(azimuth)), math.radians(float(elevation))
        lz = float(target[2]) + LOOK_FRAC["MS"] * float(height)
        pos = [float(target[0]) + d * math.cos(el) * math.cos(a),
               float(target[1]) + d * math.cos(el) * math.sin(a), lz + d * math.sin(el)]
        out.append(shot_key(t, pos, [float(target[0]), float(target[1]), lz], f, **lens_kw))
    return out


def rack_focus(a, b, t0, t1, cross=0.5, keys=2):
    """-> focus keys: focus_target 'a' until the crossing time, then 'b' (a step, not an interpolation —
    trace_map._interp_key holds string fields as steps)."""
    tc = float(t0) + (float(t1) - float(t0)) * float(cross)
    out = [{"t": float(t0), "focus_target": a}, {"t": tc, "focus_target": b}]
    if int(keys) > 2:
        out.insert(1, {"t": float(t0) + (tc - float(t0)) * 0.5, "focus_target": a})
        out.append({"t": float(t1), "focus_target": b})
    return out


def aperture(fstop, t0=0.0):
    return {"t": float(t0), "fstop": float(fstop)}


def shot_key(t, pos, look_at, lens, fstop=None, focus_target=None, focus_distance=None,
             shutter_s=None, wb_k=None, ev=None, shutter_angle=None, fps=24.0, roll=None):
    """One DSL camera key. The template's convention is two keys per shot (start and end), so a static shot
    is ``shot_keys(t0, t1, pos, look_at, ...)``. ``roll`` (deg, + = CCW about the view axis, unwrapped)."""
    k = {"t": float(t), "pos": [float(v) for v in pos], "look_at": [float(v) for v in look_at],
         "lens": float(lens)}
    if roll is not None:
        k["roll"] = float(roll)
    if fstop is not None:
        k["fstop"] = float(fstop)
    if focus_target is not None:
        k["focus_target"] = focus_target
    if focus_distance is not None:
        k["focus_distance"] = float(focus_distance)
    if shutter_angle is not None:
        k["shutter_angle"] = float(shutter_angle)
    elif shutter_s is not None:
        k["shutter_angle"] = 360.0 * float(fps) * float(shutter_s)     # 1/50 s @24 fps = 172.8 deg
    if wb_k is not None:
        k["white_balance_k"] = float(wb_k)
    if ev is not None:
        k["ev"] = float(ev)
    return k


def shot_keys(t0, t1, pos, look_at, lens, fps=24.0, **kw):
    """Two keys (start, end) for a static shot — the convention every DSL template uses."""
    return [shot_key(t0, pos, look_at, lens, fps=fps, **kw), shot_key(t1, pos, look_at, lens, fps=fps, **kw)]
