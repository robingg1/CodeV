#!/usr/bin/env python
"""CWM proxy DSL -> three.js replay data. Runs in the host python (imports the vendored proxy_scene.world/rig).

    python dsl_bake.py --scene scene.json --out OUT_DIR [--lights JSON]

Writes (consumed by dsl.js in the browser and by the host-side post-processing):
  OUT_DIR/trace.json        pvg trace (render/scene_dsl/trace_map.build_trace — same as the cwm backend)
  OUT_DIR/dsl/meta.json     objects (instance id, mesh recipe, colour, static matrix | dynamic slot),
                            mesh recipes, lights, resolution, instance_to_semantic, instances
  OUT_DIR/dsl/xf.bin        float32 [nframes][ndyn][13]: row-major 3x4 world matrix + visible (0/1)
  OUT_DIR/dsl/cam.bin       float32 [nframes][17]: column-major 4x4 camera world matrix + lens (mm)
  OUT_DIR/dsl/K.bin         optional float32 [nframes][4]: fx, fy, cx, cy in preview pixels

Geometry is a 1:1 port of cwm/primitives.py: every drawn mesh is one object whose world matrix is
computed here from the baked world state exactly like primitives.animate_v2 / pose set it in Blender
(v2 parts: T(pos) R(quat) S(scale) on shape_bm(shape, size); humanoids: joint frames + rig.segments;
v1 geometry: root T(pos) Rz(yaw) [R(quat) S(scale) for v2-root entities] x child location x limb swing).
The browser only multiplies these matrices onto unit templates (prims.json, dumped from bmesh).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

# render_proxy.py look (Cycles, view transform Standard) and its clay variant (AgX).
LOOK = {
    "color": {"background": [0.55, 0.62, 0.7], "sun_strength": 3.0, "sun_euler": [0.8, 0.2, 0.6],
              "tonemap": "none", "roughness": 0.8, "ao": 0.0, "sky_ao": 0.7, "sky_dirs": 32},
    "clay": {"background": [0.50, 0.51, 0.53], "sun_strength": 2.6, "sun_euler": [0.8, 0.2, 0.6],
             "tonemap": "agx", "roughness": 0.75, "ao": 0.0, "sky_ao": 0.7, "sky_dirs": 32},
}
# "shading": "tint" = the clay look, except entities marked "tint": true keep their own colour on the whole body
# (rig limbs and every part included, no left-side darkening): a white model with one pale colour per subject.
LOOK["tint"] = dict(LOOK["clay"])


def srgb_to_lin(c):
    c = c / 255.0
    return ((c + 0.055) / 1.055) ** 2.4 if c > 0.04045 else c / 12.92


def shade(rgb, k):
    return tuple(int(max(0, min(255, round(c * k)))) for c in rgb)


def clay_rgb(rgb):
    """render_proxy.apply_clay: near-white value keeping a compressed trace of the luminance."""
    r, g, b = (srgb_to_lin(c) for c in rgb)
    luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
    v = 0.50 + 0.25 * min(max(luma, 0.0), 1.0) ** 0.5
    return [v, v, v * 1.01]                      # linear


# ------------------------------------------------------------------ mesh recipes (primitives.py)
# recipe: t template, k pre-scale, zs capsule split, tp top-pivot drop, ax "Y" swap, s post-scale, c offset, sm smooth
def _r(t, k=(1, 1, 1), zs=0.0, tp=0.0, ax="", s=(1, 1, 1), c=(0, 0, 0), sm=False):
    return {"t": t, "k": [float(v) for v in k], "zs": float(zs), "tp": float(tp), "ax": ax,
            "s": [float(v) for v in s], "c": [float(v) for v in c], "sm": bool(sm)}


def shape_recipe(shape, size, center=(0, 0, 0)):
    """primitives.shape_bm."""
    if isinstance(size, (int, float)):
        size = [size] * 3
    dx, dy, dz = (float(v) for v in size)
    if shape == "box":
        return _r("cube", s=(dx, dy, dz), c=center)
    if shape in ("sphere", "ellipsoid"):
        return _r("uvsphere", k=(0.5, 0.5, 0.5), s=(dx, dy, dz), c=center, sm=True)
    if shape == "capsule":
        r = dx / 2
        return _r("uvsphere", k=(r, r, r), zs=max(dz / 2 - r, 0.0), s=(1.0, dy / dx if dx else 1.0, 1.0), c=center,
                  sm=True)
    if shape == "cylinder":
        return _r("cyl12", k=(0.5, 0.5, 1.0), s=(dx, dy, dz), c=center, sm=True)
    if shape == "cone":
        return _r("cone12", k=(0.5, 0.5, 1.0), s=(dx, dy, dz), c=center, sm=True)
    if shape == "wedge":
        return _r("wedge", s=(dx, dy, dz), c=center)
    raise ValueError(f"unknown shape {shape!r}")


def v1_meshes(e):
    """primitives.build -> [(name, recipe, local location, limb or None)]."""
    cat = e["category"]
    out = []
    if cat == "person":
        s = e.get("height", 1.75) / 1.75
        out.append(("torso", _r("uvsphere", k=(0.16 * s,) * 3, zs=max(0.55 * s / 2 - 0.16 * s, 0), sm=True),
                    (0, 0, 1.2 * s), None))
        out.append(("head", _r("uvsphere", k=(0.12 * s,) * 3, sm=True), (0, 0, 1.62 * s), None))
        for side, y in (("l", 1), ("r", -1)):
            out.append((f"leg_{side}", _r("uvsphere", k=(0.075 * s,) * 3, zs=max(0.92 * s / 2 - 0.075 * s, 0),
                                         tp=0.92 * s / 2, sm=True), (0, 0.1 * s * y, 0.92 * s), f"leg_{side}"))
            out.append((f"arm_{side}", _r("uvsphere", k=(0.055 * s,) * 3, zs=max(0.65 * s / 2 - 0.055 * s, 0),
                                         tp=0.65 * s / 2, sm=True), (0, 0.23 * s * y, 1.44 * s), f"arm_{side}"))
    elif cat == "car":
        L, W, H = e.get("size", [4.2, 1.8, 1.5])
        out.append(("body", _r("cube", s=(L, W, 0.45 * H), c=(0, 0, 0.45 * H / 2)), (0, 0, 0.2 * H), None))
        out.append(("cabin", _r("cube", s=(0.55 * L, 0.9 * W, 0.35 * H), c=(0, 0, 0.35 * H / 2)),
                    (-0.05 * L, 0, 0.65 * H), None))
        for x in (0.32, -0.32):
            for y in (0.45, -0.45):
                out.append(("wheel", _r("cyl16", k=(0.2 * H, 0.2 * H, 0.22), ax="Y"), (x * L, y * W, 0.2 * H), None))
    elif cat == "tree":
        h = e.get("height", 4.0)
        out.append(("trunk", _r("cyl12", k=(0.06 * h, 0.06 * h, 0.5 * h)), (0, 0, 0.25 * h), None))
        out.append(("crown", _r("ico1", k=(0.28 * h,) * 3), (0, 0, 0.68 * h), None))
    elif cat in ("building", "box", "animal", "effect", "prop"):
        sx, sy, sz = e.get("size", [10, 10, 12] if cat == "building" else [1, 1, 1])
        out.append(("body", _r("cube", s=(sx, sy, sz), c=(0, 0, sz / 2)), (0, 0, 0), None))
    elif cat == "ground":
        sx, sy = e.get("size", [200, 200])[:2]
        out.append(("plane", _r("grid", s=(sx, sy, 1)), (0, 0, 0), None))
    return out


GAIT = {"leg_l": (1, 30), "leg_r": (-1, 30), "arm_l": (-1, 25), "arm_r": (1, 25)}

# ------------------------------------------------------------------ humanoid detail levels (U06)
# orient-channel codes per mesh: 0 black (not a body), 1 NOCS (torso / head: colour by object-space normal),
# 2 neutral grey (limbs), 3 flat "front" red (nose cone)
OR_NONE, OR_NOCS, OR_GREY, OR_FRONT = 0, 1, 2, 3
H_REF = 1.75               # proxy_scene/rig.py H_REF: the height every rig offset / segment is authored at
NEUTRAL = (178, 178, 178)
NOCS_JOINTS = {"pelvis", "spine", "chest", "neck", "head"}
# orient-channel handedness: +1 = body left (+Y, warm) / -1 = right (-Y, cool) / 0 = centre-line segment, whose
# warm / cool halves are split by the object-space y of each fragment (+Y is left: proxy_scene/rig.py JOINTS l_shoulder
# is at y = +0.20). Needed because a sag flip (+θ / -θ) leaves the projected point set unchanged and only swaps
# the two shoulders, so the orient channel must tell left from right, not just "which way is up".
S_NONE, S_LEFT, S_RIGHT = 0, 1, -1


def side_of(name):
    n = name.lower()
    if n.startswith("l_") or n.startswith("left"):
        return S_LEFT
    if n.startswith("r_") or n.startswith("right"):
        return S_RIGHT
    return S_NONE


def detail_segments(level, segments):
    """-> [(name, joint, shape, size, center, rot_deg | None, orient, limb)] at the scaled rig (proxy_scene/rig.py).
    L3 = CWM's capsule rig (rig.segments, unchanged). L1 = two torso OBBs + head OBB + nose cone + 8 thin square
    limb bars. L0 = two torso OBBs + head cone. Lb = ONE box spanning the whole body (no limbs, no head, no
    split): one mesh on the pelvis, sized to the actor's height, oriented by the NOCS channel alone."""
    if level == "L3":
        return [(j, j, sh, sz, c, None, OR_NOCS if j in NOCS_JOINTS else OR_GREY, j not in NOCS_JOINTS)
                for j, (sh, sz, c) in segments.items()]
    k = segments["pelvis"][1][2] / 0.20                      # height scale (pelvis segment is 0.20 m at H_REF)
    S = lambda *v: [x * k for x in v]  # noqa: E731
    out = [("pelvis_obb", "pelvis", "box", S(0.22, 0.34, 0.30), S(0, 0, 0.04), None, OR_NOCS, False),
           ("chest_obb", "chest", "box", S(0.24, 0.40, 0.36), S(0, 0, 0.14), None, OR_NOCS, False)]
    if level == "L0":
        return out + [("head_cone", "head", "cone", S(0.20, 0.20, 0.28), S(0.03, 0, 0.08), [0, 90, 0], OR_FRONT, False)]
    if level == "Lb":
        # whole body as one box: foot to crown about the pelvis (rest pelvis sits ~0.97 m up at H_REF), shoulder
        # width in y, chest depth in x. NOCS carries the facing, so no cone / nose marker is needed.
        return [("body_obb", "pelvis", "box", S(0.26, 0.42, H_REF), S(0, 0, 0.5 * H_REF - 0.97), None, OR_NOCS, False)]
    out += [("head_obb", "head", "box", S(0.20, 0.17, 0.24), S(0.01, 0, 0.08), None, OR_NOCS, False),
            ("nose", "head", "cone", S(0.06, 0.06, 0.09), S(0.15, 0, 0.07), [0, 90, 0], OR_FRONT, False)]
    for side in ("l", "r"):
        out += [(f"{side}_upperarm", f"{side}_shoulder", "box", S(0.065, 0.065, 0.30), S(0, 0, -0.15), None, OR_GREY, True),
                (f"{side}_forearm", f"{side}_elbow", "box", S(0.055, 0.055, 0.28), S(0, 0, -0.14), None, OR_GREY, True),
                (f"{side}_thigh", f"{side}_hip", "box", S(0.09, 0.09, 0.42), S(0, 0, -0.21), None, OR_GREY, True),
                (f"{side}_shin", f"{side}_knee", "box", S(0.075, 0.075, 0.44), S(0, 0, -0.22), None, OR_GREY, True)]
    return out


def detail_schedule(e, n, fps, cut_frames):
    """Per-frame level of a humanoid: "detail": "L1" or [{"t0": s, "level": "L0"}, ...] (changes only at cuts)."""
    d = e.get("detail", "L3")
    if isinstance(d, str):
        d = [{"t0": 0.0, "level": d}]
    lv = [None] * n
    for i, k in enumerate(sorted(d, key=lambda x: x["t0"])):
        if k["level"] not in ("Lb", "L0", "L1", "L3"):
            raise ValueError(f"entity {e['id']}: detail level must be L0 | L1 | L3, got {k['level']!r}")
        f0 = int(round(k["t0"] * fps))
        if i and f0 not in cut_frames:
            raise ValueError(f"entity {e['id']}: detail may only change at a shot cut (frames {sorted(cut_frames)}),"
                             f" got t0={k['t0']} (frame {f0})")
        for f in range(max(f0, 0), n):
            lv[f] = k["level"]
    return [x or d[0]["level"] for x in lv]


# ------------------------------------------------------------------ vectorised transforms
def qmats(q):
    """[n,4] wxyz -> [n,3,3] (rig.q_mat)."""
    q = np.asarray(q, float)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], 1)


def rz(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    o, z = np.ones_like(c), np.zeros_like(c)
    return np.stack([np.stack([c, -s, z], -1), np.stack([s, c, z], -1), np.stack([z, z, o], -1)], 1)


def ry(a):
    c, s = np.cos(a), np.sin(a)
    o, z = np.ones_like(c), np.zeros_like(c)
    return np.stack([np.stack([c, z, s], -1), np.stack([z, o, z], -1), np.stack([-s, z, c], -1)], 1)


def hand_curl(keys, times):
    """Interpolate artist-authored [time in seconds, closure] with eased starts and stops."""
    points = np.asarray(keys, dtype=float)
    if (points.ndim != 2 or points.shape[1] != 2 or not len(points) or not np.isfinite(points).all()
            or np.any(np.diff(points[:, 0]) <= 0) or np.any((points[:, 1] < 0) | (points[:, 1] > 1))):
        raise ValueError("hand_curl needs increasing [time, closure] pairs with closure in [0, 1]")
    return _sample_hand_keys(points, times)[:, 0]


def _sample_hand_keys(points, times):
    values = points[:, 1:]
    if len(points) == 1:
        return np.repeat(values, len(times), axis=0)
    i = np.clip(np.searchsorted(points[:, 0], times) - 1, 0, len(points) - 2)
    t = np.clip((times - points[i, 0]) / (points[i + 1, 0] - points[i, 0]), 0, 1)[:, None]
    return values[i] + (values[i + 1] - values[i]) * t**2 * (3 - 2*t)


def finger_angles(tracks, times):
    """Sample absolute spread and three local flexion angles for each authored digit."""
    if not isinstance(tracks, dict) or not tracks:
        raise ValueError("hand_pose needs a nonempty mapping of digit names to keyframes")
    angles = {}
    for digit, keys in tracks.items():
        if digit not in ("thumb", "index", "middle", "ring", "little"):
            raise ValueError(f"hand_pose: unknown digit {digit!r}")
        points = np.asarray(keys, dtype=float)
        if (points.ndim != 2 or points.shape[1] != 5 or not len(points)
                or not np.isfinite(points).all() or np.any(np.diff(points[:, 0]) <= 0)):
            raise ValueError(f"hand_pose.{digit} needs increasing [time, spread, base, middle, tip] keys")
        angles[digit] = _sample_hand_keys(points, times)
    return angles


def relaxed_hand_curl(wrist, shoulder, fps, scale):
    """Subtle finger flexion during arm swing, measured relative to the shoulder frame."""
    offsets = wrist[:, :, 3] - shoulder[:, :, 3]
    local = np.einsum("nji,nj->ni", shoulder[:, :, :3], offsets) / scale
    # A straight elbow can rotate with the shoulder at constant local offset. The
    # shoulder-relative world velocity also captures that swing without root translation.
    speed = np.linalg.norm(np.diff(offsets, axis=0, prepend=offsets[:1]), axis=1) * fps / scale
    bend_speed = np.linalg.norm(np.diff(local, axis=0, prepend=local[:1]), axis=1) * fps
    target = .29 + .12 * np.minimum(np.maximum(speed, bend_speed) / 2., 1.)
    alpha = 1. - np.exp(-1. / (.14 * fps))
    for i in range(1, len(target)):
        target[i] = target[i-1] + alpha * (target[i] - target[i-1])
    return target


def articulated_hand(side, wrist, curl, scale, angles=None):
    """Yield palm and linked finger meshes in the animated wrist frame."""
    n = len(curl)
    inward = -1 if side == "l" else 1
    def piece(name, width, depth, length, frame):
        return (side + "_" + name, shape_recipe("capsule", np.array([width, depth, length]) * scale,
                                                [0, 0, -length * scale / 2]), frame)

    yield piece("palm", .096, .05, .112, wrist)
    # Roots run across the palm from the thumb side to the little finger.
    for digit, x, z, length, width, fan, timing in (
            ("index", .030, -.084, .083, .019, -13, 1.18),
            ("middle", .010, -.091, .090, .020, -4, 1.05),
            ("ring", -.011, -.089, .082, .019, 6, .94),
            ("little", -.031, -.079, .066, .016, 18, .86),
            ("thumb", .033, -.042, .067, .022, -49, 1.60)):
        thumb = digit == "thumb"
        frame = compose(wrist, translate(n, np.array([x, inward * .015 if thumb else 0, z]) * scale))
        # Abduct the extended fingers; the thumb crosses the flexed fingers last.
        closure = curl**timing
        spread = fan * (1 - closure) + (62 if thumb else 0) * closure
        pose = angles.get(digit) if angles else None
        if pose is not None:
            spread = pose[:, 0]
        frame = compose(frame, trs(np.zeros((n, 3)), ry(np.deg2rad(spread))))
        for joint, (fraction, bend) in enumerate(((.44, 74), (.33, 91), (.23, 62))):
            flex = pose[:, joint + 1] if pose is not None else closure * (bend * .32 if thumb else bend)
            angle = np.deg2rad(inward * flex)
            q = np.column_stack((np.cos(angle / 2), np.sin(angle / 2), np.zeros((n, 2))))
            frame = compose(frame, trs(np.zeros((n, 3)), qmats(q)))
            segment = length * fraction
            diameter = width * (1 - .09 * joint)
            yield piece(f"{digit}_{joint}", diameter, diameter, segment + .006, frame)
            frame = compose(frame, translate(n, [0, 0, -segment * scale]))


def trs(pos, rot, scale=None):
    """[n,3], [n,3,3], [n,3] -> [n,3,4]."""
    L = rot if scale is None else rot * np.asarray(scale, float)[:, None, :]
    return np.concatenate([L, np.asarray(pos, float)[:, :, None]], 2)


def _safe_resolution(res) -> list:
    """A frame size ffmpeg can encode: libx264 refuses an odd height ("height not divisible by 2"),
    and a scene that carries an aspect ratio ([16, 9]) instead of a resolution would otherwise fail
    every mp4 write of the round."""
    try:
        w, h = int(res[0]), int(res[1])
    except (TypeError, ValueError, IndexError, KeyError):
        return [1344, 768]
    if w < 64 or h < 64:
        return [1344, 768]
    return [w - (w % 2), h - (h % 2)]


def compose(A, B):
    """[n,3,4] x [n,3,4] -> [n,3,4]."""
    R = A[:, :, :3] @ B[:, :, :3]
    t = (A[:, :, :3] @ B[:, :, 3:4])[:, :, 0] + A[:, :, 3]
    return np.concatenate([R, t[:, :, None]], 2)


def translate(n, loc):
    M = np.zeros((n, 3, 4))
    M[:, 0, 0] = M[:, 1, 1] = M[:, 2, 2] = 1.0
    M[:, :, 3] = loc
    return M


def calibrated_camera_K(scene, spec, n):
    """ThreeJS-only intrinsics; ordered frame keys hold until the next key (no interpolation across cuts)."""
    keys = scene.get("calibrated_camera_K")
    if keys is None:
        return None
    if not isinstance(keys, list) or not keys:
        raise ValueError("calibrated_camera_K: expected nonempty frame-key list")
    if int(scene["nframes"]) != n or scene.get("preview_resolution") != spec.get("preview_resolution"):
        raise ValueError("calibrated_camera_K: baked frame count/resolution differs from source scene")
    result = np.empty((n, 4), np.float32)
    previous = -1
    for i, key in enumerate(keys):
        if not isinstance(key, dict) or set(key) != {"frame", "fx", "fy", "cx", "cy"}:
            raise ValueError(f"calibrated_camera_K[{i}]: expected frame, fx, fy, cx, cy")
        f = key["frame"]
        if type(f) is not int or not previous < f < n or (i == 0 and f != 0):
            raise ValueError(f"calibrated_camera_K[{i}]: frame must start at 0 and increase within 0..{n - 1}")
        values = np.asarray([key[k] for k in ("fx", "fy", "cx", "cy")], dtype=float)
        if not np.isfinite(values).all() or min(values[:2]) <= 0:
            raise ValueError(f"calibrated_camera_K[{i}]: fx/fy must be positive, all values finite")
        if i:
            result[previous:f] = previous_values
        previous, previous_values = f, values
    result[previous:] = previous_values
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lights", default="", help="JSON overrides for the look (background, sun_strength, ...)")
    ap.add_argument("--no-render-data", action="store_true", help="trace only (dry run)")
    a = ap.parse_args()
    sys.path.insert(0, str(HERE.parent / "scene_dsl"))
    from proxy_scene import rig, world                      # noqa: E402
    from trace_map import build_trace, camera_matrix, camera_rolls  # noqa: E402

    source_scene = json.loads(Path(a.scene).read_text())
    spec = world.load_spec(a.scene)
    from pvgdsl import preprocess   # noqa: E402  (pvg DSL extensions -> plain DSL v2, same as bake_trace.py)

    spec, warnings = preprocess.run(spec, a.scene)
    states = world.bake(spec)
    n = len(states)
    K_px = calibrated_camera_K(source_scene, spec, n)
    out = Path(a.out)
    shading = spec.get("shading") if spec.get("shading") in ("clay", "tint") else "color"
    look = dict(LOOK[shading])
    look.update(spec.get("pvg_lights") or {})
    if a.lights:
        look.update(json.loads(a.lights))
    eul = look["sun_euler"]
    sun_dir = (np.array(world_rot(eul)) @ np.array([0.0, 0.0, 1.0])).tolist()   # direction TO the sun
    if look.get("ground_bounce") is None:   # radiance of the ground seen from below (hemisphere fill)
        g = [world.rgb_color(e.get("color")) or world.PALETTE[1] for e in spec["entities"] if e["category"] == "ground"]
        if not g:                           # no ground: the world colour is seen below the horizon too
            look["ground_bounce"] = list(look["background"])
        else:
            alb = clay_rgb(g[0]) if shading != "color" else [srgb_to_lin(c) for c in g[0]]
            sun_dir0 = np.array(world_rot(look["sun_euler"])) @ np.array([0.0, 0.0, 1.0])
            e_ = look["sun_strength"] * max(float(sun_dir0[2]), 0.0) / math.pi
            look["ground_bounce"] = [round(alb[k] * (e_ + look["background"][k]), 4) for k in range(3)]
    lights = {"model": "cwm render_proxy (sun + uniform world background)", "shading": shading,
              "sun": {"strength": look["sun_strength"], "euler_xyz_rad": eul, "direction_to_sun": sun_dir,
                      "color": look.get("sun_color", [1.0, 1.0, 1.0])},
              "background": look["background"], "tonemap": look["tonemap"],
              "ground_bounce": look.get("ground_bounce"), "shadows": look.get("shadows", True),
              "env_intensity": look.get("env_intensity", 1.0), "ao": look.get("ao", 0.0),
              "ao_radius": look.get("ao_radius", 2.0), "sky_ao": look.get("sky_ao", 0.0),
              "sky_dirs": look.get("sky_dirs", 32)}

    trace = build_trace(spec, states, calibrated_K_px=K_px)
    trace["meta"]["engine"] = "threejs-dsl"
    trace["meta"]["lights"] = lights
    if warnings:
        trace["meta"]["warnings"] = warnings
    (out / "trace.json").write_text(json.dumps(trace))
    if a.no_render_data:
        print(f"WROTE trace frames={n}")
        return 0

    recipes, rkey = [], {}

    def recipe_id(r):
        k = json.dumps(r, sort_keys=True)
        if k not in rkey:
            rkey[k] = len(recipes)
            recipes.append(r)
        return rkey[k]

    objects, dyn = [], []          # dyn: [n,3,4] matrices + [n] visibility
    persons = []                   # humanoid ids in spec order (orient-channel tint index)
    cut_frames = {s["frames"][0] for s in trace["shots"]}
    inst2sem, instances = {}, {}

    def color_out(rgb, tinted=False):
        rgb = tuple(int(v) for v in rgb)
        clay = shading != "color" and not tinted
        return {"srgb": list(rgb), "linear": clay_rgb(rgb) if clay else [srgb_to_lin(c) for c in rgb]}

    def add(inst, eid, name, recipe, rgb, M, vis, orient=OR_NONE, person=-1, side=S_NONE, tinted=False):
        static = np.all(np.abs(M - M[0]) < 1e-9) and np.all(vis == vis[0])
        o = {"inst": inst, "ent": eid, "name": name, "geo": recipe_id(recipe), "color": color_out(rgb, tinted)}
        if orient:
            o.update(orient=orient, person=person, side=side)
        if static:
            o.update(dyn=-1, m=[round(float(v), 7) for v in M[0].reshape(-1)], vis=bool(vis[0]))
        else:
            o["dyn"] = len(dyn)
            dyn.append((M, vis))
        objects.append(o)

    for i, e in enumerate(spec["entities"], start=1):
        eid, cat = e["id"], e["category"]
        inst2sem[i] = world.semantic_of(cat)
        instances[eid] = i
        sts = [fr["entities"][eid] for fr in states]
        base = world.rgb_color(e.get("color")) or world.PALETTE[world.semantic_of(cat)]
        tinted = shading == "tint" and e.get("tint") is True
        if world.is_v2(e):
            vis = np.array([1.0 if s.get("visible", True) else 0.0 for s in sts])
            if world.is_humanoid(e):
                persons.append(eid)
                sched = detail_schedule(e, n, spec["fps"], cut_frames)
                segs = rig.segments(e.get("height", 1.75), world.rig_kind(e))
                frames_j = {}
                for lvl in sorted(set(sched), key=["L3", "L1", "L0", "Lb"].index):
                    mask = np.array([1.0 if x == lvl else 0.0 for x in sched])
                    curls = e.get("hand_curl", {}) if lvl == "L3" else {}
                    poses = e.get("hand_pose", {}) if lvl == "L3" else {}
                    if not isinstance(curls, dict) or not isinstance(poses, dict):
                        raise ValueError(f"{eid}: hand_curl and hand_pose must map hand sides to tracks")
                    styles = e.get("hand_style", {}) if lvl == "L3" else {}
                    if not isinstance(styles, dict) or any(v not in ("simple", "relaxed", "rig", "omit") for v in styles.values()):
                        raise ValueError(f"{eid}: hand_style must map l/r to simple, relaxed, rig or omit")
                    # A motion-focused actor can omit unspecified hands while keeping all
                    # skeletal joints available for contacts, attachments and verification.
                    policy = e.get("hand_policy", "authored")
                    if policy not in ("authored", "omit_unspecified"):
                        raise ValueError(f"{eid}: unknown hand_policy {policy!r}")
                    if lvl == "L3" and policy == "omit_unspecified":
                        styles = dict(styles)
                        for side in ("l", "r"):
                            if side not in curls and side not in poses:
                                styles.setdefault(side, "omit")
                    hands = sorted(curls.keys() | poses.keys() | {k for k in styles if styles[k] != "rig"})
                    if set(styles) - {"l", "r"}:
                        raise ValueError(f"{eid}: hand_style sides must be l or r")
                    for side in hands:
                        if side not in ("l", "r"):
                            raise ValueError(f"{eid}: hand side must be l or r")
                        if styles.get(side) == "omit":
                            continue
                        wrist = [s["parts"][side + "_wrist"] for s in sts]
                        frame = trs([j["pos"] for j in wrist], qmats([j["quat"] for j in wrist]))
                        times = np.arange(n) / spec["fps"]
                        curl = hand_curl(curls[side], times) if side in curls else np.zeros(n)
                        angles = finger_angles(poses[side], times) if side in poses else None
                        rgb = shade(base, 0.72) if side == "l" and not tinted else base
                        scale = e.get("height", H_REF) / H_REF
                        if styles.get(side) == "simple" and side not in curls and side not in poses:
                            rec = shape_recipe("ellipsoid", np.array([.087, .057, .15]) * scale,
                                               np.array([0, 0, -.067]) * scale)
                            pieces = [(side + "_palm", rec, frame)]
                        else:
                            if styles.get(side) == "relaxed" and side not in curls:
                                shoulder = [s["parts"][side + "_shoulder"] for s in sts]
                                shoulder_frame = trs([j["pos"] for j in shoulder], qmats([j["quat"] for j in shoulder]))
                                curl = relaxed_hand_curl(frame, shoulder_frame, spec["fps"], scale)
                            pieces = articulated_hand(side, frame, curl, scale, angles)
                        for name, rec, matrix in pieces:
                            add(i, eid, name, rec, rgb, matrix, vis * mask, OR_GREY, len(persons)-1,
                                side_of(name), tinted)
                    for nm, j, shape, size, c, rot, orc, limb in detail_segments(lvl, segs):
                        if j[:1] in hands and j[2:] in ("wrist", "fingers", "thumb"):
                            continue
                        if j not in frames_j:
                            frames_j[j] = trs(np.array([s["parts"][j]["pos"] for s in sts]),
                                              qmats(np.array([s["parts"][j]["quat"] for s in sts])))
                        if rot is None:
                            rec, M = shape_recipe(shape, size, c), frames_j[j]
                        else:                        # local rotation: centred mesh x T(c) R(rot) in the joint frame
                            Rl = np.array(world_rot([math.radians(v) for v in rot]))
                            rec = shape_recipe(shape, size)
                            M = compose(frames_j[j], np.broadcast_to(np.concatenate([Rl, np.asarray(c)[:, None]], 1),
                                                                     (n, 3, 4)).copy())
                        rgb = base if tinted else (NEUTRAL if (limb and lvl != "L3") else base)
                        if nm.startswith("l_") and not tinted:
                            rgb = shade(rgb, 0.72)
                        add(i, eid, nm, rec, rgb, M, vis * mask, orc, len(persons) - 1, side_of(nm), tinted)
                continue
            parts = world.entity_parts(e)
            if parts:
                for p in parts:
                    nm = p["name"]
                    P = np.array([s["parts"][nm]["pos"] for s in sts])
                    Q = np.array([s["parts"][nm]["quat"] for s in sts])
                    S = np.array([s["parts"][nm]["scale"] for s in sts])
                    add(i, eid, nm, shape_recipe(p["shape"], p["size"]),
                        base if tinted else (world.rgb_color(p.get("color")) or base), trs(P, qmats(Q), S), vis,
                        tinted=tinted)
                continue
            root = trs(np.array([s["pos"] for s in sts]), qmats(np.array([s["quat"] for s in sts])),
                       np.array([s["scale"] for s in sts]))
        else:
            vis = np.ones(n)
            root = trs(np.array([s["pos"] for s in sts], float), rz(np.array([s["yaw"] for s in sts], float)))
        rgb = world.rgb_color(e.get("color")) or world.PALETTE[world.semantic_of(cat)]
        dynamic = "track" in e or bool(e.get("attach"))
        for nm, rec, loc, limb in v1_meshes(e):
            M = compose(root, translate(n, loc))
            if limb and dynamic:
                sign, ang = GAIT[limb]
                amp = np.minimum(np.array([s.get("speed", 0.0) for s in sts]) / 1.2, 1.0)
                swing = np.sin(np.array([s.get("phase", 0.0) for s in sts])) * amp
                M = compose(M, np.concatenate([ry(math.radians(ang) * sign * swing), np.zeros((n, 3, 1))], 2))
            add(i, eid, nm, rec, rgb, M, vis, tinted=tinted)

    d = out / "dsl"
    d.mkdir(parents=True, exist_ok=True)
    nd = len(dyn)
    xf = np.zeros((n, nd, 13), np.float32)
    for k, (M, vis) in enumerate(dyn):
        xf[:, k, :12] = M.reshape(n, 12)
        xf[:, k, 12] = vis
    xf.tofile(d / "xf.bin")
    cam = np.zeros((n, 17), np.float32)
    mats = np.zeros((n, 4, 4))
    lens = np.zeros(n)
    rolls, ups = camera_rolls(spec, n)
    for f, st in enumerate(states):         # same pos/look_at/roll/up -> matrix mapping as the trace (trace_map)
        c = st["camera"]
        look_at = c["look_at"]
        if isinstance(look_at, str):
            look_at = st["entities"][look_at]["pos"]
        mats[f] = np.asarray(camera_matrix(c["pos"], look_at, rolls[f], ups[f]))
        lens[f] = float(c.get("lens", 35.0))
    cam[:, :16] = mats.transpose(0, 2, 1).reshape(n, 16)      # column-major for THREE.Matrix4.fromArray
    cam[:, 16] = lens
    cam.tofile(d / "cam.bin")
    if K_px is not None:
        K_px.tofile(d / "K.bin")
    res = _safe_resolution(spec.get("preview_resolution"))
    meta = {"fps": spec["fps"], "nframes": n, "resolution": [int(res[0]), int(res[1])],
            "proxy_resolution": list(spec.get("proxy_resolution", [336, 192])), "ndyn": nd,
            "objects": objects, "recipes": recipes, "look": look, "lights": lights,
            "clip": [0.05, 1000.0], "sensor_width": 36.0,
            "instance_to_semantic": {str(k): int(v) for k, v in inst2sem.items()}, "instances": instances,
            "persons": persons,
            "shots": trace["shots"]}
    if K_px is not None:
        meta["camera_K_px"] = "K.bin"
    (d / "meta.json").write_text(json.dumps(meta))
    print(f"WROTE trace + dsl: frames={n} objects={len(objects)} dynamic={nd} recipes={len(recipes)} "
          f"xf={xf.nbytes / 1e6:.1f}MB")
    return 0


def world_rot(eul):
    """Blender XYZ euler (radians) -> 3x3 (R = Rz Ry Rx)."""
    x, y, z = eul
    cx, sx, cy, sy, cz, sz = math.cos(x), math.sin(x), math.cos(y), math.sin(y), math.cos(z), math.sin(z)
    Rx = [[1, 0, 0], [0, cx, -sx], [0, sx, cx]]
    Ry = [[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]
    Rz = [[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]
    return (np.array(Rz) @ np.array(Ry) @ np.array(Rx)).tolist()


if __name__ == "__main__":
    raise SystemExit(main())
