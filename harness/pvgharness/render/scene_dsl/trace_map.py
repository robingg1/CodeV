"""CWM world_state -> pvg trace.json mapping.

Pure numpy + stdlib; runs in the host process and in the bake subprocess (bake_trace.py / dsl_bake.py).

Conventions shared with pvg: metres, Z up, yaw degrees CCW from +X, camera looks along
its local -Z with +Y up (Blender/OpenGL). CWM already uses metres and Z up, but stores
yaw in radians and has no camera matrix (only pos + look_at), so both are converted here.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# CWM rig.py joint names -> pvg trace joint names.
# Trace.point("A") resolves to "hips", so pelvis must map there or every actor lookup fails.
JOINT_MAP = {
    "pelvis": "hips",
    "spine": "spine",
    "chest": "chest",
    "neck": "neck",
    "head": "head",
    "l_shoulder": "shoulder.L",
    "l_elbow": "elbow.L",
    "l_wrist": "wrist.L",
    "r_shoulder": "shoulder.R",
    "r_elbow": "elbow.R",
    "r_wrist": "wrist.R",
    "l_hip": "hip.L",
    "l_knee": "knee.L",
    "l_ankle": "ankle.L",
    "r_hip": "hip.R",
    "r_knee": "knee.R",
    "r_ankle": "ankle.R",
}

# humanoid_plus extras (proxy_scene/rig.py JOINTS_PLUS): written as trace joint POSITIONS only. The 17 names above keep
# their meaning on both rigs (a plus actor's shoulder local rotation w.r.t. the chest is collar x shoulder, the
# folded rotation of the 17-joint rig), so every check / gate that reads them is unchanged.
EXTRA_JOINT_MAP = {"spine2": "spine2", "l_collar": "collar.L", "r_collar": "collar.R",
                   "l_toe": "toe.L", "r_toe": "toe.R", "l_fingers": "fingers.L", "r_fingers": "fingers.R",
                   "l_thumb": "thumb.L", "r_thumb": "thumb.R"}

JOINT_PARENTS = {"spine": "pelvis", "chest": "spine", "neck": "chest", "head": "neck",
                 **{f"{s}_{j}": p for s in ("l", "r") for j, p in (
                     ("shoulder", "chest"), ("elbow", f"{s}_shoulder"), ("wrist", f"{s}_elbow"),
                     ("hip", "pelvis"), ("knee", f"{s}_hip"), ("ankle", f"{s}_knee"))}}

SENSOR_WIDTH = 36.0   # mm (Blender default); checks derive fx = lens / sensor_width * W
CAM_ID = "cam"        # used when the spec has no shot list
DEFAULT_HEIGHT = 1.6


def is_humanoid(e: dict) -> bool:
    """Mirror of proxy_scene.world.is_humanoid, kept local so this module needs no CWM import."""
    if e.get("rig") in ("humanoid", "humanoid_plus", "humanoid_pro"):
        return True
    return e.get("category") == "person" and (
        "pose" in e or any("pose" in k for k in (e.get("track") or [])))


def _norm(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else v


def camera_matrix(pos, look_at, roll: float = 0.0, up=None) -> List[List[float]]:
    """Blender/OpenGL camera world matrix from CWM's pos + look_at (+ optional roll / up).

    Equivalent to Blender's ``(look_at - pos).to_track_quat('-Z', 'Y')`` used by
    cwm/bcommon.py:aim_camera: local -Z looks at the target, local +Y is up.
    Trace.cam_forward reads -M[:3, 2], i.e. the third basis column must be -forward.
    ``up`` replaces world +Z as the reference up (only its component across the view axis counts); ``roll`` (deg)
    then turns the camera about its view axis, + = CCW: right' = right cos r + up sin r — the same convention as the
    three.js kit (kit/camera.js) and the control IR (ir/compiler.py camera_matrix). Unwrapped: 0 -> 360 over a
    time span is one full barrel roll.
    """
    p = np.asarray(pos, dtype=np.float64)
    tgt = np.asarray(look_at, dtype=np.float64)
    z = _norm(p - tgt)                                  # local +Z = -forward
    up = np.array([0.0, 0.0, 1.0]) if up is None else _norm(up)
    if abs(float(np.dot(z, up))) > 0.999:               # looking straight along up
        up = np.array([0.0, 1.0, 0.0]) if abs(z[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    x = _norm(np.cross(up, z))
    y = np.cross(z, x)
    if roll:
        r = math.radians(float(roll))
        x, y = x * math.cos(r) + y * math.sin(r), -x * math.sin(r) + y * math.cos(r)
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = x, y, z, p
    return [[float(v) for v in row] for row in M]


PART_BOX_MAX = 24     # compound props with up to this many parts also get one box per part in the trace


def _one_part_box(st: dict, size) -> Tuple[np.ndarray, np.ndarray]:
    """World AABB of one part: its shape's local extents (``size`` = full extents on the part's local axes, as
    cwm primitives.shape_bm) times its scale, rotated by its world orientation. Without an orientation the part
    is a cube of its largest extent (the old approximation)."""
    c = np.asarray(st.get("pos"), dtype=np.float64)
    sz = np.asarray(size if not isinstance(size, (int, float)) else [size] * 3, dtype=np.float64)
    sc = st.get("scale")
    if sc is not None:
        sz = sz * (np.asarray(sc, dtype=np.float64) if not isinstance(sc, (int, float)) else float(sc))
    q = st.get("quat")
    if q is None:
        half = np.full(3, float(np.max(np.abs(sz))) / 2.0)
    else:
        half = np.abs(_q_mat(np.asarray(q, dtype=np.float64))) @ (np.abs(sz) / 2.0)
    return c - half, c + half


def _part_bbox(parts: dict, sizes: Dict[str, Sequence[float]],
               fallback: Optional[Sequence[float]] = None) -> Tuple[np.ndarray, np.ndarray]:
    """World AABB over a prop's parts (each part's oriented extents, see _one_part_box)."""
    lo = np.full(3, np.inf)
    hi = np.full(3, -np.inf)
    for name, st in (parts or {}).items():
        a, b = _one_part_box(st, sizes.get(name) or (0.0, 0.0, 0.0))
        lo = np.minimum(lo, a)
        hi = np.maximum(hi, b)
    if not np.isfinite(lo).all():
        c = np.asarray(fallback if fallback is not None else (0.0, 0.0, 0.0), dtype=np.float64)
        return c.copy(), c.copy()
    return lo, hi


def _quat_mat(q) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _v1_root_bbox(e: dict, pos, quat, scale) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """World AABB of v1 geometry on a v2 root (held / scaled / world-state bound): the drawn mesh is
    T(pos) R(quat) S(scale) x the v1 solid (dsl_bake), so the box turns with the hand and grows with the
    scale - the yaw-only box below did neither (a staff in a moving hand kept its rest box)."""
    cat = e.get("category")
    if cat not in ("building", "box", "animal", "effect", "prop", "car", "ground"):
        return None
    if cat == "ground":
        sx, sy = (float(v) for v in (list(e.get("size", [200, 200])) + [0, 0])[:2])
        lo_l, hi_l = np.array([-sx / 2, -sy / 2, 0.0]), np.array([sx / 2, sy / 2, 0.0])
    else:
        dflt = {"building": [10, 10, 12], "car": [4.2, 1.8, 1.5]}.get(cat, [1, 1, 1])
        sx, sy, sz = (float(v) for v in (list(e.get("size") or dflt) + [1, 1, 1])[:3])
        lo_l, hi_l = np.array([-sx / 2, -sy / 2, 0.0]), np.array([sx / 2, sy / 2, sz])
    sc = np.asarray(scale if isinstance(scale, (list, tuple)) else [scale] * 3, float)
    corners = np.array([[a, b, c] for a in (lo_l[0], hi_l[0]) for b in (lo_l[1], hi_l[1]) for c in (lo_l[2], hi_l[2])])
    w = (_quat_mat(quat) @ (corners * sc).T).T + np.asarray(pos if pos is not None else (0, 0, 0), float)
    return w.min(axis=0), w.max(axis=0)


_CORNERS = np.array([[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)])


def _root_extent(e: dict, s: dict, sizes: Dict[str, Sequence[float]]) -> Optional[List[float]]:
    """The prop's extent on its OWN root axes (metres, entity scale included) at one frame.

    The world AABB's largest side depends on orientation: a 2.1 m staff held diagonally measured 1.53 m
    (d6, 2026-11-01), and "the staff is only 1.53 m" became a failing test and a review issue. Parts: every
    part's oriented box (world pos / quat / scale from CWM, root scale already folded in) taken into the root
    frame. v1 solids: the category box times the root scale. None when the geometry is unknown."""
    if not s.get("parts"):
        box = _v1_root_bbox(e, None, (1.0, 0.0, 0.0, 0.0), s.get("scale", 1.0)) or _v1_bbox(e, None, 0.0)
        return None if box is None else [round(float(v), 4) for v in np.asarray(box[1]) - np.asarray(box[0])]
    R = _q_mat(np.asarray(s.get("quat") or _q_yaw(float(s.get("yaw", 0.0))), dtype=np.float64))
    p0 = np.asarray(s.get("pos") or (0.0, 0.0, 0.0), dtype=np.float64)
    pts = []
    for nm, ps in s["parts"].items():
        sz = np.abs(np.asarray(sizes.get(nm) or (0.0, 0.0, 0.0), dtype=np.float64))
        sc = ps.get("scale")
        if sc is not None:
            sz = sz * (np.asarray(sc, dtype=np.float64) if not isinstance(sc, (int, float)) else float(sc))
        Rp = _q_mat(np.asarray(ps["quat"], dtype=np.float64)) if ps.get("quat") is not None else np.eye(3)
        world = np.asarray(ps.get("pos") or p0, dtype=np.float64) + (_CORNERS * sz) @ Rp.T
        pts.append((world - p0) @ R)            # rows: R^T (corner - root)
    pts = np.concatenate(pts)
    return [round(float(v), 4) for v in pts.max(axis=0) - pts.min(axis=0)]


def _v1_bbox(e: dict, pos, yaw_rad: float) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """World AABB of a v1 (part-less) entity from its category geometry in cwm/primitives.build:
    box / building / prop / animal / effect and car = size box standing on pos (rotated by yaw),
    tree = crown sphere r=0.28h at 0.68h, ground = flat plane. None if the size is unknown."""
    cat = e.get("category")
    c = np.asarray(pos if pos is not None else (0.0, 0.0, 0.0), dtype=np.float64)
    if cat == "tree":
        h = float(e.get("height", 4.0))
        r = 0.28 * h
        return c + (-r, -r, 0.0), c + (r, r, 0.96 * h)
    if cat == "ground":
        sx, sy = (list(e.get("size", [200, 200])) + [0, 0])[:2]
        return c - (sx / 2, sy / 2, 0.0), c + (sx / 2, sy / 2, 0.0)
    if cat in ("building", "box", "animal", "effect", "prop", "car"):
        dflt = {"building": [10, 10, 12], "car": [4.2, 1.8, 1.5]}.get(cat, [1, 1, 1])
        sx, sy, sz = (float(v) for v in (list(e.get("size") or dflt) + [1, 1, 1])[:3])
        ca, sa = abs(math.cos(yaw_rad)), abs(math.sin(yaw_rad))
        hx, hy = (ca * sx + sa * sy) / 2, (sa * sx + ca * sy) / 2
        return c - (hx, hy, 0.0), c + (hx, hy, sz)
    return None


# drawn segment that covers each bone (proxy_scene/rig.py SEGMENTS), plus the two ellipsoid "blobs"
_BONE_SEG = [("hips", "spine", "spine"), ("spine", "chest", "chest"), ("chest", "neck", "neck"),
             ("chest", "shoulder.L", "l_shoulder"), ("shoulder.L", "elbow.L", "l_shoulder"),
             ("elbow.L", "wrist.L", "l_elbow"), ("chest", "shoulder.R", "r_shoulder"),
             ("shoulder.R", "elbow.R", "r_shoulder"), ("elbow.R", "wrist.R", "r_elbow"),
             ("hips", "hip.L", "l_hip"), ("hip.L", "knee.L", "l_hip"), ("knee.L", "ankle.L", "l_knee"),
             ("hips", "hip.R", "r_hip"), ("hip.R", "knee.R", "r_hip"), ("knee.R", "ankle.R", "r_knee")]
_BLOB_SEG = [("head", "head"), ("hips", "pelvis")]


def body_capsules(height: float = 1.75) -> list:
    """Drawn body geometry as capsules: [[joint_a, joint_b, radius_m], …] (a==b: a sphere at that joint).
    Radii come from ``proxy_scene.rig.SEGMENTS`` (whose ``size`` is the full extent, so r = min(dx,dy)/2), scaled by
    height / H_REF. Written into the trace so the host-side checks never need cwm — and so the declared and
    evaluated sides share one source. See checks/interaction.py."""
    from proxy_scene import rig

    s = float(height) / rig.H_REF
    segs = rig.segments(float(height))
    out = []
    for a, b, key in _BONE_SEG:
        size = segs[key][1]
        out.append([a, b, round(min(size[0], size[1]) / 2, 5)])
    for j, key in _BLOB_SEG:
        size = segs[key][1]
        out.append([j, j, round(min(size[0], size[1]) / 2, 5)])
    return out


def _estimate_height(actor: dict) -> float:
    """height from the head/ankle gap when the spec omits it (pvg's 'top' = head + 0.11*H)."""
    j = actor.get("joints") or {}
    head, ankles = j.get("head"), [j[k] for k in ("ankle.L", "ankle.R") if j.get(k)]
    if head and ankles:
        gap = float(np.asarray(head[0])[2]) - min(float(np.asarray(a[0])[2]) for a in ankles)
        if gap > 0.2:
            return round(gap / 0.89, 3)
    return DEFAULT_HEIGHT


def _shots(spec: dict, fps: float, nframes: int) -> List[dict]:
    """CWM has a single per-frame camera, but pvg models a shot as "a camera over a time window".

    So every shot gets its own camera object whose pose is the CWM camera during the shot's
    frames, clamped outside them. Continuity checks compare two shots *at the cut*; with one
    shared camera they would compare a pose with itself and read 0° (degenerate).
    """
    out = []
    shots = spec.get("shots") or []
    if not shots and spec.get("shot_plan"):      # authoring extras some CWM jobs carry instead of "shots"
        shots = [{"shot": p.get("shot", i + 1), "start_frame": p["frames"][0], "end_frame": p["frames"][1]}
                 for i, p in enumerate(spec["shot_plan"])]
    if not shots and spec.get("shot_cuts"):
        c = [int(x) for x in spec["shot_cuts"]]
        if c[-1] < nframes:
            c.append(nframes)
        shots = [{"shot": i + 1, "start_frame": a, "end_frame": b - 1} for i, (a, b) in enumerate(zip(c, c[1:])) if b > a]
    for i, s in enumerate(shots):
        f0, f1 = int(s.get("start_frame", 0)), int(s.get("end_frame", 0))
        name = f"shot{int(s.get('shot', i + 1))}"
        out.append({"name": name, "camera": f"cam_{name}", "t": [f0 / fps, (f1 + 1) / fps],
                    "frames": [f0, f1], "note": ""})
    if not out:                                  # no shot list: one shot over the whole clip
        out = [{"name": "shot1", "camera": CAM_ID, "t": [0.0, nframes / fps],
                "frames": [0, max(nframes - 1, 0)], "note": ""}]
    return out


# ---------------------------------------------------------------- body orientation (U01)
def _q_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def _q_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _q_yaw(yaw_rad: float) -> np.ndarray:
    return np.array([math.cos(yaw_rad / 2), 0.0, 0.0, math.sin(yaw_rad / 2)])


ROT_AXES = {"sag": 0, "lat": 1, "long": 2}   # body X forward (roll / cartwheel), Y left (flip), Z up (spin)


def rot_cum(quats: Sequence[Sequence[float]]) -> Dict[str, List[float]]:
    """Unwrapped accumulated rotation (deg) about each BODY axis: per-frame relative rotation
    conj(q[f-1]) * q[f] as a rotation vector in the previous body frame, summed per axis. Exact for spins about
    one body axis (3 pirouettes -> long = 1080); never wraps. Needs < 180 deg per frame."""
    out = {k: [0.0] for k in ROT_AXES}
    acc = np.zeros(3)
    for qa, qb in zip(quats, quats[1:]):
        qa, qb = np.asarray(qa, float), np.asarray(qb, float)
        d = _q_mul(np.array([qa[0], -qa[1], -qa[2], -qa[3]]), qb)
        if d[0] < 0:
            d = -d
        v = d[1:]
        nv = float(np.linalg.norm(v))
        acc += (v / nv * 2.0 * math.atan2(nv, d[0])) if nv > 1e-12 else 0.0
        for k, i in ROT_AXES.items():
            out[k].append(math.degrees(acc[i]))
    return out


# extra drawn extremities (joint, local offset at H_REF=1.75 m, proxy_scene/rig.py SEGMENTS): head top, toes, finger tips
_EXTREMITIES = (("head", (0.015, 0.0, 0.19)), ("l_ankle", (0.185, 0.0, -0.08)), ("r_ankle", (0.185, 0.0, -0.08)),
                ("l_wrist", (0.0, 0.0, -0.17)), ("r_wrist", (0.0, 0.0, -0.17)))
# humanoid_plus: the toe tip rides on the toe joint (ball of the foot, proxy_scene/rig.py TOE_OFFSET), not on the ankle
_TOE_TIP = {"l_ankle": ("l_toe", (0.055, 0.0, 0.0)), "r_ankle": ("r_toe", (0.055, 0.0, 0.0))}
# humanoid_pro: the finger tip rides on the fingers segment (proxy_scene/rig.py), not on the wrist
_FINGER_TIP = {"l_wrist": ("l_fingers", (0.0, 0.0, -0.085)), "r_wrist": ("r_fingers", (0.0, 0.0, -0.085))}


def _actor_points(state: dict, height: float) -> np.ndarray:
    parts = state.get("parts") or {}
    pts = [p["pos"] for p in parts.values()]
    s = height / 1.75
    for j, off in _EXTREMITIES:
        if j in _TOE_TIP and _TOE_TIP[j][0] in parts:
            j, off = _TOE_TIP[j]
        if j in _FINGER_TIP and _FINGER_TIP[j][0] in parts:
            j, off = _FINGER_TIP[j]
        if j in parts:
            pts.append(np.asarray(parts[j]["pos"], float) + _q_mat(parts[j]["quat"]) @ (np.asarray(off) * s))
    return np.asarray(pts, float) if pts else np.zeros((0, 3))


def _extent(pts: np.ndarray, M: np.ndarray, lens: float, W: int, H: int, K_px=None) -> dict:
    """Screen extent through the lens or optional ThreeJS calibrated pixel intrinsics."""
    if not len(pts):
        return {"h_px": 0.0, "long_px": 0.0, "bbox": None, "in_frame": 0.0}
    R, C = M[:3, :3], M[:3, 3]
    pc = (pts - C) @ R
    depth = -pc[:, 2]
    front = depth > 1e-3
    if not front.any():
        return {"h_px": 0.0, "long_px": 0.0, "bbox": None, "in_frame": 0.0}
    fx, fy, cx, cy = K_px if K_px is not None else (lens / SENSOR_WIDTH * max(W, H),) * 2 + (W / 2, H / 2)
    u = cx + fx * pc[front, 0] / depth[front]
    v = cy - fy * pc[front, 1] / depth[front]
    inside = (u >= 0) & (u <= W) & (v >= 0) & (v <= H)
    x0, x1, y0, y1 = float(u.min()), float(u.max()), float(v.min()), float(v.max())
    r = lambda x: round(x, 2)  # noqa: E731
    return {"h_px": r(y1 - y0), "long_px": r(max(x1 - x0, y1 - y0)),
            "bbox": [round(x0 / W, 4), round(y0 / H, 4), round(x1 / W, 4), round(y1 / H, 4)],
            "in_frame": round(float(inside.sum()) / len(pts), 3)}


# ---------------------------------------------------------------- lens parameters (U03)
LENS_DEFAULTS = {"fstop": 0.0, "shutter_angle": 180.0, "ev": 0.0, "white_balance_k": 0.0}   # fstop 0 = pinhole; white_balance_k 0 = unset


def _interp_key(keys: Sequence[dict], t: float, field: str):
    """Value of ``field`` at time t from the keys that carry it: the LAST key with key.t <= t is the current one
    (so at a cut frame — the first key of the next shot — the new shot's value applies, and of keys sharing a time
    the later wins); numbers interpolate linearly to the next key (smoothstep when the current key has ease),
    strings / null are a step function (no interpolation)."""
    ks = [k for k in keys if field in k]
    if not ks:
        return None
    eps = 1e-9
    i = max((j for j, k in enumerate(ks) if k["t"] <= t + eps), default=0)
    a = ks[i]
    va = a[field]
    if i == len(ks) - 1 or t <= ks[0]["t"]:
        return va
    b = ks[i + 1]
    vb = b[field]
    if not isinstance(va, (int, float)) or not isinstance(vb, (int, float)) or isinstance(va, bool):
        return va
    u = (t - a["t"]) / (b["t"] - a["t"]) if b["t"] > a["t"] else 1.0
    u = u * u * (3 - 2 * u) if a.get("ease") else u
    return va + (vb - va) * u


_HEAD_CENTRE = (0.015, 0.0, 0.07)   # head ellipsoid centre in the head joint frame at H_REF 1.75 m (proxy_scene/rig.py)
FOCUS_PERSON_FRAC = 0.9             # person without a head joint: focus at 0.9 x height above its root


def _entity_anchor(e: dict, st: dict) -> np.ndarray:
    """Focus point of an entity. People: the head (face) — the head joint + the head-ellipsoid centre offset, so a
    seated / bent person is focused on the face, not the chest; without a head joint 0.9 x height above the root.
    Other entities: the look_at aim point (proxy_scene.world: pos + 0.6 * entity height)."""
    person = is_humanoid(e) or e.get("category") == "person"
    head = (st.get("parts") or {}).get("head") if person else None
    if head and head.get("pos") is not None:
        s = float(e.get("height", 1.75)) / 1.75
        q = head.get("quat")
        off = np.asarray(_HEAD_CENTRE) * s
        return np.asarray(head["pos"], float) + (_q_mat(q) @ off if q is not None else off)
    if person:
        p = np.asarray(st.get("pos", (0.0, 0.0, 0.0)), float)
        return p + np.array([0.0, 0.0, FOCUS_PERSON_FRAC * float(e.get("height", 1.75))])
    if is_humanoid(e):
        h = float(e.get("height", 1.75))
    elif "size" not in e and ("parts" in e or "preset" in e):
        h = float(e.get("height", 0.0))
    elif e.get("category") == "person":
        h = float(e.get("height", 1.75))
    elif e.get("category") == "tree":
        h = float(e.get("height", 4.0))
    else:
        sz = e.get("size", [1, 1, 1])
        h = float(sz[2]) if len(sz) > 2 else 0.0
    p = np.asarray(st.get("pos", (0.0, 0.0, 0.0)), float)
    return p + np.array([0.0, 0.0, 0.6 * h])


CAMERA_KEY_FIELDS = {"t", "pos", "look_at", "lens", "ease", "roll", "up", "offset",
                     "fstop", "focus_distance", "focus_target", "shutter_angle", "ev", "white_balance_k"}


def validate_camera_keys(spec: dict) -> None:
    """Reject camera key fields nothing reads (they used to be dropped silently: a barrel roll that never rendered)."""
    bad = {}
    for i, k in enumerate((spec.get("camera") or {}).get("keys") or []):
        for f in set(k) - CAMERA_KEY_FIELDS:
            bad.setdefault(f, i)
    if bad:
        raise ValueError("camera.keys: unsupported field(s) " + ", ".join(f"{f!r} (first in key {i})" for f, i in
                         sorted(bad.items())) + f"; supported: {', '.join(sorted(CAMERA_KEY_FIELDS))}")


def camera_rolls(spec: dict, n: int) -> Tuple[List[float], List[Optional[list]]]:
    """Per-frame camera roll (deg, unwrapped, linear / eased like the other key fields) and up vector (None = +Z)."""
    keys = (spec.get("camera") or {}).get("keys") or []
    fps = float(spec.get("fps", 24))
    ukeys = [k for k in keys if "up" in k]
    rolls, ups = [], []
    for f in range(n):
        r = _interp_key(keys, f / fps, "roll")
        u = None
        if ukeys:                                  # vector: interpolate component-wise with the same key rule
            u = [_interp_key([{**k, "up": float(k["up"][j])} for k in ukeys], f / fps, "up") for j in range(3)]
        rolls.append(float(r or 0.0))
        ups.append(u)
    return rolls, ups


def lens_params(spec: dict, states: Sequence[dict], poses: Sequence, entities: Dict[str, dict]) -> Dict[str, list]:
    """Per-frame fstop / focus_distance / focus_target / shutter_angle / ev / white_balance_k (white balance, metadata only)
    from optional camera.keys fields.
    focus_distance = distance along the view axis; default = the aim (look_at) point, a focus_target entity
    overrides it with that entity's anchor (planar depth)."""
    keys = (spec.get("camera") or {}).get("keys") or []
    fps = float(spec.get("fps", 24))
    out = {k: [] for k in ("fstop", "focus_distance", "focus_target", "shutter_angle", "ev", "white_balance_k")}
    for f, st in enumerate(states):
        t = f / fps
        for k, d in LENS_DEFAULTS.items():
            v = _interp_key(keys, t, k)
            out[k].append(float(d if v is None else v))
        tks = [k for k in keys if "focus_target" in k]
        tgt = _interp_key(keys, t, "focus_target") if tks and t >= tks[0]["t"] - 1e-9 else None   # step, from its key on
        M = np.asarray(poses[f], float)
        fwd = -M[:3, 2]
        if tgt is not None:
            if tgt not in entities:
                raise ValueError(f"camera focus_target {tgt!r} is not an entity id")
            p = _entity_anchor(entities[tgt], (st.get("entities") or {}).get(tgt) or {})
            fd = float((p - M[:3, 3]) @ fwd)
        else:
            fd = _interp_key(keys, t, "focus_distance")
            if fd is None:
                look = np.asarray((st.get("camera") or {}).get("look_at", M[:3, 3] + fwd), float)
                fd = float((look - M[:3, 3]) @ fwd)
        out["focus_target"].append(tgt)
        out["focus_distance"].append(round(float(fd), 4))
    return out


def contact_events(spec: dict, fps: float) -> List[dict]:
    """Scene-level contact_events (CWM: {frame, a, b, point}) normalised: frame_end, part_a, part_b, t, t_end."""
    out = []
    for c in spec.get("contact_events") or []:
        e = dict(c)
        f0 = int(e.get("frame", round(float(e.get("t", 0.0)) * fps)))
        f1 = int(e.get("frame_end", f0))
        e.update(frame=f0, frame_end=f1, t=f0 / fps, t_end=f1 / fps,
                 part_a=e.get("part_a"), part_b=e.get("part_b"), source=e.get("source", "scene"))
        out.append(e)
    return out


def build_trace(spec: dict, states: Sequence[dict], calibrated_K_px=None) -> dict:
    """Convert CWM baked states to trace; optional ThreeJS-only [frame, fx/fy/cx/cy] calibration."""
    fps = float(spec.get("fps", 24))
    n = len(states)
    res = spec.get("preview_resolution") or spec.get("resolution") or [1280, 720]
    entities = {e["id"]: e for e in spec.get("entities", [])}

    actors: Dict[str, dict] = {}
    props: Dict[str, dict] = {}
    for eid, e in entities.items():
        if is_humanoid(e):
            actors[eid] = {"height": float(e.get("height") or 0.0), "root": [], "yaw": [], "joints": {},
                           "quat": [], "visible": []}
        else:
            props[eid] = {"semantic": e.get("category", "prop"),
                          "animated": bool(e.get("track") or e.get("attach")),
                          "bbox_min_t": [], "bbox_max_t": [], "pos_t": [], "quat_t": []}
            if e.get("attach"):          # who carries it, when (body-first checks: a held prop follows a hand)
                props[eid]["held_by"] = [{"to": a.get("to"), "joint": a.get("joint", "root"),
                                          "t0": float(a.get("t0", 0.0)),
                                          "t1": None if a.get("t1") is None else float(a["t1"])}
                                         for a in e["attach"]]

    sizes = {eid: {p.get("name"): (p.get("size") or (0.0, 0.0, 0.0))
                   for p in (e.get("parts") or []) if p.get("name")}
             for eid, e in entities.items()}

    for st in states:
        ents = st.get("entities") or {}
        for eid, a in actors.items():
            s = ents.get(eid)
            if s is None:
                continue
            a["root"].append([float(v) for v in s.get("pos", (0.0, 0.0, 0.0))])
            a["yaw"].append(math.degrees(float(s.get("yaw", 0.0))))
            pel = (s.get("parts") or {}).get("pelvis")      # body orientation = pelvis frame (root rot x pelvis pose)
            q = pel["quat"] if pel else (s.get("quat") or _q_yaw(float(s.get("yaw", 0.0))))
            a["quat"].append([round(float(v), 6) for v in q])
            a["visible"].append(bool(s.get("visible", True)))
            for cwm_name, joint in (s.get("parts") or {}).items():
                tgt = JOINT_MAP.get(cwm_name) or EXTRA_JOINT_MAP.get(cwm_name)
                if tgt:
                    a["joints"].setdefault(tgt, []).append([float(v) for v in joint.get("pos", (0.0, 0.0, 0.0))])
        for eid, p in props.items():
            s = ents.get(eid)
            if s is None:
                continue
            p.setdefault("visible_t", []).append(bool(s.get("visible", True)))
            v1 = None
            if not s.get("parts"):
                v1 = (_v1_root_bbox(entities[eid], s.get("pos"), s["quat"], s.get("scale", 1.0)) if s.get("quat")
                      else None) or _v1_bbox(entities[eid], s.get("pos"), float(s.get("yaw", 0.0)))
            lo, hi = v1 if v1 is not None else _part_bbox(s.get("parts") or {}, sizes.get(eid, {}),
                                                            fallback=s.get("pos"))
            p["bbox_min_t"].append([float(v) for v in lo])
            p["bbox_max_t"].append([float(v) for v in hi])
            if v1 is None and 1 < len(s.get("parts") or {}) <= PART_BOX_MAX:   # compound: one box per part
                pb = p.setdefault("part_bbox_t", {})
                for nm, ps in (s.get("parts") or {}).items():
                    a_, b_ = _one_part_box(ps, sizes.get(eid, {}).get(nm) or (0.0, 0.0, 0.0))
                    pb.setdefault(nm, []).append([[round(float(v), 4) for v in a_], [round(float(v), 4) for v in b_]])
            p["pos_t"].append([float(v) for v in (s.get("pos") or (0.0, 0.0, 0.0))])
            q = s.get("quat") or _q_yaw(float(s.get("yaw", 0.0)))
            p["quat_t"].append([round(float(v), 6) for v in q])
            p.setdefault("extent_t", []).append(_root_extent(entities[eid], s, sizes.get(eid, {})))

    if spec.get("motion_pose_trace"):
        # Only the opt-in pose lowering sets this marker. Preserve frame holes rather than inventing rotations.
        def local_quat(parent, child):
            if parent is None or child is None:
                return None
            p, q = np.asarray(parent, float), np.asarray(child, float)
            if p.shape != (4,) or q.shape != (4,) or not np.isfinite(p).all() or not np.isfinite(q).all():
                return None
            if min(np.linalg.norm(p), np.linalg.norm(q)) < 1e-12:
                return None
            p, q = p / np.linalg.norm(p), q / np.linalg.norm(q)
            w, x, y, z = p * [1, -1, -1, -1]
            a, b, c, d = q
            return [float(v) for v in (w*a-x*b-y*c-z*d, w*b+x*a+y*d-z*c,
                                      w*c-x*d+y*a+z*b, w*d+x*c-y*b+z*a)]

        for eid, actor in actors.items():
            names = dict(JOINT_MAP)
            parents = dict(JOINT_PARENTS)
            if entities[eid].get("rig") in ("humanoid_plus", "humanoid_pro"):
                names.update(EXTRA_JOINT_MAP)
                parents.update({"spine2": "spine", "chest": "spine2",
                                "l_collar": "chest", "r_collar": "chest",
                                "l_shoulder": "l_collar", "r_shoulder": "r_collar",
                                "l_toe": "l_ankle", "r_toe": "r_ankle"})
                if entities[eid].get("rig") == "humanoid_pro":
                    parents.update({f"{side}_{part}": f"{side}_wrist" for side in ("l", "r")
                                    for part in ("fingers", "thumb")})
            actor["joint_quat"] = {names[j]: [
                (((st.get("entities") or {}).get(eid) or {}).get("parts") or {}).get(j, {}).get("quat")
                for st in states] for j in names}
            actor["joint_local_quat"] = {names[j]: [local_quat(p, q) for p, q in zip(
                actor["joint_quat"][names[parent]], actor["joint_quat"][names[j]])]
                for j, parent in parents.items() if j in names and parent in names}

    for a in actors.values():
        if not a["height"]:
            a["height"] = _estimate_height(a)
        a["capsules"] = body_capsules(a["height"])
        a["rot_cum"] = {k: [round(v, 3) for v in vs] for k, vs in rot_cum(a["quat"]).items()}

    # Collapse props that never move to scalar bboxes (Trace.prop_bbox supports both).
    for p in props.values():
        vis = p.pop("visible_t", [])
        if vis and not all(vis):
            p["visible"] = vis
        lo, hi, pos = p.pop("bbox_min_t"), p.pop("bbox_max_t"), p.pop("pos_t")
        quat = p.pop("quat_t")
        ext = p.pop("extent_t", [])
        if ext and all(x == ext[0] for x in ext):
            if ext[0] is not None:
                p["extent"] = ext[0]      # own-axes size; constant for a rigid prop however it moves
        elif ext:
            p["extent_t"] = ext           # scaled / world-state grown props: per frame
        pb = p.pop("part_bbox_t", None)
        if pb:            # per-part boxes (collision with a revolving door's wings, not the whole drum)
            p["part_bbox"] = {nm: (v[0] if all(x == v[0] for x in v) else v) for nm, v in pb.items()}
        if lo and all(x == lo[0] for x in lo) and all(x == hi[0] for x in hi):
            p["bbox_min"], p["bbox_max"] = lo[0], hi[0]
        else:
            p["bbox_min_t"], p["bbox_max_t"] = lo, hi
            p["pos_t"] = pos          # evaluated root per frame (moving props only; the bbox centre is biased)
            p["quat_t"] = quat        # evaluated root orientation [w,x,y,z] per frame (moving props only)
        if spec.get("reference_grounding_trace"):
            p["pos_t"] = pos          # Grounding gates need the static origin too, not a biased bbox centre.

    shots = _shots(spec, fps, n)
    validate_camera_keys(spec)
    rolls, ups = camera_rolls(spec, n)
    poses, lenses_all = [], []
    for f, st in enumerate(states):
        c = st.get("camera") or {}
        look = c.get("look_at")
        if isinstance(look, str):                     # look_at may name an entity
            look = ((st.get("entities") or {}).get(look) or {}).get("pos", (0.0, 0.0, 0.0))
        poses.append(camera_matrix(c.get("pos", (0.0, 0.0, 0.0)), look, rolls[f], ups[f]))
        lenses_all.append(float(c.get("lens", 50.0)))
    if not poses:
        poses = [camera_matrix((0.0, 0.0, 0.0), (0.0, 1.0, 0.0))]
        lenses_all = [50.0]

    lp = lens_params(spec, states, poses, entities) if states else {}
    W, H = int(res[0]), int(res[1])
    pts = {eid: [_actor_points((st.get("entities") or {}).get(eid) or {}, a["height"]) for st in states]
           for eid, a in actors.items()}
    cameras: Dict[str, dict] = {}
    for s in shots:
        f0, f1 = s["frames"]
        idx = [min(max(f, f0), f1) for f in range(len(poses))]
        cam = {"matrix_world": [poses[i] for i in idx],
               "lens": [lenses_all[i] for i in idx],
               "sensor_width": SENSOR_WIDTH, "sensor_fit": "AUTO"}
        if calibrated_K_px is not None:
            cam["K_px"] = [[float(v) for v in calibrated_K_px[i]] for i in idx]
        for k, vs in lp.items():
            cam[k] = [vs[i] for i in idx]
        ext = {}
        for eid in actors:     # projected screen extent of the drawn body, inside this shot's frames only
            e = [_extent(pts[eid][f], np.asarray(cam["matrix_world"][f]), cam["lens"][f], W, H,
                         cam["K_px"][f] if calibrated_K_px is not None else None)
                 for f in range(f0, min(f1, len(states) - 1) + 1)]
            ext[eid] = {k: [x[k] for x in e] for k in ("h_px", "long_px", "bbox", "in_frame")}
        if ext:
            cam["actor_extent"] = {"frames": [f0, f1], "actors": ext}
        cameras[s["camera"]] = cam

    return {
        "meta": {"fps": fps, "units": "m", "up": "Z", "resolution": [int(res[0]), int(res[1])],
                 "frame_range": [0, max(n - 1, 0)], "engine": "cwm-proxy", "frames": n},
        "actors": actors,
        "cameras": cameras,
        "props": props,
        "swarms": {},
        "shots": shots,
        "contact_events": contact_events(spec, fps),
    }
