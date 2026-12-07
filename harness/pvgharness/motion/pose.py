"""Approved-pose binding and SO(3) gate, migrated from fullquat_v02.py (no CWM/model dependency)."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from ..ir.model import sample
from ..render.scene_dsl.trace_map import JOINT_MAP, JOINT_PARENTS

POSE_TOL_DEG = 2.0  # research fullquat residual < 3e-6 deg; 2 deg tolerates numeric/resampling noise, not edits


def load_pose_asset(source, mask, interval, fps):
    path = Path(source.get("asset", ""))
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != source.get("hash"):
        raise ValueError("asset_hash")
    asset = json.loads(path.read_text())
    if (asset.get("time_base") != "world_seconds" or asset.get("interval_s") != list(interval)
            or asset.get("fps") != fps):
        raise ValueError("asset_binding: time_base=world_seconds, interval_s and fps must match the motion")
    pose = asset.get("local_rotations", {})
    if not mask or any(j == "pelvis" or j not in pose or j not in JOINT_PARENTS for j in mask):
        raise ValueError("mask_coverage")
    for j in mask:
        c = pose[j]
        keys = c.get("keys", [])
        times = [k["t"] for k in keys]
        values = np.asarray([k["value"] for k in keys], float)
        if (not keys or values.shape != (len(keys), 3) or not np.isfinite(values).all()
                or not np.isfinite(times).all() or any(a >= b for a, b in zip(times, times[1:]))
                or c.get("interpolation", "linear") not in {"linear", "hold", "smoothstep"}):
            raise ValueError("invalid_pose_curve")
        if c["keys"][0]["t"] > interval[0] + 1e-6 or c["keys"][-1]["t"] < interval[1] - 1e-6:
            raise ValueError("time_coverage")
    return asset


def quat_matrix(q):
    q = np.asarray(q, float)
    if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-12:
        raise ValueError("invalid quaternion")
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def euler_matrix(e):
    x, y, z = np.radians(e)
    cx, sx, cy, sy, cz, sz = math.cos(x), math.sin(x), math.cos(y), math.sin(y), math.cos(z), math.sin(z)
    return np.array([[cz*cy, cz*sy*sx-sz*cx, cz*sy*cx+sz*sx],
                     [sz*cy, sz*sy*sx+cz*cx, sz*sy*cx-cz*sx], [-sy, cy*sx, cy*cx]])


def pose_gate(source, trace, actor_id, mask, interval, fps, tol_deg=POSE_TOL_DEG):
    try:
        asset = load_pose_asset(source, mask, interval, fps)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        return {"verdict": "fail", "reason": str(exc)}
    q = trace.actors.get(actor_id, {}).get("joint_quat")
    if not q:
        return {"verdict": "unobservable", "reason": "joint_quat_missing"}
    frames = list(range(math.ceil(interval[0]*fps-1e-9), math.ceil(interval[1]*fps-1e-9)))
    if not frames or trace.fps != fps or trace.f0 != 0 or frames[-1] >= trace.n_frames:
        return {"verdict": "unobservable", "reason": "quat_coverage"}
    errors = {}
    try:
        for j in mask:
            actual_local = trace.joint_local_rotations(actor_id, JOINT_MAP[j], JOINT_MAP[JOINT_PARENTS[j]], frames)
            expected = [euler_matrix(sample(asset["local_rotations"][j], f / fps)) for f in frames]
            es = [math.degrees(math.acos(float(np.clip((np.trace(E.T @ L)-1)/2, -1, 1))))
                  for E, L in zip(expected, actual_local)]
            errors[j] = max(es)
    except (KeyError, ValueError, IndexError, TypeError) as exc:
        return {"verdict": "unobservable", "reason": "quat_coverage: " + str(exc)}
    maximum = max(errors.values())
    return {"verdict": "pass" if maximum <= tol_deg else "fail", "max_deg": maximum,
            "per_joint_max_deg": errors, "tol_deg": tol_deg, "frames_checked": len(frames), "locked_joints": len(mask)}


def procedural_gait(positions, fps, height):
    """Exact proxy_scene.world central-difference speed/distance phase and proxy_scene.motion.walk_cycle, no heavy import."""
    stride = 1.6 * (height or 1.75) / 1.75
    distance = 0.0
    poses = []
    for i, pos in enumerate(positions):
        lo, hi = max(i - 1, 0), min(i + 1, len(positions) - 1)
        speed = float(np.linalg.norm((positions[hi][:2] - positions[lo][:2]) / ((hi - lo) / fps))) if hi > lo else 0.0
        if i:
            distance += float(np.linalg.norm(pos[:2] - positions[i-1][:2]))
        phase = 2 * math.pi * distance / stride
        a = min(speed / 1.2, 1.0)
        s, c = math.sin(phase), math.cos(phase)
        hl, hr = -25*a*s, 25*a*s
        kl, kr = a*(6+45*max(0.0,c)), a*(6+45*max(0.0,-c))
        poses.append({"l_hip": [0,hl,0], "r_hip": [0,hr,0], "l_knee": [0,kl,0], "r_knee": [0,kr,0],
                      "l_ankle": [0,-0.5*(hl+kl),0], "r_ankle": [0,-0.5*(hr+kr),0],
                      "l_shoulder": [4,20*a*s,0], "r_shoulder": [-4,-20*a*s,0],
                      "l_elbow": [0,-10-15*a,0], "r_elbow": [0,-10-15*a,0], "spine": [0,3*a,0]})
    return poses
