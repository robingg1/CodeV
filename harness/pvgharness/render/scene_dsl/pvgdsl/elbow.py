"""Elbow swivel repair: an arm whose elbow folds the wrong way is re-solved on its swivel circle.

A two-bone arm reaching a wrist target has one free degree of freedom: the elbow's rotation about the
shoulder -> wrist line. ``proxy_scene.rig.ik_two_bone`` picks it from a pole direction (default: elbows back-out-down),
which for hands raised overhead / swung forward lands the elbow pointing forward, so the forearm folds back
toward the body — read by ``checks/motion.joint_flexion`` (and by eye) as an elbow bent the wrong way.

``fix_arm`` keeps the wrist position AND the hand's world orientation (so a held prop / attach / grip stays
exactly where it was) and only turns the elbow along that circle, to the nearest angle whose bend reads the
anatomical way under the same criterion as the hyperextension check (bend about the pelvis' left axis, only
judged while the bend lies within 45 deg of the sagittal plane). It is a different arm solution for the same
hand, not a clamp of a joint angle after IK.
"""
from __future__ import annotations

import math
import os

import numpy as np

from proxy_scene import rig

TOL_DEG = 10.0                          # = checks/motion.HYPEREXT_TOL
_SAGITTAL_COS = math.cos(math.radians(45.0))
STEP_DEG = 10                           # swivel samples
MAX_WRIST_ERR = 0.005                   # m: the hand / ankle must not move
ARM_JOINTS = ("shoulder", "elbow", "wrist")
LEG_JOINTS = ("hip", "knee")


def enabled() -> bool:
    """PVG_ELBOW_SWIVEL_REPAIR=0 turns it off (default on)."""
    return os.environ.get("PVG_ELBOW_SWIVEL_REPAIR", "1").strip().lower() not in ("0", "false", "no", "off")


def limb_repair_enabled() -> bool:
    """PVG_LIMB_REPAIR=0 (or PVG_ELBOW_SWIVEL_REPAIR=0) turns off pre-bake elbow + knee anatomical repair."""
    return enabled() and os.environ.get("PVG_LIMB_REPAIR", "1").strip().lower() not in ("0", "false", "no", "off")


def _limb_flexion(J, joints: tuple, sgn: float):
    P, M, D = (np.asarray(J[j][0], float) for j in joints)
    left = rig.q_rot(np.asarray(J["pelvis"][1], float), [0.0, 1.0, 0.0])
    a, b = M - P, D - M
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-6 or nb < 1e-6:
        return None
    ah, bh = a / na, b / nb
    cr = np.cross(ah, bh)
    sn, mag = float(cr @ left), float(np.linalg.norm(cr))
    if mag < 1e-6 or abs(sn) < _SAGITTAL_COS * mag:
        return None
    return sgn * math.degrees(math.atan2(sn, float(ah @ bh)))


def flexion(J, side: str):
    """Signed elbow flexion (deg, + = anatomical) as checks/motion.joint_flexion reads it, or None (not legible)."""
    return _limb_flexion(J, tuple(f"{side}_{j}" for j in ARM_JOINTS), -1.0)


def knee_flexion(J, side: str):
    """Signed knee flexion (deg, + = anatomical) as checks/motion.joint_flexion reads it, or None (not legible)."""
    return _limb_flexion(J, (f"{side}_hip", f"{side}_knee", f"{side}_ankle"), 1.0)


def _rotate(v, k, ang):
    """Rodrigues: v rotated by ang (rad) about unit axis k."""
    return v * math.cos(ang) + np.cross(k, v) * math.sin(ang) + k * float(k @ v) * (1 - math.cos(ang))


def fix_arm(height, root_pos, root_rot, pose, side, plant=True, kind=None, tol=TOL_DEG, prev_elbow=None):
    """-> (pose, swivel_deg or None). pose unchanged (None) unless that elbow reads more than ``tol`` the wrong
    way and a correct solution with the same wrist position and hand orientation exists on the swivel circle.
    prev_elbow: the previous frame's elbow direction from the shoulder (world), to stay continuous."""
    J = rig.fk(height, root_pos, root_rot, pose, plant, kind)
    f = flexion(J, side)
    if f is None or f >= -tol:
        return pose, None
    S = np.asarray(J[f"{side}_shoulder"][0], float)
    W = np.asarray(J[f"{side}_wrist"][0], float)
    E = np.asarray(J[f"{side}_elbow"][0], float)
    hand_q = np.asarray(J[f"{side}_hand"][1], float)
    axis = W - S
    if float(np.linalg.norm(axis)) < 1e-6:
        return pose, None
    axis = axis / np.linalg.norm(axis)
    base = (E - S) - axis * float((E - S) @ axis)
    if float(np.linalg.norm(base)) < 1e-6:                 # straight arm: no swivel to read, nothing folds
        return pose, None
    base = base / np.linalg.norm(base)
    best = None
    for k in range(1, 360 // STEP_DEG):
        for sgn in (1, -1):
            ang = sgn * k * STEP_DEG
            if abs(ang) > 180:
                continue
            pole = _rotate(base, axis, math.radians(ang))
            p2 = rig.ik_two_bone(height, root_pos, root_rot, pose, f"{side}_arm", W.tolist(), pole=pole.tolist(),
                                 plant=plant, kind=kind)
            p2 = rig.orient_hand(height, root_pos, root_rot, p2, side, hand_q.tolist(), plant=plant, kind=kind)
            J2 = rig.fk(height, root_pos, root_rot, p2, plant, kind)
            if float(np.linalg.norm(np.asarray(J2[f"{side}_wrist"][0], float) - W)) > MAX_WRIST_ERR:
                continue
            f2 = flexion(J2, side)
            if f2 is not None and f2 < 0.0:
                continue
            # nearest swivel first; a readable correct bend beats an unreadable one; then continuity
            cost = abs(ang) + (0 if f2 is not None else 45)
            if prev_elbow is not None:
                e2 = np.asarray(J2[f"{side}_elbow"][0], float) - S
                c = float(e2 @ prev_elbow) / max(float(np.linalg.norm(e2) * np.linalg.norm(prev_elbow)), 1e-9)
                cost += 30.0 * (1.0 - c)
            if best is None or cost < best[0]:
                best = (cost, ang, p2)
        if best is not None and best[0] <= (k + 1) * STEP_DEG:
            break
    if best is None:
        return pose, None
    out = dict(pose)
    for j in ARM_JOINTS:
        out[f"{side}_{j}"] = [round(float(x), 4) for x in best[2][f"{side}_{j}"]]
    return out, float(best[1])


def elbow_dir(height, root_pos, root_rot, pose, side, plant=True, kind=None):
    J = rig.fk(height, root_pos, root_rot, pose, plant, kind)
    return np.asarray(J[f"{side}_elbow"][0], float) - np.asarray(J[f"{side}_shoulder"][0], float)


def knee_dir(height, root_pos, root_rot, pose, side, plant=True, kind=None):
    J = rig.fk(height, root_pos, root_rot, pose, plant, kind)
    return np.asarray(J[f"{side}_knee"][0], float) - np.asarray(J[f"{side}_hip"][0], float)


def fix_leg(height, root_pos, root_rot, pose, side, plant=True, kind=None, tol=TOL_DEG, prev_knee=None):
    """-> (pose, swivel_deg or None). Keeps the ankle world position exact (planted feet do not slip) and re-solves
    the hip+knee on the hip->ankle swivel circle when the knee bends backwards beyond ``tol`` under the same
    criterion as checks/motion.joint_flexion. Falls back to hinge projection when the leg is near-degenerate."""
    J = rig.fk(height, root_pos, root_rot, pose, plant, kind)
    f = knee_flexion(J, side)
    if f is None or f >= -tol:
        return pose, None
    H = np.asarray(J[f"{side}_hip"][0], float)
    K = np.asarray(J[f"{side}_knee"][0], float)
    A = np.asarray(J[f"{side}_ankle"][0], float)
    fwd = rig.q_rot(np.asarray(J["pelvis"][1], float), [1.0, 0.0, 0.0])
    axis = A - H
    if float(np.linalg.norm(axis)) >= 1e-6:
        axis = axis / np.linalg.norm(axis)
        base = (K - H) - axis * float((K - H) @ axis)
        if float(np.linalg.norm(base)) < 1e-6:
            base = fwd - axis * float(fwd @ axis)
        if float(np.linalg.norm(base)) >= 1e-6:
            base = base / np.linalg.norm(base)
            best = None
            candidates = [(0.0, fwd)]
            for k in range(1, 360 // STEP_DEG):
                for sgn in (1, -1):
                    ang = sgn * k * STEP_DEG
                    if abs(ang) <= 180:
                        candidates.append((float(ang), _rotate(base, axis, math.radians(ang))))
            for ang, pole in candidates:
                p2 = rig.ik_two_bone(height, root_pos, root_rot, pose, f"{side}_leg", A.tolist(),
                                     pole=pole.tolist(), plant=plant, kind=kind)
                J2 = rig.fk(height, root_pos, root_rot, p2, plant, kind)
                if float(np.linalg.norm(np.asarray(J2[f"{side}_ankle"][0], float) - A)) > MAX_WRIST_ERR:
                    continue
                f2 = knee_flexion(J2, side)
                if f2 is not None and f2 < 0.0:
                    continue
                k2 = np.asarray(J2[f"{side}_knee"][0], float) - H
                nk2 = max(float(np.linalg.norm(k2)), 1e-9)
                fwd_pen = 40.0 * (1.0 - float(k2 @ fwd) / nk2)
                cost = fwd_pen + (0.0 if f2 is not None else 35.0)
                if prev_knee is not None:
                    npk = max(float(np.linalg.norm(prev_knee)), 1e-9)
                    cost += 25.0 * (1.0 - float(k2 @ prev_knee) / (nk2 * npk))
                if best is None or cost < best[0]:
                    best = (cost, ang, p2)
            if best is not None:
                out = dict(pose)
                for j in LEG_JOINTS:
                    out[f"{side}_{j}"] = [round(float(x), 4) for x in best[2][f"{side}_{j}"]]
                return out, float(best[1])
    k_key = f"{side}_knee"
    if k_key in pose:
        ang_y = abs(float(pose[k_key][1])) if len(pose[k_key]) >= 2 else 0.0
        for cand_y in (ang_y, 0.0):
            out = dict(pose)
            out[k_key] = [0.0, round(cand_y, 4), 0.0]
            f2 = knee_flexion(rig.fk(height, root_pos, root_rot, out, plant, kind), side)
            if f2 is None or f2 >= -tol:
                return out, round(cand_y, 1)
    return pose, None


def repair_track(e: dict, include_legs: bool = False) -> dict:
    """Repair every row of a humanoid entity's track in place.
    include_legs=False (legacy): returns {"<t>": {"l"|"r": swivel_deg}} for arms.
    include_legs=True: repairs both arms and knees, returning {"<t>": {"l_arm"|"r_arm"|"l_knee"|"r_knee": deg}}."""
    h, plant, kind = e.get("height", 1.75), e.get("plant", True), e.get("rig")
    fixed = {}
    prev_e, prev_k = {"l": None, "r": None}, {"l": None, "r": None}
    for row in e.get("track") or []:
        if "pos" not in row or "pose" not in row:
            continue
        root_rot = row["rot"] if "rot" in row else float(row.get("yaw", 0.0))   # proxy_scene.world: rot wins over yaw
        pose = row["pose"]
        t_key = f"{float(row['t']):.4f}"
        for side in ("l", "r"):
            pose, ang = fix_arm(h, row["pos"], root_rot, pose, side, plant, kind, prev_elbow=prev_e[side])
            if ang is not None:
                fixed.setdefault(t_key, {})[f"{side}_arm" if include_legs else side] = round(ang, 1)
            prev_e[side] = elbow_dir(h, row["pos"], root_rot, pose, side, plant, kind)
        if include_legs:
            for side in ("l", "r"):
                pose, ang = fix_leg(h, row["pos"], root_rot, pose, side, plant, kind, prev_knee=prev_k[side])
                if ang is not None:
                    fixed.setdefault(t_key, {})[f"{side}_knee"] = round(ang, 1)
                prev_k[side] = knee_dir(h, row["pos"], root_rot, pose, side, plant, kind)
        row["pose"] = pose
    return fixed


def repair_scene(scene: dict) -> dict:
    """Pre-bake anatomical repair for EVERY humanoid entity in a DSL scene (elbows + knees)."""
    if not limb_repair_enabled():
        return {}
    out = {}
    for e in scene.get("entities", []):
        if e.get("category") == "person" and e.get("track"):
            fixed = repair_track(e, include_legs=True)
            if fixed:
                out[e["id"]] = fixed
    return out


def reach(height, root_pos, root_rot, pose, side, target, pole=None, plant=True, kind=None, prev_elbow=None):
    """Arm IK for make_spec.py: ``rig.ik_two_bone`` to put the ``side`` wrist on ``target`` (world), then, if that
    elbow folds the wrong way, the same wrist on the nearest anatomical swivel. Use it instead of a bare
    ik_two_bone whenever the hand goes overhead / forward (strikes, two-hand weapon grips, reaching up).
    prev_elbow (``elbow_dir`` of the previous frame) keeps the swivel continuous frame to frame."""
    p = rig.ik_two_bone(height, root_pos, root_rot, pose, f"{side}_arm", list(map(float, target)), pole=pole,
                        plant=plant, kind=kind)
    p, _ = fix_arm(height, root_pos, root_rot, p, side, plant, kind, prev_elbow=prev_elbow)
    return p
