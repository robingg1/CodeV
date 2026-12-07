"""Humanoid skeleton, FK, analytic two-bone IK, look-at. Pure Python + numpy (no bpy).

Conventions (same as proxy_scene/world.py): meters, Z up, the body faces +X at yaw 0 (+Y = body left).
Angles in the JSON / pose dicts are DEGREES; quaternions are [w, x, y, z] (Blender order).
Euler angles are Blender "XYZ": R = Rz @ Ry @ Rx (X applied first), in the PARENT joint frame.

Rest pose: standing upright, arms hanging straight down, every joint frame aligned with the root frame.
Bones of the limbs point along local -Z, the spine/neck chain along +Z, so for a pose dict
{joint: [rx, ry, rz]}:
  shoulder / hip  ry < 0  swing the limb FORWARD (flexion);   ry > 0 backward
  l_shoulder/l_hip rx > 0 move the limb OUTWARD (abduction);   r_* outward is rx < 0
  elbow           ry < 0  bends the forearm forward/up (only physical direction)
  knee            ry > 0  bends the shin backward (only physical direction)
  ankle           ry < 0  lifts the toes;  wrist ry < 0 bends the hand forward
  spine/chest/neck/head  ry > 0 bends forward, rx < 0 leans to the body left, rz > 0 twists to the left
  rz on a limb twists it about its own bone axis.
"""
import math

import numpy as np

H_REF = 1.75
# joint -> (parent, offset from the parent joint in the parent frame, at height H_REF)
JOINTS = {
    "pelvis": (None, (0.0, 0.0, 0.97)),           # offset from the ground point under the pelvis
    "spine": ("pelvis", (0.0, 0.0, 0.10)),
    "chest": ("spine", (0.0, 0.0, 0.20)),
    "neck": ("chest", (0.0, 0.0, 0.20)),
    "head": ("neck", (0.0, 0.0, 0.10)),
    "l_shoulder": ("chest", (0.0, 0.20, 0.17)),
    "l_elbow": ("l_shoulder", (0.0, 0.0, -0.30)),
    "l_wrist": ("l_elbow", (0.0, 0.0, -0.27)),
    "r_shoulder": ("chest", (0.0, -0.20, 0.17)),
    "r_elbow": ("r_shoulder", (0.0, 0.0, -0.30)),
    "r_wrist": ("r_elbow", (0.0, 0.0, -0.27)),
    "l_hip": ("pelvis", (0.0, 0.09, -0.05)),
    "l_knee": ("l_hip", (0.0, 0.0, -0.42)),
    "l_ankle": ("l_knee", (0.0, 0.0, -0.42)),
    "r_hip": ("pelvis", (0.0, -0.09, -0.05)),
    "r_knee": ("r_hip", (0.0, 0.0, -0.42)),
    "r_ankle": ("r_knee", (0.0, 0.0, -0.42)),
}
JOINT_NAMES = list(JOINTS)
# Virtual sockets (attach targets only, not drawn): grip point in the palm, same axes as the wrist.
# A held object's local +X points out of the fist (forward when the arm hangs down).
SOCKETS = {"l_hand": ("l_wrist", (0.0, 0.0, -0.08)), "r_hand": ("r_wrist", (0.0, 0.0, -0.08))}
# Drawn segment per joint, in that joint's local frame: (shape, size [dx,dy,dz], center). Capsule axis = Z.
SEGMENTS = {
    "pelvis": ("ellipsoid", (0.22, 0.34, 0.20), (0.0, 0.0, -0.01)),
    "spine": ("capsule", (0.22, 0.28, 0.30), (0.0, 0.0, 0.10)),
    "chest": ("ellipsoid", (0.26, 0.40, 0.38), (0.0, 0.0, 0.13)),
    "neck": ("capsule", (0.10, 0.10, 0.16), (0.0, 0.0, 0.06)),
    "head": ("ellipsoid", (0.21, 0.19, 0.24), (0.015, 0.0, 0.07)),
    "l_shoulder": ("capsule", (0.10, 0.10, 0.34), (0.0, 0.0, -0.14)),
    "l_elbow": ("capsule", (0.085, 0.085, 0.31), (0.0, 0.0, -0.13)),
    "l_wrist": ("box", (0.10, 0.04, 0.17), (0.0, 0.0, -0.085)),
    "r_shoulder": ("capsule", (0.10, 0.10, 0.34), (0.0, 0.0, -0.14)),
    "r_elbow": ("capsule", (0.085, 0.085, 0.31), (0.0, 0.0, -0.13)),
    "r_wrist": ("box", (0.10, 0.04, 0.17), (0.0, 0.0, -0.085)),
    "l_hip": ("capsule", (0.16, 0.16, 0.48), (0.0, 0.0, -0.20)),
    "l_knee": ("capsule", (0.12, 0.12, 0.46), (0.0, 0.0, -0.20)),
    "l_ankle": ("box", (0.25, 0.10, 0.08), (0.06, 0.0, -0.04)),
    "r_hip": ("capsule", (0.16, 0.16, 0.48), (0.0, 0.0, -0.20)),
    "r_knee": ("capsule", (0.12, 0.12, 0.46), (0.0, 0.0, -0.20)),
    "r_ankle": ("box", (0.25, 0.10, 0.08), (0.06, 0.0, -0.04)),
}
LIMBS = {"l_arm": ("l_shoulder", "l_elbow", "l_wrist"), "r_arm": ("r_shoulder", "r_elbow", "r_wrist"),
         "l_leg": ("l_hip", "l_knee", "l_ankle"), "r_leg": ("r_hip", "r_knee", "r_ankle")}

# ---- "humanoid_plus": the same body with 5 more joints, one-to-one with SMPL's 22 body joints
#   spine2           between spine and chest (bends / twists like spine)
#   l_collar/r_collar between chest and shoulder: l_collar rx > 0 / r_collar rx < 0 raise the shoulder (shrug);
#                    l_collar rz < 0 / r_collar rz > 0 bring it forward (protraction)
#   l_toe/r_toe      ball of the foot: ry < 0 lifts the toes (same sign as the ankle)
# REST IDENTITY: with the new joints at zero (or absent from the pose) every original joint has exactly the same
# world position / orientation as on "humanoid", and the drawn surface is the same (the foot box is split at the
# ball, the spine2 / collar segments lie inside the spine capsule / chest ellipsoid). So a pose written for
# "humanoid" renders identically on "humanoid_plus"; the arm / leg IK chains are unchanged (collar / toe are
# never moved by IK).
HUMANOID, HUMANOID_PLUS, HUMANOID_PRO = "humanoid", "humanoid_plus", "humanoid_pro"
RIGS = (HUMANOID, HUMANOID_PLUS, HUMANOID_PRO)
PLUS_ONLY = ("spine2", "l_collar", "r_collar", "l_toe", "r_toe")
PRO_ONLY = ("l_fingers", "l_thumb", "r_fingers", "r_thumb")
COLLAR_Y = 0.07                                   # collar pivot (sternoclavicular) off the midline, at H_REF
TOE_OFFSET = (0.13, 0.0, -0.08)                   # ball of the foot in the ankle frame (sole height)
JOINTS_PLUS = {}
for _j, (_p, _o) in JOINTS.items():
    if _j == "chest":
        JOINTS_PLUS["spine2"] = ("spine", (0.0, 0.0, 0.12))
        JOINTS_PLUS["chest"] = ("spine2", (0.0, 0.0, JOINTS["chest"][1][2] - 0.12))
        continue
    if _j in ("l_shoulder", "r_shoulder"):
        _s = 1.0 if _j[0] == "l" else -1.0
        JOINTS_PLUS[_j[0] + "_collar"] = ("chest", (0.0, _s * COLLAR_Y, _o[2]))
        JOINTS_PLUS[_j] = (_j[0] + "_collar", (0.0, _o[1] - _s * COLLAR_Y, 0.0))
        continue
    JOINTS_PLUS[_j] = (_p, _o)
    if _j in ("l_ankle", "r_ankle"):
        JOINTS_PLUS[_j[0] + "_toe"] = (_j, TOE_OFFSET)
SEGMENTS_PLUS = dict(SEGMENTS)
_FOOT_SH, _FOOT_SZ, _FOOT_C = SEGMENTS["l_ankle"]
_heel, _tip = _FOOT_C[0] - _FOOT_SZ[0] / 2, _FOOT_C[0] + _FOOT_SZ[0] / 2
for _s, _y in (("l", 1.0), ("r", -1.0)):
    SEGMENTS_PLUS[_s + "_ankle"] = ("box", (TOE_OFFSET[0] - _heel, _FOOT_SZ[1], _FOOT_SZ[2]),
                                    ((_heel + TOE_OFFSET[0]) / 2, 0.0, _FOOT_C[2]))
    SEGMENTS_PLUS[_s + "_toe"] = ("box", (_tip - TOE_OFFSET[0], _FOOT_SZ[1], _FOOT_SZ[2]),
                                  ((_tip - TOE_OFFSET[0]) / 2, 0.0, _FOOT_C[2] - TOE_OFFSET[2]))
    SEGMENTS_PLUS[_s + "_collar"] = ("ellipsoid", (0.10, 0.12, 0.08), (0.0, _y * 0.05, -0.02))
SEGMENTS_PLUS["spine2"] = ("capsule", (0.22, 0.28, 0.22), (0.0, 0.0, 0.02))
JOINT_NAMES_PLUS = list(JOINTS_PLUS)

# ---- "humanoid_pro": humanoid_plus with the new joints DRAWN (opt-in, [hy_motion].enable_rig_pro)
#   spine / spine2 / chest  three visible torso segments: the waist (spine2) is the one that folds, so a bow /
#                           a taichi curl shows a crease instead of a straight tube. Each pair overlaps ~6 cm,
#                           so no gap opens at any bend.
#   l_collar / r_collar     a shoulder pad from the sternum out past the shoulder point (5 cm clear of the chest
#                           ellipsoid), so a shrug / protraction reads on the silhouette.
#   l_fingers / l_thumb     a LEGO-like two-piece gripper on the wrist. At zero it is the same slab as the
#   (+ r_*)                 17-joint hand; open, the two halves swing about X into a V the host sizes to a held
#                           prop (grip_open_deg below). HY-Motion carries no finger motion, so nothing drives
#                           them but the host's grip and the Coder's own poses.
# FK is unchanged: with the new joints at zero every humanoid / humanoid_plus joint keeps its exact world pose,
# so every pose, IK chain and check written for those rigs behaves identically. Only the drawn surface differs.
JOINTS_PRO = dict(JOINTS_PLUS)
for _s2, _y2 in (("l", 1.0), ("r", -1.0)):
    JOINTS_PRO[_s2 + "_fingers"] = (_s2 + "_wrist", (0.0, _y2 * 0.012, -0.11))
    JOINTS_PRO[_s2 + "_thumb"] = (_s2 + "_wrist", (0.0, -_y2 * 0.012, -0.055))
SEGMENTS_PRO = dict(SEGMENTS_PLUS)
SEGMENTS_PRO.update({
    "spine": ("capsule", (0.22, 0.26, 0.22), (0.0, 0.0, 0.04)),
    "spine2": ("capsule", (0.24, 0.29, 0.22), (0.0, 0.0, 0.08)),
    "chest": ("ellipsoid", (0.26, 0.40, 0.27), (0.0, 0.0, 0.185)),
    "l_collar": ("ellipsoid", (0.12, 0.28, 0.16), (0.0, 0.04, 0.02)),
    "r_collar": ("ellipsoid", (0.12, 0.28, 0.16), (0.0, -0.04, 0.02)),
    "l_wrist": ("box", (0.09, 0.045, 0.11), (0.0, 0.0, -0.055)),      # palm: the slab
    "r_wrist": ("box", (0.09, 0.045, 0.11), (0.0, 0.0, -0.055)),
    "l_fingers": ("box", (0.055, 0.022, 0.06), (0.0, 0.0, -0.03)),     # the two halves: short and narrow, so
    "r_fingers": ("box", (0.055, 0.022, 0.06), (0.0, 0.0, -0.03)),     # they read as fingers off the palm's end
    "l_thumb": ("box", (0.035, 0.022, 0.05), (0.0, 0.0, -0.025)),      #   and not as the palm carried on
    "r_thumb": ("box", (0.035, 0.022, 0.05), (0.0, 0.0, -0.025)),
})
JOINT_NAMES_PRO = list(JOINTS_PRO)
FINGER_LEN = 0.06                                 # l_fingers segment length at H_REF (m)
del _j, _p, _o, _s, _y, _s2, _y2, _FOOT_SH, _FOOT_SZ, _FOOT_C, _heel, _tip


def grip_open_deg(diameter, finger_len=FINGER_LEN):
    """Half-angle (deg) the gripper needs to hold a prop of `diameter` (m): l_fingers rx = +a, l_thumb rx = -a."""
    return math.degrees(math.asin(min(1.0, max(0.0, float(diameter)) / 2.0 / finger_len)))


def rig_kind(kind=None, pose=None):
    """Explicit kind, else "humanoid_plus" iff the pose uses a plus-only joint (on such a pose both rigs agree
    anyway, see REST IDENTITY), else "humanoid"."""
    if kind is not None:
        if kind not in RIGS:
            raise ValueError(f"rig must be one of {RIGS}, got {kind!r}")
        return kind
    if pose and any(j in pose for j in PRO_ONLY):
        return HUMANOID_PRO
    return HUMANOID_PLUS if pose and any(j in pose for j in PLUS_ONLY) else HUMANOID


def joints_of(kind=None):
    k = rig_kind(kind)
    return JOINTS_PRO if k == HUMANOID_PRO else (JOINTS_PLUS if k == HUMANOID_PLUS else JOINTS)


def joint_names(kind=None):
    k = rig_kind(kind)
    return JOINT_NAMES_PRO if k == HUMANOID_PRO else (JOINT_NAMES_PLUS if k == HUMANOID_PLUS else JOINT_NAMES)


# ---------------------------------------------------------------- quaternion / matrix helpers
def q_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def q_axis(axis, ang_rad):
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    s = math.sin(ang_rad / 2)
    return np.array([math.cos(ang_rad / 2), a[0] * s, a[1] * s, a[2] * s])


def q_euler(deg):
    """Blender XYZ Euler (degrees) -> quaternion [w,x,y,z]."""
    rx, ry, rz = (math.radians(float(v)) for v in deg)
    return q_mul(q_axis((0, 0, 1), rz), q_mul(q_axis((0, 1, 0), ry), q_axis((1, 0, 0), rx)))


def q_yaw(yaw_rad):
    return q_axis((0, 0, 1), yaw_rad)


def q_conj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def q_rot(q, v):
    """Rotate vector v by unit quaternion q."""
    return q_mat(q) @ np.asarray(v, float)


def q_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def mat_q(m):
    m = np.asarray(m, float)
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    return q / np.linalg.norm(q)


def mat_euler(m):
    """Rotation matrix -> Blender XYZ Euler in degrees."""
    m = np.asarray(m, float)
    ry = math.asin(max(-1.0, min(1.0, -m[2, 0])))
    if abs(m[2, 0]) < 0.99999:
        rx = math.atan2(m[2, 1], m[2, 2])
        rz = math.atan2(m[1, 0], m[0, 0])
    else:
        rx, rz = math.atan2(-m[1, 2], m[1, 1]), 0.0
    return [math.degrees(rx), math.degrees(ry), math.degrees(rz)]


def root_quat(root_rot):
    """yaw in degrees (number) | XYZ Euler degrees [rx,ry,rz] | quaternion [w,x,y,z] -> quaternion."""
    if root_rot is None:
        return np.array([1.0, 0, 0, 0])
    if isinstance(root_rot, (int, float)):
        return q_yaw(math.radians(root_rot))
    if len(root_rot) == 4:
        q = np.asarray(root_rot, float)
        return q / np.linalg.norm(q)
    return q_euler(root_rot)


# ---------------------------------------------------------------- skeleton / FK
def skeleton(height=H_REF, kind=None):
    """-> {joint: (parent, offset ndarray)} scaled to `height` (standard ~7.5-head adult proportions)."""
    s = height / H_REF
    return {j: (p, np.asarray(o, float) * s) for j, (p, o) in joints_of(kind).items()}


def segments(height=H_REF, kind=None):
    """-> {joint: (shape, size, center)} drawn geometry in each joint's local frame, scaled to `height`."""
    s = height / H_REF
    k = rig_kind(kind)
    segs = SEGMENTS_PRO if k == HUMANOID_PRO else (SEGMENTS_PLUS if k == HUMANOID_PLUS else SEGMENTS)
    return {j: (sh, [v * s for v in size], [v * s for v in c]) for j, (sh, size, c) in segs.items()}


def _fk_raw(height, root_pos, q_root, pose, kind=None):
    sk = skeleton(height, kind)
    out = {}
    for j, (par, off) in sk.items():
        ql = q_euler(pose[j]) if j in pose else np.array([1.0, 0, 0, 0])
        if par is None:
            p = np.asarray(root_pos, float) + off  # pelvis height added in world Z, rotation about the pelvis
            q = q_mul(q_root, ql)
        else:
            pp, pq = out[par]
            p = pp + q_rot(pq, off)
            q = q_mul(pq, ql)
        out[j] = (p, q)
    return out


def lowest_point(joints, height=H_REF, kind=None):
    """Lowest world Z over all drawn segments (exact for boxes/ellipsoids/capsules)."""
    lo = 1e9
    if kind is None:
        kind = HUMANOID_PRO if "l_fingers" in joints else (HUMANOID_PLUS if "l_toe" in joints else HUMANOID)
    for j, (shape, size, c) in segments(height, kind).items():
        p, q = joints[j]
        m = q_mat(q)
        cz = p[2] + m[2] @ np.asarray(c)
        half = np.asarray(size) / 2
        if shape == "box":
            ext = np.abs(m[2]) @ half
        elif shape == "capsule":
            r = half[0]
            ext = abs(m[2, 2]) * max(half[2] - r, 0) + math.sqrt(
                (m[2, 0] * r) ** 2 + (m[2, 1] * half[1]) ** 2 + (m[2, 2] * r) ** 2)
        else:
            ext = math.sqrt(((m[2] * half) ** 2).sum())
        lo = min(lo, cz - ext)
    return lo


def fk(height, root_pos, root_rot, pose, plant=True, kind=None):
    """Forward kinematics.

    root_pos: ground point under the pelvis [x,y,z]; root_rot: yaw deg | [rx,ry,rz] deg | quat.
    pose: {joint: [rx,ry,rz] degrees}; missing joints stay at rest.
    plant=True (the bake default for humanoids): shift the body vertically so its lowest point sits at root_pos z
    (feet on the ground for crouch/kick/lunge; raise root z for a jump).
    kind: "humanoid" | "humanoid_plus" | None (= humanoid_plus iff the pose uses a plus-only joint).
    -> {joint or socket: (pos ndarray(3), quat ndarray(4) [w,x,y,z])} in world coordinates.
    """
    kind = rig_kind(kind, pose)
    q_root = root_quat(root_rot)
    out = _fk_raw(height, root_pos, q_root, pose, kind)
    if plant:
        dz = float(root_pos[2]) - lowest_point(out, height, kind)
        out = {j: (p + np.array([0, 0, dz]), q) for j, (p, q) in out.items()}
    s = height / H_REF
    for name, (j, off) in SOCKETS.items():
        p, q = out[j]
        out[name] = (p + q_rot(q, np.asarray(off) * s), q)
    return out


# ---------------------------------------------------------------- IK
def _default_pole(limb, q_root):
    side = 1.0 if limb[0] == "l" else -1.0
    if limb.endswith("arm"):
        d = (-0.6, 0.5 * side, -0.6)   # elbows point back, out and down
    else:
        d = (1.0, 0.15 * side, 0.0)    # knees point forward
    return q_rot(q_root, d)


def ik_two_bone(height, root_pos, root_rot, pose, limb, target, pole=None, plant=True, iters=3, kind=None):
    """Analytic two-bone IK: put the wrist (arm) or ankle (leg) joint on `target` (world).

    limb: "l_arm" | "r_arm" | "l_leg" | "r_leg". pole: world-space DIRECTION (from the shoulder/hip) the
    elbow/knee should point toward (default: elbows back-out-down, knees forward).
    Unreachable targets are clamped to 99.9% reach. Returns a NEW pose dict (other joints unchanged);
    the wrist/ankle keeps its local angles. With plant=True, iterates because the plant offset depends on the pose.
    """
    up, mid, end = LIMBS[limb]
    kind = rig_kind(kind, pose)
    sk = skeleton(height, kind)
    a = float(np.linalg.norm(sk[mid][1]))
    b = float(np.linalg.norm(sk[end][1]))
    arm = limb.endswith("arm")
    q_root = root_quat(root_rot)
    pole_w = np.asarray(pole, float) if pole is not None else _default_pole(limb, q_root)
    pose = {k: list(v) for k, v in pose.items()}
    for _ in range(iters if plant else 1):
        J = fk(height, root_pos, root_rot, pose, plant, kind)
        par = sk[up][0]
        S = J[up][0]
        qp = J[par][1]
        mp = q_mat(qp).T  # world -> parent local
        d = mp @ (np.asarray(target, float) - S)
        pl = mp @ pole_w
        dist = float(np.linalg.norm(d))
        dist = min(max(dist, abs(a - b) + 1e-4), (a + b) * 0.999)
        dh = d / max(np.linalg.norm(d), 1e-9)
        pperp = pl - (pl @ dh) * dh
        if np.linalg.norm(pperp) < 1e-6:
            pperp = np.cross(dh, [0, 1, 0]) if abs(dh[1]) < 0.9 else np.cross(dh, [1, 0, 0])
        pperp = pperp / np.linalg.norm(pperp)
        cos_a = (a * a + dist * dist - b * b) / (2 * a * dist)
        al = math.acos(max(-1.0, min(1.0, cos_a)))
        E = a * (math.cos(al) * dh + math.sin(al) * pperp)
        T = dist * dh
        u = E / a
        w = (T - E) / b
        wperp = w - (w @ u) * u
        if np.linalg.norm(wperp) < 1e-6:
            wperp = -pperp - (-pperp @ u) * u
        X = wperp / np.linalg.norm(wperp)
        if not arm:
            X = -X
        Z = -u
        Y = np.cross(Z, X)
        R = np.stack([X, Y, Z], axis=1)
        cos_i = (a * a + b * b - dist * dist) / (2 * a * b)
        bend = math.pi - math.acos(max(-1.0, min(1.0, cos_i)))
        pose[up] = mat_euler(R)
        pose[mid] = [0.0, -math.degrees(bend) if arm else math.degrees(bend), 0.0]
    return pose


def look_at_angles(height, root_pos, root_rot, pose, target, plant=True, neck_share=0.4, kind=None):
    """Return a NEW pose with neck+head turned so the face (+X of the head) looks at world point `target`."""
    pose = {k: list(v) for k, v in pose.items()}
    pose.pop("neck", None)
    pose.pop("head", None)
    J = fk(height, root_pos, root_rot, pose, plant, kind)
    hp, _ = J["head"]
    qc = J["neck"][1]  # neck frame with neck/head at rest
    d = q_mat(qc).T @ (np.asarray(target, float) - (hp + q_rot(qc, [0, 0, 0.07 * height / H_REF])))
    yaw = math.degrees(math.atan2(d[1], d[0]))
    pitch = math.degrees(math.atan2(d[2], math.hypot(d[0], d[1])))
    k = neck_share
    pose["neck"] = [0.0, -pitch * k, yaw * k]
    pose["head"] = [0.0, -pitch * (1 - k), yaw * (1 - k)]
    return pose


def aim_hand(height, root_pos, root_rot, pose, side, direction, plant=True, kind=None):
    """Return a NEW pose whose `side` ("l"|"r") wrist is rotated so the hand's local +X (= the blade/handle axis of
    an object attached to the "<side>_hand" socket with rot [0,0,0]) points along world `direction`, keeping the
    palm as close to in line with the forearm as possible. Call after IK of that arm."""
    pose = {k: list(v) for k, v in pose.items()}
    pose.pop(f"{side}_wrist", None)
    J = fk(height, root_pos, root_rot, pose, plant, kind)
    qe = J[f"{side}_elbow"][1]
    X = q_mat(qe).T @ np.asarray(direction, float)
    X = X / np.linalg.norm(X)
    ref = np.array([0.0, 0.0, 1.0])
    Z = ref - (ref @ X) * X
    if np.linalg.norm(Z) < 1e-6:
        Z = np.array([1.0, 0, 0]) - X[0] * X
    Z = Z / np.linalg.norm(Z)
    pose[f"{side}_wrist"] = mat_euler(np.stack([X, np.cross(Z, X), Z], axis=1))
    return pose


def orient_hand(height, root_pos, root_rot, pose, side, quat_world, plant=True, kind=None):
    """Return a NEW pose whose `side` wrist gives the hand (and anything attached to "<side>_hand") the world
    orientation `quat_world` [w,x,y,z] — e.g. keep a carried jug upright: grab the hand quat at the grasp frame
    from fk()["r_hand"][1] and re-apply it every frame after the arm IK."""
    pose = {k: list(v) for k, v in pose.items()}
    J = fk(height, root_pos, root_rot, pose, plant, kind)
    ql = q_mul(q_conj(J[f"{side}_elbow"][1]), np.asarray(quat_world, float))
    pose[f"{side}_wrist"] = mat_euler(q_mat(ql))
    return pose
