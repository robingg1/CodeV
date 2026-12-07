"""HY-Motion SMPL-H npz -> CWM local-Euler pose asset (host side, numpy only).

Coordinate conventions:

  SMPL: Y-up, +Z forward, +X = subject's left, 30 fps, rest = T-pose.
  CWM : Z-up, +X forward, +Y = body left, 24 fps, rest = arms down.   (x,y,z)_cwm = (z,x,y)_smpl
  Q_j = G_parent^-1 @ (M @ dR_j @ M.T) @ G_j   (per-joint constant G_j from rest bone directions)

Two target skeletons (proxy_scene/rig.py): "humanoid" (17 joints: SMPL spine1+spine2 fold into spine, collar into
shoulder, the foot joint is dropped) and "humanoid_plus" (22 joints, one-to-one with SMPL's body joints:
spine2, l/r_collar, l/r_toe added). HY-Motion's 30 SMPL-H finger joints are a constant hand pose in every clip,
so neither skeleton carries hands.

The asset carries 16 local joints (no pelvis: global rotation belongs to the IR root, root_policy=plan_override),
Blender XYZ Euler degrees, key times in WORLD seconds aligned to the motion interval, explicit t0 and t1 keys.
The HY root (position / yaw / tilt) is only reported in root_reference; it is never consumed.
"""
from __future__ import annotations

import json
import math
import zipfile

import numpy as np

CONVERT_VERSION = "pvg-smplh-pose/1"
SCHEMA = "pvg-pose-asset/0.1"
FPS_SRC = 30.0

SMPL_J_TEMPLATE = np.array([
    [-0.0018, -0.1908, 0.0282], [0.0806, -0.2808, 0.0251], [-0.0806, -0.2808, 0.0251],
    [0.0000, -0.0966, 0.0317], [0.0998, -0.6581, 0.0147], [-0.0979, -0.6582, 0.0147],
    [0.0000, 0.0260, 0.0292], [0.1011, -1.0562, -0.0375], [-0.0970, -1.0563, -0.0375],
    [0.0000, 0.1062, 0.0050], [0.1136, -1.1279, 0.1052], [-0.1092, -1.1280, 0.1052],
    [0.0000, 0.3021, -0.0150], [0.0547, 0.2251, -0.0202], [-0.0547, 0.2251, -0.0202],
    [0.0000, 0.3977, -0.0165], [0.1654, 0.2375, -0.0169], [-0.1654, 0.2375, -0.0169],
    [0.4334, 0.2494, -0.0296], [-0.4334, 0.2494, -0.0296], [0.7025, 0.2534, -0.0427],
    [-0.7025, 0.2534, -0.0427],
], float)

CWM_JOINTS = {
    "pelvis": (None, (0.0, 0.0, 0.97)),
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
CWM_ORDER = list(CWM_JOINTS)
LOCAL_JOINTS = [j for j in CWM_ORDER if j != "pelvis"]
SRCMAP = {"pelvis": [0], "spine": [3, 6], "chest": [9], "neck": [12], "head": [15],
          "l_shoulder": [13, 16], "l_elbow": [18], "l_wrist": [20], "r_shoulder": [14, 17], "r_elbow": [19],
          "r_wrist": [21], "l_hip": [1], "l_knee": [4], "l_ankle": [7], "r_hip": [2], "r_knee": [5], "r_ankle": [8]}
PRIMARY_CHILD = {"pelvis": "spine", "spine": "chest", "chest": "neck", "neck": "head",
                 "l_shoulder": "l_elbow", "l_elbow": "l_wrist", "r_shoulder": "r_elbow",
                 "r_elbow": "r_wrist", "l_hip": "l_knee", "l_knee": "l_ankle",
                 "r_hip": "r_knee", "r_knee": "r_ankle"}
BONE_CHORD = {("pelvis", "spine"): (0, 6), ("spine", "chest"): (6, 9), ("chest", "neck"): (9, 12),
              ("neck", "head"): (12, 15), ("l_shoulder", "l_elbow"): (16, 18),
              ("l_elbow", "l_wrist"): (18, 20), ("r_shoulder", "r_elbow"): (17, 19),
              ("r_elbow", "r_wrist"): (19, 21), ("l_hip", "l_knee"): (1, 4),
              ("l_knee", "l_ankle"): (4, 7), ("r_hip", "r_knee"): (2, 5),
              ("r_knee", "r_ankle"): (5, 8)}
M = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])   # smpl -> cwm, det +1
H_REF = 1.75

# ---- humanoid_plus (mirror of proxy_scene/rig.py JOINTS_PLUS; tests/test_rig_plus.py asserts they agree)
HUMANOID, HUMANOID_PLUS, HUMANOID_PRO = "humanoid", "humanoid_plus", "humanoid_pro"
CWM_JOINTS_PLUS = {}
for _j, (_p, _o) in CWM_JOINTS.items():
    if _j == "chest":
        CWM_JOINTS_PLUS["spine2"] = ("spine", (0.0, 0.0, 0.12))
        CWM_JOINTS_PLUS["chest"] = ("spine2", (0.0, 0.0, _o[2] - 0.12))
        continue
    if _j in ("l_shoulder", "r_shoulder"):
        _s = 1.0 if _j[0] == "l" else -1.0
        CWM_JOINTS_PLUS[_j[0] + "_collar"] = ("chest", (0.0, _s * 0.07, _o[2]))
        CWM_JOINTS_PLUS[_j] = (_j[0] + "_collar", (0.0, _o[1] - _s * 0.07, 0.0))
        continue
    CWM_JOINTS_PLUS[_j] = (_p, _o)
    if _j in ("l_ankle", "r_ankle"):
        CWM_JOINTS_PLUS[_j[0] + "_toe"] = (_j, (0.13, 0.0, -0.08))
del _j, _p, _o, _s
SRCMAP_PLUS = {"pelvis": [0], "spine": [3], "spine2": [6], "chest": [9], "neck": [12], "head": [15],
               "l_collar": [13], "l_shoulder": [16], "l_elbow": [18], "l_wrist": [20],
               "r_collar": [14], "r_shoulder": [17], "r_elbow": [19], "r_wrist": [21],
               "l_hip": [1], "l_knee": [4], "l_ankle": [7], "l_toe": [10],
               "r_hip": [2], "r_knee": [5], "r_ankle": [8], "r_toe": [11]}
PRIMARY_CHILD_PLUS = {"pelvis": "spine", "spine": "spine2", "spine2": "chest", "chest": "neck", "neck": "head",
                      "l_collar": "l_shoulder", "l_shoulder": "l_elbow", "l_elbow": "l_wrist",
                      "r_collar": "r_shoulder", "r_shoulder": "r_elbow", "r_elbow": "r_wrist",
                      "l_hip": "l_knee", "l_knee": "l_ankle", "l_ankle": "l_toe",
                      "r_hip": "r_knee", "r_knee": "r_ankle", "r_ankle": "r_toe"}
BONE_CHORD_PLUS = {("pelvis", "spine"): (0, 3), ("spine", "spine2"): (3, 6), ("spine2", "chest"): (6, 9),
                   ("chest", "neck"): (9, 12), ("neck", "head"): (12, 15),
                   ("l_collar", "l_shoulder"): (13, 16), ("r_collar", "r_shoulder"): (14, 17),
                   ("l_shoulder", "l_elbow"): (16, 18), ("l_elbow", "l_wrist"): (18, 20),
                   ("r_shoulder", "r_elbow"): (17, 19), ("r_elbow", "r_wrist"): (19, 21),
                   ("l_hip", "l_knee"): (1, 4), ("l_knee", "l_ankle"): (4, 7), ("l_ankle", "l_toe"): (7, 10),
                   ("r_hip", "r_knee"): (2, 5), ("r_knee", "r_ankle"): (5, 8), ("r_ankle", "r_toe"): (8, 11)}
LOCAL_JOINTS_PLUS = [j for j in CWM_JOINTS_PLUS if j != "pelvis"]
# humanoid_pro = humanoid_plus + the two-piece gripper on each wrist (proxy_scene/rig.py JOINTS_PRO). HY-Motion's 30
# SMPL-H finger joints are a constant hand pose in every clip, so the gripper maps to nothing: it stays closed
# (rest) in the reference and is driven by the host's grip (see motion.reference / proxy_scene rig grip_open_deg).
CWM_JOINTS_PRO = dict(CWM_JOINTS_PLUS)
for _s2, _y2 in (("l", 1.0), ("r", -1.0)):
    CWM_JOINTS_PRO[_s2 + "_fingers"] = (_s2 + "_wrist", (0.0, _y2 * 0.012, -0.11))
    CWM_JOINTS_PRO[_s2 + "_thumb"] = (_s2 + "_wrist", (0.0, -_y2 * 0.012, -0.055))
del _s2, _y2
SRCMAP_PRO = {**SRCMAP_PLUS, "l_fingers": [], "l_thumb": [], "r_fingers": [], "r_thumb": []}
PRIMARY_CHILD_PRO = dict(PRIMARY_CHILD_PLUS)      # a finger has no primary child -> its G is the identity
BONE_CHORD_PRO = dict(BONE_CHORD_PLUS)
LOCAL_JOINTS_PRO = [j for j in CWM_JOINTS_PRO if j != "pelvis"]


def rodrigues(a):
    ang = float(np.linalg.norm(a))
    if ang < 1e-12:
        return np.eye(3)
    k = np.asarray(a, float) / ang
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * (K @ K)


def mat_euler(m):
    """Rotation matrix -> Blender XYZ Euler degrees (proxy_scene/rig.py convention, R = Rz Ry Rx)."""
    m = np.asarray(m, float)
    ry = math.asin(max(-1.0, min(1.0, -m[2, 0])))
    if abs(m[2, 0]) < 0.99999:
        rx, rz = math.atan2(m[2, 1], m[2, 2]), math.atan2(m[1, 0], m[0, 0])
    else:
        rx, rz = math.atan2(-m[1, 2], m[1, 1]), 0.0
    return [math.degrees(rx), math.degrees(ry), math.degrees(rz)]


def mat_quat(m):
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


def quat_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def slerp_mats(mats, t_out, t_in):
    """Rotation-domain resampling of a (T,3,3) sequence from grid t_in to t_out (clamped at the ends)."""
    q = np.stack([mat_quat(m) for m in mats])
    out = np.empty((len(t_out), 3, 3))
    for i, t in enumerate(t_out):
        j = max(0, min(int(np.searchsorted(t_in, t, side="right") - 1), len(t_in) - 2))
        u = min(max((t - t_in[j]) / (t_in[j + 1] - t_in[j]), 0.0), 1.0)
        a, b = q[j], q[j + 1]
        d = float(np.dot(a, b))
        if d < 0:
            b, d = -b, -d
        if d > 0.9995:
            qq = a + u * (b - a)
        else:
            th = math.acos(d)
            qq = (math.sin((1 - u) * th) * a + math.sin(u * th) * b) / math.sin(th)
        out[i] = quat_mat(qq / np.linalg.norm(qq))
    return out


def min_rotation(a, b):
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    d = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if d > 1 - 1e-12:
        return np.eye(3)
    if d < -1 + 1e-12:
        ax = np.array([0, 1.0, 0]) if abs(a[0]) > 0.9 else np.array([1.0, 0, 0])
        k = np.cross(a, ax)
        return rodrigues(k / np.linalg.norm(k) * math.pi)
    k = np.cross(a, b)
    return rodrigues(k / np.linalg.norm(k) * math.acos(d))


def _build_G(joints=CWM_JOINTS, primary=PRIMARY_CHILD, chord=BONE_CHORD):
    G = {}
    for j in joints:
        child = primary.get(j)
        if child is None:
            G[j] = np.eye(3)
            continue
        u = np.array(joints[child][1], float)
        s, e = chord[(j, child)]
        v = SMPL_J_TEMPLATE[e] - SMPL_J_TEMPLATE[s]
        G[j] = min_rotation(u / np.linalg.norm(u), M @ (v / np.linalg.norm(v)))
    return G


G = _build_G()
G_PLUS = _build_G(CWM_JOINTS_PLUS, PRIMARY_CHILD_PLUS, BONE_CHORD_PLUS)
G_PRO = _build_G(CWM_JOINTS_PRO, PRIMARY_CHILD_PRO, BONE_CHORD_PRO)


def tables(kind=HUMANOID):
    """-> (joints {name: (parent, offset)}, srcmap {name: [smpl ids]}, G {name: 3x3}, local joint names)."""
    if kind == HUMANOID_PLUS:
        return CWM_JOINTS_PLUS, SRCMAP_PLUS, G_PLUS, LOCAL_JOINTS_PLUS
    if kind == HUMANOID_PRO:
        return CWM_JOINTS_PRO, SRCMAP_PRO, G_PRO, LOCAL_JOINTS_PRO
    if kind != HUMANOID:
        raise ValueError(f"unknown rig kind {kind!r}")
    return CWM_JOINTS, SRCMAP, G, LOCAL_JOINTS


def load_npz(path):
    """-> (poses (T,22,3) axis-angle, trans (T,3)); raises ValueError on a malformed / non-finite HY output."""
    try:
        z = np.load(path, allow_pickle=False)
        if not isinstance(z, np.lib.npyio.NpzFile):
            raise ValueError("npz_not_archive")
        with z:
            if "poses" not in z.files or "trans" not in z.files:
                raise ValueError("npz_missing_poses_or_trans")
            poses, trans = np.asarray(z["poses"], float), np.asarray(z["trans"], float)
    except (zipfile.BadZipFile, EOFError) as exc:
        raise ValueError(f"npz_corrupt: {exc}") from exc
    if poses.ndim != 2 or poses.shape[1] < 66 or poses.shape[1] % 3 or trans.shape != (len(poses), 3) or len(poses) < 2:
        raise ValueError(f"npz_bad_shape poses={poses.shape} trans={trans.shape}")
    if not (np.isfinite(poses).all() and np.isfinite(trans).all()):
        raise ValueError("npz_non_finite")
    return poses.reshape(len(poses), -1, 3)[:, :22], trans


def source_rotations(poses, trans, height=H_REF, kind=HUMANOID):
    """SMPL-H 30 fps -> per-joint CWM local rotations on the SOURCE grid (no resampling yet).
    Returns (t_src, rot {joint: (T,3,3)} over the joints of ``kind``, root_pos (T,3), root_rot (T,3,3))."""
    joints, srcmap, GG, _ = tables(kind)
    T = len(poses)
    t_src = np.arange(T) / FPS_SRC
    rot_in = np.stack([[rodrigues(poses[t, i]) for i in range(22)] for t in range(T)])
    rot17 = {}
    for j in joints:
        dR = np.tile(np.eye(3), (T, 1, 1))
        for i in srcmap[j]:
            dR = np.einsum("tij,tjk->tik", dR, rot_in[:, i])
        dR_cwm = np.einsum("ij,tjk,lk->til", M, dR, M)
        par = joints[j][0]
        gp = np.eye(3) if par is None else GG[par]
        rot17[j] = np.einsum("ij,tjk,kl->til", np.linalg.inv(gp), dR_cwm, GG[j])
    pelvis_world = np.einsum("ij,tj->ti", M, trans + SMPL_J_TEMPLATE[0])
    root_pos = pelvis_world - np.array([0.0, 0.0, 0.97 * height / H_REF])
    return t_src, rot17, root_pos, rot17["pelvis"]


def frame_times(t0, t1, fps):
    """World key times covering [t0, t1]: explicit t0, every frame time inside, explicit t1."""
    eps = 1e-9
    times = [f / fps for f in range(int(math.ceil(t0 * fps - eps)), int(math.ceil(t1 * fps - eps)))]
    if not times or times[0] - t0 > eps:
        times.insert(0, t0)
    if t1 - times[-1] > eps:
        times.append(t1)
    return times


def yaw_of(R):
    """Heading of ONE pelvis matrix from its forward (x) axis projected on the floor. Only meaningful while the
    pelvis is near upright: leaning past ~60 deg or upside down, x points at the floor and this jumps around
    (a forward roll read as 136 -> -169 -> 148 deg). For a clip, use heading_track()."""
    return math.degrees(math.atan2(R[1, 0], R[0, 0]))


def tilt_deg(R):
    """Swing of the pelvis away from upright (angle between its up axis and world +Z), heading-independent."""
    return math.degrees(math.acos(max(-1.0, min(1.0, float(R[2, 2])))))


def _heading_one(R):
    """(heading deg, reliable) of one pelvis matrix from whichever of its forward (x) / left (y) axes lies flatter:
    a forward pitch (bow, roll, dive) keeps the left axis level, a sideways roll keeps the forward axis level."""
    if abs(R[2, 0]) <= abs(R[2, 1]):
        return math.degrees(math.atan2(R[1, 0], R[0, 0])), abs(R[2, 0]) < 0.87
    return math.degrees(math.atan2(-R[0, 1], R[1, 1])), abs(R[2, 1]) < 0.87


def heading_track(Rs) -> np.ndarray:
    """Unwrapped heading (deg) per pelvis matrix of a clip, robust to rolls / flips / dives / deep leans (where the
    plain forward-axis yaw_of jumps around). Each frame reads the flatter of the pelvis forward / left axes; an
    inverted body flips that projection by 180 deg, so the 180 deg ambiguity is resolved by continuity, walking out
    from the most upright frame (a real turn never moves > 90 deg between two frames). Frames where both axes point
    steeply up or down are interpolated between their neighbours (held at the ends)."""
    Rs = np.asarray(Rs, float)
    if len(Rs) == 0:
        return np.zeros(0)
    hs = [_heading_one(r) for r in Rs]
    raw = np.array([h for h, _ in hs])
    ok = np.array([k for _, k in hs])
    if not ok.any():
        return np.degrees(np.unwrap(np.radians(raw)))
    idx = np.flatnonzero(ok)
    start = idx[int(np.argmax(Rs[idx, 2, 2]))]
    out = {int(start): float(raw[start])}

    def near(h, ref):                      # h + k*180 closest to ref
        return h + 180.0 * round((ref - h) / 180.0)

    for seq in (idx[idx > start], idx[idx < start][::-1]):
        prev = out[int(start)]
        for i in seq:
            prev = near(raw[i], prev)
            out[int(i)] = prev
    keys = np.array(sorted(out))
    return np.interp(np.arange(len(Rs)), keys, [out[k] for k in keys])


def yaw_matrix(deg: float) -> np.ndarray:
    y = math.radians(deg)
    return np.array([[math.cos(y), -math.sin(y), 0.0], [math.sin(y), math.cos(y), 0.0], [0.0, 0.0, 1.0]])


class Clip:
    """One HY sample mapped onto a world span [t0, t1]: src time s = s0 + (t - t0) * k."""

    def __init__(self, npz_path, span, src_window=None, height=H_REF):
        poses, trans = load_npz(npz_path)
        self.t_src, self.rot17, self.root_pos, self.root_rot = source_rotations(poses, trans, height)
        self.span = (float(span[0]), float(span[1]))
        if src_window is None:     # the clip's first span-length seconds; a slightly short clip is time-warped
            src_window = (0.0, min(self.span[1] - self.span[0], float(self.t_src[-1])))
        s0, s1 = float(src_window[0]), float(src_window[1])
        if not (0 <= s0 < s1 <= self.t_src[-1] + 1e-9) or self.span[1] <= self.span[0]:
            raise ValueError(f"src_window {src_window} outside source 0..{self.t_src[-1]:.3f}s")
        self.src_window = (s0, s1)
        self.k = (s1 - s0) / (self.span[1] - self.span[0])

    def src(self, times):
        return np.asarray([self.src_window[0] + (t - self.span[0]) * self.k for t in times])

    def local(self, joint, times):
        return slerp_mats(self.rot17[joint], self.src(times), self.t_src)

    def root(self, times):
        Rr = slerp_mats(self.root_rot, self.src(times), self.t_src)
        P = np.stack([np.interp(self.src(times), self.t_src, self.root_pos[:, i]) for i in range(3)], 1)
        return P, Rr


def asset_bytes(clip: Clip, interval, fps, provenance: dict) -> bytes:
    """Canonical JSON bytes of the pose asset for one motion window inside the clip's span."""
    t0, t1 = float(interval[0]), float(interval[1])
    if t0 < clip.span[0] - 1e-9 or t1 > clip.span[1] + 1e-9 or t1 <= t0:
        raise ValueError("asset_interval_outside_span")
    times = frame_times(t0, t1, fps)
    curves = {}
    for j in LOCAL_JOINTS:
        E = np.asarray([mat_euler(r) for r in clip.local(j, times)])
        E = np.degrees(np.unwrap(np.radians(E), axis=0))      # the DSL lerps Euler: avoid +-180 flips between keys
        if not np.isfinite(E).all():
            raise ValueError("non_finite_pose")
        curves[j] = {"keys": [{"t": float(t), "value": [round(float(v), 4) for v in e]} for t, e in zip(times, E)],
                     "interpolation": "linear"}
    for c in curves.values():                               # interval ends are the IR's exact floats
        c["keys"][0]["t"], c["keys"][-1]["t"] = interval[0], interval[1]
    P, Rr = clip.root(times)
    yaw = heading_track(Rr)
    asset = {
        "schema": SCHEMA, "rig": "humanoid", "coordinates": "cwm_local_xyz_deg", "fps": fps,
        "interval_s": [interval[0], interval[1]], "time_base": "world_seconds", "local_rotations": curves,
        "root_reference": {
            "note": "HY native root; NOT consumed (root_policy=plan_override, the IR root path/yaw render)",
            "yaw_total_deg": round(float(yaw[-1] - yaw[0]), 3),
            "tilt_deg_max": round(float(max(tilt_deg(r) for r in Rr)), 3),
            "horizontal_drift_m": round(float(np.linalg.norm(P[-1, :2] - P[0, :2])), 4)},
        "provenance": {"converter": CONVERT_VERSION, "axis_map": "(x,y,z)_cwm=(z,x,y)_smpl",
                       "pelvis": "omitted (global rotation -> IR root only)", "span_s": list(clip.span),
                       "src_window_s": [round(v, 6) for v in clip.src_window], "time_warp_k": round(clip.k, 6),
                       **provenance},
    }
    return json.dumps(asset, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
