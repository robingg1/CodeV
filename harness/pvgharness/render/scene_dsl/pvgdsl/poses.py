"""Pose library for DSL humanoids (proxy_scene/rig.py 17-joint rig): flight + ballet poses on top of proxy_scene.motion.POSES.

    from pvgdsl import poses
    p = poses.get("arabesque")                     # pvg poses first, then proxy_scene.motion.POSES
    track_poses = poses.pose_track([(0, "fifth"), (0.3, "plie", True), (0.6, "passe")], fps, n)

Pose dicts are {joint: [rx, ry, rz]} degrees (Blender XYZ Euler, parent-local, relative to rest), with proxy_scene.rig's
signs: shoulder/hip ry < 0 = forward, l_* rx > 0 / r_* rx < 0 = outward, elbow ry < 0 / knee ry > 0 = bend,
ankle ry > 0 = point the toes (releve), spine/chest/neck/head ry > 0 = bend forward, rz > 0 = twist left.
Arm placements use proxy_scene.motion._mk reach offsets (metres from the shoulder, root axes: +X forward, +Y left, +Z up).
Body orientation (dive, inverted, flips) belongs to the track's root ``rot`` (with ``plant: false``), not here.
"""
from __future__ import annotations

import numpy as np

from proxy_scene import motion as M
from proxy_scene import rig

_mk = M._mk


def _hand_to_chin():
    """Left hand cupping the chin: palm socket a few cm in front of / below the chin, elbow down and forward."""
    base = {"neck": [0, 6, 0], "head": [0, -4, 6], "r_shoulder": [-4, 0, 0], "r_elbow": [0, -8, 0]}
    J = rig.fk(rig.H_REF, [0, 0, 0], 0, base, plant=False)
    chin = J["head"][0] + rig.q_rot(J["head"][1], [0.11, 0.0, -0.01])
    wrist_goal = chin + np.array([0.0, 0.0, -0.09])             # palm socket = wrist - 0.08 along the hand
    off = wrist_goal - J["l_shoulder"][0]
    return _mk(base, [("l_arm", list(off), (0.4, 0.3, -1.0))])


def _build():
    P = {}
    # ---------------------------------------------------------------- ballet (from the ballet_duet prototype)
    P["fifth"] = _mk({"l_hip": [6, 0, 0], "r_hip": [-6, 0, 0]},
                     [("r_arm", [0.18, 0.10, -0.42]), ("l_arm", [0.18, -0.10, -0.42])])          # bras bas
    P["plie"] = _mk({"l_hip": [12, -28, 0], "r_hip": [-12, -28, 0], "l_knee": [0, 50, 0], "r_knee": [0, 50, 0],
                     "l_ankle": [0, -20, 0], "r_ankle": [0, -20, 0]},
                    [("r_arm", [0.32, 0.12, -0.18]), ("l_arm", [0.32, -0.12, -0.18])])           # first-position arms
    P["releve"] = _mk({"l_hip": [6, 0, 0], "r_hip": [-6, 0, 0], "l_ankle": [0, 40, 0], "r_ankle": [0, 40, 0]},
                      [("r_arm", [0.32, 0.12, -0.18]), ("l_arm", [0.32, -0.12, -0.18])])
    P["passe"] = _mk({"r_hip": [-45, -70, 0], "r_knee": [0, 115, 0], "r_ankle": [0, 35, 0], "l_ankle": [0, 35, 0]},
                     [("r_arm", [0.34, 0.13, -0.16]), ("l_arm", [0.34, -0.13, -0.16])])
    P["arabesque"] = _mk({"r_hip": [0, 85, 0], "r_ankle": [0, 35, 0], "spine": [0, 12, 0], "chest": [0, -6, 0],
                          "l_ankle": [0, 30, 0]},
                         [("l_arm", [0.52, 0.06, 0.18]), ("r_arm", [0.05, -0.56, 0.02])])
    P["attitude"] = _mk({"r_hip": [-20, 75, 0], "r_knee": [0, 85, 0], "r_ankle": [0, 35, 0], "spine": [0, 8, 0],
                         "l_ankle": [0, 35, 0]},
                        [("l_arm", [0.12, 0.12, 0.58]), ("r_arm", [0.06, -0.55, 0.05])])          # arm en haut + a la seconde
    P["port_de_bras"] = _mk({"l_hip": [6, 0, 0], "r_hip": [-6, 0, 0], "spine": [0, -4, 0], "neck": [0, -8, 0]},
                            [("r_arm", [0.10, 0.14, 0.56]), ("l_arm", [0.10, -0.14, 0.56])])      # fifth en haut
    P["jete"] = _mk({"l_hip": [0, -88, 0], "r_hip": [0, 80, 0], "l_ankle": [0, 35, 0], "r_ankle": [0, 35, 0],
                     "spine": [0, -6, 0]},
                    [("l_arm", [0.46, 0.04, 0.30]), ("r_arm", [0.02, -0.56, 0.14])])
    P["lift_arch"] = _mk({"spine": [0, -16, 0], "chest": [0, -12, 0], "neck": [0, -12, 0],
                          "r_hip": [0, 35, 0], "r_knee": [0, 70, 0], "r_ankle": [0, 35, 0], "l_ankle": [0, 35, 0]},
                         [("l_arm", [0.10, 0.30, 0.50]), ("r_arm", [0.10, -0.30, 0.50])])        # V arms overhead
    P["m_plie"] = _mk({"l_hip": [8, -30, 0], "r_hip": [-8, -30, 0], "l_knee": [0, 45, 0], "r_knee": [0, 45, 0],
                       "l_ankle": [0, -15, 0], "r_ankle": [0, -15, 0]})
    # ---------------------------------------------------------------- flight (xianxia)
    legs_long = {"l_hip": [3, 8, 0], "r_hip": [-3, 8, 0], "l_ankle": [0, 30, 0], "r_ankle": [0, 30, 0]}
    P["dive_spread"] = _mk({**legs_long, "spine": [0, -8, 0], "chest": [0, -6, 0], "neck": [0, -14, 0]},
                           [("l_arm", [0.12, 0.55, 0.08]), ("r_arm", [0.12, -0.55, 0.08])])       # arms wide, chest open
    P["soar"] = _mk({**legs_long, "spine": [0, -5, 0], "neck": [0, -10, 0]},
                    [("l_arm", [-0.12, 0.52, -0.10]), ("r_arm", [-0.12, -0.52, -0.10])])        # arms swept back
    P["tuck"] = _mk({"l_hip": [6, -115, 0], "r_hip": [-6, -115, 0], "l_knee": [0, 135, 0], "r_knee": [0, 135, 0],
                     "l_ankle": [0, 20, 0], "r_ankle": [0, 20, 0], "spine": [0, 28, 0], "chest": [0, 14, 0],
                     "neck": [0, 18, 0]},
                    [("l_arm", [0.36, -0.02, -0.34]), ("r_arm", [0.36, 0.02, -0.34])])          # hugging the shins
    P["arch_back_spread"] = _mk({"spine": [0, -20, 0], "chest": [0, -15, 0], "neck": [0, -18, 0],
                                 "l_hip": [3, 14, 0], "r_hip": [-3, 14, 0], "l_knee": [0, 28, 0], "r_knee": [0, 28, 0],
                                 "l_ankle": [0, 25, 0], "r_ankle": [0, 25, 0]},
                                [("l_arm", [-0.02, 0.46, 0.36]), ("r_arm", [-0.02, -0.46, 0.36])])
    P["hand_to_chin"] = _hand_to_chin()
    P["inverted"] = _mk({**legs_long, "l_hip": [2, 0, 0], "r_hip": [-2, 0, 0]},
                        [("l_arm", [0.04, 0.16, 0.60]), ("r_arm", [0.04, -0.16, 0.60])])         # straight line, arms past head
    return P


POSES = _build()
BALLET = ("fifth", "plie", "releve", "passe", "arabesque", "attitude", "port_de_bras", "jete", "lift_arch", "m_plie")
FLIGHT = ("dive_spread", "soar", "tuck", "arch_back_spread", "hand_to_chin", "inverted")


def names():
    return sorted(set(POSES) | set(M.POSES))


def get(p):
    """Pose by name (pvgdsl first, then proxy_scene.motion.POSES) or a pose dict (copied)."""
    if isinstance(p, dict):
        return {k: list(v) for k, v in p.items()}
    if p in POSES:
        return {k: list(v) for k, v in POSES[p].items()}
    if p in M.POSES:
        return {k: list(v) for k, v in M.POSES[p].items()}
    raise KeyError(f"unknown pose {p!r}; known: {', '.join(names())}")


blend, add, mirror = M.blend, M.add, M.mirror


def pose_track(keys, fps, n):
    """proxy_scene.motion.pose_track accepting pvgdsl pose names: keys [(t, pose_or_name, ease?)] -> n per-frame poses."""
    return M.pose_track([(k[0], get(k[1]), *k[2:]) for k in keys], fps, n)
