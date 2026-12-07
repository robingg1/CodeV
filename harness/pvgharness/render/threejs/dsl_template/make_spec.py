"""Minimal CWM-DSL scene template (pvg): two dressed people (skin body + per-segment clothes + a face on the
head's +X, see dress()), a seated reach with IK + a held prop (attach), a pointing gesture, a static set, two cut
shots with lens parameters. Generic on purpose — copy the patterns,
not the content. Tested by tests/test_orchestration.py (bake + trace names)."""
import json
import os

import numpy as np
from proxy_scene import motion as M, rig

FPS, DUR = 24, 4.0
N = round(DUR * FPS)                                   # nframes = round(duration * fps)
CUT = round(2.0 * FPS)                                 # first frame of shot 2


def smooth(u):
    u = min(max(u, 0.0), 1.0)
    return u * u * (3 - 2 * u)


# ---------------------------------------------------------------- people: skin body + clothes + readable face
SKIN, HAIR = [221, 171, 143], [30, 26, 28]
UPPER = ("spine", "chest", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow")


def dress(pid, h, top, bottom, hair=HAIR, shoes=(45, 45, 55), extra_head=()):
    """Clothes + head for humanoid `pid` (whose own colour is SKIN): one attached compound per body segment
    (rig.segments, 8% larger) in the top / bottom colour, and a head with the FACE ON LOCAL +X (eyes, nose,
    mouth) and hair on the top / back. Without it the head takes the shirt colour and a face-down head reads
    as the back of the head. extra_head: more parts in the head frame (cap, pigtails, glasses ...)."""
    out = []
    for joint, (shape, size, center) in rig.segments(h).items():
        if joint in ("head", "neck", "l_wrist", "r_wrist"):
            continue
        col = list(shoes) if "ankle" in joint else list(top) if joint in UPPER else list(bottom)
        out.append({"id": f"{pid}_{joint}_clothes", "category": "person", "color": col,
                    "parts": [{"name": "cloth", "shape": shape, "size": [v * 1.08 for v in size], "pos": center}],
                    "attach": [{"t0": 0, "to": pid, "joint": joint, "offset": [0, 0, 0], "rot": [0, 0, 0]}]})
    k = h / 1.75
    S = lambda v: [x * k for x in v]                       # noqa: E731 — head-frame sizes scale with height
    face = [{"name": "skin", "shape": "ellipsoid", "size": S([.225, .215, .25]), "pos": S([.012, 0, .057]), "color": SKIN},
            {"name": "hair", "shape": "ellipsoid", "size": S([.23, .222, .115]), "pos": S([-.017, 0, .166]),
             "color": list(hair)},
            {"name": "nose", "shape": "ellipsoid", "size": S([.05, .04, .045]), "pos": S([.128, 0, .052]), "color": SKIN},
            {"name": "mouth", "shape": "ellipsoid", "size": S([.014, .044, .018]), "pos": S([.12, 0, .012]),
             "color": [88, 45, 44]}]
    for side in (-1, 1):
        face.append({"name": f"eye{side}", "shape": "sphere", "size": S([.027] * 3), "pos": S([.111, side * .056, .09]),
                     "color": [29, 28, 34]})
    out.append({"id": f"{pid}_head", "category": "person", "parts": face + list(extra_head),
                "attach": [{"t0": 0, "to": pid, "joint": "head", "offset": [0, 0, 0], "rot": [0, 0, 0]}]})
    return out


# ---------------------------------------------------------------- set (v1 boxes: pos = bottom centre)
ents = [
    {"id": "floor", "category": "ground", "size": [12, 12], "color": [190, 190, 185]},
    {"id": "table", "category": "box", "pos": [0.75, 0, 0], "size": [0.7, 1.2, 0.72], "color": [150, 110, 80]},
    {"id": "stool", "category": "prop", "pos": [0.0, 0.0, 0.0],
     "parts": [{"name": "seat", "shape": "cylinder", "size": [0.36, 0.36, 0.05], "pos": [0, 0, 0.5]},
               {"name": "leg", "shape": "cylinder", "size": [0.05, 0.05, 0.5], "pos": [0, 0, 0.25]}],
     "color": [90, 90, 100]},
    {"id": "wall", "category": "building", "pos": [2.2, 0, 0], "size": [0.15, 6, 2.8], "color": [225, 228, 232]},
]

# ---------------------------------------------------------------- A: seated, right hand reaches a cup (IK)
H_A, ROOT_A, YAW_A = 1.70, [0.0, 0.0, 0.0], 0.0            # yaw 0 = facing +X (the table)
SIT = {**M.POSES["stand"], "l_hip": [0, -90, 0], "r_hip": [0, -90, 0], "l_knee": [0, 90, 0], "r_knee": [0, 90, 0]}
# plant=True (default) keeps the feet on the floor: this sit pose puts the pelvis at ~0.31*height (stool top 0.5-0.55)
CUP = np.array([0.55, -0.12, 0.72])                       # cup base on the table top
T_GRAB = 1.2
hand0 = rig.fk(H_A, ROOT_A, YAW_A, SIT)["r_wrist"][0]
keys_a = []
for i in range(N):
    t = i / FPS
    tgt = hand0 + (CUP + [0, 0, 0.06] - hand0) * smooth((t - 0.3) / (T_GRAB - 0.3))   # wrist path to the grip
    if t > T_GRAB + 0.3:                                    # lift the cup 15 cm after grabbing it
        tgt = tgt + np.array([-0.05, 0.0, 0.15]) * smooth((t - T_GRAB - 0.3) / 0.6)
    pose = rig.ik_two_bone(H_A, ROOT_A, YAW_A, {**SIT, "spine": [0, 12, 0]}, "r_arm", tgt.tolist())
    pose = rig.look_at_angles(H_A, ROOT_A, YAW_A, pose, (CUP + [0, 0, 0.05]).tolist())
    keys_a.append({"t": t, "pos": ROOT_A, "yaw": YAW_A, "pose": pose})
ents.append({"id": "A", "category": "person", "rig": "humanoid", "height": H_A, "color": SKIN, "track": keys_a})
# clothes / hair / face are attached entities named "<actor>_<thing>" (counted as part of the actor)
ents += dress("A", H_A, top=[70, 110, 200], bottom=[50, 55, 70])
ents.append({"id": "cup", "category": "prop", "pos": CUP.tolist(), "color": [220, 60, 60],
             "parts": [{"name": "body", "shape": "cylinder", "size": [0.08, 0.08, 0.10], "pos": [0, 0, 0.05]}],
             "attach": [{"t0": T_GRAB, "to": "A", "joint": "r_hand", "after": "hold"}]})

# ---------------------------------------------------------------- B: standing, points at A (library pose + look)
H_B, ROOT_B, YAW_B = 1.80, [1.0, 1.6, 0.0], -110.0
keys_b = []
for i in range(N):
    t = i / FPS
    base = M.blend(M.POSES["stand"], M.POSES["point"], smooth((t - 1.0) / 0.6))
    pose = rig.look_at_angles(H_B, ROOT_B, YAW_B, base, [0.0, 0.0, 1.0])
    keys_b.append({"t": t, "pos": ROOT_B, "yaw": YAW_B, "pose": pose})
ents.append({"id": "B", "category": "person", "rig": "humanoid", "height": H_B, "color": SKIN, "track": keys_b})
ents += dress("B", H_B, top=[200, 80, 70], bottom=[60, 60, 60], hair=[120, 80, 40],
              extra_head=[{"name": "cap", "shape": "ellipsoid", "size": [0.25, 0.24, 0.11], "pos": [0, 0, 0.18],
                           "color": [40, 60, 110]}])

# ---------------------------------------------------------------- camera: one key per shot start (+ hold)
# lens per shot = the Shot list's focal / f-stop / shutter (angle = 360*fps*exposure) / WB, on every key of the shot
L1 = {"lens": 28, "fstop": 5.6, "shutter_angle": 360 * FPS / 50, "white_balance_k": 5600}
L2 = {"lens": 45, "fstop": 2.8, "shutter_angle": 360 * FPS / 50, "white_balance_k": 5600}
cam = [
    {"t": 0.0, "pos": [-2.6, -2.4, 1.7], "look_at": [0.5, 0.3, 0.9], **L1},          # shot 1: WS
    {"t": (CUT - 1) / FPS, "pos": [-2.6, -2.4, 1.7], "look_at": [0.5, 0.3, 0.9], **L1},
    {"t": CUT / FPS, "pos": [1.6, -1.9, 1.3], "look_at": [0.4, -0.1, 0.85], **L2},    # shot 2: MCU A + cup
]
spec = {"name": "template", "fps": FPS, "nframes": N, "preview_resolution": [1280, 720],
        "camera": {"keys": cam}, "entities": ents,
        "shots": [{"shot": 1, "start_frame": 0, "end_frame": CUT - 1},          # -> trace "shot1" / "cam_shot1"
                  {"shot": 2, "start_frame": CUT, "end_frame": N - 1}]}         # -> trace "shot2" / "cam_shot2"
json.dump(spec, open(os.environ["PVG_CWM_SCENE_OUT"], "w"))
