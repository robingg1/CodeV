"""Scene code seeded from the control IR (control_ir.json, revision 217).

ir_plan.json is the IR lowering: per-frame root track (pos, yaw) of every person and moving object,
the camera keys (pos, look_at, lens, optics) and the shots. The harness regenerates it whenever the
plan changes -- do not edit it, build on it here.

IR-owned (the pre-raster gate compares the ACTUAL trace with the IR and names what moved):
  entity ids, every person's root pos/yaw per frame, object paths, camera lens per frame, shot boundaries
  (camera pos/look_at in ir_plan.json are a SEED -- [ir].camera_owner = coder: frame each shot yourself,
  pvgdsl.camhelp; the shot-contract tests check the Shot list's declaration), fps / nframes / resolution.
Yours (the brief and the storyboard decide): body pose per frame (track[i]["pose"]), parts / colours /
clothes (attached entities), extra static set dressing, lights.
"""
import json
import os

spec = json.load(open("ir_plan.json"))
ents = {e["id"]: e for e in spec["entities"]}

# ---- expressive layer ---------------------------------------------------------------------------
# e.g. ents["P1"]["color"] = [...]
#      for row in ents["P1"]["track"]:
#          row["pose"] = {...}          # local joint angles only; never write global yaw into pose
#      spec["entities"].append({"id": "bench_01", "category": "box", ...})   # new static props
# Body first: a held prop is ATTACHED to the hand that holds it ("attach": [{"to": "P1", "joint": "r_hand",
# "t0": ..., "t1": ..., "offset": [...]}], motion_prior.hold() builds it) and follows that hand; never key its
# path while held and then IK the arm onto it. Always give "offset" (without it the prop is glued wherever it is
# at t0, even 1 m from the hand). Keep its track keys OUTSIDE the hold: where it rests before / lands after.

import math
import numpy as np
from proxy_scene import motion as M, rig

FPS = spec["fps"]
N = spec["nframes"]
DT = 1.0 / FPS


def V(x):
    return np.asarray(x, dtype=float)


def sm(u):
    u = min(max(u, 0.0), 1.0)
    return u * u * (3 - 2 * u)


def ramp(t, a, b):
    return sm((t - a) / (b - a))


def bump(t, a, b, c, d):
    return ramp(t, a, b) * (1.0 - ramp(t, c, d))


def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def mix(p1, p2, w):
    out = {}
    for k in set(p1) | set(p2):
        a = V(p1.get(k, [0, 0, 0]))
        b = V(p2.get(k, [0, 0, 0]))
        out[k] = (a + (b - a) * w).tolist()
    return out


def addp(p, d):
    out = {k: list(v) for k, v in p.items()}
    for k, v in d.items():
        out[k] = (V(out.get(k, [0, 0, 0])) + V(v)).tolist()
    return out


STAND = {k: list(v) for k, v in M.POSES["stand"].items()}
SIT = {**STAND, "l_hip": [0, -90, 0], "r_hip": [0, -90, 0], "l_knee": [0, 90, 0], "r_knee": [0, 90, 0]}


def gait(phi, amp=1.0, arm=1.0):
    s, c = math.sin(phi), math.cos(phi)
    return {"l_hip": [0, -28 * amp * s, 0], "r_hip": [0, 28 * amp * s, 0],
            "l_knee": [0, 5 + 45 * amp * max(0.0, c), 0], "r_knee": [0, 5 + 45 * amp * max(0.0, -c), 0],
            "l_shoulder": [6, 20 * arm * s, 0], "r_shoulder": [-6, -20 * arm * s, 0],
            "l_elbow": [0, -15, 0], "r_elbow": [0, -15, 0], "spine": [0, 4 * amp, 0]}


def trap(u, r=0.2):
    u = min(max(u, 0.0), 1.0)
    vm = 1.0 / (1.0 - r)
    if u < r:
        return 0.5 * vm * u * u / r
    if u < 1 - r:
        return 0.5 * vm * r + vm * (u - r)
    return 1.0 - 0.5 * vm * (1 - u) ** 2 / r


def along(poly, s):
    poly = [V(p) for p in poly]
    L = [np.linalg.norm(poly[k + 1] - poly[k]) for k in range(len(poly) - 1)]
    tot = sum(L)
    d = s * tot
    for k, l in enumerate(L):
        if d <= l or k == len(L) - 1:
            return poly[k] + (poly[k + 1] - poly[k]) * (min(d, l) / max(l, 1e-9))
        d -= l
    return poly[-1]


def build_path(start, legs):
    P = np.zeros((N, 2))
    for i in range(N):
        t = i / FPS
        p = V(start)
        for (t0, t1, pts) in legs:
            if t <= t0:
                break
            if t >= t1:
                p = V(pts[-1])
                continue
            p = along([p] + list(pts), trap((t - t0) / (t1 - t0)))
            break
        P[i] = p
    return P


def motion_info(P, stride):
    vel = np.gradient(P, DT, axis=0)
    speed = np.linalg.norm(vel, axis=1)
    head = np.degrees(np.arctan2(vel[:, 1], vel[:, 0]))
    dist = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    phi = 2 * math.pi * dist / stride
    return speed, head, phi


def yaw_series(speed, head, overrides, y0, R):
    out, y, d = [], y0, y0
    for i in range(N):
        t = i / FPS
        ov = None
        for (a, b, yv) in overrides:
            if a <= t < b:
                ov = yv
        if ov is not None:
            d = ov
        elif speed[i] > 0.35:
            d = head[i]
        step = wrap(d - y)
        y += max(-R * DT, min(R * DT, step))
        out.append(y)
    return out


def ik_hand(h, pos, yaw, pose, side, tgt):
    tgt = V(tgt)
    aim = tgt.copy()
    p = pose
    for _ in range(3):
        p = rig.ik_two_bone(h, pos, yaw, pose, side + "_arm", aim.tolist())
        f = rig.fk(h, pos, yaw, p)
        aim = aim + (tgt - V(f[side + "_hand"][0]))
    return p


def hand_toward(h, pos, yaw, pose, side, goal, w):
    if w <= 1e-4:
        return pose
    nat = V(rig.fk(h, pos, yaw, pose)[side + "_hand"][0])
    return ik_hand(h, pos, yaw, pose, side, nat + (V(goal) - nat) * w)


def look(h, pos, yaw, pose, tgt, w=1.0):
    if w <= 1e-4:
        return pose
    lp = rig.look_at_angles(h, pos, yaw, pose, list(map(float, tgt)))
    return mix(pose, lp, w) if w < 0.999 else lp


def seg_lerp(t, keys):
    """keys: [(t, xyz)], smoothstep between consecutive keys, hold at ends."""
    if t <= keys[0][0]:
        return V(keys[0][1])
    for (ta, pa), (tb, pb) in zip(keys, keys[1:]):
        if t <= tb:
            return V(pa) + (V(pb) - V(pa)) * sm((t - ta) / (tb - ta))
    return V(keys[-1][1])


# ---------------------------------------------------------------- tints (pale, half-mixed with white)
def pale(c):
    return [int(255 - (255 - v) * 0.45) for v in c]


COL_ZHOU = pale([97, 112, 128])     # slate
COL_MENG = pale([242, 204, 26])     # courier yellow
COL_QIAN = pale([128, 82, 46])      # brown
H1, H2, H3 = 1.66, 1.76, 1.70

# ---------------------------------------------------------------- Meng (A2) root path
MK = (2.72, -1.32)                  # counter mark (all three visits), bag lands front-right, helmet front-left
meng_legs = [
    (0.0, 2.0, [(0.3, -2.3), (1.4, -1.28), MK]),
    (2.45, 3.75, [(1.7, -1.42), (0.4, -2.1)]),
    (4.2, 5.45, [(1.7, -1.40), MK]),
    (5.8, 6.8, [(0.75, -0.45)]),
    (6.8, 7.15, [(0.2, -0.45)]),
    (11.3, 11.7, [(0.75, -0.45)]),
    (11.7, 12.65, [MK]),
    (13.05, 15.0, [(1.75, -1.45), (0.3, -2.4), (0.25, -3.25), (1.45, -3.75)]),
]
P2 = build_path((0.2, -3.0), meng_legs)
sp2, hd2, ph2 = motion_info(P2, 1.6)
Y2 = yaw_series(sp2, hd2, [(1.8, 2.5, -90), (3.7, 4.25, 70), (5.3, 5.85, -90), (6.75, 11.4, 90),
                           (12.5, 13.1, -90)], 90.0, 450.0)

BAG_GOAL = V([2.52, -1.86, 1.39])
HEL_GOAL = V([2.92, -1.86, 1.33])
BOWL_G = V([0.6, 0.05, 0.82])
POISE = V([0.2, 0.25, 0.96])
STONE_S = V([0.2, 0.25, 0.805])
QIAN_HEAD_EST = V([-3.45, 0.9, 1.15])

handR2, handL2, head2 = [], [], []
bag_land = None
hel_land = None
keys_a2 = []
for i in range(N):
    t = i / FPS
    pos = [float(P2[i, 0]), float(P2[i, 1]), 0.0]
    yaw = float(Y2[i])
    ws = ramp(t, 6.85, 7.2) * (1.0 - ramp(t, 11.25, 11.6))
    wg = min(1.0, sp2[i] / 0.9) * (1.0 - ws)
    carryR = t < 2.25 or t >= 12.9
    carryL = t < 5.65 or t >= 12.9
    g = gait(ph2[i], 1.0, 0.5 if (carryR or carryL) else 1.0)
    base = mix(STAND, g, wg)
    base = addp(base, {"l_shoulder": [8 if carryL else 3, 0, 0], "r_shoulder": [-8 if carryR else -3, 0, 0]})
    base = mix(base, SIT, ws) if ws > 0 else base
    lean = (14 * bump(t, 2.0, 2.15, 2.32, 2.5) + 14 * bump(t, 5.42, 5.55, 5.72, 5.85)
            + 28 * bump(t, 7.18, 7.4, 8.15, 8.5) + 16 * bump(t, 12.68, 12.82, 12.98, 13.12)
            + 25 * math.sin(math.pi * ramp(t, 11.25, 11.6)) + 18 * math.sin(math.pi * ramp(t, 6.85, 7.2)))
    base = addp(base, {"spine": [0, lean * 0.6, 0], "chest": [0, lean * 0.4, 0]})
    pose = base
    # --- right hand: bag down (2.25), stone (7.35 -> 8.1), bag up (12.9)
    wb = bump(t, 2.02, 2.2, 2.3, 2.48)
    if wb > 0:
        pose = hand_toward(H2, pos, yaw, pose, "r", BAG_GOAL, wb)
    if 7.15 <= t <= 8.55:
        nat = V(rig.fk(H2, pos, yaw, pose)["r_hand"][0])
        tg = seg_lerp(t, [(7.15, nat), (7.31, BOWL_G), (7.39, BOWL_G), (7.5, POISE), (7.82, POISE + [0, 0, 0.02]),
                          (8.06, STONE_S), (8.14, STONE_S), (8.55, nat)])
        pose = ik_hand(H2, pos, yaw, pose, "r", tg)
    wp = bump(t, 12.72, 12.86, 12.94, 13.12)
    if wp > 0 and bag_land is not None:
        pose = hand_toward(H2, pos, yaw, pose, "r", bag_land, wp)
        pose = hand_toward(H2, pos, yaw, pose, "l", hel_land, wp)
    # --- left hand: helmet down (5.65)
    wh = bump(t, 5.47, 5.6, 5.7, 5.84)
    if wh > 0:
        pose = hand_toward(H2, pos, yaw, pose, "l", HEL_GOAL, wh)
    # --- seated: hands on knees
    if ws > 0.05 and not (7.15 <= t <= 8.55):
        fk0 = rig.fk(H2, pos, yaw, pose)
        pose = hand_toward(H2, pos, yaw, pose, "r", V(fk0["r_knee"][0]) + [0, 0, 0.08], ws)
    if ws > 0.05:
        fk0 = rig.fk(H2, pos, yaw, pose)
        pose = hand_toward(H2, pos, yaw, pose, "l", V(fk0["l_knee"][0]) + [0, 0, 0.08], ws)
    # --- head
    if 3.7 <= t < 4.6:
        pose = look(H2, pos, yaw, pose, QIAN_HEAD_EST, bump(t, 3.7, 3.85, 4.3, 4.6))
    elif 7.1 <= t < 8.3:
        pose = look(H2, pos, yaw, pose, STONE_S, bump(t, 7.1, 7.25, 8.15, 8.3))
    elif 8.3 <= t < 11.4:
        pose = look(H2, pos, yaw, pose, [0.2, 1.12, 1.2], bump(t, 8.3, 8.5, 11.2, 11.4))
    f = rig.fk(H2, pos, yaw, pose)
    handR2.append(V(f["r_hand"][0]))
    handL2.append(V(f["l_hand"][0]))
    head2.append(V(f["head"][0]))
    if i == math.ceil(2.25 * FPS) - 1:
        bag_land = V([handR2[-1][0], handR2[-1][1], 1.39])
    if i == math.ceil(5.65 * FPS) - 1:
        hel_land = V([handL2[-1][0], handL2[-1][1], 1.33])
    keys_a2.append({"t": t, "pos": pos, "yaw": yaw, "pose": pose})

# ---------------------------------------------------------------- Zhou (A1): seated whole clip
ROOT1 = [0.2, 1.15, 0.0]
keys_a1 = []
for i in range(N):
    t = i / FPS
    lean = 8 + 22 * ramp(t, 8.2, 8.6) - 16 * ramp(t, 9.6, 10.2)
    pose = addp(SIT, {"spine": [0, lean * 0.6, 0], "chest": [0, lean * 0.4, 0]})
    hy = 0.62 - 0.12 * ramp(t, 8.2, 8.6) + 0.06 * ramp(t, 9.6, 10.2)
    pose = ik_hand(H1, ROOT1, -90.0, pose, "r", [0.02, hy, 0.77])
    pose = ik_hand(H1, ROOT1, -90.0, pose, "l", [0.38, hy, 0.77])
    w_up = bump(t, 8.75, 8.95, 9.5, 9.75)
    tgt = V([0.2, 0.33, 0.8]) + (head2[i] - V([0.2, 0.33, 0.8])) * w_up
    pose = look(H1, ROOT1, -90.0, pose, tgt)
    keys_a1.append({"t": t, "pos": ROOT1, "yaw": -90.0, "pose": pose})

# ---------------------------------------------------------------- Qian (A3): sofa -> table
qian_legs = [(8.4, 9.0, [(-3.0, 0.9)]), (9.0, 11.25, [(-0.7, 0.15)])]
P3 = build_path((-3.45, 0.9), qian_legs)
sp3, hd3, ph3 = motion_info(P3, 1.3)
Y3 = yaw_series(sp3, hd3, [(0.0, 9.05, 0.0), (10.9, 15.1, 12.0)], 0.0, 250.0)
BOARD = V([0.2, 0.33, 0.8])
keys_a3 = []
for i in range(N):
    t = i / FPS
    pos = [float(P3[i, 0]), float(P3[i, 1]), 0.0]
    yaw = float(Y3[i])
    ws = 1.0 - ramp(t, 8.45, 9.0)
    wg = min(1.0, sp3[i] / 0.6) * (1.0 - ws) * (1.0 if t > 8.9 else 0.0)
    base = mix(STAND, gait(ph3[i], 0.8, 0.8), wg)
    base = mix(base, SIT, ws)
    tease = bump(t, 3.75, 4.0, 5.1, 5.4)
    lean = (-10 * (1 - ramp(t, 3.6, 3.9)) - 14 * bump(t, 4.9, 5.05, 5.25, 5.45) + 20 * ramp(t, 5.4, 5.8)
            * (1 - ramp(t, 8.45, 8.6)) + 30 * math.sin(math.pi * ramp(t, 8.45, 9.0)) + 12 * ramp(t, 11.0, 11.6))
    base = addp(base, {"spine": [0, lean * 0.6, -18 * tease], "chest": [0, lean * 0.4, -14 * tease]})
    pose = base
    yaw_r = math.radians(yaw)
    fwd, lft = V([math.cos(yaw_r), math.sin(yaw_r), 0]), V([-math.sin(yaw_r), math.cos(yaw_r), 0])
    if ws > 0.05:
        fk0 = rig.fk(H3, pos, yaw, pose)
        for sd in ("l", "r"):
            if sd == "r" and tease > 0.02:
                continue
            k = V(fk0[sd + "_knee"][0])
            hp = V(fk0[sd + "_hip"][0])
            on_knee = ramp(t, 5.4, 5.8)
            tg = (hp + (k - hp) * (0.55 + 0.4 * on_knee)) + [0, 0, 0.09]
            pose = hand_toward(H3, pos, yaw, pose, sd, tg, ws)
    if tease > 0.02:
        fk0 = rig.fk(H3, pos, yaw, pose)
        sh = V(fk0["r_shoulder"][0])
        d = head2[i] - sh
        d = d / max(np.linalg.norm(d), 1e-6)
        wv = 0.07 * math.sin(2 * math.pi * 2.5 * (t - 3.9)) * bump(t, 4.0, 4.15, 4.8, 4.95)
        tg = sh + d * 0.6 + [0, 0, 0.05 + wv]
        pose = hand_toward(H3, pos, yaw, pose, "r", tg, bump(t, 3.8, 4.05, 4.95, 5.25))
    wbk = ramp(t, 11.0, 11.6)
    if wbk > 0:
        fk0 = rig.fk(H3, pos, yaw, pose)
        pel = V(fk0["pelvis"][0])
        for sd, sgn in (("l", 1), ("r", -1)):
            tg = pel - fwd * 0.17 + lft * (0.07 * sgn) + [0, 0, 0.02]
            pose = hand_toward(H3, pos, yaw, pose, sd, tg, wbk)
    if t < 5.4:
        pose = look(H3, pos, yaw, pose, head2[i])
    else:
        pose = look(H3, pos, yaw, pose, BOARD)
    keys_a3.append({"t": t, "pos": pos, "yaw": yaw, "pose": pose})

# ---------------------------------------------------------------- replace people / moving props / sit furniture
REPL = {"A1", "A2", "A3", "takeout_bag", "helmet", "white_stone", "door_leaf_w", "door_leaf_e",
        "go_table", "zhou_chair", "guest_chair", "sofa"}
E = [e for e in spec["entities"] if e["id"] not in REPL]

E.append({"id": "A1", "category": "person", "rig": "humanoid", "height": H1, "color": COL_ZHOU, "tint": True,
          "hand_style": {"l": "relaxed", "r": "relaxed"}, "track": keys_a1})
E.append({"id": "A2", "category": "person", "rig": "humanoid", "height": H2, "color": COL_MENG, "tint": True,
          "track": keys_a2})
E.append({"id": "A3", "category": "person", "rig": "humanoid", "height": H3, "color": COL_QIAN, "tint": True,
          "hand_style": {"l": "relaxed", "r": "relaxed"}, "track": keys_a3})
# Qian: stocky build (belly mass on the spine, same tint)
E.append({"id": "A3_belly", "category": "person", "color": COL_QIAN, "tint": True,
          "parts": [{"name": "belly", "shape": "ellipsoid", "size": [0.30, 0.40, 0.34], "pos": [0.03, 0, 0.06]}],
          "attach": [{"t0": 0, "to": "A3", "joint": "spine", "offset": [0, 0, 0], "rot": [0, 0, 0]}]})

# sit furniture: seat + back (the space under the Go table open)
E.append({"id": "go_table", "category": "box", "pos": [0.2, 0.35, 0.0], "color": [120, 90, 70],
          "parts": [{"name": "top", "shape": "box", "size": [1.2, 0.8, 0.05], "pos": [0, 0, 0.695]},
                    {"name": "side_w", "shape": "box", "size": [0.06, 0.8, 0.67], "pos": [-0.57, 0, 0.335]},
                    {"name": "side_e", "shape": "box", "size": [0.06, 0.8, 0.67], "pos": [0.57, 0, 0.335]}]})
E.append({"id": "zhou_chair", "category": "box", "pos": [0.2, 1.2, 0.0], "color": [120, 90, 70],
          "parts": [{"name": "seat", "shape": "box", "size": [0.46, 0.46, 0.45], "pos": [0, 0, 0.225]},
                    {"name": "back", "shape": "box", "size": [0.46, 0.06, 0.5], "pos": [0, 0.22, 0.7]}]})
E.append({"id": "guest_chair", "category": "box", "pos": [0.2, -0.45, 0.0], "color": [120, 90, 70],
          "parts": [{"name": "seat", "shape": "box", "size": [0.46, 0.46, 0.46], "pos": [0, 0, 0.23]},
                    {"name": "back", "shape": "box", "size": [0.46, 0.06, 0.45], "pos": [0, -0.22, 0.685]}]})
E.append({"id": "sofa", "category": "box", "pos": [-3.55, 0.2, 0.0], "color": [110, 130, 100],
          "parts": [{"name": "seat", "shape": "box", "size": [0.8, 2.2, 0.44], "pos": [0, 0, 0.22]},
                    {"name": "back", "shape": "box", "size": [0.18, 2.2, 0.85], "pos": [-0.31, 0, 0.425]}]})

# held props: origin = grip point (handle top); bare attach glues them where the hand is at t0
bag0 = handR2[0]
E.append({"id": "takeout_bag", "category": "prop", "color": [235, 235, 230],
          "parts": [{"name": "bag", "shape": "box", "size": [0.3, 0.2, 0.32], "pos": [0, 0, -0.18]}],
          "track": [{"t": 0.0, "pos": bag0.tolist(), "yaw": 0},
                    {"t": 2.25, "pos": bag_land.tolist(), "yaw": 0},
                    {"t": 15.0, "pos": bag_land.tolist(), "yaw": 0}],
          "attach": [{"t0": 0.0, "t1": 2.25, "to": "A2", "joint": "r_hand", "after": "track"},
                     {"t0": 12.9, "t1": None, "to": "A2", "joint": "r_hand", "after": "track"}]})
hel0 = handL2[0]
E.append({"id": "helmet", "category": "prop", "color": [70, 70, 75],
          "parts": [{"name": "shell", "shape": "ellipsoid", "size": [0.28, 0.28, 0.26], "pos": [0, 0, -0.15]}],
          "track": [{"t": 0.0, "pos": hel0.tolist(), "yaw": 0},
                    {"t": 5.65, "pos": hel_land.tolist(), "yaw": 0},
                    {"t": 15.0, "pos": hel_land.tolist(), "yaw": 0}],
          "attach": [{"t0": 0.0, "t1": 5.65, "to": "A2", "joint": "l_hand", "after": "track"},
                     {"t0": 12.9, "t1": None, "to": "A2", "joint": "l_hand", "after": "track"}]})
st0 = handR2[math.ceil(7.35 * FPS)]
E.append({"id": "white_stone", "category": "prop", "color": [250, 250, 250],
          "parts": [{"name": "stone", "shape": "cylinder", "size": [0.03, 0.03, 0.01], "pos": [0, 0, 0]}],
          "track": [{"t": 0.0, "pos": st0.tolist()}, {"t": 7.35, "pos": st0.tolist()},
                    {"t": 8.1, "pos": STONE_S.tolist()}, {"t": 15.0, "pos": STONE_S.tolist()}],
          "attach": [{"t0": 7.35, "t1": 8.1, "to": "A2", "joint": "r_hand", "after": "track"}]})

# glass door leaves: open outward 0-14.75, swing closed by 14.98 (per-frame track about the hinge)
for did, hinge, sgn in (("door_leaf_w", (-0.3, -2.6), -1), ("door_leaf_e", (0.7, -2.6), 1)):
    trk = []
    for i in range(N):
        t = i / FPS
        if 0 < i < N - 1 and not (14.6 <= t <= 15.0):
            continue
        th = sgn * 90.0 * (1.0 - sm((t - 14.75) / 0.23))
        a = math.radians(th)
        r = -sgn * 0.25 if False else (0.25 if sgn < 0 else -0.25)
        cx, cy = hinge[0] + r * math.cos(a), hinge[1] + r * math.sin(a)
        trk.append({"t": t, "pos": [cx, cy, 0.0], "yaw": th})
    # glass pane invisible: only the leaf frame (2 stiles + 2 rails) so the room reads through the closed doors
    E.append({"id": did, "category": "building", "color": [200, 210, 215],
              "parts": [{"name": "stile_a", "shape": "box", "size": [0.04, 0.04, 2.1], "pos": [-0.23, 0, 1.05]},
                        {"name": "stile_b", "shape": "box", "size": [0.04, 0.04, 2.1], "pos": [0.23, 0, 1.05]},
                        {"name": "rail_lo", "shape": "box", "size": [0.5, 0.04, 0.08], "pos": [0, 0, 0.04]},
                        {"name": "rail_hi", "shape": "box", "size": [0.5, 0.04, 0.06], "pos": [0, 0, 2.07]}],
              "pos": trk[0]["pos"], "yaw": trk[0]["yaw"], "track": trk})
spec["entities"] = E

# ---------------------------------------------------------------- cameras (one key at each shot's start / end)
def LENS(f):
    return {"lens": f, "fstop": 2.8, "shutter_angle": 172.8, "white_balance_k": 3200}


CAM1 = ([0.25, -5.2, 2.1], [0.1, 0.6, 0.95], 28)
CAM4 = ([0.6, 2.0, 1.75], [0.9, -1.5, 0.95], 28)
CAM2 = ([3.82, -2.2, 2.3], [-0.78, -0.25, 0.87], 20)   # above the counter's east end: counter no longer masks Meng
for _e in E:
    if _e["id"] == "lamp_counter":                    # pendant raised so it hangs above CAM2's frame
        _e.pop("track", None)
        _e.pop("parts", None)
        _e.update({"category": "prop", "pos": [2.95, -2.05, 2.55], "size": [0.3, 0.3, 0.15]})
CAM3 = ([1.85, 0.3, 1.2], [-0.3, 0.7, 1.12], 35)
CAM4W = ([0.6, 2.0, 1.75], [0.4, -1.5, 0.95], 20)
CAM4B = ([0.6, 2.0, 1.75], [0.75, -1.5, 0.95], 24)
SHOT_CAM = {1: CAM1, 2: CAM4, 3: CAM2, 4: CAM2, 5: CAM4B, 6: CAM3, 7: CAM4W, 8: CAM1}
cam = []
for sh in spec["shots"]:
    p, la, fl = SHOT_CAM[sh["shot"]]
    for fr in (sh["start_frame"], sh["end_frame"]):
        cam.append({"t": fr / FPS, "pos": list(p), "look_at": list(la), **LENS(fl)})
spec["camera"] = {"keys": cam}
spec["preview_resolution"] = [1280, 720]
spec["shading"] = "tint"

json.dump(spec, open(os.environ["PVG_CWM_SCENE_OUT"], "w"))
