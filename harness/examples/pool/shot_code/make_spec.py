"""Scene code seeded from the control IR (control_ir.json, revision 106).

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

# ---- coder: stance root, own poses outside the prior windows (written BEFORE perform so its ease blends to them)
import math
import numpy as np
from proxy_scene import motion as M, rig
from motion_prior import prior as _prior, _mix

FPS = spec.get("fps", 24)
N = spec["nframes"]


def sm(u):
    u = min(max(u, 0.0), 1.0)
    return u * u * (3 - 2 * u)


D = np.array([0.6, 0.8, 0.0])            # cue line white -> red, heading 53.13 deg
LEFT = np.array([-0.8, 0.6, 0.0])
YAW_ST = 53.0
# pelvis 0.16 m left of the cue line (the cue runs past the right hip, not through the belly), 0.03 m back
ROOT_ST = np.array([-1.05, -1.18, 0.0]) + 0.16 * LEFT - 0.10 * D
ROOT_END = np.array([-1.9, -1.4, 0.0])
A = ents["A1"]
H = A.get("height", 1.8)
TR = A["track"]
for r in TR:
    t = r["t"]
    if t < 6.0:
        p, y = ROOT_ST, YAW_ST
    elif t < 7.4:
        w = sm((t - 6.0) / 1.4)
        p, y = ROOT_ST + (ROOT_END - ROOT_ST) * w, YAW_ST + (40.0 - YAW_ST) * w
    else:
        p, y = ROOT_END, 40.0
    r["pos"] = [float(v) for v in p]
    r["yaw"] = float(y)
    r.pop("rot", None)
S06, S07 = 2.73, 3.48                     # one shift for the chain: deep stance covers the stroke
# authored cueing stance (the reference crouches with both knees ~85 deg and the head turned 45 deg off the
# cue line - it was generated without a cue; see motion_prior_edits.json, contact_target replace)
STANCE = {"l_collar": [0, 0, 0], "r_collar": [0, 0, 0], "l_toe": [0, 0, 0], "r_toe": [0, 0, 0],
          "spine": [0, 10, 0], "spine2": [0, 10, -3], "chest": [0, 10, -6],
          "neck": [0, -25, 3], "head": [0, -30, 5],
          "l_hip": [8, -70, 10], "l_knee": [0, 25, 0], "l_ankle": [0, 0, 0],
          "r_hip": [-6, -42, -12], "r_knee": [0, 5, 0], "r_ankle": [0, 0, 0],
          "l_shoulder": [0, -70, 0], "l_elbow": [0, -20, 0], "l_wrist": [0, 0, 0],
          "r_shoulder": [0, 40, 0], "r_elbow": [0, -90, 0], "r_wrist": [0, 0, 0]}
PITCH = 50.0          # the bow comes from the pelvis (root rot), hips extend the legs back to vertical
POSE_S = STANCE
POSE_E = STANCE
STAND = {k: list(v) for k, v in M.POSES["stand"].items()}
for r in TR:
    t = r["t"]
    if t < 3.4:
        r["pose"] = {k: list(v) for k, v in POSE_S.items()}
    elif t < 4.6:
        r["pose"] = {k: list(v) for k, v in POSE_E.items()}
    else:
        r["pose"] = _mix(POSE_E, STAND, sm((t - 4.6) / 0.9))

# ---- motion prior (host seed, motion-prior-v2): each technique chain is ONE generated clip; its cards share one
# timing (the clip's impact on the plan's beat). adopt_root() gives each window the clip's OWN root (travel speed,
# take-off / flight height) anchored on the plan's window ends - the plan is a suggestion: change it if it reads
# wrong. perform() plants the stance feet on that root; moves of different clips cross-fade (PERFORM_OPTS).
# Tune per move: {"tempo": 1.2, "amplitude": 0.9, "start": 4.5, "ease_in": 0.4}; overwrite what the case needs
# (arms on a prop, chest toward a target) AFTER this block, and write the joins to your own motion around it.
from motion_prior import adopt_root, perform

PRIOR_MOVES = {
    'A1': [
        ('A1_06', {'tempo': 1.0, 'amplitude': 1.0, 'start': 2.73, 'ease_in': 0.4}),
        ('A1_07', {'tempo': 1.0, 'amplitude': 1.0, 'start': 3.48}),
    ],
}
PERFORM_OPTS = {'blend': 0.3, 'smooth': True}
for _actor, _moves in PRIOR_MOVES.items():
    _e = ents[_actor]
    adopt_root(_e["track"], _moves)
    for _i, _pose in perform(_e["track"], _e.get("height", 1.75), _moves, **PERFORM_OPTS).items():
        _e["track"][_i]["pose"] = _pose

# ================================================================ coder layer
R_B = 0.0285
ZC = 0.79                                  # cloth top = ball bottom


# ---------------- ball paths (friction-decelerated segments, contacts 3.60 / 4.60 / 6.30 / 9.20 / 12.34 s)
def _seg(p0, p1, t, t0, t1, v0):
    """p0 -> p1 over [t0, t1], start speed v0, constant deceleration that lands exactly on p1 at t1."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    L = float(np.linalg.norm(p1 - p0))
    T = t1 - t0
    a = 2 * (v0 * T - L) / (T * T)
    tau = min(max(t - t0, 0.0), T)
    s = v0 * tau - 0.5 * a * tau * tau
    return p0 + (p1 - p0) / L * s


W_0 = np.array([-0.538, -0.498])
W_C = W_0 + D[:2] * 0.6875                 # white centre at the red contact (centres 0.0595 apart)
W_END = np.array([-0.444, 0.294])
R_0 = np.array([-0.09, 0.1])
R_H = np.array([0.29, 0.607])              # top rail contact
R_E = np.array([0.77, -0.033])             # meets the black
R_END = np.array([0.775, -0.04])
B_0 = np.array([0.806, -0.077])
POCKET = np.array([1.24, -0.605])


def white_xy(t):
    if t < 3.6:
        return W_0
    if t < 4.6:
        return _seg(W_0, W_C, t, 3.6, 4.6, 0.70)
    return _seg(W_C, W_END, t, 4.6, 8.6, 0.20)


def red_xy(t):
    if t < 4.6:
        return R_0
    if t < 6.3:
        return _seg(R_0, R_H, t, 4.6, 6.3, 0.42)
    if t < 9.2:
        return _seg(R_H, R_E, t, 6.3, 9.2, 0.31)
    return R_E + (R_END - R_E) * (1 - (1 - min((t - 9.2) / 0.3, 1.0)) ** 2)


def black_xyz(t):
    if t < 9.2:
        return [B_0[0], B_0[1], ZC]
    if t < 12.34:
        p = _seg(B_0, POCKET, t, 9.2, 12.34, 0.235)
        return [p[0], p[1], ZC]
    u = min((t - 12.34) / 0.22, 1.0)
    return [POCKET[0], POCKET[1], ZC - 0.25 * u * u]


def _ball(bid, fn):
    e = ents[bid]
    col = e.get("color")
    keys = [{"t": i / FPS, "pos": [float(v) for v in fn(i / FPS)]} for i in range(N)]
    for k in keys:
        k["pos"][2] += R_B                   # entity origin = ball centre (rolls about its own centre)
    e.clear()
    e.update({"id": bid, "category": "prop", "pos": keys[0]["pos"], "track": keys,
              "parts": [{"name": "ball", "shape": "sphere", "size": [0.057] * 3, "pos": [0, 0, 0]}]})
    if col:
        e["color"] = col


_ball("ball_white", lambda t: [*white_xy(t), ZC])
_ball("ball_red", lambda t: [*red_xy(t), ZC])
_ball("ball_black8", black_xyz)

# ---------------- room = four thin walls (a solid 8x8x3.2 box swallowed every camera)
_room = ents["room"]
_rc = _room.get("color")
_room.clear()
_room.update({"id": "room", "category": "building", "pos": [0, 3.95, 0], "size": [8.0, 0.1, 3.2]})
for _wid, _p, _s in (("room_s", [0, -3.95, 0], [8.0, 0.1, 3.2]), ("room_e", [3.95, 0, 0], [0.1, 8.0, 3.2]),
                     ("room_w", [-3.95, 0, 0], [0.1, 8.0, 3.2])):
    spec["entities"].append({"id": _wid, "category": "building", "pos": _p, "size": _s})
_po = ents["pockets_other"]
_po.clear()
_po.update({"id": "pockets_other", "category": "prop", "pos": [0, 0, 0],
            "parts": [{"name": f"p{k}", "shape": "cylinder", "size": [0.12, 0.12, 0.005], "pos": [x, y, 0.7925]}
                      for k, (x, y) in enumerate([(-1.24, 0.605), (-1.24, -0.605), (1.24, 0.605), (0, 0.64), (0, -0.64)])]})

# ---------------- cue: origin at the right-hand grip (0.55 m from the butt), +X = butt -> tip
GRIP_TO_TIP = 0.92
_cue = ents["cue_stick"]
_cue.clear()
_cue.update({"id": "cue_stick", "category": "prop", "pos": [-0.95, -1.03, 0.86],
             "parts": [{"name": "shaft", "shape": "cylinder", "size": [0.025, 0.025, 1.47],
                        "pos": [1.47 / 2 - 0.55, 0, 0], "rot": [0, 90, 0]}],
             "attach": [{"t0": 0.0, "t1": 5.5, "to": "A1", "joint": "r_hand", "offset": [0, 0, 0], "rot": [0, 0, 0],
                         "after": "track"},
                        {"t0": 5.5, "t1": None, "to": "A1", "joint": "r_hand", "offset": [-0.45, 0, 0],
                         "rot": [0, 0, 0], "after": "hold"}]})

# ---------------- A1 arms: right palm drives the cue along the white->red line, left hand bridges on the rail
TH = math.radians(10.0)
U = np.array([0.6 * math.cos(TH), 0.8 * math.cos(TH), -math.sin(TH)])   # cue axis, tip slightly down
W0C = np.array([W_0[0], W_0[1], ZC + R_B])
GAP0 = 0.05
TIP0 = W0C - U * (R_B + GAP0)


def stroke(t):
    def g(a, b, v0, v1):
        return v0 + (v1 - v0) * sm((t - a) / (b - a))
    if t < 0.8: return 0.0
    if t < 1.2: return g(0.8, 1.2, 0.0, -0.12)
    if t < 1.6: return g(1.2, 1.6, -0.12, 0.0)
    if t < 1.8: return 0.0
    if t < 2.2: return g(1.8, 2.2, 0.0, -0.12)
    if t < 2.6: return g(2.2, 2.6, -0.12, 0.0)
    if t < 3.0: return 0.0
    if t < 3.45: return g(3.0, 3.45, 0.0, -0.20)
    if t < 3.6:
        u = (t - 3.45) / 0.15
        return -0.20 + (0.20 + GAP0) * (0.5 * u * u + 0.5 * u)
    if t < 3.68:
        u = (t - 3.6) / 0.08
        return GAP0 + 0.02 * (1 - (1 - u) ** 2)
    if t < 3.72: return GAP0 + 0.02
    if t < 4.5: return g(3.72, 4.5, GAP0 + 0.02, GAP0 + 0.02 - 0.30)
    return GAP0 + 0.02 - 0.30


def tip(t):
    return TIP0 + U * stroke(t)


BRIDGE = TIP0 - U * 0.25
LWRIST = BRIDGE - D * 0.07 + LEFT * 0.03 + np.array([0, 0, -0.035])


def solve_arm(pose, pos, yaw, side, palm_tgt, aim=None, iters=3):
    palm_tgt = np.asarray(palm_tgt, float)
    tgt = palm_tgt.copy()
    p = pose
    for _ in range(iters):
        p = rig.ik_two_bone(H, pos, yaw, p, side + "_arm", tgt.tolist())
        if aim is not None:
            p = rig.aim_hand(H, pos, yaw, p, side, [float(v) for v in aim])
        got = np.array(rig.fk(H, pos, yaw, p)[side + "_hand"][0], float)
        tgt = tgt + (palm_tgt - got)
    return p


LOOK_PT = [0.4, 0.0, 0.82]
for r in TR:
    t = r["t"]
    if t < 6.0:
        r["pos"] = [float(v) for v in ROOT_ST]          # still stance: no root sway under the bridge hand
    pos, yaw = r["pos"], r["yaw"]
    pitch = PITCH if t < 4.6 else PITCH * (1 - sm((t - 4.6) / 0.9))
    ROT = [0.0, float(pitch), float(yaw)]
    r["yaw"] = float(yaw)
    r["rot"] = ROT
    if t < 4.6:
        p = {k: list(v) for k, v in STANCE.items()}
    else:
        p = {k: list(v) for k, v in r["pose"].items()}
    c, s_ = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))

    def Wd(v):
        return np.array(pos, float) + np.array([c * v[0] - s_ * v[1], s_ * v[0] + c * v[1], v[2]])

    stand_hand = Wd((0.14, -0.26, 1.0))
    hang_l = Wd((0.02, 0.22, 0.86))
    if 6.0 <= t < 7.4:                                   # two slow steps back
        wc = M.walk_cycle(-(t - 6.0) / 1.4, 0.5)
        for k in ("l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle"):
            if k in wc:
                p[k] = list(wc[k])
    if t < 4.6:
        p = solve_arm(p, pos, ROT, "r", tip(t) - U * GRIP_TO_TIP, U)
        p["l_wrist"] = [0.0, 0.0, 0.0]
        p = rig.ik_two_bone(H, pos, ROT, p, "l_arm", LWRIST.tolist())
    else:
        w = sm((t - 4.6) / 0.9)
        g0 = tip(4.6) - U * GRIP_TO_TIP
        aim = U * (1 - w) + np.array([0, 0, 1.0]) * w
        aim = aim / np.linalg.norm(aim)
        p = solve_arm(p, pos, ROT, "r", g0 * (1 - w) + stand_hand * w, aim)
        p["l_wrist"] = [0.0, 0.0, 0.0]
        p = rig.ik_two_bone(H, pos, ROT, p, "l_arm", (LWRIST * (1 - w) + hang_l * w).tolist())
        if t >= 5.0:
            p = rig.look_at_angles(H, pos, ROT, p, LOOK_PT)
    r["pose"] = {k: [float(x) for x in v] for k, v in p.items()}


# ---------------- camera: one continuous take 0-4 s (static, push-in), the game cut at 4.0 s, then one take
LENS = {"fstop": 4.0, "shutter_angle": 172.8, "white_balance_k": 5600}
# shoulder cam trucked right / raised: the vertical right forearm no longer sits on the camera->white sight line
C1 = np.array(ROOT_ST) - 0.70 * D + 0.90 * np.array([0.8, -0.6, 0.0]) + np.array([0, 0, 1.75])
L1 = np.array([0.0, -0.5, 0.85])
C2 = C1 + (L1 - C1) / np.linalg.norm(L1 - C1) * 0.15
CZ3 = 0.97
C46 = np.array([*(W_C - 0.35 * D[:2]), CZ3])
C6 = C46 + np.array([*(0.138 * D[:2]), 0.0])
C9 = np.array([0.2, -0.42, 1.05])
C12 = np.array([0.2, -2.6, 3.0])
A9 = np.array([0.85, -0.3, 0.79])
A12 = np.array([0.2, 0.0, 0.79])
AIM3 = [(4.0, [-0.23, -0.088, 0.82]), (4.6, [-0.1, 0.08, 0.82]), (5.4, [0.15, 0.25, 0.82]), (6.0, [0.4, 0.3, 0.82])]


def _pl(keys, t):
    for (ta, a), (tb, b) in zip(keys, keys[1:]):
        if t <= tb:
            u = (t - ta) / (tb - ta)
            return np.array(a) + (np.array(b) - np.array(a)) * u
    return np.array(keys[-1][1])


def cam(t):
    if t < 3.0:
        return C1, L1, 28
    if t < 4.0:
        return C1 + (C2 - C1) * sm(t - 3.0), L1, 28
    if t < 4.6:
        return np.array([*(white_xy(t) - 0.35 * D[:2]), CZ3]), _pl(AIM3, t), 24
    if t < 6.0:
        k = 4.9
        f = (1 - math.exp(-k * (t - 4.6))) / (1 - math.exp(-k * 1.4))
        return C46 + (C6 - C46) * f, _pl(AIM3, t), 24
    if t < 9.0:
        u = sm((t - 6.0) / 3.0)
        pos = C6 + (C9 - C6) * u
        if t < 6.3:
            aim = np.array([0.4, 0.3, 0.82]) + (np.array([*R_H, 0.82]) - np.array([0.4, 0.3, 0.82])) * sm((t - 6.0) / 0.3)
        else:
            wa = sm((t - 6.3) / 2.7)
            aim = np.array([*red_xy(t), 0.82]) * (1 - wa) + A9 * wa
        return pos, aim, 24
    if t < 12.0:
        u = sm((t - 9.0) / 2.95)
        return C9 + (C12 - C9) * u, A9 + (A12 - A9) * (u * u), 24
    return C12, A12, 24


_keys = []
for i in range(N):
    t = i / FPS
    cp, ca, f = cam(t)
    _keys.append({"t": t, "pos": [float(v) for v in cp], "look_at": [float(v) for v in ca], "lens": f, **LENS})
spec["camera"]["keys"] = _keys
spec["preview_resolution"] = [1344, 768]
spec["shading"] = "clay"

# ---- expressive layer ---------------------------------------------------------------------------
# e.g. ents["P1"]["color"] = [...]
#      for row in ents["P1"]["track"]:
#          row["pose"] = {...}          # local joint angles only; never write global yaw into pose
#      spec["entities"].append({"id": "bench_01", "category": "box", ...})   # new static props
# Body first: a held prop is ATTACHED to the hand that holds it ("attach": [{"to": "P1", "joint": "r_hand",
# "t0": ..., "t1": ..., "offset": [...]}], motion_prior.hold() builds it) and follows that hand; never key its
# path while held and then IK the arm onto it. Always give "offset" (without it the prop is glued wherever it is
# at t0, even 1 m from the hand). Keep its track keys OUTSIDE the hold: where it rests before / lands after.

json.dump(spec, open(os.environ["PVG_CWM_SCENE_OUT"], "w"))
