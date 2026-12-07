"""Motion helper library for Proxy DSL v2 (pure Python + numpy, deterministic). Import it from make_spec.py
and bake the results into the scene JSON; the renderer only replays the JSON.

Units / conventions: meters, seconds, Z up, body forward = +X at yaw 0, +Y = body left.
Pose dicts are {joint: [rx, ry, rz]} in DEGREES (Blender XYZ Euler, local to the parent joint, relative to rest);
see proxy_scene/rig.py for the sign conventions (shoulder/hip ry<0 = forward, elbow ry<0, knee ry>0 = bend).
Compound-part dicts (track key "parts") are {part: {"rot": [deg x3], "pos": [m x3], "scale": s}}.
"""
import math
import random

import numpy as np

from proxy_scene import rig

H = rig.H_REF
ZERO = [0.0, 0.0, 0.0]


# ---------------------------------------------------------------- pose utilities
def blend(p1, p2, w):
    """Per-joint linear blend: w=0 -> p1, w=1 -> p2. Missing joints count as rest [0,0,0]."""
    return {j: [a + (b - a) * w for a, b in zip(p1.get(j, ZERO), p2.get(j, ZERO))] for j in set(p1) | set(p2)}


def add(*poses):
    """Sum of pose offsets (layering, e.g. a pose + a breathing/recoil offset)."""
    out = {}
    for p in poses:
        for j, v in p.items():
            out[j] = [a + b for a, b in zip(out.get(j, ZERO), v)]
    return out


def mirror(pose):
    """Left/right mirror (across the body's XZ plane)."""
    out = {}
    for j, (rx, ry, rz) in pose.items():
        k = "r_" + j[2:] if j.startswith("l_") else "l_" + j[2:] if j.startswith("r_") else j
        out[k] = [-rx, ry, -rz]
    return out


def reach(pose, limb, offset, pole=None, height=H):
    """Return pose with `limb` IK-solved so the wrist/ankle sits at `offset` (meters, root-frame axes:
    +X forward, +Y left, +Z up) from that limb's shoulder/hip joint. Height-invariant angles."""
    J = rig.fk(height, [0, 0, 0], 0, pose, plant=False)
    S = J[rig.LIMBS[limb][0]][0]
    return rig.ik_two_bone(height, [0, 0, 0], 0, pose, limb, S + np.asarray(offset, float) * height / H,
                           pole=pole, plant=False)


def aim(pose, side, direction, height=H):
    """Rotate the `side` ("l"|"r") wrist so a held object's +X points along `direction` (root-frame axes)."""
    return rig.aim_hand(height, [0, 0, 0], 0, pose, side, direction, plant=False)


def _mk(base, arms=(), blade=None, **extra):
    p = {k: list(v) for k, v in base.items()}
    for limb, off, *pole in arms:
        p = reach(p, limb, off, pole[0] if pole else None)
    for k, v in extra.items():
        p[k] = list(v)
    if blade is not None:
        p = aim(p, "r", blade)
    return {k: [round(float(x), 2) for x in v] for k, v in p.items()}


def walk_cycle(phase, speed=1.2, amp=1.0):
    """Gait pose at gait `phase` (radians, 2*pi per two steps; the bake uses 2*pi*distance/(1.6 m*height/1.75))
    and ground `speed` (m/s; amplitude saturates at 1.2 m/s, 0 -> stand). amp scales it (run ~1.6)."""
    a = min(speed / 1.2, 1.0) * amp
    s, c = math.sin(phase), math.cos(phase)
    hl, hr = -25 * a * s, 25 * a * s
    kl, kr = a * (6 + 45 * max(0.0, c)), a * (6 + 45 * max(0.0, -c))
    return {"l_hip": [0, hl, 0], "r_hip": [0, hr, 0], "l_knee": [0, kl, 0], "r_knee": [0, kr, 0],
            "l_ankle": [0, -0.5 * (hl + kl), 0], "r_ankle": [0, -0.5 * (hr + kr), 0],
            "l_shoulder": [4, 20 * a * s, 0], "r_shoulder": [-4, -20 * a * s, 0],
            "l_elbow": [0, -10 - 15 * a, 0], "r_elbow": [0, -10 - 15 * a, 0], "spine": [0, 3 * a, 0]}


_GUARD_LEGS = {"l_hip": [4, -22, 0], "l_knee": [0, 28, 0], "l_ankle": [0, -6, 0],
               "r_hip": [-6, 12, 0], "r_knee": [0, 22, 0], "r_ankle": [0, -34, 0]}
_LUNGE = {"l_hip": [4, -45, 0], "l_knee": [0, 55, 0], "l_ankle": [0, -10, 0],
          "r_hip": [-6, 25, 0], "r_knee": [0, 8, 0], "r_ankle": [0, -33, 0]}


def _build_poses():
    P = {}
    P["stand"] = _mk({"l_shoulder": [4, 0, 0], "r_shoulder": [-4, 0, 0], "l_elbow": [0, -8, 0], "r_elbow": [0, -8, 0]})
    # Right-handed fighter (weapon in r_hand), left foot forward.
    P["guard"] = _mk({**_GUARD_LEGS, "spine": [0, 8, 0], "chest": [0, 3, -10]},
                     [("r_arm", [0.34, 0.12, -0.36]), ("l_arm", [0.30, -0.08, -0.12])], blade=[0.55, 0.05, 0.85])
    P["slash_windup"] = _mk({"l_hip": [4, -25, 0], "l_knee": [0, 20, 0], "l_ankle": [0, 5, 0],
                             "r_hip": [-6, 10, 0], "r_knee": [0, 30, 0], "r_ankle": [0, -40, 0],
                             "spine": [0, -4, -12], "chest": [0, -6, -28]},
                            [("r_arm", [-0.08, -0.10, 0.40]), ("l_arm", [0.32, -0.04, -0.20])], blade=[-0.75, -0.15, -0.25])
    P["slash_follow"] = _mk({**_LUNGE, "spine": [0, 14, 14], "chest": [0, 14, 30]},
                            [("r_arm", [0.40, 0.34, -0.36]), ("l_arm", [0.05, 0.12, -0.42])], blade=[0.45, 0.55, -0.70])
    P["thrust"] = _mk({**_LUNGE, "l_hip": [4, -52, 0], "l_knee": [0, 62, 0], "spine": [0, 10, 10], "chest": [0, 8, 25]},
                      [("r_arm", [0.55, 0.06, -0.04]), ("l_arm", [-0.18, 0.02, -0.38])], blade=[1.0, 0.0, 0.05])
    # Weapon held horizontally across the front at head height (blade pointing to the body's left).
    P["block"] = _mk({**_GUARD_LEGS, "r_knee": [0, 30, 0], "r_ankle": [0, -42, 0], "spine": [0, -3, 0], "chest": [0, -3, -12]},
                     [("r_arm", [0.30, 0.06, 0.12]), ("l_arm", [0.28, -0.10, 0.10])], blade=[0.15, 1.0, 0.12])
    P["dodge_left"] = _mk({"spine": [-16, 4, 0], "chest": [-10, 0, 0], "neck": [8, 0, 0],
                           "l_hip": [22, -10, 0], "l_knee": [0, 34, 0], "l_ankle": [-12, -24, 0],
                           "r_hip": [-2, 4, 0], "r_knee": [0, 10, 0], "r_ankle": [10, -14, 0]},
                          [("r_arm", [0.26, 0.14, -0.26]), ("l_arm", [0.20, 0.10, -0.20])], blade=[0.5, 0.1, 0.85])
    P["dodge_right"] = mirror(P["dodge_left"])
    P["kick"] = _mk({"r_hip": [-4, -100, 0], "r_knee": [0, 12, 0], "r_ankle": [0, 25, 0],
                     "l_hip": [4, 8, 0], "l_knee": [0, 14, 0], "l_ankle": [0, -22, 0], "spine": [0, -20, 0]},
                    [("r_arm", [0.24, 0.16, -0.28]), ("l_arm", [0.22, -0.10, -0.12])], blade=[0.5, 0.05, 0.85])
    P["crouch"] = _mk({"l_hip": [6, -75, 0], "r_hip": [-6, -75, 0], "l_knee": [0, 120, 0], "r_knee": [0, 120, 0],
                       "l_ankle": [0, -45, 0], "r_ankle": [0, -45, 0], "spine": [0, 30, 0], "chest": [0, 10, 0]},
                      [("r_arm", [0.36, 0.06, -0.42]), ("l_arm", [0.36, -0.06, -0.42])])
    P["jump"] = _mk({"l_hip": [4, -45, 0], "r_hip": [-4, -45, 0], "l_knee": [0, 75, 0], "r_knee": [0, 75, 0],
                     "l_ankle": [0, 15, 0], "r_ankle": [0, 15, 0], "spine": [0, -5, 0]},
                    [("r_arm", [0.10, -0.12, 0.50]), ("l_arm", [0.10, 0.12, 0.50])])
    P["land"] = _mk({"l_hip": [6, -50, 0], "r_hip": [-6, -50, 0], "l_knee": [0, 85, 0], "r_knee": [0, 85, 0],
                     "l_ankle": [0, -35, 0], "r_ankle": [0, -35, 0], "spine": [0, 25, 0]},
                    [("r_arm", [0.30, -0.25, -0.25]), ("l_arm", [0.30, 0.25, -0.25])])
    P["reach"] = _mk({"spine": [0, 15, 0], "chest": [0, 5, 8]}, [("r_arm", [0.52, 0.04, -0.12])], l_elbow=[0, -10, 0])
    P["pour"] = _mk({"spine": [0, 8, 0]}, [("r_arm", [0.38, 0.10, -0.12])], r_wrist=[0, 0, -70], l_elbow=[0, -10, 0])
    P["hold_object"] = _mk({"spine": [0, 4, 0]}, [("r_arm", [0.30, 0.10, -0.36]), ("l_arm", [0.30, -0.10, -0.36])])
    P["point"] = _mk({"chest": [0, 0, 6]}, [("r_arm", [0.55, 0.0, 0.06])], l_elbow=[0, -8, 0])
    P["walk_a"] = {k: [round(x, 2) for x in v] for k, v in walk_cycle(math.pi / 2).items()}
    P["walk_b"] = {k: [round(x, 2) for x in v] for k, v in walk_cycle(3 * math.pi / 2).items()}
    P["hit_recoil"] = _mk({"spine": [0, -18, 0], "chest": [0, -12, 0], "neck": [0, -15, 0],
                           "l_hip": [4, -10, 0], "l_knee": [0, 25, 0], "l_ankle": [0, -15, 0],
                           "r_hip": [-6, 20, 0], "r_knee": [0, 15, 0], "r_ankle": [0, -35, 0]},
                          [("r_arm", [0.15, -0.30, -0.10]), ("l_arm", [0.15, 0.30, -0.10])])
    return P


POSES = _build_poses()


def get_pose(p):
    return POSES[p] if isinstance(p, str) else p


def pose_track(keys, fps, n):
    """keys: [(t, pose_or_name, ease)] (ease optional; True = smoothstep to the next key).
    -> list of n per-frame pose dicts (held before the first / after the last key)."""
    ks = sorted(((k[0], get_pose(k[1]), bool(k[2]) if len(k) > 2 else False) for k in keys), key=lambda k: k[0])
    out = []
    for i in range(n):
        t = i / fps
        if t <= ks[0][0]:
            out.append(dict(ks[0][1]))
            continue
        if t >= ks[-1][0]:
            out.append(dict(ks[-1][1]))
            continue
        for (ta, pa, ea), (tb, pb, _) in zip(ks, ks[1:]):
            if ta <= t <= tb:
                u = (t - ta) / (tb - ta) if tb > ta else 1.0
                out.append(blend(pa, pb, u * u * (3 - 2 * u) if ea else u))
                break
    return out


# ---------------------------------------------------------------- physics
def ballistic(p0, v0, t, g=9.81):
    """Position at time t (s after launch) of a point launched at p0 with velocity v0 (m/s), gravity -Z."""
    return [p0[0] + v0[0] * t, p0[1] + v0[1] * t, p0[2] + v0[2] * t - 0.5 * g * t * t]


def dir_rot(v):
    """Euler [rx,ry,rz] degrees that turns local +X to point along vector v (no roll)."""
    yaw = math.degrees(math.atan2(v[1], v[0]))
    pitch = math.degrees(math.atan2(v[2], math.hypot(v[0], v[1])))
    return [0.0, -pitch, yaw]


def arrow_path(p0, target_fn, speed, t0, fps, n=None, radius=0.2, g=9.81, max_time=4.0, embed=0.4):
    """Arrow/projectile shot at time t0 (s) from p0, aimed (with lead + gravity compensation) at the moving
    target_fn(t) -> [x,y,z] (world, the target center at absolute time t), launch speed m/s.
    Hit = first time the tip comes within `radius` of the target center (sub-frame sampled). At the hit frame the
    tip is placed `embed`*radius inside the hit sphere. Orientation follows the velocity (local +X = flight dir;
    use arrow_parts(), whose origin is the tip).
    -> {"keys": per-frame track keys (hidden before t0), "hit": bool, "hit_t": t of the hit frame,
        "hit_frame": int, "dir": unit flight dir at hit}. To embed: add
        {"t0": res["hit_t"], "t1": None, "to": <target id>, "joint": <part>} to the arrow's "attach"."""
    p0 = np.asarray(p0, float)
    gv = np.array([0, 0, -g])
    T = float(np.linalg.norm(np.asarray(target_fn(t0)) - p0)) / speed
    for _ in range(8):
        P = np.asarray(target_fn(t0 + T), float)
        T = max(float(np.linalg.norm(P - p0)) / speed, 1e-3)
    v0 = (P - p0 - 0.5 * gv * T * T) / T
    pos = lambda tau: p0 + v0 * tau + 0.5 * gv * tau * tau  # noqa: E731
    vel = lambda tau: v0 + gv * tau  # noqa: E731
    f0 = math.ceil(t0 * fps - 1e-9)
    f_end = f0 + int(max_time * fps)
    if n is not None:
        f_end = min(f_end, n - 1)
    hit_t = None
    for f in range(f0, f_end):
        for s in range(8):
            ta = max(f / fps + s / (8 * fps), t0)
            if np.linalg.norm(pos(ta - t0) - np.asarray(target_fn(ta))) <= radius:
                hit_t = ta
                break
        if hit_t is not None:
            break
    keys = []
    if f0 > 0:
        keys.append({"t": 0.0, "pos": [float(x) for x in p0], "rot": dir_rot(v0), "visible": False})
    hit_frame = math.ceil(hit_t * fps - 1e-9) if hit_t is not None else None
    last = hit_frame if hit_frame is not None else f_end
    d = None
    for f in range(f0, last + 1):
        tau = max(f / fps - t0, 0.0)
        p, v = pos(tau), vel(tau)
        if f == hit_frame:
            d = v / np.linalg.norm(v)
            p = np.asarray(target_fn(f / fps), float) - d * radius * (1 - embed)
        keys.append({"t": f / fps, "pos": [float(x) for x in p], "rot": dir_rot(v), "visible": True})
    return {"keys": keys, "hit": hit_t is not None, "hit_frame": hit_frame,
            "hit_t": hit_frame / fps if hit_frame is not None else None,
            "dir": [float(x) for x in d] if d is not None else None}


def spring(series, omega, zeta=1.0, fps=24, x0=None, v0=None):
    """Damped follower of a per-frame target series (floats or vectors): x'' = w^2 (target - x) - 2 z w x'.
    omega in rad/s (higher = stiffer), zeta 1 = critical, < 1 overshoots (wobble). -> list like series."""
    arr = np.asarray(series, float)
    x = np.array(arr[0] if x0 is None else x0, float)
    v = np.zeros_like(x) if v0 is None else np.asarray(v0, float)
    out, sub = [], 8
    h = 1.0 / (fps * sub)
    for tgt in arr:
        for _ in range(sub):
            v = v + h * (omega * omega * (tgt - x) - 2 * zeta * omega * v)
            x = x + h * v
        out.append(x.tolist() if x.ndim else float(x))
    return out


def impulse_recoil(t_hit, dir, mag, omega=12.0, zeta=0.35):
    """-> f(t) giving the displacement (dir * signed amplitude) of a damped oscillation kicked at t_hit;
    peak = mag (meters, or degrees if you use it on angles), 0 before t_hit. Sum several for multiple hits."""
    d = np.asarray(dir, float)
    nrm = float(np.linalg.norm(d))
    d = d / nrm if nrm > 0 else d
    wd = omega * math.sqrt(max(1 - zeta * zeta, 1e-6))
    resp = lambda tau: math.exp(-zeta * omega * tau) * math.sin(wd * tau)  # noqa: E731
    peak = max(resp(k / 2000.0) for k in range(1, 4000))

    def f(t):
        if t < t_hit:
            return [0.0, 0.0, 0.0]
        a = mag * resp(t - t_hit) / peak
        return [float(x) for x in d * a]
    return f


def debris_burst(center, n, t0, speed, seed, fps=24, nframes=None, size=0.06, life=1.0, g=9.81, ground_z=0.0,
                 prefix="debris", category="effect", color=None, up=0.6, dir=None, spread=1.0):
    """n small tumbling chips launched from `center` at t0 (s) with ~`speed` m/s, ballistic, resting on ground_z,
    hidden before t0 and after t0+life. dir: optional bias direction. Deterministic for a given seed.
    -> list of entity dicts (compound single-box parts so they tumble about their center) to append to entities."""
    rnd = random.Random(seed)
    c = np.asarray(center, float)
    bias = np.asarray(dir, float) if dir is not None else np.zeros(3)
    f0 = math.ceil(t0 * fps - 1e-9)
    f1 = f0 + max(int(round(life * fps)), 1)
    if nframes is not None:
        f1 = min(f1, nframes - 1)
    ents = []
    for k in range(n):
        d = np.array([rnd.gauss(0, 1), rnd.gauss(0, 1), rnd.gauss(0, 1)]) * spread + np.array([0, 0, up]) + bias
        d = d / max(np.linalg.norm(d), 1e-9)
        v0 = d * speed * rnd.uniform(0.5, 1.0)
        w = [rnd.uniform(-720, 720) for _ in range(3)]
        s = [size * rnd.uniform(0.6, 1.4) for _ in range(3)]
        keys = []
        if f0 > 0:
            keys.append({"t": 0.0, "pos": [float(x) for x in c], "rot": [0, 0, 0], "visible": False})
        landed = None
        for f in range(f0, f1 + 1):
            tau = f / fps - t0
            if landed is None:
                p = np.asarray(ballistic(c, v0, max(tau, 0.0), g))
                if p[2] < ground_z + s[2] / 2 and tau > 0:
                    p[2] = ground_z + s[2] / 2
                    landed = (p, [wi * tau for wi in w])
                rot = [wi * max(tau, 0.0) for wi in w]
            if landed is not None:
                p, rot = landed
            keys.append({"t": f / fps, "pos": [float(x) for x in p], "rot": [float(r) for r in rot], "visible": True})
        keys.append({"t": (f1 + 1) / fps, "visible": False})
        e = {"id": f"{prefix}_{k}", "category": category,
             "parts": [{"name": "chip", "shape": "box", "size": s}], "track": keys}
        if color is not None:
            e["color"] = list(color)
        ents.append(e)
    return ents


def target_from_states(states, eid, part=None, fps=24):
    """-> f(t) = world position of entity `eid` (root, or a part/joint) from world.bake(spec) output,
    linearly interpolated between frames. Use it as arrow_path's target_fn."""
    def at(i):
        st = states[i]["entities"][eid]
        return np.asarray(st["parts"][part]["pos"] if part else st["pos"], float)

    def f(t):
        x = min(max(t * fps, 0.0), len(states) - 1.0)
        i = int(math.floor(x))
        j = min(i + 1, len(states) - 1)
        u = x - i
        return (at(i) * (1 - u) + at(j) * u).tolist()
    return f


# ---------------------------------------------------------------- birds
def _side_rot(rx, ry=0.0, rz=0.0):
    """Left-wing angles -> (left, right) mirrored."""
    return [rx, ry, rz], [-rx, ry, -rz]


def wing_flap(t, freq=3.0, amp=55.0, phase=0.0):
    """Flapping parts dict for preset "bird" at time t: inner wings sweep +-amp deg (with ~10 deg dihedral),
    outer wings lag behind, body bobs opposite the stroke. freq in Hz."""
    w = 2 * math.pi * freq * t + phase
    s, lag = math.sin(w), math.sin(w - 0.9)
    k = amp / 55.0
    out = {}
    il, ir = _side_rot(amp * s + 10, 6 * math.cos(w))
    ol, orr = _side_rot(0.55 * amp * lag - 4)
    out["wing_l_in"], out["wing_r_in"] = {"rot": il}, {"rot": ir}
    out["wing_l_out"], out["wing_r_out"] = {"rot": ol}, {"rot": orr}
    for j in range(1, 5):
        pl, pr = _side_rot(0.15 * amp * lag)
        out[f"prim_l_{j}"], out[f"prim_r_{j}"] = {"rot": pl}, {"rot": pr}
    out["tail"] = {"rot": [0, 4 * s * k, 0]}
    out["body"] = {"pos": [0, 0, -0.03 * k * s], "rot": [0, -3 * k * math.cos(w), 0]}
    return out


def _glide():
    out = {}
    il, ir = _side_rot(8)
    ol, orr = _side_rot(3)
    out["wing_l_in"], out["wing_r_in"] = {"rot": il}, {"rot": ir}
    out["wing_l_out"], out["wing_r_out"] = {"rot": ol}, {"rot": orr}
    for j in range(1, 6):
        out[f"tail_fan_{j}"] = {"rot": [0, 0, (j - 3) * 6]}
    return out


def _pain():
    out = {}
    il, ir = _side_rot(70, 0, 35)
    ol, orr = _side_rot(-65, 0, 20)
    out["wing_l_in"], out["wing_r_in"] = {"rot": il}, {"rot": ir}
    out["wing_l_out"], out["wing_r_out"] = {"rot": ol}, {"rot": orr}
    for j in range(1, 5):
        pl, pr = _side_rot(-20, 0, 15)
        out[f"prim_l_{j}"], out[f"prim_r_{j}"] = {"rot": pl}, {"rot": pr}
    out["neck"] = {"rot": [0, -30, 0]}
    out["head"] = {"rot": [0, -20, 0]}
    out["tail"] = {"rot": [0, -25, 0]}
    for j in range(1, 6):
        out[f"tail_fan_{j}"] = {"rot": [0, 0, (j - 3) * 10]}
    out["leg_l"] = {"rot": [0, -40, 0]}
    out["leg_r"] = {"rot": [0, -40, 0]}
    out["body"] = {"rot": [0, -15, 0]}
    return out


def _parts_mix(terms):
    """Weighted sum of parts dicts [(w, dict)] (rot/pos summed with weights; scale weighted around 1)."""
    out = {}
    for w, d in terms:
        for nm, v in d.items():
            o = out.setdefault(nm, {"rot": [0.0] * 3, "pos": [0.0] * 3})
            for f in ("rot", "pos"):
                if f in v:
                    o[f] = [a + w * b for a, b in zip(o[f], v[f])]
    return out


def bird_pose(t, flap=1.0, glide=0.0, pain=0.0, freq=3.0, amp=55.0):
    """Parts dict for preset "bird": mix of flapping (weight flap), gliding (glide) and a pain/recoil contraction
    (pain 0..1: wings snap up-and-back and fold, neck pulls back, tail flares, legs dangle). Weights are
    normalized so flap+glide <= 1; pain then blends that toward the contraction."""
    tot = flap + glide
    if tot > 1:
        flap, glide = flap / tot, glide / tot
    base = _parts_mix([(flap, wing_flap(t, freq, amp)), (glide, _glide())])
    return _parts_mix([(1 - pain, base), (pain, _pain())])


# ---------------------------------------------------------------- handy prop part sets
def arrow_parts(length=0.9, thick=0.022, color_shaft=(150, 110, 70), color_head=(90, 90, 100),
                color_fletch=(235, 235, 235)):
    """Arrow along local +X, origin AT THE TIP (so arrow_path positions the tip). Proxy-thick by default
    (shaft 2.2 cm) so it reads at 336x192; pass thick=0.01 for realism."""
    hl = 3.5 * thick
    return [
        {"name": "head", "shape": "cone", "size": [2.2 * thick, 2.2 * thick, hl], "pos": [-hl / 2, 0, 0],
         "rot": [0, 90, 0], "color": list(color_head)},
        {"name": "shaft", "shape": "cylinder", "size": [thick, thick, length - hl], "pos": [-hl - (length - hl) / 2, 0, 0],
         "rot": [0, 90, 0], "color": list(color_shaft)},
        {"name": "fletch_a", "shape": "box", "size": [0.14, 0.006, 3 * thick], "pos": [-length + 0.08, 0, 0],
         "color": list(color_fletch)},
        {"name": "fletch_b", "shape": "box", "size": [0.14, 3 * thick, 0.006], "pos": [-length + 0.08, 0, 0],
         "color": list(color_fletch)},
    ]


def sword_parts(blade=0.80, color_blade=(210, 215, 225), color_hilt=(70, 50, 35)):
    """One-handed sword, origin = grip center, blade along local +X, edge in the local XZ plane.
    Attach to a humanoid with {"to": <id>, "joint": "r_hand", "offset": [0,0,0], "rot": [0,0,0]}."""
    return [
        {"name": "grip", "shape": "cylinder", "size": [0.035, 0.035, 0.16], "pos": [-0.02, 0, 0], "rot": [0, 90, 0],
         "color": list(color_hilt)},
        {"name": "guard", "shape": "box", "size": [0.03, 0.05, 0.20], "pos": [0.07, 0, 0], "color": list(color_hilt)},
        {"name": "blade", "shape": "wedge", "size": [blade, 0.012, 0.05], "pos": [0.085 + blade / 2, 0, 0],
         "rot": [0, 0, 0], "color": list(color_blade)},
    ]
