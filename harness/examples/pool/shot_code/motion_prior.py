"""HOST-OWNED (rewritten by the harness; do not edit): HY-Motion reference curves for this take.

    from motion_prior import prior
    W = prior("W03_sweep")             # one per hard motion id listed in the MOTION PRIOR section
    W.t0, W.t1, W.card                  # its plan window and the reference card (rhythm, key poses, ...)
    pose = W.pose(t)                    # the reference pose at world time t ({joint: [rx, ry, rz]} degrees)
    pose = W.pose(t, start=2.3, tempo=1.3, amplitude=0.8)   # begin at 2.3 s, 30% faster, 20% smaller
    pose = W.blend(t, my_pose, 0.6, joints=("spine", "chest", "l_hip", "l_knee", "r_hip", "r_knee"))

    from motion_prior import perform        # the reference ON THE PLAN (needs proxy_scene.rig, i.e. inside make_spec.py)
    poses = perform(ents["P1"]["track"], ents["P1"]["height"], ["W03_sweep", ("W04_kick", {"tempo": 1.2})])
    for i, pose in poses.items():           # {track index: pose}; stance feet planted, no foot slide
        ents["P1"]["track"][i]["pose"] = pose
    perform(..., [("W04_kick", {"peak_at": 6.2})])   # its strongest burst lands on the 6.2 s impact beat
    perform(..., [("W04_kick", {"peak_at": 6.2, "peak_ref": 3.4})])   # the card event at 3.4 s lands on 6.2 s
    perform(..., [("W04_kick", {"mirror": True})])   # played left <-> right (the right-leg kick becomes left)

    from motion_prior import hold         # BODY FIRST: prop follows hand that swings it
    h = hold("staff", "P1", 6.0, None, hand="r_hand", grip=0.3, second_hand="l_hand", second_grip=0.85)
    ents["staff"].setdefault("attach", []).extend(h["attach"]); spec.setdefault("contacts", []).extend(h["contacts"])

For hand IK (replace edits on HARD segments), prefer a valid pole direction (prior elbow direction if the prior
bent > 20 deg, else up / forward-up) so the elbow bends correctly from the start. Elbows backwards, knees forward.
If an elbow still reverses (flexion < -10° after IK), the host will swivel it around the shoulder–wrist axis to
the nearest correct solution (same hand position & orientation, elbow no longer folds the wrong way).

tempo > 1 = faster (the reference is consumed tempo x real time), amplitude scales every angle about rest
(0 = rest, 1 = as generated), joints restricts which joints are taken. Outside the reference (before start /
after its end) the first / last frame is held. Between two reference frames and under `amplitude` a joint moves
in the ROTATION domain (quaternion slerp / power about rest), knees / elbows on their own bend axis, so a large or
fast rotation is not distorted by Euler-angle arithmetic. Plain Python, no deps.
"""
import json
import math
import os

_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "motion_prior")
_HINGE_OK = {"l_knee": 1, "r_knee": 1, "l_elbow": -1, "r_elbow": -1}


def _q_euler(e):
    """Blender XYZ Euler degrees (R = Rz Ry Rx) -> quaternion (w, x, y, z)."""
    x, y, z = (math.radians(float(v)) / 2 for v in e)
    cx, sx, cy, sy, cz, sz = math.cos(x), math.sin(x), math.cos(y), math.sin(y), math.cos(z), math.sin(z)
    return (cz * cy * cx + sz * sy * sx, cz * cy * sx - sz * sy * cx,
            cz * sy * cx + sz * cy * sx, sz * cy * cx - cz * sy * sx)


def _euler_q(q):
    w, x, y, z = q
    m20, m21, m22 = 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)
    m10, m00 = 2 * (x * y + w * z), 1 - 2 * (y * y + z * z)
    ry = math.asin(max(-1.0, min(1.0, -m20)))
    if abs(m20) < 0.99999:
        rx, rz = math.atan2(m21, m22), math.atan2(m10, m00)
    else:
        rx, rz = math.atan2(-2 * (y * z - w * x), 1 - 2 * (x * x + z * z)), 0.0
    return [math.degrees(rx), math.degrees(ry), math.degrees(rz)]


def _slerp(a, b, u):
    d = sum(p * q for p, q in zip(a, b))
    if d < 0:
        b, d = tuple(-v for v in b), -d
    if d > 0.9995:
        q = [p + u * (r - p) for p, r in zip(a, b)]
    else:
        th = math.acos(d)
        q = [(math.sin((1 - u) * th) * p + math.sin(u * th) * r) / math.sin(th) for p, r in zip(a, b)]
    n = math.sqrt(sum(v * v for v in q))
    return tuple(v / n for v in q)


def _qpow(q, k):
    """The rotation q scaled by k about rest (same axis, k x the angle)."""
    w, x, y, z = q if q[0] >= 0 else tuple(-v for v in q)
    s = math.sqrt(x * x + y * y + z * z)
    if s < 1e-12:
        return (1.0, 0.0, 0.0, 0.0)
    th = math.atan2(s, w) * k
    return (math.cos(th), x / s * math.sin(th), y / s * math.sin(th), z / s * math.sin(th))


def _qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return (w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2)


def _near(e, ref):
    """The Euler triple of the same rotation closest to ref (both XYZ solutions, components wrapped by 360)."""
    best = None
    for c in (e, [e[0] + 180.0, 180.0 - e[1], e[2] + 180.0]):
        c = [v + 360.0 * round((r - v) / 360.0) for v, r in zip(c, ref)]
        dist = sum(abs(v - r) for v, r in zip(c, ref))
        if best is None or dist < best[0]:
            best = (dist, c)
    return best[1]


class Prior:
    def __init__(self, motion_id):
        with open(os.path.join(_DIR, motion_id + ".json")) as fh:
            d = json.load(fh)
        self.motion_id, self.card = motion_id, d["card"]
        self.t0, self.t1, self.fps, self.frames = float(d["t0"]), float(d["t1"]), float(d["fps"]), d["frames"]
        self.contacts = d.get("contacts")
        self.frames_mirror, self.contacts_mirror = d.get("frames_mirror"), d.get("contacts_mirror")
        self.pad = d.get("pad")
        self.root_curve = d.get("root")       # [[forward, left, lift] m] per frame (clips of motion-prior-v2)
        self.duration = len(self.frames) / self.fps

    def _frames(self, mirror):
        if not mirror:
            return self.frames
        if not self.frames_mirror:
            raise ValueError(self.motion_id + ": no mirrored curve for mirror=True")
        return self.frames_mirror

    def _track(self, mirror, src_shift, key="frames", extend=False):
        """(samples, index of the window's first frame, lowest index, highest index) to read from. src_shift
        (s, card time) slides the window over the clip's padded material (card["src_shift_range_s"]); extend
        reads on past the window's ends into that material (a cross-fade: both sides keep moving)."""
        n = len(self.frames)
        s = float(src_shift or 0.0)
        pkey = key if key == "root" else key + ("_mirror" if mirror else "")
        if (abs(s) < 1e-9 and not extend) or not self.pad or (extend and self.pad.get(pkey) is None):
            seq = (self._frames(mirror) if key == "frames" else self.root_curve if key == "root"
                   else (self.contacts_mirror if mirror else self.contacts))
            return seq, 0.0, 0.0, n - 1.0
        seq = self.pad[pkey]
        k = self.pad["lead"] + s * self.fps
        if extend:
            return seq, k, 0.0, len(seq) - 1.0
        return seq, k, max(0.0, k), min(len(seq) - 1.0, k + n - 1.0)

    def pose(self, t, start=None, tempo=1.0, amplitude=1.0, joints=None, mirror=False, src_shift=0.0,
             extend=False, **_):
        frames, k0, lo, hi = self._track(mirror, src_shift, extend=extend)
        u = (t - (self.t0 if start is None else start)) * float(tempo)
        x = min(max(u * self.fps + k0, lo), hi)
        i = int(x)
        j, w = min(i + 1, len(frames) - 1), x - int(x)
        a, b = frames[i], frames[j]
        out = {}
        for k in (joints or a.keys()):
            if k not in a:
                continue
            v = [(a[k][n] * (1 - w) + b[k][n] * w) * float(amplitude) for n in range(3)]
            if k not in _HINGE_OK and (w > 1e-9 or abs(float(amplitude) - 1.0) > 1e-9):
                q = _slerp(_q_euler(a[k]), _q_euler(b[k]), w)
                if abs(float(amplitude) - 1.0) > 1e-9:
                    q = _qpow(q, float(amplitude))
                v = _near(_euler_q(q), v)
            if k in _HINGE_OK and v[1] * _HINGE_OK[k] < 0:
                v = [0.0, 0.0, 0.0]
            out[k] = v
        return out

    def contact(self, t, start=None, tempo=1.0, mirror=False, src_shift=0.0, extend=False, **_):
        """(left planted, right planted) in the reference at world time t, or None if not recorded."""
        cs, k0, lo, hi = self._track(mirror, src_shift, "contacts", extend=extend)
        if not cs:
            return None
        u = (t - (self.t0 if start is None else start)) * float(tempo)
        return tuple(cs[int(min(max(round(u * self.fps + k0), lo), hi))])

    def root(self, t, start=None, tempo=1.0, mirror=False, src_shift=0.0, **_):
        """The clip's OWN root at world time t: [forward, left, lift] metres - pelvis travel in the clip's start
        heading frame and how high its lowest body point is above the clip's floor (> 0 = off the ground, a
        jump's flight). None for a reference without a root curve. Mirror flips left."""
        rs, k0, lo, hi = self._track(False, src_shift, "root", extend=True)
        if not rs:
            return None
        u = (t - (self.t0 if start is None else start)) * float(tempo)
        x = min(max(u * self.fps + k0, lo), hi)
        i = int(x)
        j, w = min(i + 1, len(rs) - 1), x - int(x)
        r = [rs[i][n] * (1 - w) + rs[j][n] * w for n in range(3)]
        if mirror:
            r[1] = -r[1]
        return r

    def blend(self, t, own, weight, joints=None, **kw):
        ref = self.pose(t, joints=joints, **kw)
        out = {k: list(v) for k, v in own.items()}
        for k, v in ref.items():
            o = out.get(k, [0.0, 0.0, 0.0])
            out[k] = [o[n] * (1 - weight) + v[n] * weight for n in range(3)]
        return out


def prior(motion_id):
    return Prior(motion_id)


def main_peak(W):
    """World time (start = window start, tempo 1) of the reference's strongest burst, or None."""
    bursts = ((W.card or {}).get("rhythm") or {}).get("bursts") or []
    if not bursts:
        return None
    return float(max(bursts, key=lambda b: b.get("peak_speed_deg_s", 0.0))["peak_s"])


def resolve(W, kw):
    """kw with `peak_at` turned into `start`: the move is shifted so its reference moment `peak_ref` (card time,
    e.g. an event of the card's table; default the strongest burst) lands at peak_at (under the given tempo).
    Without peak_at the move starts at `start` (default: its window start)."""
    kw = dict(kw or {})
    peak_at = kw.pop("peak_at", None)
    peak_ref = kw.pop("peak_ref", None)
    tempo = float(kw.get("tempo", 1.0))
    if peak_at is not None:
        peak = main_peak(W) if peak_ref is None else float(peak_ref)
        if peak is not None:
            kw["start"] = float(peak_at) - (peak - W.t0) / tempo
    if kw.get("start") is None:
        kw["start"] = W.t0
    kw["start"] = float(kw["start"])
    return kw


def hold(prop, actor, t0, t1=None, hand="r_hand", grip=0.0, rot=(0.0, 0.0, 0.0), second_hand=None,
         second_grip=None, tol=0.03, after="hold"):
    """BODY FIRST: the held prop FOLLOWS the hand; it is never animated on its own while held.

    prop's own +X is its long axis (handle -> tip); `grip` / `second_grip` = metres along +X from the prop's
    origin where each palm sits. The prop rides the `hand` palm socket (rot [0,0,0] = prop +X along the hand's
    handle axis, as proxy_scene rig.aim_hand), so it swings exactly as the performed arm swings it. A two-hand grip puts
    the other palm on the same rigid prop with a contacts IK (it follows, it does not steer).
    -> {"attach": [...], "contacts": [...]}: extend the prop entity's "attach" and the scene's "contacts" with
    them (replace the plan's seeded carry entry for the same interval). Track keys inside [t0, t1) are ignored;
    KEEP the keys outside: where it rests before t0 and, with after="track", a key at the spot it is put down
    on after t1 (after="hold" freezes it at the release point - only when that point is a support)."""
    att = {"t0": float(t0), "t1": None if t1 is None else float(t1), "to": actor, "joint": hand,
           "offset": [-float(grip), 0.0, 0.0], "rot": [float(v) for v in rot], "after": after}
    contacts = []
    if second_hand:
        if second_grip is None:
            raise ValueError("hold(): second_hand needs second_grip (metres along the prop's +X)")
        contacts.append({"a": actor, "part_a": second_hand, "b": prop, "part_b": "root", "t0": float(t0),
                         "t1": None if t1 is None else float(t1), "mode": "ik",
                         "offset": [float(second_grip), 0.0, 0.0], "tol": float(tol)})
    return {"attach": [att], "contacts": contacts}


# ---------------------------------------------------------------- perform: reference on the plan's root
STANCE_DZ = 0.04          # a foot within 4 cm of the run's lowest ankle height is on the ground


def _runs(spans, gap):
    out = []
    for a, b in sorted(spans):
        if out and a - out[-1][1] <= gap:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def _segments(flags):
    out, i = [], 0
    while i < len(flags):
        j = i
        while j + 1 < len(flags) and flags[j + 1] == flags[i]:
            j += 1
        out.append((flags[i], i, j))
        i = j + 1
    return out


def _plant_feet(track, height, idx, poses, contacts=None):
    """Stance feet stay where they touched down (in the plan's world): the reference's legs came with HY's own
    root travel, the plan's root is different, so copying the angles would slide the feet. Swing feet follow the
    reference relative to the body, with the stance-to-stance offset spread linearly over the swing."""
    import numpy as np
    from proxy_scene import rig

    def fk(i, pose):
        r = track[i]
        return rig.fk(height, r["pos"], r.get("rot", r["yaw"]), pose)

    J = [fk(i, poses[i]) for i in idx]
    out = {i: dict(poses[i]) for i in idx}
    targets = {}
    for k_side, side in enumerate(("l", "r")):
        A = np.array([np.asarray(j[side + "_ankle"][0], float) for j in J])
        zmin = float(A[:, 2].min())
        if contacts and all(c is not None for c in contacts):
            flags = [bool(c[k_side]) for c in contacts]          # what the reference's foot did (HY world)
        else:
            flags = [bool(z <= zmin + STANCE_DZ) for z in A[:, 2]]
        segs = _segments(flags)
        err = np.zeros((len(idx), 2))
        locks = {}
        for k, (st, a, b) in enumerate(segs):
            if st:
                lock = A[a, :2]
                for f in range(a, b + 1):
                    err[f] = lock - A[f, :2]
                locks[k] = (err[a].copy(), err[b].copy())
        for k, (st, a, b) in enumerate(segs):
            if st:
                continue
            e0 = locks.get(k - 1, (None, None))[1]
            e1 = locks.get(k + 1, (None, None))[0]
            e0 = e1 if e0 is None else e0
            e1 = e0 if e1 is None else e1
            if e0 is None:
                continue
            for f in range(a, b + 1):
                w = (f - a + 1) / (b - a + 2)
                err[f] = e0 * (1 - w) + e1 * w
        targets[side] = [[float(A[f, 0] + err[f, 0]), float(A[f, 1] + err[f, 1]), float(A[f, 2])]
                         for f in range(len(idx))]
    for f, i in enumerate(idx):
        r, pose = track[i], out[i]
        for side in ("l", "r"):
            pose = rig.ik_two_bone(height, r["pos"], r.get("rot", r["yaw"]), pose, side + "_leg", targets[side][f])
        out[i] = {k: [float(x) for x in v] for k, v in pose.items()}
    return out


def _smooth(u):
    u = min(1.0, max(0.0, u))
    return u * u * (3.0 - 2.0 * u)


def _mix(a, b, u):
    """Pose a -> pose b at u (0..1) in the rotation domain (quaternion slerp; knees / elbows on their bend
    axis). A joint missing on one side counts as rest there."""
    out = {}
    for k in set(a) | set(b):
        p, q = a.get(k, [0.0, 0.0, 0.0]), b.get(k, [0.0, 0.0, 0.0])
        lin = [p[n] * (1 - u) + q[n] * u for n in range(3)]
        out[k] = lin if k in _HINGE_OK else _near(_euler_q(_slerp(_q_euler(p), _q_euler(q), u)), lin)
    return out


def _same_take(x, y):
    """Two consecutive moves read one continuous piece of the same generated clip (no cross-fade needed)."""
    (s0, _, W0, k0), (s1, _, W1, k1) = x, y
    g0 = ((W0.card or {}).get("provenance") or {}).get("group")
    g1 = ((W1.card or {}).get("provenance") or {}).get("group")

    def same(k, d):
        return abs(float(k0.get(k, d)) - float(k1.get(k, d))) < 1e-6

    return (g0 is not None and g0 == g1 and abs((s0 - W0.t0) - (s1 - W1.t0)) < 1e-6 and same("tempo", 1.0)
            and same("amplitude", 1.0) and same("src_shift", 0.0) and bool(k0.get("mirror")) == bool(k1.get("mirror")))


def perform(track, height, moves, feet="plan", ease=0.25, blend=0.0, smooth=False):
    """The reference performed on the plan: -> {track index: pose} (does not write the track).

    track: ir_plan.json entity["track"] rows ({"t", "pos", "yaw", ["pose"]}); height: the entity height.
    moves: motion ids or (motion_id, {start=, peak_at=, tempo=, amplitude=, joints=}) pairs. peak_at puts the
    move's strongest burst at that world time (the beat its impact must land on). Contiguous moves form one
    run; each frame takes the latest-starting move (a finished move holds its last pose until the next one).
    feet="plan": stance feet planted on the plan's root (no foot slide), swing feet as in the reference;
    feet=None: raw angles. A move's own knob feet="free" keeps its raw angles (a roll / flip: no stance foot).
    src_shift (s): play the clip's material that much later (+) / earlier (-) than this window's own frames.
    ease: seconds to blend in from / out to the row's own pose at each run's ends (per move: knobs ease_in /
    ease_out on the run's first / last move).
    blend: seconds of cross-fade, centred on the start of a move that does not continue the previous one's
    clip (another clip, or other timing knobs): both moves keep playing their clip's material through it (per
    move: knob blend; 0 = hard cut). smooth: smoothstep + rotation-domain easing (else linear Euler).
    """
    fps = 1.0 / max(track[1]["t"] - track[0]["t"], 1e-6) if len(track) > 1 else 24.0
    ws = []
    for m in moves:
        mid, kw = (m, {}) if isinstance(m, str) else (m[0], dict(m[1] or {}))
        W = prior(mid)
        kw = resolve(W, kw)
        start = kw["start"]
        ws.append((start, start + (W.t1 - W.t0) / float(kw.get("tempo", 1.0)), W, kw))
    ws.sort(key=lambda x: x[0])
    out = {}
    for a, b in _runs([(w[0], w[1]) for w in ws], 1.5 / fps):
        idx = [i for i, r in enumerate(track) if a - 1e-9 <= r["t"] < b - 1e-9]
        if not idx:
            continue
        run = [x for x in ws if x[0] < b - 1e-9 and x[1] > a + 1e-9] or ws[:1]
        fades = []                       # (boundary t, half width, previous move, next move)
        for x, y in zip(run, run[1:]):
            d = float(y[3].get("blend", blend) or 0.0)
            if d > 0 and x[1] >= y[0] - 1.5 / fps and not _same_take(x, y):
                fades.append((y[0], d / 2.0, x, y))
        poses, contacts, free = {}, [], []
        for i in idx:
            t = track[i]["t"]
            w = [x for x in ws if x[0] <= t + 1e-9 and x[0] < b] or ws[:1]
            _, _, W, kw = w[-1]
            fade = next((f for f in fades if abs(t - f[0]) < f[1]), None)
            if fade is None:
                poses[i] = W.pose(t, **kw)
                contacts.append(W.contact(t, **kw))
            else:
                tb, h, x, y = fade
                u = _smooth((t - (tb - h)) / (2 * h))
                poses[i] = _mix(x[2].pose(t, extend=True, **x[3]), y[2].pose(t, extend=True, **y[3]), u)
                ca, cb = x[2].contact(t, extend=True, **x[3]), y[2].contact(t, extend=True, **y[3])
                contacts.append(None if ca is None or cb is None else tuple(p and q for p, q in zip(ca, cb)))
                kw = y[3] if u >= 0.5 else x[3]
            free.append(kw.get("feet", "plan") == "free")
        if feet == "plan":
            for fr, a_, b_ in _segments(free):
                if not fr:
                    sub = idx[a_:b_ + 1]
                    poses.update(_plant_feet(track, height, sub, poses, contacts[a_:b_ + 1]))
        e_in = float(run[0][3].get("ease_in", ease))
        e_out = float(run[-1][3].get("ease_out", ease))
        for i in idx:
            t = track[i]["t"]
            wgt = max(0.0, min(1.0, (t - a) / e_in if e_in > 0 else 1.0, (b - t) / e_out if e_out > 0 else 1.0))
            if wgt < 1.0:
                own = track[i].get("pose") or {}
                if smooth:
                    pose = _mix({k: own.get(k, [0.0, 0.0, 0.0]) for k in poses[i]}, poses[i], _smooth(wgt))
                else:
                    pose = {k: [o * (1 - wgt) + v[n] * wgt for n, o in enumerate(own.get(k, [0.0, 0.0, 0.0]))]
                            for k, v in poses[i].items()}
                pose.update({k: list(v) for k, v in own.items() if k not in pose})
                poses[i] = pose
            out[i] = poses[i]
    return out


def adopt_root(track, moves, xy="fit", z=True, min_travel=0.3, deadband=0.03):
    """The reference's OWN root inside its windows, anchored on the plan (writes track rows' "pos"; -> number of
    rows changed; call it BEFORE perform(), whose stance feet plant on this root). Per move window:
    xy="fit": the clip's travel is rotated + scaled onto the plan's window start -> end, so the window still
    starts / ends where the plan has the person, but speeds up / slows / lunges / stops like the clip; when
    either travel is under min_travel the plan's path is kept plus the clip's sway; xy="plan": plan path kept.
    z=True: the clip's lift (its lowest body point above its floor, minus deadband) is added on the plan's
    ground line - a jump leaves the ground as high and as long as the clip does (the higher of that and the
    plan's own height wins). Moves are motion ids or (motion_id, knobs) pairs, the same as perform()'s."""
    n = 0
    for m in moves:
        mid, kw = (m, {}) if isinstance(m, str) else (m[0], dict(m[1] or {}))
        W = prior(mid)
        kw = resolve(W, kw)
        if not W.root_curve:
            continue
        start = kw["start"]
        end = start + (W.t1 - W.t0) / float(kw.get("tempo", 1.0))
        idx = [i for i, r in enumerate(track) if start - 1e-9 <= r["t"] < end - 1e-9]
        if len(idx) < 2:
            continue
        o = [W.root(track[i]["t"], **kw) for i in idx]
        base = [list(track[i]["pos"]) + [0.0] * (3 - len(track[i]["pos"])) for i in idx]
        p0, p1 = base[0], base[-1]
        h = math.radians(float(track[idx[0]].get("yaw", 0.0)))
        c, s = math.cos(h), math.sin(h)
        v = [((q[0] - o[0][0]) * c - (q[1] - o[0][1]) * s, (q[0] - o[0][0]) * s + (q[1] - o[0][1]) * c) for q in o]
        D, V = complex(p1[0] - p0[0], p1[1] - p0[1]), complex(*v[-1])
        fit = xy == "fit" and abs(D) >= min_travel and abs(V) >= min_travel
        for k, i in enumerate(idx):
            u = k / (len(idx) - 1)
            x, y, zz = base[k]
            if fit:
                w = complex(*v[k]) * (D / V)
                x, y = p0[0] + w.real, p0[1] + w.imag
            elif xy == "fit":
                x, y = x + v[k][0] - u * V.real, y + v[k][1] - u * V.imag
            if z:
                ground = p0[2] + (p1[2] - p0[2]) * u
                zz = max(zz, ground + max(0.0, o[k][2] - deadband))
            track[i]["pos"] = [x, y, zz]
            n += 1
    return n
