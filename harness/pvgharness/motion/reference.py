"""HY-Motion as a motion REFERENCE for the Coder (``[hy_motion].mode = "reference"``, the default).

A HY clip is prior knowledge about *how* a hard move is done - which limbs lead, in what rhythm, how hard,
how far the body travels - not a pose lock. The Coder writes the actual performance and adapts it to the case
(overall speed, force / extension, facing, how the hands sit on a prop). So this module never touches the
control IR (no ``pose_source`` / ``joint_mask``, no pose gate): it turns the selected clip into

  * a **reference card** per hard motion (rhythm bursts, range of motion per limb group, root travel, a few
    key poses in the rig's own Euler format), pasted into the Coder prompt; and
  * a **sampled curve** + a tiny pure-Python helper ``shot_code/motion_prior.py`` so a Coder can sample /
    retime / scale / blend the prior inside make_spec.py instead of hand-copying numbers.

Proxy precision is coarse by design: the selected clip supplies body motion and timing, and the Coder
adapts prop grip and interaction joints. The host recomposes trusted curves after make_spec.py so an accidental
whole-pose rewrite cannot silently discard the reference; reference similarity is never a pose lock.
"""
from __future__ import annotations

import copy
import json
import math
import re
import shutil
from pathlib import Path

import numpy as np

from .. import config

SCHEMA = "pvg-motion-reference/0.3"   # /0.2: pelvis tilt folded into hips + spine; /0.3: card.rig (humanoid_plus)
MODES = ("reference", "lock")
HARD_REJECT = ("joint_jump", "missing_output", "conversion_failed", "hy_")  # structural corruption only
GROUPS = {"torso": ("spine", "spine2", "chest", "neck", "head"),
          "left_arm": ("l_collar", "l_shoulder", "l_elbow", "l_wrist"),
          "right_arm": ("r_collar", "r_shoulder", "r_elbow", "r_wrist"),
          "left_leg": ("l_hip", "l_knee", "l_ankle", "l_toe"), "right_leg": ("r_hip", "r_knee", "r_ankle", "r_toe")}
LIMB_JOINTS = ("l_shoulder", "l_elbow", "r_shoulder", "r_elbow", "l_hip", "l_knee", "r_hip", "r_knee",
               "spine", "chest")
HINGE_OK = {"l_knee": 1, "r_knee": 1, "l_elbow": -1, "r_elbow": -1}    # valid sign of the local y bend (rig)
BURST_FRAC = 0.35          # a burst = speed >= 35% of the window's peak speed
BURST_MIN_S = 0.08
BURST_MERGE_S = 0.12
N_KEYPOSES = 5
KEYPOSE_SHOW_DEG = 8.0     # key-pose joints closer than this to rest are omitted from the prompt text
MAX_WINDOW_S = 12.0
MIN_GROUP_S = 1.5          # [hy_motion].group = "length" (old): consecutive moves joined until a group spans >= 1.5 s
MIN_GEN_S = 1.0            # HY is asked for >= 1 s; a shorter group is played back faster to fit its window
LOCO_AMPLITUDE = 0.85      # default amplitude of a liveliness (loco) reference: timing + weight, not a strut
PROMPT_VERSION = "hy-prompt/3"     # /2: professional technique wording, explicit limb / travel / ground;
                                   # /3: the writer also labels each move's strikes / kicks (expected_events)
REF_MAX_STEP_DEG = 120.0   # reference mode: only a near-flip per frame is a broken clip (lock mode keeps 30)
HELPER = "motion_prior.py"
# Why a "replace" edit may discard the reference (motion_prior_edits.json "basis"); all but contact_target cite
# the card's health ids / the Body Inspector in "diag" (test_motion_prior_rewrite_justified).
REPLACE_BASES = {"exaggerated": "the clip overdoes it (H2 limb speed / an over-wide swing)",
                 "non_biomechanical": "a joint a real body cannot do (H1, or the Body Inspector's finding)",
                 "semantic_mismatch": "the clip does another move than the plan (H3 jump, H4 technique, H5 direction)",
                 "contact_target": "the hand / foot must reach a prop or a person the bare clip does not know"}
KNOBS = ("tempo", "amplitude", "start", "peak_at", "peak_ref", "mirror", "src_shift", "feet",
         "blend", "ease_in", "ease_out")  # Coder's per-move knobs (the last three: perform() joins, v2)
PAD_S = 0.6                # each curve also carries this much of the clip before / after its window (src_shift)
FEET_MODES = ("plan", "free")
CURVES_DIR = "motion_prior"


def mode() -> str:
    m = str(config.setting("hy_motion", "mode", "reference", "PVG_HY_MOTION_MODE")).strip().lower()
    return m if m in MODES else "reference"


def rig_kind() -> str:
    """Skeleton the reference is converted to: "humanoid_pro" ([hy_motion].enable_rig_pro, default on — the drawn
    torso segments, shoulder pads and two-piece gripper of proxy_scene rig humanoid_pro), "humanoid_plus" (HY's 22 body
    joints one-to-one: spine2, collars, toes kept) or "humanoid" (the 17-joint fold). Only actors that carry a
    reference use it."""
    if config.setting("hy_motion", "enable_rig_pro", True, "PVG_ENABLE_RIG_PRO"):
        return "humanoid_pro"
    return "humanoid_plus" if config.setting("hy_motion", "rig_plus", True, "PVG_HY_RIG_PLUS") else "humanoid"


def seed_start() -> bool:
    """[hy_motion].seed_start (PVG_HY_SEED_START): the seed make_spec.py starts the hard moves from the reference."""
    return bool(config.setting("hy_motion", "seed_start", True, "PVG_HY_SEED_START"))


SEED_BLOCK = '''
# ---- motion prior (host seed, [hy_motion].seed_start): the hard moves START from the HY reference, performed
# on the plan's root (stance feet planted). Tune per move: {{"tempo": 1.2, "amplitude": 0.9, "start": 4.5}};
# then overwrite what the case needs (arms on a prop, chest toward a target) AFTER this block.
from motion_prior import perform

PRIOR_MOVES = {moves}
for _actor, _moves in PRIOR_MOVES.items():
    _e = ents[_actor]
    for _i, _pose in perform(_e["track"], _e.get("height", 1.75), _moves).items():
        _e["track"][_i]["pose"] = _pose
'''


SEED_BLOCK_V2 = '''
# ---- motion prior (host seed, motion-prior-v2): each technique chain is ONE generated clip; its cards share one
# timing (the clip's impact on the plan's beat). adopt_root() gives each window the clip's OWN root (travel speed,
# take-off / flight height) anchored on the plan's window ends - the plan is a suggestion: change it if it reads
# wrong. perform() plants the stance feet on that root; moves of different clips cross-fade (PERFORM_OPTS).
# Tune per move: {{"tempo": 1.2, "amplitude": 0.9, "start": 4.5, "ease_in": 0.4}}; overwrite what the case needs
# (arms on a prop, chest toward a target) AFTER this block, and write the joins to your own motion around it.
from motion_prior import adopt_root, perform

PRIOR_MOVES = {moves}
PERFORM_OPTS = {opts}
for _actor, _moves in PRIOR_MOVES.items():
    _e = ents[_actor]
{root}    for _i, _pose in perform(_e["track"], _e.get("height", 1.75), _moves, **PERFORM_OPTS).items():
        _e["track"][_i]["pose"] = _pose
'''


def seed_entry(p, text: str) -> str:
    """The IR seed make_spec.py with the PRIOR_MOVES block inserted before the expressive layer."""
    moves = {}
    host = host_knobs(load_cards(p))
    for c in sorted(load_cards(p), key=lambda c: c["interval_s"][0]):
        moves.setdefault(c["actor_id"], []).append(
            (c["motion_id"], {"tempo": 1.0, "amplitude": 1.0, **host[c["motion_id"]]}))
    if not moves:
        return text
    body = "{\n" + "".join(f"    {a!r}: [\n" + "".join(f"        ({m!r}, {kw!r}),\n" for m, kw in ms) + "    ],\n"
                           for a, ms in moves.items()) + "}"
    mark = "# ---- expressive layer"
    i = text.find(mark)
    if i < 0:
        return text
    if config.motion_prior_v2() or perform_opts() or seed_root():
        block = SEED_BLOCK_V2.format(moves=body, opts=repr(perform_opts()),
                                     root="    adopt_root(_e[\"track\"], _moves)\n" if seed_root() else "")
    else:
        block = SEED_BLOCK.format(moves=body)
    return text[:i] + block.lstrip("\n") + "\n" + text[i:]


def ref_dir(p) -> Path:
    return p.ir_dir / "hy_motion" / "reference"


def index_path(p) -> Path:
    return p.ir_dir / "hy_motion" / "reference.json"


# --------------------------------------------------------------------------- card
def _hinge_y(R) -> float:
    from .knobs import _log

    return math.degrees(float(_log(R)[1]))


def _euler(joint, R) -> list:
    from .smplh import mat_euler

    if joint in HINGE_OK:              # a 1-dof bend, read on its own axis (Euler y saturates at 90 deg)
        return [0.0, _hinge_y(R), 0.0]
    return mat_euler(R)


def _project_hinges(pose: dict) -> int:
    n = 0
    for j, ok in HINGE_OK.items():
        if j in pose and pose[j][1] * ok < 0:
            pose[j] = [0.0, 0.0, 0.0]
            n += 1
    return n


def _ang(a, b) -> float:
    return float(sum(abs(x - y) for x, y in zip(a, b)))


def _bursts(times, speed, fps):
    peak = float(speed.max()) if len(speed) else 0.0
    if peak <= 1e-6:
        return [], peak
    on = speed >= BURST_FRAC * peak
    runs, i = [], 0
    while i < len(on):
        if on[i]:
            j = i
            while j + 1 < len(on) and on[j + 1]:
                j += 1
            runs.append([i, j])
            i = j + 1
        else:
            i += 1
    merged = []
    for r in runs:
        if merged and (r[0] - merged[-1][1]) / fps <= BURST_MERGE_S:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    return [r for r in merged if (r[1] - r[0] + 1) / fps >= BURST_MIN_S], peak


FOLD_JOINTS = ("l_hip", "r_hip", "spine")


CONTACT_DZ = 0.05         # a foot within 5 cm of its lowest height in HY's own world is planted (HY skates its
                          # feet - 0.4-0.7 m/s in a lunge - so speed is no contact cue; locking also removes it)


def _rig():
    from proxy_scene import rig

    return rig


def _heading(source, src) -> np.ndarray:
    """Robust pelvis heading (deg) of the clip at clip times ``src``: smplh.heading_track over the whole clip
    (so a roll / dive keeps the heading of the upright frames around it), interpolated to ``src``."""
    from .smplh import heading_track

    H = getattr(source, "_heading_cache", None)
    if H is None:
        H = heading_track(source.root_rot)
        try:
            source._heading_cache = H
        except AttributeError:
            pass
    return np.interp(np.asarray(src, float), source.t_src, H)


def _contacts(source, src, frames, src_fps):
    """[[left planted, right planted]] per curve frame, measured in HY's own world (its pelvis travel + heading,
    the folded pose): what the clip's feet did, independent of the plan's root. None without proxy_scene.rig."""
    try:
        rig = _rig()
    except ImportError:
        return None
    src = np.asarray(src, float)
    pos = np.stack([np.interp(src, source.t_src, source.root_pos[:, k]) for k in range(3)], 1)
    yaws = [float(y) for y in _heading(source, src)]
    A = np.array([[rig.fk(1.75, pos[i].tolist(), yaws[i], frames[i], plant=False)[s + "_ankle"][0]
                   for s in ("l", "r")] for i in range(len(frames))])
    out = []
    for k in range(2):
        z = A[:, k, 2]
        out.append(z <= z.min() + CONTACT_DZ)
    return [[bool(out[0][i]), bool(out[1][i])] for i in range(len(frames))]


ROOT_GRID_FPS = 30.0


def _low_track(source):
    """(clip times, lowest body point z) over the whole clip at ROOT_GRID_FPS, measured in HY's own world (FK of
    the folded pose on its pelvis travel + heading); cached on the source. None without proxy_scene.rig."""
    cached = getattr(source, "_low_cache", None)
    if cached is not None:
        return cached
    try:
        rig = _rig()
    except ImportError:
        return None
    grid = np.arange(0.0, source.avail_s + 1e-9, 1.0 / ROOT_GRID_FPS)
    if len(grid) < 2:
        return None
    _, frames, _, _ = _pose_frames(source, grid)
    pos = np.stack([np.interp(grid, source.t_src, source.root_pos[:, k]) for k in range(3)], 1)
    yaw = _heading(source, grid)
    low = np.array([min(v[0][2] for v in rig.fk(1.75, pos[i].tolist(), float(yaw[i]), frames[i], plant=False).values())
                    for i in range(len(grid))])
    out = (grid, low)
    try:
        source._low_cache = out
    except AttributeError:
        pass
    return out


def _root_curve(source, src):
    """[[forward, left, lift] per clip time in src] (m): the clip's pelvis travel in the clip's START heading frame
    (x forward, y left; as generated - Prior.root flips left for mirror) and how high its lowest body point is
    above the clip's floor (its lowest point over the whole clip; 0 = on the ground, > 0 = a flight). None
    without proxy_scene.rig."""
    lt = _low_track(source)
    if lt is None:
        return None
    grid, low = lt
    src = np.clip(np.asarray(src, float), 0.0, source.avail_s)
    pos = np.stack([np.interp(src, source.t_src, source.root_pos[:, k]) for k in range(3)], 1)
    o = np.array([np.interp(0.0, source.t_src, source.root_pos[:, k]) for k in range(2)])
    h0 = math.radians(float(_heading(source, [0.0])[0]))
    d = pos[:, :2] - o
    fwd = d[:, 0] * math.cos(h0) + d[:, 1] * math.sin(h0)
    left = -d[:, 0] * math.sin(h0) + d[:, 1] * math.cos(h0)
    lift = np.maximum(0.0, np.interp(src, grid, low) - float(low.min()))
    return [[round(float(a), 3), round(float(b), 3), round(float(c), 3)] for a, b, c in zip(fwd, left, lift)]


def _pelvis_tilt(source, src):
    """Per sample: R_yaw(heading)^T @ R_pelvis - the pelvis rotation without its heading (slerped). The heading is
    the robust clip heading (_heading), so a roll / flip keeps its real pitch instead of a spurious yaw."""
    from .smplh import slerp_mats, yaw_matrix

    R = slerp_mats(source.root_rot, np.asarray(src, float), source.t_src)
    return np.asarray([yaw_matrix(h).T @ m for h, m in zip(_heading(source, src), R)])


_MIRROR = np.diag([1.0, -1.0, 1.0])


def _partner(j: str) -> str:
    return ("r_" + j[2:]) if j.startswith("l_") else ("l_" + j[2:]) if j.startswith("r_") else j


def _pose_frames(source, src, mirror: bool = False):
    """-> (joints, [pose per sample], hinge-projected count, folded pelvis tilt deg per sample) at clip times src.
    The plan owns the root (position + yaw only), so HY's pelvis tilt / roll would be lost - and a side kick or a
    deep lean lives in it (side kick: 76 deg pelvis tilt, ankle 1.86 m with it, 0.63 m without). Fold the non-yaw
    part of the pelvis into its children (hips, spine): same world orientation of legs and torso.
    mirror: the clip reflected left <-> right (a right-leg kick becomes a left-leg kick): M R M on every local
    rotation with the l_ / r_ joints swapped (the Coder's ``mirror`` knob plays this variant)."""
    from .smplh import tables

    LOCAL_JOINTS = tables(getattr(source, "kind", "humanoid"))[3]
    src = np.asarray(src, float)
    joints = [j for j in LOCAL_JOINTS if j in source.rot and (not mirror or _partner(j) in source.rot)]
    if mirror:
        mats = {j: np.einsum("ij,njk,kl->nil", _MIRROR, source.local(_partner(j), src), _MIRROR) for j in joints}
    else:
        mats = {j: source.local(j, src) for j in joints}
    tilt = _pelvis_tilt(source, src)
    tilt_deg = [math.degrees(math.acos(max(-1.0, min(1.0, float(T[2, 2]))))) for T in tilt]
    if mirror:
        tilt = np.einsum("ij,njk,kl->nil", _MIRROR, tilt, _MIRROR)
    for j in FOLD_JOINTS:
        if j in mats:
            mats[j] = np.einsum("nij,njk->nik", tilt, mats[j])
    frames, projected = [], 0
    for i in range(len(src)):
        pose = {j: _euler(j, mats[j][i]) for j in joints}
        projected += _project_hinges(pose)
        frames.append({j: [round(v, 1) for v in pose[j]] for j in joints})
    return joints, frames, projected, tilt_deg


AIR_DZ = 0.12             # every body point this far above the clip's floor ...
AIR_LIFT_M = 0.15         # ... with the pelvis this far above its standing height ...
AIR_MIN_S = 0.2           # ... for at least this long = airborne (a run's flight phase / a roll's feet-up are not)
KICK_ANKLE_M = 0.7        # an ankle this high above the floor, ahead of the pelvis = a kick (a sprint knee drive < 0.6)
STRIKE_WRIST_MS = 6.5     # wrist speed relative to the pelvis = an arm strike event (sprint arm swing stays < 6)
# H2 "exaggerated": hand / foot speed relative to the pelvis beyond what the window's class does naturally.
# Professional techniques are fast (a football kick's foot passes 20 m/s): only clearly implausible speeds count.
LIMB_FAST_MS = {"loco": {"arm": 6.5, "leg": 12.0}, "technique": {"arm": 16.0, "leg": 28.0}}
LOCO_BOUND_M = 0.4        # a loco window's flight phase lifting the pelvis less than this is a bounding stride
SEVERE_AMP = 0.7          # mild = amplitude 0.7 brings it back under the limit; severe = it does not
AIRBORNE_RX = re.compile(r"jump|leap|hop|flying|airborne|vault|flip|somersault|dive|bound|take[- ]?off|ballistic|"
                         r"跳|腾空|飞踢|空翻|跃|扑|起跳", re.I)
INVERT_DZ = 0.05          # the legs (mean of knees + ankles) this far above the head = upside down (roll / flip)
INVERT_MIN_S = 0.08


def _root_lift(motion: dict) -> float:
    """Height (m) the plan's root path rises above the lower of its end points (a ballistic arc), 0 if none."""
    try:
        z = [float(k["value"][2]) for k in motion["root_path"]["keys"]]
    except (KeyError, IndexError, TypeError, ValueError):
        return 0.0
    return max(0.0, max(z) - min(z[0], z[-1])) if z else 0.0


def plan_airborne(motion: dict, seg: dict | None = None) -> bool:
    """Does the PLAN want this move off the ground (jump / flying kick / vault / flip / dive)? The plan's root
    arc decides first (a root rising > AIR_LIFT_M is a jump whatever the action is called); the words second."""
    cues = (seg or {}).get("cues") or []
    if any("airborne" in str(c) for c in cues) or _root_lift(motion) > AIR_LIFT_M:
        return True
    return bool(AIRBORNE_RX.search(f"{motion.get('action') or ''} {motion.get('intent') or ''}"))


def clip_profile(source, fps: float = 30.0) -> dict | None:
    """What the WHOLE HY clip does, measured in HY's own world (its pelvis travel + robust heading + folded pose):
    airborne spans, high-leg (kick) and fast-arm (strike) events, the fastest hand / foot. Clip seconds. None
    without proxy_scene.rig. Used for seed selection, the card's event table and its health diagnostics."""
    try:
        rig = _rig()
    except ImportError:
        return None
    src = np.arange(0.0, source.avail_s + 1e-9, 1.0 / fps)
    if len(src) < 3:
        return None
    _, frames, _, _ = _pose_frames(source, src)
    pos = np.stack([np.interp(src, source.t_src, source.root_pos[:, k]) for k in range(3)], 1)
    yaw = _heading(source, src)
    J = [rig.fk(1.75, pos[i].tolist(), float(yaw[i]), frames[i], plant=False) for i in range(len(src))]
    P = {k: np.array([j[k][0] for j in J]) for k in ("pelvis", "l_ankle", "r_ankle", "l_wrist", "r_wrist",
                                                      "l_knee", "r_knee", "head")}
    legs = (P["l_knee"][:, 2] + P["r_knee"][:, 2] + P["l_ankle"][:, 2] + P["r_ankle"][:, 2]) / 4.0
    low = np.array([min(v[0][2] for v in j.values()) for j in J])         # lowest body point per frame
    floor = float(min(P["l_ankle"][:, 2].min(), P["r_ankle"][:, 2].min(), low.min()))
    up = P["pelvis"][:, 2]
    feet = (P["l_ankle"][:, 2] <= floor + AIR_DZ) | (P["r_ankle"][:, 2] <= floor + AIR_DZ)
    stand = float(np.percentile(up[feet], 75)) if feet.any() else float(np.median(up))
    off = (low > floor + AIR_DZ) & (up > stand + AIR_LIFT_M)
    events, air = [], []
    i = 0
    while i < len(src):                                    # airborne spans
        if off[i]:
            j = i
            while j + 1 < len(src) and off[j + 1]:
                j += 1
            if (j - i + 1) / fps >= AIR_MIN_S:
                air.append([round(float(src[i]), 3), round(float(src[j]), 3)])
                events.append({"t": round(float(src[i]), 3), "t1": round(float(src[j]), 3), "limb": "body",
                               "kind": "airborne",
                               "lift_m": round(float(up[i:j + 1].max() - stand), 2)})
            i = j + 1
        else:
            i += 1
    inv = legs - P["head"][:, 2]
    for a, b in _spans(inv > INVERT_DZ):                   # upside down: a roll / flip / handstand
        if (b - a + 1) / fps >= INVERT_MIN_S:
            k = a + int(np.argmax(inv[a:b + 1]))
            events.append({"t": round(float(src[k]), 3), "t_begin": round(float(src[a]), 3),
                           "t1": round(float(src[b]), 3), "limb": "body", "kind": "inversion",
                           "legs_over_head_m": round(float(inv[k]), 2)})
    fw = np.stack([np.cos(np.radians(yaw)), np.sin(np.radians(yaw))], 1)
    vel_rel = {}
    for side in ("l", "r"):
        a = P[f"{side}_ankle"]
        h = a[:, 2] - floor
        ahead = ((a[:, :2] - P["pelvis"][:, :2]) * fw).sum(1)
        cand = [k for k in range(1, len(src) - 1) if h[k] >= KICK_ANKLE_M and ahead[k] > 0.15
                and h[k] >= h[k - 1] and h[k] >= h[k + 1]]
        for k in _sparse(cand, h, fps):
            events.append({"t": round(float(src[k]), 3), "limb": f"{side}_leg", "kind": "kick",
                           "height_m": round(float(h[k]), 2)})
        for limb, key in ((f"{side}_leg", f"{side}_ankle"), (f"{side}_arm", f"{side}_wrist")):
            v = np.gradient(P[key] - P["pelvis"], 1.0 / fps, axis=0)
            vel_rel[limb] = np.linalg.norm(v, axis=1)
        w = vel_rel[f"{side}_arm"]
        cand = [k for k in range(1, len(src) - 1) if w[k] >= STRIKE_WRIST_MS and w[k] >= w[k - 1] and w[k] >= w[k + 1]]
        for k in _sparse(cand, w, fps):
            events.append({"t": round(float(src[k]), 3), "limb": f"{side}_arm", "kind": "strike",
                           "speed_ms": round(float(w[k]), 1)})
    events.sort(key=lambda e: e["t"])
    return {"src_fps": fps, "t": src, "airborne_s": [a for a in air], "events": events,
            "standing_pelvis_z": round(stand, 3), "pelvis_lift": up - stand,
            "limb_speed": {k: v for k, v in vel_rel.items()}}


def _spans(flags):
    """[(first, last)] index runs where flags is true."""
    out, i, n = [], 0, len(flags)
    while i < n:
        if flags[i]:
            j = i
            while j + 1 < n and flags[j + 1]:
                j += 1
            out.append((i, j))
            i = j + 1
        else:
            i += 1
    return out


def _sparse(cand, val, fps, gap_s=0.25):
    """Strongest local maxima at least gap_s apart."""
    out = []
    for k in sorted(cand, key=lambda k: -val[k]):
        if all(abs(k - o) / fps >= gap_s for o in out):
            out.append(k)
    return sorted(out)


_NEG_RX = re.compile(r"\b(no|not|never|without|avoid)\b|不|没|无|别", re.I)
_KICK_RX = re.compile(r"\bkick(s|ing)?\b|踢|射门|\bvolley|\bpunt", re.I)
_LEG_SWING_RX = re.compile(r"(leg|foot|instep|heel|shin|腿|脚).{0,40}(swings? (through|forward)|whip|snap|thrust|"
                           r"strikes?\b|抽|甩)|(\bwhip|\bsnap|\bstrikes?\b|抽|甩).{0,40}(leg|foot|instep|heel|shin|腿|脚)",
                           re.I)
_ARM_RX = re.compile(r"\bpunch|\bjab|(left|right|lead|rear|body|hand)[- ]hook\b|\bhook (punch|to)\b|uppercut|"
                     r"(left|right|rear|straight|hand)[- ]cross\b|\bstrikes?\b|\bchop|\bslam|\bthrust|\bstab\b|"
                     r"拳|击打|劈|砍|刺|戳", re.I)
# A clause that only mentions a technique (the kicker, the kick line, after the kick, a follow-through, a swim's
# flutter kick) or describes firing / aiming a weapon is not one: the window performs no kick / strike there.
_MENTION_RX = re.compile(r"kicker|kick line|kick pass|(after|post)[- ]?(the )?kick|follow(s|ing)?[- ]through|flutter|"
                         r"wind[- ]?up|(under|dodg|duck|avoid|block|parr)\w*.{0,30}(kick|strike|punch|hook)|"
                         r"\b(the|his|her|their|\w+'s) (kick|punch|strike|hook|jab)\b", re.I)
_FIRE_RX = re.compile(r"\bfir(e|es|ing)\b|recoil|trigger|\bgun|pistol|rifle|开火|开枪|射击|枪|后坐|扳机", re.I)
_SIDE_LIMB_RX = re.compile(r"(right|left|右|左)\s*-?\s*(leg|foot|instep|knee|fist|hand|arm|elbow|wrist|hook|"
                           r"jab|cross|kick|腿|脚|膝|拳|手|臂|肘|腕)", re.I)
_INVERT_RX = re.compile(r"(forward|backward|front|back|shoulder|dive|diving|parkour|combat|judo|tuck(ed)?)[- _]roll|"
                        r"\broll(s|ing|ed)? (forward|backward|over)\b|^\s*(forward_?|backward_?)?roll\b|somersault|"
                        r"\bflips?\b|cartwheel|handspring|handstand|翻滚|滚翻|空翻|侧手翻|倒立", re.I)
EVENT_KINDS = ("kick", "strike", "inversion")
EVENT_LIMBS = ("l_leg", "r_leg", "l_arm", "r_arm")


def expected_events(motion: dict) -> list:
    """Technique events the PLAN asks for in this window: [{"kind": "kick" | "strike", "limb": "r_leg" | "l_arm" |
    ... | None}] (None = side not stated). Only a technique (hard) window expects events; a walk / step / retreat
    (loco) window expects none. The HY prompt writer labels them (``motion["expected_events"]``, agentic: it reads
    the move like a coach); without it a conservative reading of action + intent stands in."""
    if motion.get("prior_class") == "loco":
        return []
    if isinstance(motion.get("expected_events"), list):
        out = [dict(e) for e in motion["expected_events"]]
        # the writer labels kicks / strikes; a roll / flip (body upside down) is read from the plan's words
        return out + [e for e in _text_events(motion) if e["kind"] == "inversion" and e not in out]
    return _text_events(motion)


def _text_events(motion: dict) -> list:
    text = f"{motion.get('action') or ''}. {motion.get('intent') or ''}"
    firing = bool(_FIRE_RX.search(text))           # a gun's recoil "jab" is not an arm strike
    out = []
    for cl in re.split(r"[,;:，；：。]|\.(?!\d)|\bthen\b|然后|随后", text):
        if not cl.strip() or _NEG_RX.search(cl) or _MENTION_RX.search(cl):
            continue
        if _INVERT_RX.search(cl):
            e = {"kind": "inversion", "limb": None}
            if e not in out:
                out.append(e)
            continue
        kind = "kick" if (_KICK_RX.search(cl) or _LEG_SWING_RX.search(cl)) else "strike" if _ARM_RX.search(cl) else None
        if kind is None or (kind == "strike" and firing):
            continue
        m = _SIDE_LIMB_RX.search(cl)
        word = (m.group(1) if m else next((w for w in ("right", "left", "右", "左") if w in cl.lower()), None))
        side = None if word is None else ("r" if word.lower() in ("right", "右") else "l")
        e = {"kind": kind, "limb": f"{side}_{'leg' if kind == 'kick' else 'arm'}" if side else None}
        if e not in out:
            out.append(e)
    # "kick" in the action + "right-leg kick" in the intent are one kick, the right one
    sided = {e["kind"] for e in out if e["limb"]}
    return [e for e in out if e["limb"] or e["kind"] not in sided]


def mirror_profile(profile: dict | None) -> dict | None:
    """The clip profile with left <-> right swapped (events' limbs, limb speeds)."""
    if profile is None:
        return None
    sw = lambda limb: _partner(limb) if isinstance(limb, str) else limb      # noqa: E731
    return {**profile, "events": [{**e, "limb": sw(e["limb"])} for e in profile["events"]],
            "limb_speed": {sw(k): v for k, v in profile["limb_speed"].items()}, "mirrored": True}


def _match(evs, exp) -> bool:
    return any(e["kind"] == exp["kind"] and (exp["limb"] is None or e["limb"] == exp["limb"]) for e in evs)


def semantic(profile: dict | None, ms: list) -> dict:
    """Does the clip do what the plan's windows ask? -> {"ok", "mirror", "airborne_vs_grounded", "missing": [..]}.
    A clip doing the requested technique with the other side is usable MIRRORED (host-applied, exact)."""
    if profile is None:
        return {"ok": True, "mirror": False, "airborne_vs_grounded": False, "missing": [], "unmeasured": True}
    grounded = not any(m.get("plan_airborne") for m in ms)
    lift = max((e.get("lift_m", 0) for e in profile["events"] if e["kind"] == "airborne"), default=0.0)
    # a run's bounding stride (a loco-only group lifting < LOCO_BOUND_M) is liveliness, not a jump
    loco = all(m.get("prior_class") == "loco" for m in ms)
    air = bool(grounded and profile["airborne_s"] and not (loco and lift < LOCO_BOUND_M))
    exp = [e for m in ms for e in expected_events(m)]
    evs = [e for e in profile["events"] if e["kind"] in EVENT_KINDS]
    plain = [x for x in exp if not _match(evs, x)]
    flipped = [x for x in exp if not _match(mirror_profile(profile)["events"], x)]
    mirror = bool(exp) and len(flipped) < len(plain)
    missing = flipped if mirror else plain
    return {"ok": not air and not missing, "mirror": mirror, "airborne_vs_grounded": air,
            "missing": [f"{x['limb'] or 'any'} {x['kind']}" for x in missing], "airborne_lift_m": lift}


def group_events(profile: dict | None, g0: float, rate: float, ms: list) -> list:
    """Clip events -> world time at the default knobs (the clip stretched linearly over the group window: the
    card's own timeline, start = window start, tempo 1) + the window (motion_id) each falls in."""
    if not profile:
        return []
    out = []
    for e in profile["events"]:
        w = g0 + e["t"] / rate
        mid = next((m["id"] for m in ms if m["interval"][0] - 1e-6 <= w < m["interval"][1] + 1e-6), None)
        if mid is None:
            continue
        r = {**{k: v for k, v in e.items() if k not in ("t", "t1", "t_begin")}, "t": round(w, 2), "motion_id": mid}
        for k in ("t1", "t_begin"):
            if k in e:
                r[k] = round(g0 + e[k] / rate, 2)
        out.append(r)
    return out


ALIGN_MIN_TRAVEL_M = 0.3      # below this either side "stays in place": no travel direction to compare
ALIGN_TOL_DEG = 30.0          # travel-vs-facing residual above this = H5


def _wrap(d: float) -> float:
    return (d + 180.0) % 360.0 - 180.0


def plan_travel(motion: dict):
    """(metres, travel direction relative to the plan's facing, deg) of a planned window, or None."""
    try:
        rp = motion["root_path"]["keys"]
        ro = motion["root_orientation"]["keys"]
        d = np.array(rp[-1]["value"][:2], float) - np.array(rp[0]["value"][:2], float)
        yaw = float(np.degrees(np.unwrap(np.radians([float(k["value"]) for k in ro]))).mean())
    except (KeyError, IndexError, TypeError, ValueError):
        return None
    dist = float(np.linalg.norm(d))
    return dist, (_wrap(math.degrees(math.atan2(d[1], d[0])) - yaw) if dist > 1e-6 else 0.0)


def clip_travel(source, c0: float, c1: float, mirror: bool = False):
    """(metres, travel direction relative to the clip's own facing, deg) over clip seconds [c0, c1]."""
    c = np.clip(np.array([c0, c1], float), 0.0, source.avail_s)
    pos = np.stack([np.interp(c, source.t_src, source.root_pos[:, k]) for k in range(2)], 1)
    d = pos[1] - pos[0]
    hs = _heading(source, np.linspace(c[0], c[1], 9))
    dist = float(np.linalg.norm(d))
    rel = _wrap(math.degrees(math.atan2(d[1], d[0])) - float(np.mean(hs))) if dist > 1e-6 else 0.0
    return dist, (-rel if mirror else rel)


def alignment(source, motion: dict, src0: float, rate: float, mirror: bool) -> dict:
    """MEASUREMENT for the Coder (nothing is applied): the clip's travel direction relative to its own facing vs
    the plan's (root path relative to root yaw) over one window, for the default orientation (``mirror``) and the
    other one. residual_deg = how many degrees the Coder would add to the root yaw in this window for the body to
    travel the way the plan's root moves (or the move may be fine as it is: a sidestep, a backward roll)."""
    t0, t1 = float(motion["interval"][0]), float(motion["interval"][1])
    c0, c1 = src0, src0 + (t1 - t0) * rate
    pl = plan_travel(motion)
    cl = clip_travel(source, c0, c1, mirror)
    out = {"mirror": bool(mirror), "clip_travel_m": round(cl[0], 2), "clip_travel_rel_deg": round(cl[1])}
    if pl is None or pl[0] < ALIGN_MIN_TRAVEL_M or cl[0] < ALIGN_MIN_TRAVEL_M:
        out.update(status="n/a (stays in place)", residual_deg=0.0,
                   plan_travel_m=None if pl is None else round(pl[0], 2))
        return out
    other = clip_travel(source, c0, c1, not mirror)
    out.update(status="compared", plan_travel_m=round(pl[0], 2), plan_travel_rel_deg=round(pl[1]),
               residual_deg=round(_wrap(pl[1] - cl[1])), residual_other_mirror_deg=round(_wrap(pl[1] - other[1])))
    return out


def shown_events(events: list, kinds) -> list:
    """The events a card lists: airborne spans, kicks (a raised leg is distinctive), arm strikes only when the
    generated clip was asked for one (a sprint's arm pump / a roll's hand plant passes the strike speed too)."""
    return [e for e in events if e["kind"] in ("airborne", "kick", "inversion") or e["kind"] in set(kinds)]


def card_health(card: dict, motion: dict, profile: dict | None, events: list, g0: float, rate: float,
                airborne_plan: bool, alignment_: dict | None = None, group_kinds=()) -> list:
    """Host diagnostics a Coder's replace must cite (stable ids <motion_id>:H<n>):
    H1 joint out of range (hinges the clip bent the wrong way), H2 exaggerated hand / foot speed (mild: amplitude
    0.7 fixes it; severe: it does not), H3 airborne vs a grounded plan, H4 events vs plan (a technique the window
    does not ask for - e.g. a kick hidden in a run-up - or the requested technique missing / done with another
    limb), H5 travel direction vs facing differs from the plan's by > 30 deg (the Coder decides: root yaw /
    mirror, or keep it). Measurements only: the host never changes the reference because of them."""
    mid, out = card["motion_id"], []
    if card.get("hinge_projected_frames"):
        out.append({"id": f"{mid}:H1", "severity": "mild",
                    "text": f"{card['hinge_projected_frames']} hinge sample(s) bent the wrong way in the clip "
                            "(projected to straight)"})
    t0, t1 = card["interval_s"]
    if profile is not None:
        ts = g0 + profile["t"] / rate
        sel = (ts >= t0) & (ts < t1)
        lrate = rate
        lim = LIMB_FAST_MS["loco" if card.get("prior_class") == "loco" else "technique"]
        worst = None
        for limb, x in profile["limb_speed"].items() if sel.any() else ():
            # playback faster than the clip (rate > 1) speeds the limbs up by the same factor
            v, cap = float(x[sel].max()) * max(lrate, 1e-6), lim[limb.split("_")[1]]
            if v > cap and (worst is None or v / cap > worst[1] / worst[2]):
                worst = (limb, v, cap)
        if worst:
            limb, v, cap = worst
            out.append({"id": f"{mid}:H2", "severity": "severe" if v * SEVERE_AMP > cap else "mild",
                        "text": f"{limb} moves {v:.1f} m/s relative to the pelvis (natural for this move "
                                f"<= {cap:g}; amplitude {SEVERE_AMP} gives {v * SEVERE_AMP:.1f})"})
    mine = [e for e in events if e["motion_id"] == mid]
    loco = card.get("prior_class") == "loco"
    if not airborne_plan and any(e["kind"] == "airborne" for e in mine):
        lift = max(e.get("lift_m", 0) for e in mine if e["kind"] == "airborne")
        # a bounding stride is liveliness gone big (amplitude fixes it); a technique that jumps is a different move
        sev = "mild" if loco and lift < LOCO_BOUND_M else "severe"
        out.append({"id": f"{mid}:H3", "severity": sev,
                    "text": f"the clip leaves the ground here (pelvis +{lift:.2f} m, both feet up) but the plan is "
                            "grounded: its legs are posed for a jump"})
    exp = expected_events({**motion, "prior_class": card.get("prior_class")})
    tech = [e for e in mine if e["kind"] in EVENT_KINDS]
    # Extra = a kick in a plain movement window, or a technique of a kind the generated clip was asked for
    # (group_kinds: a kick group's run-up that already kicks = the kick performed twice) that this window does
    # not ask for, or does with another limb. A fast hand in a roll / vault of a kick group is not a strike.
    extra = [e for e in tech if (loco and e["kind"] == "kick")
             or (e["kind"] in set(group_kinds) | {x["kind"] for x in exp} and not any(_match([e], x) for x in exp))]
    missing = [x for x in exp if not _match(tech, x)]
    if extra or missing:
        txt = []
        if extra:
            txt.append("technique event(s) the plan does not have in this window: " + ", ".join(
                f"{e['limb']} {e['kind']} {e['t']:.2f}s" for e in extra))
        if missing:
            txt.append("the planned " + ", ".join(f"{x['limb'] or ''} {x['kind']}".strip() for x in missing)
                       + " is not in the clip here")
            beat = card.get("beat_s")
            for x in missing:          # HY may have placed it in a neighbouring window of the same clip
                near = [e for e in events if e["motion_id"] != mid and _match([e], x)]
                if near:
                    e = min(near, key=lambda e: abs(e["t"] - (beat if beat is not None else t0)))
                    shift = e["t"] - (beat if beat is not None else (t0 + t1) / 2)
                    lo, hi = card.get("src_shift_range_s") or [0.0, 0.0]
                    shift = round(min(max(shift, lo), hi), 2)
                    txt.append(f"the clip does it at {e['t']:.2f}s, inside {e['motion_id']}"
                               + (f" ({e['t'] - beat:+.2f}s from the beat {beat:g})" if beat is not None else "")
                               + f": bring it into this window - knob src_shift {shift:+.2f} plays the clip's "
                                 f"material from {abs(shift):.2f}s {'later' if shift > 0 else 'earlier'} here "
                                 f"(range {card.get('src_shift_range_s')}) - and keep {e['motion_id']} from "
                                 "doing it as well")
        out.append({"id": f"{mid}:H4", "severity": "severe", "text": "; ".join(txt)})
    al = alignment_ or card.get("alignment") or {}
    if abs(al.get("residual_deg") or 0.0) > ALIGN_TOL_DEG:
        r = al["residual_deg"]
        out.append({"id": f"{mid}:H5", "severity": "severe" if abs(r) > 90 else "mild",
                    "text": f"the clip travels {al['clip_travel_rel_deg']:+.0f} deg from its facing, the plan "
                            f"{al['plan_travel_rel_deg']:+.0f} deg (residual {r:+.0f} deg; mirrored "
                            f"{al.get('residual_other_mirror_deg', 0):+.0f}): the body moves another way than the "
                            "plan's root"})
    return out


def build_card(source, motion: dict, src0: float, fps: float, provenance: dict, rate: float = 1.0,
               mirror: bool = False) -> tuple:
    """-> (card dict, curve dict). ``source``: knobs.Source of the selected clip; ``src0``: clip seconds at the
    motion's start; ``rate``: clip seconds per world second (> 1 when a short group was generated over 1 s).
    The curve carries both orientations (``frames`` as generated, ``frames_mirror`` left <-> right); the card
    describes the one the host suggests (``mirror``), which the Coder's ``mirror`` knob may flip."""
    kind = getattr(source, "kind", "humanoid")
    t0, t1 = float(motion["interval"][0]), float(motion["interval"][1])
    n = max(2, int(round((t1 - t0) * fps)))
    times = [t0 + i / fps for i in range(n)]
    src = np.clip(np.array([src0 + (t - t0) * rate for t in times]), 0.0, source.avail_s)
    joints, frames, projected, tilt_deg = _pose_frames(source, src, mirror=mirror)
    # rhythm: summed angular speed of the big joints (deg / s), lightly smoothed
    step = np.zeros(n)
    group_step = {g: np.zeros(n) for g in GROUPS}
    for j in joints:
        d = np.array([0.0] + [_ang(frames[i][j], frames[i - 1][j]) for i in range(1, n)]) * fps
        if j in LIMB_JOINTS:
            step += d
        for g, js in GROUPS.items():
            if j in js:
                group_step[g] += d
    # mode="same" returns max(n, 3) samples, so a motion shorter than 3 frames would index past ``times``
    speed = np.convolve(step, np.ones(3) / 3, mode="same") if n >= 3 else step.copy()
    runs, peak = _bursts(times, speed, fps)
    bursts = []
    for a, b in runs:
        k = a + int(np.argmax(speed[a:b + 1]))
        lead = max(GROUPS, key=lambda g: float(group_step[g][a:b + 1].sum()))
        bursts.append({"t0": round(times[a], 2), "t1": round(times[b] + 1 / fps, 2), "peak_s": round(times[k], 2),
                       "peak_speed_deg_s": round(float(speed[k])), "lead": lead})
    rom = {g: round(max(max(_ang(frames[i][j], frames[0][j]) for i in range(n)) for j in js if j in frames[0]))
           for g, js in GROUPS.items() if any(j in frames[0] for j in js)}
    # key poses: start, end + the most different frames in between (farthest-point sampling)
    keys = [0, n - 1]
    dist = lambda i, k: sum(_ang(frames[i][j], frames[k][j]) for j in joints)   # noqa: E731
    while len(keys) < min(N_KEYPOSES, n):
        cand = max((i for i in range(n) if i not in keys), key=lambda i: min(dist(i, k) for k in keys))
        keys.append(cand)
    keyposes = [{"t": round(times[i], 2), "pose": {j: [round(v) for v in frames[i][j]] for j in joints}}
                for i in sorted(keys)]
    # root travel in the clip, in its start heading frame (x forward, y left); NOT applied (the plan owns root)
    rt = np.clip(src, 0.0, source.avail_s)
    pos = np.stack([np.interp(rt, source.t_src, source.root_pos[:, k]) for k in range(3)], 1)
    yaws = _heading(source, rt)
    h0 = math.radians(yaws[0])
    d = pos[-1, :2] - pos[0, :2]
    fwd = d[0] * math.cos(h0) + d[1] * math.sin(h0)
    left = -d[0] * math.sin(h0) + d[1] * math.cos(h0)
    sgn = -1.0 if mirror else 1.0
    root = {"forward_m": round(float(fwd), 2), "left_m": round(float(sgn * left), 2),
            "turn_deg": round(float(sgn * (yaws[-1] - yaws[0]))),
            "pelvis_dz_m": [round(float((pos[:, 2] - pos[0, 2]).min()), 2),
                            round(float((pos[:, 2] - pos[0, 2]).max()), 2)]}
    card = {"schema": SCHEMA, "rig": kind, "prior_class": motion.get("prior_class") or "technique",
            "motion_id": motion["id"], "actor_id": motion["actor_id"], "interval_s": [t0, t1],
            "intent": motion.get("intent") or motion.get("action") or "", "fps": fps,
            "rhythm": {"peak_speed_deg_s": round(peak), "bursts": bursts},
            "range_of_motion_deg": rom, "root_in_clip": {**root, "pelvis_tilt_folded_max_deg": round(max(tilt_deg))},
            "keyposes": keyposes,
            "hinge_projected_frames": projected, "provenance": provenance}
    contacts = _contacts(source, src, frames, fps / max(rate, 1e-6))   # FK of the (mirrored) frames
    _, other, _, _ = _pose_frames(source, src, mirror=not mirror)
    other_contacts = _contacts(source, src, other, fps / max(rate, 1e-6))
    plain, flipped = (other, frames) if mirror else (frames, other)
    pc, fc = (other_contacts, contacts) if mirror else (contacts, other_contacts)
    curve = {"schema": SCHEMA, "motion_id": motion["id"], "t0": t0, "t1": t1, "fps": fps, "frames": plain,
             "contacts": pc, "frames_mirror": flipped, "contacts_mirror": fc}
    # motion-prior-v2: the clip's own root (Prior.root / adopt_root); old curves have none (adopt_root: no-op)
    with_root = config.motion_prior_v2() or seed_root()
    if with_root:
        root_curve = _root_curve(source, src)
        if root_curve is not None:
            curve["root"] = root_curve
        else:
            with_root = False
    # the clip's own material around the window (same generated clip: the neighbouring windows of the group),
    # so the Coder can slide the window over the clip (knob src_shift) when HY did the move a little early / late
    lead = [t0 - k / fps for k in range(int(round(PAD_S * fps)), 0, -1) if src0 - (k / fps) * rate >= -1e-9]
    tail = [t0 + (n + k) / fps for k in range(int(round(PAD_S * fps)))
            if src0 + ((n + k) / fps) * rate <= source.avail_s + 1e-9]
    if lead or tail:
        ext_t = lead + times + tail
        ext_src = np.clip(np.array([src0 + (t - t0) * rate for t in ext_t]), 0.0, source.avail_s)
        _, ef, _, _ = _pose_frames(source, ext_src, mirror=False)
        _, em, _, _ = _pose_frames(source, ext_src, mirror=True)
        sf = fps / max(rate, 1e-6)
        curve["pad"] = {"lead": len(lead), "tail": len(tail), "frames": ef, "frames_mirror": em,
                        "contacts": _contacts(source, ext_src, ef, sf), "contacts_mirror": _contacts(source, ext_src, em, sf)}
        if with_root:
            curve["pad"]["root"] = _root_curve(source, ext_src)
    card["src_shift_range_s"] = [round(-len(lead) / fps, 3), round(len(tail) / fps, 3)]
    card["mirror_default"] = bool(mirror)
    card["foot_contacts"] = None if contacts is None else {
        s: round(sum(c[k] for c in contacts) / len(contacts), 2) for k, s in enumerate(("left", "right"))}
    beat = motion.get("beat_s")
    if isinstance(beat, (int, float)) and math.isfinite(beat) and t0 <= float(beat) <= t1:
        card["beat_s"] = float(beat)     # the plan's impact / contact instant: the strongest burst lands here
    return card, curve


def default_knobs(card: dict) -> dict:
    """Host default for a reference's knobs - a starting point the Coder may change: the plan's beat gets the
    planned technique's moment in the clip (the card's impact_event, else its strongest burst); the suggested
    orientation (mirror when the clip does the planned technique with the other side). A liveliness (loco)
    reference is a walk / step / retreat, not a technique, so it plays at a gentler amplitude."""
    out = {"amplitude": LOCO_AMPLITUDE} if card.get("prior_class") == "loco" else {}
    if card.get("mirror_default"):
        out["mirror"] = True
    if any(e.get("kind") == "inversion" for e in card.get("events") or []):
        out["feet"] = "free"          # upside down: no stance foot to pin (IK would bend the legs out of the roll)
    if card.get("beat_s") is not None:
        out["peak_at"] = card["beat_s"]
        if card.get("impact_event"):
            out["peak_ref"] = card["impact_event"]["t"]
    return out


def align_mode() -> str:
    """[hy_motion].align (PVG_HY_ALIGN; "auto" = "clip" under [motion_prior_v2], else "card"): the host default
    timing. "clip" = one start shift for every card of a generated clip (the clip's planned impact lands on the
    plan's beat and its cards stay one continuous motion); "card" = each card's own peak_at (old)."""
    m = str(config.v2_setting("hy_motion", "align", "card", "clip", "PVG_HY_ALIGN")).strip().lower()
    return m if m in ("card", "clip") else "card"


def blend_s() -> float:
    """[hy_motion].blend_s (PVG_HY_BLEND_S): seconds of cross-fade between moves of different clips (+ smooth
    easing); < 0 = auto: 0.3 under [motion_prior_v2], else 0 (hard cut + linear ease, old)."""
    v = float(config.setting("hy_motion", "blend_s", -1.0, "PVG_HY_BLEND_S"))
    return (0.3 if config.motion_prior_v2() else 0.0) if v < 0 else v


def perform_opts() -> dict:
    """Keyword options of perform() the seed and the host's recompose both use (empty = old behaviour)."""
    b = blend_s()
    return {"blend": b, "smooth": True} if b > 0 else {}


def seed_root() -> bool:
    """[hy_motion].seed_root (PVG_HY_SEED_ROOT; "auto" = on under [motion_prior_v2]): the seed calls adopt_root()
    (the clip's own travel / flight inside its windows, anchored on the plan's ends). Only with the plan as advice
    ([ir].plan_role = advice): under a contract gate a moved root would block the take."""
    return bool(config.v2_setting("hy_motion", "seed_root", False, True, "PVG_HY_SEED_ROOT")) and config.plan_advice()


CLIP_SHIFT_MAX_S = 0.6     # align = clip: the clip moves at most this much to put its impact on the beat


def _group_of(card: dict):
    return (card.get("provenance") or {}).get("group")


def host_knobs(cards) -> dict:
    """{motion_id: host default knobs} for these cards. align = "card": default_knobs per card (old). align =
    "clip": the cards of one generated clip share ONE start shift - the clip's planned impact (the first card
    with a beat and an impact event, else none) lands on the plan's beat, clamped to CLIP_SHIFT_MAX_S - so the
    clip plays as one continuous motion; a loco card inside a technique clip plays at full amplitude (a 0.85
    card next to a 1.0 one would jump at their seam); mirror / feet per card as default_knobs."""
    cards = list(cards)
    if align_mode() != "clip":
        return {c["motion_id"]: default_knobs(c) for c in cards}
    groups = {}
    for c in cards:
        groups.setdefault(_group_of(c) or c["motion_id"], []).append(c)
    out = {}
    for cs in groups.values():
        cs.sort(key=lambda c: c["interval_s"][0])
        anchor = next((c for c in cs if c.get("beat_s") is not None and c.get("impact_event")), None)
        shift = 0.0
        if anchor is not None:
            shift = float(anchor["beat_s"]) - float(anchor["impact_event"]["t"])
            shift = max(-CLIP_SHIFT_MAX_S, min(CLIP_SHIFT_MAX_S, shift))
        all_loco = all(c.get("prior_class") == "loco" for c in cs)
        for c in cs:
            k = {kk: v for kk, v in default_knobs(c).items() if kk not in ("peak_at", "peak_ref", "amplitude")}
            if all_loco:
                k["amplitude"] = LOCO_AMPLITUDE
            if abs(shift) > 1e-6:
                k["start"] = round(float(c["interval_s"][0]) + shift, 4)
            out[c["motion_id"]] = k
    return out


# --------------------------------------------------------------------------- produce
def _screen_reasons(reasons):
    hard = [r for r in reasons if any(r.startswith(h) for h in HARD_REJECT)]
    return hard, [r for r in reasons if r not in hard]


def group_mode() -> str:
    """[hy_motion].group (PVG_HY_GROUP; "auto" = "span" under [motion_prior_v2], else "length"): "span" = one HY clip per prior span (a technique chain with its
    attached run-up / landing and the short bridges between them: the moves of one chain come from ONE continuous
    clip, so there is no seam inside it), split only where it exceeds HY's 12 s; "length" = the old >= 1.5 s groups
    (a chain cut into several unrelated clips)."""
    m = str(config.v2_setting("hy_motion", "group", "length", "span", "PVG_HY_GROUP")).strip().lower()
    return m if m in ("span", "length") else "length"


def _groups(span, motions, segs, fps):
    """Prior-bearing moves of one span (a technique, or a lively move attached to one) -> generation groups. Each
    motion carries its ``prior_class`` so the card and the Coder know whether it is a technique or liveliness.
    group_mode "span": the whole span is one clip (its bridges - short non-prior moves between two prior moves -
    are generated in it as liveliness, so the clip never jumps), cut only where it would exceed MAX_WINDOW_S;
    "length": consecutive moves joined until a group spans >= MIN_GROUP_S (old)."""
    whole = bool(span.get("whole")) or group_mode() == "span"     # a judge clip is always one clip
    bridges = set(span.get("bridges") or ()) if whole else set()
    ms = []
    for mid in span["motion_ids"]:
        m, s = motions.get(mid), segs.get(mid, {})
        cls = s.get("prior_class") or ("technique" if s.get("tier") == "hard" else None) \
            or ("loco" if mid in bridges else None)
        if m is not None and cls:
            ms.append({**m, "prior_class": cls, "plan_airborne": plan_airborne(m, s)})
    ms.sort(key=lambda m: m["interval"][0])
    out = []
    for m in ms:
        g = out[-1] if out else None
        if (g and m["interval"][0] - g[-1]["interval"][1] <= 1.0 / fps + 1e-6
                and (whole or g[-1]["interval"][1] - g[0]["interval"][0] < MIN_GROUP_S)
                and m["interval"][1] - g[0]["interval"][0] <= MAX_WINDOW_S):
            g.append(m)
        else:
            out.append([m])
    return out


class _Prompt:            # lazily built pydantic schema (pydantic is only needed when the LLM is asked)
    model = None


def _prompt_schema():
    if _Prompt.model is None:
        from pydantic import BaseModel

        class Tech(BaseModel):
            motion_id: str
            kind: str
            limb: str

        class Item(BaseModel):
            id: str
            prompt: str
            techniques: list[Tech] = []

        class Out(BaseModel):
            items: list[Item]

        _Prompt.model = Out
    return _Prompt.model


PROMPT_SYSTEM = """You write prompts for HY-Motion, a text-to-3D-human-motion model. It is a strong generator of
professional sport, martial-arts, dance and acrobatic technique when it is told the technique precisely. It
understands ENGLISH only and only body movement. It does NOT understand coordinates, metres, seconds, objects /
props / weapons / balls, scenery, camera, other people, names or costumes.

For every item, rewrite the planned move(s) into ONE English prompt:
- start with "A person ...", under 60 words, present tense, the phases in order joined by "then";
- use the discipline's own technique vocabulary and phases (preparation -> execution -> recovery), e.g.
  penalty kick: "takes a short angled approach run, plants the left foot beside the ball, swings the right leg
  through and strikes with the instep, then follows through and steps forward"; forward shoulder roll: "tucks
  the chin, reaches both hands to the floor, rolls over the right shoulder and across the back, then comes up
  into a low crouch"; Tai Chi "Parting the Wild Horse's Mane"; "lead-hand jab"; "rear-hand body hook";
- state the constraints the item gives: WHICH limb performs each technique (keep left / right exactly), the
  direction of travel relative to the facing (forward / backward / to the left / to the right / in place), and
  - when "airborne" is false - that the person keeps at least one foot on the ground and does not jump;
  when "airborne" is true, describe the take-off and the landing;
- no intensifiers or style adjectives ("powerful", "explosive", "fierce", "dramatic", "whips", "high", "extremely",
  "dynamic") unless the plan itself asks for that height or force; describe the technique, not its drama;
- a hand-held prop becomes what the hands / arms do ("raises both hands together above the head, then swings both
  arms down"); a ball becomes the foot / hand action; drop every number, position, time and object word.
If an item carries "previous_attempt", the model's last output for the old prompt had the listed problems:
rewrite so the technique, limb, ground contact and travel are unambiguous and those problems cannot recur.

Also label, for every item, the "techniques" the PERSON performs - the clip is checked against them: one entry
per strike or kick, {"motion_id": the move's id, "kind": "kick" (a leg / foot strikes: football kick, front /
side / snap / roundhouse / flying kick) or "strike" (a hand / arm / fist / a weapon held in the hands strikes:
jab, hook, uppercut, chop, staff or sword strike), "limb": "l_leg" | "r_leg" | "l_arm" | "r_arm", or
"either_leg" / "either_arm" when the plan does not say which side (a two-hand weapon strike = "either_arm")}.
Do NOT list a technique that is only mentioned (dodging / ducking / blocking someone else's kick, "the kicker",
a follow-through or landing after the kick, a wind-up before it), firing or aiming a gun (recoil), swim flutter
kicks, running arm pumps, climbing leg swings, reaching / placing / hanging / handing an object. A move with no
strike or kick gets no entry.
Return JSON {"items": [{"id": ..., "prompt": ..., "techniques": [...]}]} with one entry per input id."""


def _travel_word(m: dict) -> str:
    pl = plan_travel(m)
    if pl is None or pl[0] < ALIGN_MIN_TRAVEL_M:
        return "in place"
    a = pl[1]
    return ("forward" if abs(a) <= 45 else "backward" if abs(a) >= 135 else "to the left" if a > 0 else "to the right")


def _norm_techs(techs, ms) -> dict:
    """LLM technique labels -> {motion_id: [{"kind", "limb"}]} for every move of the group (unknown ids / kinds
    dropped; "either_*" -> limb None)."""
    ids = {m["id"] for m in ms}
    out = {m["id"]: [] for m in ms}
    for t in techs or []:
        get = (lambda k: t.get(k)) if isinstance(t, dict) else (lambda k: getattr(t, k, None))   # noqa: E731
        mid, kind, limb = get("motion_id"), str(get("kind") or "").lower(), str(get("limb") or "").lower()
        if mid not in ids or kind not in EVENT_KINDS:
            continue
        e = {"kind": kind, "limb": limb if limb in EVENT_LIMBS else None}
        if e["limb"] and e["limb"].split("_")[1] != ("leg" if kind == "kick" else "arm"):
            e["limb"] = None
        if e not in out[mid]:
            out[mid].append(e)
    return out


def hy_prompts(cfg, groups, log=None, retry: dict | None = None) -> dict:
    """{gid: [motion dicts]} -> {gid: (english prompt, source, techniques)}; one cached LLM call for all groups.
    source = "llm" | "cache" | "raw" (LLM unavailable: the plan's own intents, as before); techniques =
    {motion_id: [{"kind", "limb"}]} the writer read from the plan (None with "raw": the text fallback applies).
    retry: {gid: {"prompt": old prompt, "problems": [..]}} - rewrite after a semantically failed generation."""
    import hashlib

    from .bind import _span_text

    raw = {g: (_span_text(ms), "raw", None) for g, ms in groups.items()}
    req = {gid: [{"motion_id": m["id"], "window_s": m["interval"], "action": m.get("action"),
                  "intent": m.get("intent") or "", "class": m.get("prior_class") or "technique",
                  "airborne": bool(m.get("plan_airborne")), "travel": _travel_word(m)} for m in ms]
           for gid, ms in groups.items()}
    payload = [{"id": g, "moves": r, **({"previous_attempt": retry[g]} if retry and g in retry else {})}
               for g, r in req.items()]
    key = hashlib.sha256(json.dumps({"v": PROMPT_VERSION, "req": payload}, sort_keys=True,
                                    ensure_ascii=False).encode()).hexdigest()
    if not config.setting("hy_motion", "prompt_rewrite", True, "PVG_HY_PROMPT_REWRITE"):
        return raw
    f = cfg.cache_dir / "prompts" / key[:2] / f"{key}.json"
    try:
        got = json.loads(f.read_text())
        if set(got) == set(groups):
            return {g: (v["prompt"], "cache", _norm_techs(v.get("techniques"), groups[g])) for g, v in got.items()}
    except (OSError, ValueError, TypeError, KeyError):
        pass
    try:
        from ..llm.registry import backend_for

        out = backend_for("hy_prompt").chat(PROMPT_SYSTEM, json.dumps(payload, ensure_ascii=False, indent=1),
                                            schema=_prompt_schema())
        got = {it.id: {"prompt": " ".join(it.prompt.split()),
                       "techniques": [t.model_dump() if hasattr(t, "model_dump") else dict(t)
                                      for t in (it.techniques or [])]}
               for it in out.items if it.id in groups and it.prompt.strip()}
        if set(got) != set(groups):
            raise ValueError(f"missing ids {sorted(set(groups) - set(got))}")
    except Exception as exc:  # noqa: BLE001 — no LLM = the old raw text, recorded as such
        from ..llm import LLMQuotaError

        if isinstance(exc, LLMQuotaError):   # quota used up: pause the production, do not prompt HY raw
            raise
        if log:
            log("hy prompt rewrite failed", error=f"{type(exc).__name__}: {exc}"[:400])
        return raw
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(got, ensure_ascii=False, indent=1))
    return {g: (v["prompt"], "llm", _norm_techs(v["techniques"], groups[g])) for g, v in got.items()}


def _label(ms: list, techs: dict | None) -> list:
    """The group's moves with the writer's technique labels attached (copies; None = text fallback)."""
    if techs is None:
        return ms
    return [{**m, "expected_events": techs.get(m["id"], [])} for m in ms]


def semantic_retry() -> bool:
    return bool(config.setting("hy_motion", "semantic_retry", True, "PVG_HY_SEMANTIC_RETRY"))


def _screen_group(gen: dict, gen_s: float, fps: float, ms: list, cfg, log) -> tuple:
    """Physical screen + clip profile + plan semantics per seed -> (results, profiles)."""
    from . import knobs
    from .select import screen
    from .smplh import Clip

    results, profiles = {}, {}
    for seed in cfg.seeds:
        g = gen[seed]
        if g.get("error") or g.get("npz") is None:
            results[seed] = {"gen_key": g.get("key"), "metrics": {},
                             "reasons": [g.get("error") or "missing_output"]}
            continue
        try:
            r = screen(Clip(g["npz"], (0.0, gen_s)), fps, 0.0)
        except (ValueError, OSError) as exc:
            r = {"metrics": {}, "reasons": [f"conversion_failed: {exc}"]}
        if ("joint_jump" in r["reasons"]
                and r["metrics"].get("so3_step_deg_per_frame", {}).get("max", 1e9) <= REF_MAX_STEP_DEG):
            # a snap kick / strike moves a knee / shoulder 40-80 deg per 24 fps frame: fast, not broken
            r["reasons"] = [x for x in r["reasons"] if x != "joint_jump"] + ["fast_joint"]
        hard, warn = _screen_reasons(r["reasons"])
        results[seed] = {"gen_key": g["key"], "metrics": r["metrics"], "reasons": hard, "warnings": warn}
    # Semantics the physical screen cannot see: a clip that jumps where the plan stays on the ground (a penalty
    # kick generated as a flying scissor kick), or that does the technique with the wrong limb / not at all.
    for seed, r in results.items():
        if r["reasons"]:
            continue
        try:
            profiles[seed] = clip_profile(knobs.Source(gen[seed]["npz"], kind=rig_kind()))
        except (ValueError, OSError, KeyError, IndexError) as exc:
            log and log("clip profile failed", seed=seed, error=str(exc)[:200])
            profiles[seed] = None
        prof = profiles[seed]
        sem = semantic(prof, ms)
        r["semantic"] = sem
        if prof is not None:
            r["events"] = [dict(e) for e in prof["events"]]
        if sem["airborne_vs_grounded"]:
            r.setdefault("warnings", []).append("airborne_vs_grounded_plan")
        if sem["missing"]:
            r.setdefault("warnings", []).append("technique_missing: " + ", ".join(sem["missing"]))
    return results, profiles


def _semantic_ok(results: dict) -> dict:
    return {s_: r for s_, r in results.items() if not r["reasons"] and r.get("semantic", {}).get("ok", True)}


def _problems(results: dict) -> list:
    out = []
    for seed, r in results.items():
        if r["reasons"]:
            out.append(f"seed {seed}: unusable ({', '.join(r['reasons'])[:80]})")
            continue
        sem = r.get("semantic") or {}
        bits = []
        if sem.get("airborne_vs_grounded"):
            bits.append(f"jumps (pelvis +{sem.get('airborne_lift_m', 0):.2f} m) though the plan keeps a foot down")
        if sem.get("missing"):
            bits.append("technique not performed: " + ", ".join(sem["missing"]))
        if bits:
            out.append(f"seed {seed}: " + "; ".join(bits))
    return out


def _produce_all(p, base, jobs, cfg, log):
    """jobs: [(gid, g0, g1, [motions])] -> {gid: (record, {motion_id: (card, curve)})}; one HY child for all
    (plus at most one more for the groups whose every seed failed the plan's semantics)."""
    from . import knobs
    from .prior_hy import MAX_SECONDS, generate_many
    from .select import RULES_VERSION, select

    fps = float(base.get("fps", 24.0))
    groups = {gid: ms for gid, _, _, ms in jobs}
    texts = hy_prompts(cfg, groups, log=log)
    groups = {gid: _label(ms, texts[gid][2]) for gid, ms in groups.items()}      # the plan's techniques, labelled
    gen_s = {gid: round(min(MAX_SECONDS, max(MIN_GEN_S, g1 - g0)), 4) for gid, g0, g1, _ in jobs}
    gens = dict(zip(groups, generate_many(cfg, [(texts[gid][0], gen_s[gid]) for gid in groups], log=log)))
    screened = {gid: _screen_group(gens[gid], gen_s[gid], fps, groups[gid], cfg, log) for gid in groups}
    retried = {}
    redo = [gid for gid in groups if not _semantic_ok(screened[gid][0]) and texts[gid][1] != "raw"]
    if redo and semantic_retry():
        ask = {gid: {"prompt": texts[gid][0], "problems": _problems(screened[gid][0])} for gid in redo}
        new = hy_prompts(cfg, {gid: groups[gid] for gid in redo}, log=log, retry=ask)
        redo = [gid for gid in redo if new[gid][1] != "raw" and new[gid][0] != texts[gid][0]]
        if redo:
            log and log("semantic retry", groups=redo)
            more = dict(zip(redo, generate_many(cfg, [(new[gid][0], gen_s[gid]) for gid in redo], log=log)))
            for gid in redo:
                res2, prof2 = _screen_group(more[gid], gen_s[gid], fps, groups[gid], cfg, log)
                used = bool(_semantic_ok(res2)) or (not any(not r["reasons"] for r in screened[gid][0].values())
                                                    and any(not r["reasons"] for r in res2.values()))
                retried[gid] = {"text": new[gid][0], "text_source": new[gid][1], "problems": ask[gid]["problems"],
                                "candidates": {str(s_): r for s_, r in res2.items()}, "used": used,
                                "previous_text": texts[gid][0]}
                if used:
                    gens[gid], screened[gid] = more[gid], (res2, prof2)
                    texts[gid] = (*new[gid][:2], texts[gid][2])      # the plan's labels stay the first reading
    out = {}
    for gid, g0, g1, _ in jobs:
        ms = groups[gid]
        gen, (results, profiles) = gens[gid], screened[gid]
        rate = gen_s[gid] / (g1 - g0)
        clean = _semantic_ok(results)
        chosen = select(clean) if clean else select(results)
        text, how = texts[gid][:2]
        rec = {"group": gid, "motion_ids": [m["id"] for m in ms], "interval_s": [g0, g1], "text": text,
               "text_source": how, "model": cfg.model, "device": cfg.device, "generation_duration_s": gen_s[gid],
               "playback_rate": round(rate, 4), "screen_rules": RULES_VERSION,
               "screen_policy": "reference: physically broken clips are rejected; among usable seeds the ones "
                                "that do what the plan asks (technique + limb, ground contact) win. The plan owns "
                                "root. Supports Coder adaptation.",
               "selected_seed": chosen, "semantic_ok": bool(clean),
               "expected_events": {m["id"]: expected_events(m) for m in ms},
               "expected_events_source": "writer" if texts[gid][2] is not None else "text",
               "candidates": {str(s_): r for s_, r in results.items()},
               "hy_cache": {str(s_): g.get("cache") for s_, g in gen.items()}}
        if gid in retried:
            rec["semantic_retry"] = retried[gid]
        cards = {}
        if chosen is not None:
            source = knobs.Source(gen[chosen]["npz"], kind=rig_kind())
            mirror = bool((results[chosen].get("semantic") or {}).get("mirror"))
            prof = profiles.get(chosen)
            prof = mirror_profile(prof) if mirror else prof          # the card's (suggested) orientation
            events = group_events(prof, g0, rate, ms)
            kinds = {x["kind"] for m in ms for x in expected_events(m)}
            shown = shown_events(events, kinds)
            rec.update(events=events, mirror_default=mirror)
            for m in ms:
                t0, t1 = float(m["interval"][0]), float(m["interval"][1])
                src0 = (t0 - g0) * rate
                prov = {"generator": "hy_motion_subprocess", "model": cfg.model, "device": cfg.device, "text": text,
                        "text_source": how, "seed": chosen, "gen_key": results[chosen]["gen_key"],
                        "group": gid, "window_s": [g0, g1], "src0_s": round(src0, 4), "playback_rate": round(rate, 4)}
                card, curve = build_card(source, m, src0, fps, prov, rate, mirror=mirror)
                al = alignment(source, m, src0, rate, mirror)
                card["alignment"] = al
                card["plan_airborne"] = bool(m.get("plan_airborne"))
                exp = expected_events(m)
                card["expected_events"] = exp
                card["events"] = [e for e in shown if e["motion_id"] == m["id"]]
                card["group_events"] = shown           # the whole clip, card time, with the window each is in
                hit = [e for e in card["events"] if any(_match([e], x) for x in exp)]
                if hit:                                # the planned technique's moment in the clip (card time)
                    best = max(hit, key=lambda e: e.get("height_m", 0.0) * 10 + e.get("speed_ms", 0.0))
                    card["impact_event"] = {k: best[k] for k in ("t", "limb", "kind")}
                card["health"] = card_health(card, m, prof, events, g0, rate, bool(m.get("plan_airborne")),
                                             alignment_=al, group_kinds=kinds)
                if prof is not None:
                    ts = g0 + prof["t"] / rate
                    sel = (ts >= t0) & (ts < t1)
                    if sel.any():           # relative to the clip's standing height, not to the window's 1st frame
                        lift = prof["pelvis_lift"][sel]
                        card["root_in_clip"]["pelvis_lift_vs_standing_m"] = [round(float(lift.min()), 2),
                                                                             round(float(lift.max()), 2)]
                cards[m["id"]] = (card, curve)
        out[gid] = (rec, cards)
    return out


def apply(p, base: dict, routes: dict, cfg=None, log=None) -> tuple:
    """Reference mode of ``bind.apply``: -> (routes with hy_motion section, IR changed?). The IR is the plan's own
    (any earlier lock-mode binding removed); cards + curves go to 01_ir/hy_motion/reference/ and shot_code/."""
    from .bind import _write, hy_dir, ir_sha
    from .prior_hy import HYConfig, HYFailure, HYUnavailable

    doc = copy.deepcopy(routes)
    info = {"schema": SCHEMA, "mode": "reference", "input_ir_sha256": ir_sha(base), "spans": [],
            "claims": "A reference span carries a single-person HY motion clip as prior knowledge for the Coder "
                      "(rhythm, range of motion, key poses, a sampled curve). Nothing is locked or bound into the "
                      "IR; root path / yaw stay the plan's. Person-contact segments may be unsupported for pose "
                      "locking yet still provide single-person references: the Coder must arrange and verify "
                      "timing, contact and reactions separately."}
    segs = {s["motion_id"]: s for s in doc["segments"]}
    motions = {m["id"]: m for m in base.get("motions", [])}
    all_cards = {}
    fps = float(base.get("fps", 24.0))
    jobs = []
    for i, span in enumerate(doc["hard_spans"]):
        for k, ms in enumerate(_groups(span, motions, segs, fps)):
            jobs.append((f"s{i}g{k}", float(ms[0]["interval"][0]), float(ms[-1]["interval"][1]), ms, span))
    reason, produced = None, {}
    if jobs:
        try:
            cfg = cfg or HYConfig.from_settings()
            produced = _produce_all(p, base, [j[:4] for j in jobs], cfg, log)
        except HYUnavailable as exc:
            reason = f"hy_unavailable: {exc}"
        except HYFailure as exc:
            reason = f"hy_failed: {exc}"
        except (ValueError, KeyError, IndexError, TypeError, OSError) as exc:
            import traceback

            reason = f"reference_failed: {type(exc).__name__}: {exc}"
            if log:            # a code bug here silently costs every prior of the take: keep the traceback
                log("REFERENCE FAILED", error=reason[:600], traceback=traceback.format_exc()[-3000:])
    for gid, g0, g1, ms, span in jobs:
        rec = {"span": int(gid[1:].split("g")[0]), "actor_id": span["actor_id"], "motion_ids": [m["id"] for m in ms],
               "interval_s": [g0, g1]}
        why = reason
        if gid in produced:
            r, cards = produced[gid]
            rec.update(r)
            all_cards.update(cards)
            if r["selected_seed"] is None:
                why = "no_usable_clip: " + "; ".join(
                    f"seed {s}: {','.join(c['reasons'])}" for s, c in r["candidates"].items())
        rec.update(status="reference" if why is None else "hard_unresolved", reason=why)
        info["spans"].append(rec)
    for mid, s in segs.items():
        if not (s.get("prior_class") or (s.get("tier") == "hard" and "technique") or mid in all_cards) \
                or not any(mid in r["motion_ids"] for r in info["spans"]):
            continue
        if mid in all_cards:
            s["status"] = "prior_reference"
            s["prior"] = {"status": "reference", "card": str(ref_dir(p) / f"{mid}.card.json"),
                          "verification": "coarse: the move is performed in its window (trace); prior "
                                          "similarity is reported, not gated"}
        else:
            s["status"] = "hard_unresolved"
            rec = next(r for r in info["spans"] if mid in r["motion_ids"])
            s["prior"] = {"status": "hard_unresolved", "reason": rec.get("reason") or "no card for this motion"}
    doc["hy_motion"] = info
    d = hy_dir(p)
    _write(d / "base_ir.json", base)
    _write(d / "catalog.json", {"schema": "pvg-hy-motion/0.1", "base_ir_sha256": info["input_ir_sha256"],
                                "entries": []})                    # nothing bound (lock-mode consumers see none)
    rdir = ref_dir(p)
    if rdir.exists():
        shutil.rmtree(rdir)
    rdir.mkdir(parents=True)
    for mid, (card, curve) in all_cards.items():
        _write(rdir / f"{mid}.card.json", card)
        _write(rdir / f"{mid}.curve.json", curve)
    _write(index_path(p), {"schema": SCHEMA, "motions": sorted(all_cards)})
    sync_code(p)
    changed = json.loads(p.ir_path.read_text()) != base if p.ir_path.exists() else False
    if changed:
        _write(p.ir_path, base)
    return doc, changed


# --------------------------------------------------------------------------- shot_code
def sync_code(p, code_dir: Path | None = None) -> None:
    """Host-owned copies in shot_code/: motion_prior/<id>.json (card + curve) and motion_prior.py."""
    code = Path(code_dir) if code_dir is not None else p.code_dir
    cdir = code / CURVES_DIR
    ids = load_index(p)
    if not ids:
        if cdir.exists():
            shutil.rmtree(cdir)
        if (code / HELPER).exists():
            (code / HELPER).unlink()
        return
    code.mkdir(parents=True, exist_ok=True)
    if cdir.exists():
        shutil.rmtree(cdir)
    cdir.mkdir()
    for mid in ids:
        card = json.loads((ref_dir(p) / f"{mid}.card.json").read_text())
        curve = json.loads((ref_dir(p) / f"{mid}.curve.json").read_text())
        (cdir / f"{mid}.json").write_text(json.dumps({"card": card, **curve}, ensure_ascii=False))
    (code / HELPER).write_text(HELPER_SRC)


def _production_root(code_dir: Path) -> Path | None:
    """Find the trusted IR for both current/ and throwaway precheck/dry-run shot_code copies."""
    code_dir = Path(code_dir).resolve()
    return next((d for d in (code_dir, *code_dir.parents)
                 if (d / "01_ir" / "hy_motion" / "reference.json").is_file()), None)


def rig_actors(code_dir) -> dict:
    """Actor id -> the skeleton in the host IR reference cards (not Coder-editable copies).
    Actors without a plus/pro reference are not included."""
    out = {}
    root = _production_root(code_dir)
    if root is None:
        return out
    rdir = root / "01_ir" / "hy_motion" / "reference"
    index = rdir.parent / "reference.json"
    for mid in json.loads(index.read_text()).get("motions") or []:
        card = json.loads((rdir / f"{mid}.card.json").read_text())
        if card.get("rig") in ("humanoid_plus", "humanoid_pro") and card.get("actor_id"):
            out[card["actor_id"]] = card["rig"]
    return out


def plus_actors(code_dir) -> list:
    """Actor ids whose host-owned reference was converted to a body beyond the 17-joint one."""
    return sorted(rig_actors(code_dir))


def mark_rig(scene: dict, code_dir) -> list:
    """Host-side rewrite just before the bake: every person entity that carries a reference gets the skeleton its
    reference was built on (``rig: "humanoid_plus"`` / ``"humanoid_pro"``); nobody else is touched, and on
    humanoid_plus the body is rest-identical to the 17-joint one, so an actor whose poses never use the extra
    joints draws the same. -> the actor ids marked."""
    want = rig_actors(code_dir)
    done = []
    for e in scene.get("entities") or []:
        kind = want.get(e.get("id"))
        if (kind and e.get("category") == "person" and
                (e.get("rig") in (None, "humanoid") or
                 (kind == "humanoid_pro" and e.get("rig") == "humanoid_plus"))):
            e["rig"] = kind
            done.append(e["id"])
    return done


_GRIP_JOINTS = {"l_hand": ("l_fingers", "l_thumb"), "r_hand": ("r_fingers", "r_thumb")}
GRIP_REST_DEG = 12.0     # a pro hand nobody is opening: the two halves a little apart, so it reads as a gripper


def _prop_diameter(e: dict) -> float:
    """Cross-section of a held prop: the thickest of its parts' smallest extents (a staff's shaft), else its size."""
    vals = [min(float(v) for v in p["size"] if v) for p in e.get("parts") or [] if p.get("size")]
    if not vals:
        vals = [min(float(v) for v in e["size"] if v)] if e.get("size") else []
    return max(vals) if vals else 0.05


def grip_hands(scene: dict) -> dict:
    """[hy_motion].enable_rig_pro: set the gripper on every humanoid_pro actor. HY-Motion carries no finger motion,
    so the host owns it: both halves sit GRIP_REST_DEG apart (it reads as a gripper, not as a slab), and where an
    ``attach`` or declared hand-to-prop ``contacts`` places a prop in a hand the opening follows its diameter. A
    Coder-written l_fingers / l_thumb always wins. -> {actor: {side: deg}}."""
    pro = {e["id"]: float(e.get("height", 1.75)) for e in scene.get("entities") or []
           if e.get("rig") == "humanoid_pro" and e.get("category") == "person"}
    if not pro:
        return {}
    held = {}                                  # actor -> side -> [(t0, t1 or None, diameter)]
    props = {e["id"]: e for e in scene.get("entities") or []}
    for e in scene.get("entities") or []:
        for a in e.get("attach") or []:
            side = str(a.get("joint") or "")
            if a.get("to") not in pro or side not in _GRIP_JOINTS:
                continue
            held.setdefault(a["to"], {}).setdefault(side[0], []).append(
                (float(a.get("t0", 0.0) or 0.0), a.get("t1"), _prop_diameter(e)))
    for c in scene.get("contacts") or []:
        aid, side, prop = c.get("a"), c.get("part_a"), props.get(c.get("b"))
        if (c.get("mode", "ik") == "ik" and aid in pro and side in _GRIP_JOINTS
                and prop and prop.get("category") != "person"):
            held.setdefault(aid, {}).setdefault(side[0], []).append(
                (float(c.get("t0", 0.0) or 0.0), c.get("t1"), _prop_diameter(prop)))
    rig = None
    out = {}
    for e in scene.get("entities") or []:
        if e.get("id") not in pro:
            continue
        h = pro[e["id"]]
        sides = held.get(e["id"]) or {}
        for k in e.get("track") or []:
            t = float(k.get("t", 0.0))
            pose = k.setdefault("pose", {})
            for side in ("l", "r"):
                deg = GRIP_REST_DEG
                for t0, t1, d in sides.get(side) or ():
                    if t0 <= t and (t1 is None or t <= float(t1)):
                        if rig is None:
                            rig = _rig()
                        deg = max(deg, rig.grip_open_deg(d * rig.H_REF / h))
                fingers, thumb = _GRIP_JOINTS[side + "_hand"]
                if fingers not in pose:
                    pose[fingers] = [round(deg, 1), 0.0, 0.0]
                if thumb not in pose:
                    pose[thumb] = [round(-deg, 1), 0.0, 0.0]
                out.setdefault(e["id"], {})[side] = round(deg, 1)
    return out


def repair_elbows(scene: dict) -> dict:
    """After compose + mark_rig: any person elbow folding the wrong way is turned on its swivel circle
    (same wrist position and hand orientation, so grips / held props are untouched; Coder replace edits keep
    their hand placement). -> {actor: {"<t>": {"l"|"r": swivel_deg}}}; PVG_ELBOW_SWIVEL_REPAIR=0 = off."""
    _rig()
    from ..render.scene_dsl.pvgdsl import elbow

    if not elbow.enabled():
        return {}
    out = {}
    for e in scene.get("entities", []):
        if e.get("category") == "person" and e.get("track"):
            fixed = elbow.repair_track(e)
            if fixed:
                out[e["id"]] = fixed
    return out


def _offset_at(v, t: float) -> list:
    """An offset edit value at time t: a constant [rx,ry,rz] or keys [[t,[rx,ry,rz]],...] (linear, held)."""
    if not (isinstance(v, list) and v and isinstance(v[0], list)):
        return [float(x) for x in v]
    keys = sorted(v, key=lambda k: k[0])
    if t <= keys[0][0]:
        return [float(x) for x in keys[0][1]]
    for (ta, va), (tb, vb) in zip(keys, keys[1:]):
        if t <= tb:
            u = (t - ta) / max(tb - ta, 1e-9)
            return [float(a) * (1 - u) + float(b) * u for a, b in zip(va, vb)]
    return [float(x) for x in keys[-1][1]]


def _peak_world(card: dict, kw: dict, ref=None):
    """World time of the reference moment ``ref`` (card time; default its strongest burst) under the resolved
    knobs, or None."""
    if ref is None:
        bursts = (card.get("rhythm") or {}).get("bursts") or []
        if not bursts:
            return None
        ref = float(max(bursts, key=lambda b: b.get("peak_speed_deg_s", 0.0))["peak_s"])
    return round(kw["start"] + (float(ref) - card["interval_s"][0]) / float(kw.get("tempo", 1.0)), 4)


def compose_scene(scene: dict, code_dir: Path) -> dict:
    """Apply trusted HY curves after make_spec.py, preserving locally authored, declared edits.

    The seed in make_spec.py is convenient for the Coder, not the final authority: its frame poses can be
    replaced later in the same script. Only the host's reference cards/curves and the Coder's explicit
    motion_prior_edits.json are used here; no pose lock is added to the IR.
    """
    import hashlib

    code_dir = Path(code_dir)
    root = _production_root(code_dir)
    if root is None:
        return {}
    rdir = root / "01_ir" / "hy_motion" / "reference"
    index = rdir.parent / "reference.json"
    ids = json.loads(index.read_text()).get("motions") or []
    if not ids:
        return {}
    cards, curves = {}, {}
    for mid in ids:
        if not isinstance(mid, str) or not mid or Path(mid).name != mid or "/" in mid or "\\" in mid:
            raise ValueError(f"invalid motion prior id: {mid!r}")
        card = json.loads((rdir / f"{mid}.card.json").read_text())
        curve = json.loads((rdir / f"{mid}.curve.json").read_text())
        if (card.get("motion_id") != mid or curve.get("motion_id") != mid
                or card.get("interval_s") != [curve.get("t0"), curve.get("t1")]
                or not curve.get("frames") or card.get("actor_id") is None):
            raise ValueError(f"invalid reference card or curve: {mid}")
        cards[mid], curves[mid] = card, curve

    edits_path = code_dir / "motion_prior_edits.json"
    request = json.loads(edits_path.read_text()) if edits_path.exists() else {}
    if not isinstance(request, dict) or set(request) - {"edits", "knobs"}:
        raise ValueError("motion_prior_edits.json must contain only edits and knobs")
    edits, knobs = request.get("edits", []), request.get("knobs", {})
    if not isinstance(edits, list) or not isinstance(knobs, dict) or set(knobs) - set(ids):
        raise ValueError("motion_prior_edits.json has invalid edits or unknown knobs")
    # A move the Coder did not tune keeps the host default (its strongest burst on the plan's beat), exactly
    # as the seed's PRIOR_MOVES in make_spec.py.
    host = host_knobs(cards.values())
    knobs = {mid: dict(knobs.get(mid, host[mid])) for mid in ids}
    kinds = {c["actor_id"]: c.get("rig", "humanoid") for c in cards.values()}
    rig = _rig()
    allowed = {"humanoid": set(rig.JOINTS),
               "humanoid_plus": set(rig.JOINTS_PLUS), "humanoid_pro": set(rig.JOINTS_PRO)}
    finger_joints = set(rig.PRO_ONLY)
    by_actor = {}
    for mid, card in cards.items():
        by_actor.setdefault(card["actor_id"], []).append(mid)
    for mid, values in knobs.items():
        if not isinstance(values, dict) or set(values) - set(KNOBS):
            raise ValueError(f"invalid tuning knobs for {mid}: allowed {', '.join(KNOBS)}")
        if not isinstance(values.get("mirror", False), bool):
            raise ValueError(f"knobs for {mid}: mirror is true / false")
        if values.get("feet", "plan") not in FEET_MODES:
            raise ValueError(f"knobs for {mid}: feet is one of {', '.join(FEET_MODES)}")
        if any(not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v)
               for k, v in values.items() if k not in ("mirror", "feet")):
            raise ValueError(f"nonfinite tuning knob for {mid}")
        if "peak_ref" in values and not (cards[mid]["interval_s"][0] - 1e-6 <= values["peak_ref"]
                                         <= cards[mid]["interval_s"][1] + 1e-6):
            raise ValueError(f"knobs for {mid}: peak_ref is a card-time moment inside {cards[mid]['interval_s']}")
        if "peak_ref" in values and "peak_at" not in values:
            raise ValueError(f"knobs for {mid}: peak_ref needs peak_at (the world time it lands on)")
        if values.get("mirror") and not curves[mid].get("frames_mirror"):
            raise ValueError(f"knobs for {mid}: this reference has no mirrored curve")
        if any(values.get(k, 0) < 0 for k in ("blend", "ease_in", "ease_out")):
            raise ValueError(f"knobs for {mid}: blend / ease_in / ease_out are seconds >= 0")
        if values.get("tempo", 1) <= 0 or values.get("amplitude", 1) < 0:
            raise ValueError(f"invalid tempo or amplitude for {mid}")
        if "start" in values and "peak_at" in values:
            raise ValueError(f"knobs for {mid}: give start or peak_at, not both")
        lo, hi = cards[mid].get("src_shift_range_s") or [0.0, 0.0]
        if not lo - 1e-6 <= values.get("src_shift", 0.0) <= hi + 1e-6:
            raise ValueError(f"knobs for {mid}: src_shift must lie in {[lo, hi]} (the clip material this curve "
                             "carries around its window)")

    # Execute only the host's helper source; its prior() reads the host IR copies, not shot_code files.
    namespace = {"__file__": str(rdir / HELPER)}
    exec(HELPER_SRC, namespace)

    def trusted_prior(mid):
        c = curves[mid]
        w = object.__new__(namespace["Prior"])
        w.motion_id, w.card = mid, cards[mid]
        w.t0, w.t1, w.fps, w.frames = float(c["t0"]), float(c["t1"]), float(c["fps"]), c["frames"]
        w.contacts, w.duration = c.get("contacts"), len(w.frames) / w.fps
        w.frames_mirror, w.contacts_mirror = c.get("frames_mirror"), c.get("contacts_mirror")
        w.pad = c.get("pad")
        return w

    namespace["prior"] = trusted_prior
    resolved = {mid: namespace["resolve"](trusted_prior(mid), knobs[mid]) for mid in ids}

    def window(mid):
        t0, t1 = cards[mid]["interval_s"]
        kw = resolved[mid]
        return kw["start"], kw["start"] + (t1 - t0) / float(kw.get("tempo", 1))

    permitted, offsets, warnings = {}, {}, []
    for edit in edits:
        keys = set(edit) if isinstance(edit, dict) else set()
        required = {"actor_id", "motion_id", "interval_s", "joints", "reason"}
        if (not isinstance(edit, dict) or not required <= keys
                or keys - required - {"mode", "offset", "ramp_s", "basis", "diag"}):
            raise ValueError("each motion prior edit needs actor_id, motion_id, interval_s, joints, reason "
                             "(optional: mode, offset, ramp_s; a replace also basis + diag)")
        mode_ = edit.get("mode", "offset" if "offset" in edit else "replace")
        if mode_ not in ("offset", "replace") or (mode_ == "offset") != ("offset" in edit):
            raise ValueError("prior edit mode is 'offset' (with an offset map) or 'replace' (no offset)")
        mid = edit["motion_id"]
        if mid not in cards or edit["actor_id"] != cards[mid]["actor_id"]:
            raise ValueError(f"unknown actor/motion in prior edit: {mid}")
        t0, t1 = (float(x) for x in edit["interval_s"])
        a, b = window(mid)
        # Not fatal: a replan between rounds moves a motion's window under an edit the Coder wrote against the
        # old one, and one stale edit used to kill the render AND every rescue snapshot (d8lv90k0). An edit that
        # overhangs is clipped to the window, one with no overlap / no reason is dropped; both are recorded.
        if not isinstance(edit["reason"], str) or not edit["reason"].strip():
            warnings.append({"motion_id": mid, "actor_id": edit["actor_id"], "dropped_edit": [t0, t1],
                             "why": "prior edit without a reason"})
            continue
        if not (a <= t0 < t1 <= b):
            c0, c1 = max(t0, a), min(t1, b)
            if c1 - c0 < 1e-6:
                warnings.append({"motion_id": mid, "actor_id": edit["actor_id"], "dropped_edit": [t0, t1],
                                 "window": [a, b], "reason": edit["reason"][:300],
                                 "why": "prior edit lies outside the motion's window (plan revised?)"})
                continue
            warnings.append({"motion_id": mid, "actor_id": edit["actor_id"], "clipped_edit": [t0, t1],
                             "to": [c0, c1], "reason": edit["reason"][:300],
                             "why": "prior edit overhangs the motion's window"})
            edit = {**edit, "interval_s": [c0, c1]}
            if mode_ == "offset" and isinstance(edit.get("ramp_s", 0.15), (int, float)):
                edit["ramp_s"] = min(float(edit.get("ramp_s", 0.15)), (c1 - c0) / 2)
            t0, t1 = c0, c1
        joints = edit["joints"]
        if not isinstance(joints, list) or not joints or len(set(joints)) != len(joints):
            raise ValueError(f"invalid edited joints for {mid}: {joints!r}")   # structural: cannot be applied
        # A joint the host may not edit is DROPPED from this edit, not fatal: pelvis is the skeleton root, so a
        # rotation there composes on top of the entity's own yaw/rot and the global heading is counted twice
        # (the trace's root yaw and its pelvis quat disagree); the prior's own pelvis tilt is already folded
        # into hips + spine on import. The rest of the edit still applies, and the drop is recorded below.
        legal = set(allowed[kinds[edit["actor_id"]]]) - {"pelvis"}
        dropped = [j for j in joints if j not in legal]
        if dropped:
            warnings.append({"motion_id": mid, "actor_id": edit["actor_id"], "dropped_joints": dropped,
                             "reason": str(edit.get("reason") or "")[:300],
                             "why": "pelvis is the skeleton root (a rotation there double counts with the "
                                    "entity's own yaw/rot) or the joint is not part of this rig"})
            kept = [j for j in joints if j in legal]
            edit = {**edit, "joints": kept}
            if isinstance(edit.get("offset"), dict):
                edit = {**edit, "offset": {k: v for k, v in edit["offset"].items() if k in legal}}
            joints = kept
            if not kept:
                continue                                   # nothing legal left: the whole edit is dropped
        if mode_ == "offset":
            off = edit["offset"]
            if not isinstance(off, dict) or set(off) != set(joints):
                raise ValueError(f"offset edit for {mid}: offset must map exactly the listed joints")
            for j, v in off.items():
                keyed = isinstance(v, list) and v and isinstance(v[0], list)
                rows = v if keyed else [[None, v]]
                for row in rows:
                    ok = (isinstance(row, list) and len(row) == 2 and isinstance(row[1], list) and len(row[1]) == 3
                          and all(isinstance(x, (int, float)) and math.isfinite(x) for x in row[1])
                          and (row[0] is None or isinstance(row[0], (int, float))))
                    if not ok:
                        raise ValueError(f"offset edit for {mid}/{j}: [rx,ry,rz] or [[t,[rx,ry,rz]],...]")
            ramp = edit.get("ramp_s", 0.15)
            if not isinstance(ramp, (int, float)) or not 0 <= ramp <= (t1 - t0) / 2 + 1e-9:
                raise ValueError(f"offset edit for {mid}: ramp_s must be within half the edit window")
            offsets.setdefault(mid, []).append(edit)
        else:
            permitted.setdefault(mid, []).append(edit)
    # A replace over the frames where the clip turns the body upside down deletes the roll / flip itself (the
    # technique the window exists for): say so - the Coder decides, the host never undoes it.
    for mid, eds in permitted.items():
        kw, (c0, _) = resolved[mid], cards[mid]["interval_s"]
        a, b = window(mid)
        for ev in cards[mid].get("group_events") or []:
            if ev.get("kind") != "inversion":
                continue
            span = [ev.get("t_begin", ev["t"]), ev.get("t1", ev["t"])]
            w0, w1 = (kw["start"] + (x - c0 - float(kw.get("src_shift", 0.0))) / float(kw.get("tempo", 1.0))
                      for x in span)
            if w1 < a or w0 >= b:
                continue
            for ed in eds:
                legs = set(ed["joints"]) & {"l_hip", "r_hip", "l_knee", "r_knee", "spine"}
                if legs and ed["interval_s"][0] < w1 and w0 < ed["interval_s"][1]:
                    warnings.append({"motion_id": mid, "actor_id": ed["actor_id"], "covers_inversion": [
                        round(w0, 2), round(w1, 2)], "edit_interval_s": ed["interval_s"], "joints": sorted(legs),
                        "why": "this replace overwrites the frames where the reference turns the body upside "
                               "down (the roll / flip): the move is no longer performed. Prefer feet 'free' / "
                               "src_shift / an offset; keep the replace off these frames"})
    entities = {e["id"]: e for e in scene.get("entities", [])}
    report = {"schema": "pvg-prior-compose/1", "actors": {}, "edits": edits, "knobs": knobs, "warnings": warnings,
              "reference_sha256": hashlib.sha256(index.read_bytes() + b"".join(
                  (rdir / f"{mid}.curve.json").read_bytes() for mid in ids)).hexdigest()}
    for actor, mids in by_actor.items():
        mids = sorted(mids, key=lambda mid: window(mid)[0])
        e = entities.get(actor)
        if not e or e.get("category") != "person" or not e.get("track"):
            raise ValueError(f"prior actor {actor!r} missing from scene")
        track = e["track"]
        if not all("t" in row and "pos" in row and "yaw" in row for row in track):
            raise ValueError(f"prior actor {actor!r} requires timed root/yaw keys")
        _rig()  # make the CWM FK available to the trusted perform() foot-plant implementation
        own = [copy.deepcopy(row.get("pose") or {}) for row in track]
        moves = [(mid, resolved[mid]) for mid in mids]
        base = namespace["perform"](track, e.get("height", 1.75), moves, **perform_opts())
        counts = {mid: {"frames": 0, "authored_joints": set(), "prior_joints": set(), "offset_joints": set(),
                        "kept_frames": {}, "first_rotation": {}, "excursion_deg": {},
                        "expected_local_quat": {}, "authored_prior_quat": {},
                        "contact_ik_joints": set()} for mid in mids}
        fps = float(scene.get("fps") or curves[mids[0]]["fps"])
        for i, pose in base.items():
            t = float(track[i]["t"])
            mid = next((m for m in reversed(mids) if window(m)[0] - 1e-8 <= t
                        < window(m)[1] - 1e-8), None)
            if mid is None:
                continue
            chosen = set().union(*(set(ed["joints"]) for ed in permitted.get(mid, [])
                                   if ed["interval_s"][0] <= t < ed["interval_s"][1]))
            deltas = {}                    # joint -> local delta quaternion applied ON TOP of the prior
            for ed in offsets.get(mid, []):
                a_, b_ = ed["interval_s"]
                if not a_ <= t < b_:
                    continue
                ramp = float(ed.get("ramp_s", 0.15))
                w = 1.0 if ramp <= 0 else max(0.0, min(1.0, (t - a_) / ramp, (b_ - t) / ramp))
                w = w * w * (3 - 2 * w)
                for joint, v in ed["offset"].items():
                    deltas[joint] = namespace["_qpow"](namespace["_q_euler"](_offset_at(v, t)), w)
            contact_joints = set()
            for contact in scene.get("contacts") or []:
                if (contact.get("mode", "ik") != "ik" or contact.get("a") != actor or
                        not float(contact.get("t0", 0)) <= t < float(contact.get("t1") or scene.get("nframes", len(track)) / fps)):
                    continue
                part = contact.get("part_a", "")
                side = part[:1]
                if side in ("l", "r") and part[1:] in ("_hand", "_wrist", "_foot", "_ankle"):
                    contact_joints.update((f"{side}_shoulder", f"{side}_elbow") if part.endswith(("hand", "wrist"))
                                          else (f"{side}_hip", f"{side}_knee"))
            final = dict(own[i])
            for joint, value in pose.items():
                if joint in finger_joints:  # HY has no fingers; drawn grip or Coder owns these joints.
                    continue
                q = namespace["_q_euler"](value)
                first = counts[mid]["first_rotation"].setdefault(joint, q)
                angle = math.degrees(2 * math.acos(min(1.0, abs(sum(a * b for a, b in zip(first, q))))))
                counts[mid]["excursion_deg"][joint] = max(counts[mid]["excursion_deg"].get(joint, 0), angle)
                frame = round(t * fps)
                on_frame = abs(t - frame / fps) < 1e-5
                if joint in chosen and joint in final:
                    counts[mid]["authored_joints"].add(joint)
                    if on_frame:
                        counts[mid]["authored_prior_quat"].setdefault(joint, {})[str(frame)] = [
                            round(float(v), 7) for v in q]
                    continue
                if joint in deltas:        # offset edit: the prior's own rhythm, re-aimed / extended locally
                    q = namespace["_qmul"](q, deltas[joint])
                    value = namespace["_near"](namespace["_euler_q"](q), value)
                    counts[mid]["offset_joints"].add(joint)
                final[joint] = value
                counts[mid]["prior_joints"].add(joint)
                if joint in contact_joints:
                    counts[mid]["contact_ik_joints"].add(joint)
                    continue
                kept = counts[mid]["kept_frames"]
                kept[joint] = kept.get(joint, 0) + 1
                if on_frame:
                    counts[mid]["expected_local_quat"].setdefault(joint, {})[str(frame)] = [
                        round(float(v), 7) for v in q]
            track[i]["pose"] = final
            counts[mid]["frames"] += 1
        report["actors"][actor] = {mid: {"frames": c["frames"],
            "window_s": [round(window(mid)[0], 4), round(window(mid)[1], 4)],
            "burst_peak_s": _peak_world(cards[mid], resolved[mid]),
            "peak_ref_world_s": (_peak_world(cards[mid], resolved[mid], knobs[mid]["peak_ref"])
                                 if "peak_ref" in knobs[mid] else None),
            "mirror": bool(resolved[mid].get("mirror")),
            "beat_s": cards[mid].get("beat_s"),
            "prior_joints": sorted(c["prior_joints"]), "authored_joints": sorted(c["authored_joints"]),
            "offset_joints": sorted(c["offset_joints"]),
            "contact_ik_joints": sorted(c["contact_ik_joints"]),
            "expected_local_quat": c["expected_local_quat"],
            "authored_prior_quat": c["authored_prior_quat"],
            "prior_motion_joints": sorted(j for j, excursion in c["excursion_deg"].items()
                if excursion >= 12 and c["kept_frames"].get(j, 0) * 2 >= c["frames"])}
            for mid, c in counts.items()}
    # Body first: a held prop is posed by the hand it is attached to; its own track keys inside the hold are
    # dead (the bake overrides them). Say so instead of letting a hand-authored prop path look meaningful.
    ignored = {}
    for e in scene.get("entities", []):
        for a in e.get("attach") or []:
            if str(a.get("joint", "")).endswith(("_hand", "_wrist")):
                t0_, t1_ = float(a.get("t0", 0.0)), a.get("t1")
                n = sum(1 for k in e.get("track") or []
                        if t0_ <= float(k.get("t", 0.0)) and (t1_ is None or float(k.get("t", 0.0)) < float(t1_)))
                if n:
                    ignored[e["id"]] = ignored.get(e["id"], 0) + n
    if ignored:
        report["held_prop_track_keys_ignored"] = ignored
    return report


def load_index(p) -> list:
    try:
        return list(json.loads(index_path(p).read_text()).get("motions") or [])
    except (OSError, ValueError):
        return []


def load_cards(p) -> list:
    out = []
    for mid in load_index(p):
        try:
            out.append(json.loads((ref_dir(p) / f"{mid}.card.json").read_text()))
        except (OSError, ValueError):
            continue
    return out


def clear(p) -> None:
    """HY off after a reference run: remove the reference state and its shot_code copies."""
    for f in (index_path(p),):
        if f.exists():
            f.unlink()
    if ref_dir(p).exists():
        shutil.rmtree(ref_dir(p))
    sync_code(p)


HELPER_SRC = '''"""HOST-OWNED (rewritten by the harness; do not edit): HY-Motion reference curves for this take.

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
'''
