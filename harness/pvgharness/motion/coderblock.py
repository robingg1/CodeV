"""The Coder's MOTION PRIOR block: which intervals carry a prior, which knobs it has, and how it is measured.

Kept in ``motion/`` (next to the producer) so the only thing ``agents/coder.py`` does is paste
``prior_block(prod)`` into its system prompt and call ``rebake(prod)`` before a dry run. The block is
generated from the host's own catalog + assets, never from a free-text description the Coder could misread.
"""
from __future__ import annotations

import json
from pathlib import Path

from . import knobs

_HEAD = """MOTION PRIOR (a real motion prior is bound to this take)

{rows}
Those joints' per-frame values in shot_code/ir_plan.json ARE the prior inside those windows: keep them and
build the rest of the body / prop / scene around them. Outside the windows, and for every unmasked joint
inside them, the body performance is still yours. Root path, yaw, timing, camera and set dressing are the
plan's in every case.

The prior is NOT a dead pose lock - it is an asset with knobs. Edit shot_code/pose_knobs.json (seeded with
the host's defaults) and the harness re-bakes shot_code/ir_plan.json before your next dry_run:

  tempo.scale      r, {tlo}..{thi}   source seconds per world second. 1 = as bound, >1 = faster
                                     (something that happens at t with r=1 happens at t0+(t-t0)/r),
                                     <1 = slow motion. Needs source headroom: {avail}
  tempo.phases     [{{"from":0,"to":0.4,"scale":0.6}},{{"from":0.4,"to":1,"scale":1.4}}] - piecewise rate over
                                     interval fractions (charge slow, strike fast). Must cover [0,1].
  amplitude.scale  a, {alo}..{ahi}   joint excursion multiplier on every masked joint: 0 = rest pose,
                                     1 = as generated, 1.2 = 20% wider / higher. Knees and elbows are
                                     guarded against bending backwards; where the guard clamps, the
                                     amplitude check reports unobservable - it is not a pass you can claim.
  amplitude.joints {{"l_shoulder": 1.3}}  per-joint override of amplitude.scale.
  align.at_s       T                move the motion's energy peak to world time T (a contact / hit beat).

A knob outside its range, an unknown knob or an unknown joint is REJECTED (logged, the previous value kept)
- it is never silently clamped into something plausible. Turning a knob never changes root path, yaw or
timing; ask with report_plan_issue if the plan itself is what is wrong.

Precision comes from measurement, not from mental maths: dry_run reports
test_motion_prior_pose_deviation / _tempo / _amplitude / _no_reversal / _staging, all measured on the
ACTUAL trace (joint rotations and root positions). If one of them cannot observe what it needs it says
"unobservable" - that is not a pass.
{extra}"""


def _catalog(p):
    path = p.ir_dir / "hy_motion" / "catalog.json"
    if not path.is_file():
        return []
    try:
        return list(json.loads(path.read_text()).get("entries") or [])
    except (OSError, ValueError):
        return []


def prior_block(p) -> str:
    """System-prompt section for the Coder ("" when no prior is bound). Also seeds pose_knobs.json once."""
    from . import reference

    if reference.load_cards(p):
        return ""                   # reference mode: the block is in the round task (round_block), not the system
    entries = _catalog(p)
    if not entries:
        return ""
    try:
        knobs.write_defaults(p, entries)
    except OSError:
        pass
    rows, avail, extra = [], [], []
    for e in entries:
        try:
            asset = json.loads(Path(e["asset"]).read_text())
        except (OSError, ValueError):
            continue
        par = asset.get("parametric") or {}
        src = par.get("source") or {}
        avail.append(float(src.get("available_s") or 0.0))
        t0, t1 = e["interval_s"]
        line = (f"  {e['actor_id']} / {e['motion_id']} [{t0:g},{t1:g}) s — "
                f"{len(e.get('joint_mask') or [])} joints locked"
                + (" (all local joints except pelvis)" if len(e.get("joint_mask") or []) >= 16 else
                   " (torso + legs; the ARMS are yours: hand-prop span, close the grip on the prop)"))
        peak = par.get("baseline_centroid_world_s")
        if peak is not None:
            line += f"; motion-energy centroid at {peak:g} s (the tempo / align reference)"
        if par.get("align_at_s") is not None:
            line += f"; aligned to beat {par['align_at_s']:g} s"
        rows.append(line)
    stage = p.ir_dir / "hy_motion" / "stage.json"
    if stage.is_file():
        try:
            doc = json.loads(stage.read_text())
            for eng in doc.get("engagements") or []:
                if eng.get("status") == "unobservable":
                    extra.append(f"  staging engagement {eng.get('engagement')}: unobservable ({eng.get('reason')})")
                elif eng.get("corrections"):
                    extra.append(f"  staging engagement {eng.get('engagement')} @{eng.get('at_s')}g s: "
                                 f"{json.dumps(eng['corrections'], ensure_ascii=False)}")
        except (OSError, ValueError):
            pass
    if extra:
        extra = ["Multi-actor staging the host applied to the plan's root curves (do not undo it):"] + extra
    return _HEAD.format(rows="\n".join(rows), tlo=knobs.TEMPO_RANGE[0], thi=knobs.TEMPO_RANGE[1],
                        alo=knobs.AMPLITUDE_RANGE[0], ahi=knobs.AMPLITUDE_RANGE[1],
                        avail=f"{min(avail):.2f} s of source available" if avail else "unknown",
                        extra=("\n" + "\n".join(extra)) if extra else "")


def rebake(p, log=None) -> dict:
    """Re-apply shot_code/pose_knobs.json before a dry run / round. No-op when nothing is bound."""
    try:
        return knobs.rebake_production(p, log=log)
    except (OSError, ValueError, TypeError) as exc:      # a knob file must never break a Coder round
        if log:
            log("hy knobs", error=f"{type(exc).__name__}: {exc}")
        return {"changed": False, "rejected": {"_": f"{type(exc).__name__}: {exc}"}}


_REF_HEAD = """MOTION PRIOR (HY-Motion reference for the hard moves - and, in a performance scene, the lively
walk / step / retreat moves - of this take)

A motion generator (HY-Motion 1.0) performed each hard move below from an English body-only description. It is
PRIOR KNOWLEDGE of how the move is done - which limbs lead, the rhythm (gather -> burst -> settle), how far each
limb travels, where the feet stay planted - NOT a lock. You own the performance and ADAPT it to this case:
overall speed and where the burst lands, force / extension, which way the body and the strike face, stance
width, how the hands sit on a prop. The proxy only plans the video: clearly readable and in rhythm, not
millimetre-exact. Root path / yaw stay the plan's.

KINEMATIC ORDER (never invert it): body -> hand -> held object. The performed body (this reference, adapted)
moves the hand; a held prop is ATTACHED to that hand and goes wherever the swing takes it (use hold() below).
Never key a prop's path / angle / landing point in world space and then IK the arms onto it: that makes the
person chase the prop, the arms fold or flip, and the body's rhythm and the prop's swing fall apart. Where the
prop / fist / foot lands is a CONSEQUENCE: to change it, change the body (peak_at, tempo, amplitude, an offset
edit that extends the arm, the wrist that aims the prop) - or ask the Planner to move the root
(report_plan_issue) - not the prop. Impact = the planned technique's moment in the clip (the card's "impact"
event; else its strongest burst): it lands on the plan's beat with peak_at (+ peak_ref = which card moment).

The tool (host-owned shot_code/motion_prior.py; runs inside make_spec.py):
    from motion_prior import perform, prior, hold
    poses = perform(ents["<actor>"]["track"], ents["<actor>"]["height"],
                    ["<motion_id>", ("<motion_id>", {{"tempo": 1.2, "amplitude": 0.9, "peak_at": 4.9,
                                                      "peak_ref": 3.42, "mirror": True}})])
    for i, pose in poses.items():               # {{track index: pose}}: the reference ON the plan's root -
        ents["<actor>"]["track"][i]["pose"] = pose   # stance feet planted (no foot slide), pelvis lean kept
    h = hold("<prop>", "<actor>", t_grab, t_release, hand="r_hand", grip=0.3,    # prop +X = its long axis
             second_hand="l_hand", second_grip=0.85)                             # metres from its origin
    ents["<prop>"].setdefault("attach", []).extend(h["attach"]); spec.setdefault("contacts", []).extend(h["contacts"])
    W = prior("<motion_id>"); W.pose(t, tempo=, amplitude=, start=); W.card    # raw sampling / the card
tempo > 1 = faster; amplitude scales every angle about rest; start moves the move in time, peak_at instead puts
the card moment peak_ref (card time, e.g. an event of its table; default the strongest burst) at that world
time; mirror plays the clip left <-> right (a left-leg kick becomes a right-leg kick; exact, both curves are
baked); src_shift (s, within the card's src_shift_range_s) slides the window over the generated clip: +0.2 plays
the clip's material from 0.2 s later, -0.2 from 0.2 s earlier (the neighbouring window's part of the same clip) -
use it when HY did the move a little early / late and it sits in the next window (H4 says so with the number);
feet "free" keeps the reference's leg angles instead of planting the stance feet on the plan's root (a roll /
flip / handstand has no stance foot: planting bends the legs out of it; the host default for a window whose
clip turns the body upside down); a finished move holds its last pose until the next one;
`ease` (0.25 s) blends in / out of your own pose at each run's ends. hold() attaches the prop to the hand's palm
(rot [0,0,0]: prop +X along the hand's handle axis; pass rot= to seat it differently) and puts the second palm
on the same prop with a contacts IK; give the prop no track keys while it is held.
{rig}{seed}
{cards}
PRIOR CONTRACT - the reference is right by default: keep its direction, its limbs and its rhythm. Adapt it only
where the card's measurements (events, "health" H1-H5) or the Body Inspector show a problem, in this order, and
stop as soon as it reads right:
  1. orientation: "mirror" when the clip does the planned technique with the other side (the host already
     suggests it: see "orientation"). H5 (the body travels another way than the plan's root): mirror if the
     mirrored residual is small; if the PLAN's direction is what is wrong, report_plan_issue with the numbers.
     Never turn the body against the plan's root yaw yourself.
  2. timing: peak_at + peak_ref (pick the event of the table that IS the planned impact), tempo; src_shift when
     the planned technique (a kick, a roll's "inversion" = body upside down) happens in a NEIGHBOURING window
     of the same clip - shift this window onto it and shift / damp the neighbour so it is not done twice.
  3. size: amplitude (an H2 marked mild is fixed by amplitude 0.7; a loco window by staying <= 0.85). Never
     shrink a roll / flip with amplitude or cover its "inversion" frames with a replace: the body must still
     turn over. A knee bent the wrong way in a roll is usually the foot planting: feet "free" first.
  4. local: OFFSET edits on the few joints that must aim / reach (a wrist on a prop, an elbow that extends).
  5. last resort: mode "replace" for a short window, with "basis" (exaggerated | non_biomechanical |
     semantic_mismatch | contact_target) and "diag" = the card ids it answers (["<motion_id>:H4"], or
     "body_inspector"); contact_target needs no diag. test_motion_prior_rewrite_justified fails a replace
     without them.
  One technique, once: the events table lists the whole generated clip. If the clip's kick / strike also sits in
  a NEIGHBOURING window (a kick in the run-up), adapt that window too (amplitude / an offset that keeps the leg
  down, or move the kick with peak_at) - test_motion_prior_no_duplicate_technique measures the final body.
  Each hard move must be visibly PERFORMED in its window (test_motion_prior_reference_performed). dry_run prints
  PRIOR STATUS: what the host composed with your knobs and edits, and the kicks / strikes the body now does.
The host recomposes trusted reference curves AFTER make_spec.py and BEFORE the bake, with the knobs of
shot_code/motion_prior_edits.json (a move you do not list there keeps the host default: its strongest burst on
the plan's beat, the same as the seeded PRIOR_MOVES - mirror any knob you change in both places). Whole-frame
authored poses inside hard windows are replaced by the prior unless you declare a local adaptation there.
Prefer OFFSET edits: a local rotation [rx,ry,rz] (deg, constant or keyed [[t,[rx,ry,rz]],...]) applied ON TOP
of the prior with a smooth ramp (ramp_s, default 0.15 s) - the joint keeps the prior's timing, it is only
re-aimed / extended. Use mode "replace" (your authored angles win) only for a short window the prior cannot
serve, and say why. Example:
  {{"knobs": {{"wk_chop": {{"peak_at": 9.0, "peak_ref": 8.62, "amplitude": 1.1}}}}, "edits": [
    {{"actor_id": "wukong", "motion_id": "wk_chop", "interval_s": [8.3, 9.0],
      "joints": ["r_elbow", "r_wrist"], "offset": {{"r_elbow": [0, 25, 0], "r_wrist": [0, 0, -30]}},
      "reason": "open the elbow so the staff reaches forward; aim the staff along the chop"}},
    {{"actor_id": "wukong", "motion_id": "wk_step", "interval_s": [7.4, 7.9], "mode": "replace",
      "joints": ["r_hip", "r_knee"], "basis": "semantic_mismatch", "diag": ["wk_step:H4"],
      "reason": "the clip kicks during the step; the plan's only kick is wk_chop's"}}]}}
Never clamp or flip joints after an IK to force a pose: a joint pinned at a limit while the reference moves is
a failed adaptation (test_motion_prior_no_pinned_joint). Keep the useful reference body motion, and adapt the
parts that do not fit the scene rather than filtering out an entire prior. Finger/thumb joints of humanoid_pro
can be authored directly (HY has no finger curve)."""

_RIG_PRO = """
Body of {actors}: proxy_scene rig "humanoid_pro" (set by the host) = "humanoid_plus" (the joints below) with the extra body
DRAWN, so the moves above read on the silhouette:
- torso = three segments, spine (lower belly) -> spine2 (waist) -> chest. spine2 is the one that folds: a bow, a
  waist curl or a coil now bends at the waist instead of staying one straight tube;
- l_collar / r_collar carry a shoulder pad that clears the chest, so a shrug or a reach lifts / rounds the shoulder;
- each hand is a two-piece gripper: l_fingers / l_thumb (+ r_). Closed (zero) it is the same slab as the plain
  hand; open, the two halves swing apart about X.
spine2 / collar / toe keep exactly the meaning they have on humanoid_plus (below), and the FK is the same, so your
own poses and IK need no change.

The gripper carries no prior: HY-Motion has no finger motion. A held prop is attached to the leading palm
("r_hand" / "l_hand") with hold(); a two-hand prop puts the OTHER palm on a second point of the same rigid prop
(hold(..., second_hand=, second_grip=) = a contacts IK), never a second attach. The host opens each gripper for an
attach or a hand-to-prop contact; authored finger/thumb angles take precedence. The bare HY clip has no prop:
keep its torso / stance / arm timing, let the leading arm swing the prop, and adapt only the leading wrist (how
the prop is aimed) and elbow (reach) with offset edits. If the second palm cannot reach, move the second grip
along the prop or re-aim the leading wrist - never key the prop's arc and drag both arms after it.
Use hand_style={{"l":"omit","r":"omit"}} when free hands should be omitted from the proxy.
For free hands during footwork or running, choose hand_style={{"l":"relaxed","r":"relaxed"}} on the L3
actor. Use "simple" on incidental distant hands; leave contact hands on their rig or author their grip.
Author finger acting on the L3 actor in three.js DSL: use hand_pose for independent digit spread and joint
flexion, and hand_curl for coordinated opening/closing. Choose curves to match the beat; see the render API.
Manually opened gripper: l_fingers rx=+a and l_thumb rx=-a (~17 deg for a 5 cm shaft).
"""

_RIG_PLUS_BODY = """Body of {actors}: proxy_scene rig "humanoid_plus" (set by the host) = the 17 joints + spine2 (spine -> spine2 -> chest,
bends like spine), l_collar / r_collar (chest -> collar -> shoulder: l_collar rx > 0 / r_collar rx < 0 shrug,
l_collar rz < 0 / r_collar rz > 0 bring the shoulder forward) and l_toe / r_toe (ball of the foot, ry < 0 lifts
the toes). The reference drives them; with them at zero the body is the 17-joint one (same IK, same surface), so
your own poses / IK need no change. Keep the reference's collar / spine2 / toe values unless the case needs
otherwise (a reach, a shrug, a toe push-off or a pointed foot lives in them).
"""

_RIG_PLUS = """Body of {actors}: proxy_scene rig "humanoid_plus" (set by the host) = the 17 joints + spine2 (spine -> spine2 -> chest,
bends like spine), l_collar / r_collar (chest -> collar -> shoulder: l_collar rx > 0 / r_collar rx < 0 shrug,
l_collar rz < 0 / r_collar rz > 0 bring the shoulder forward) and l_toe / r_toe (ball of the foot, ry < 0 lifts
the toes). The reference drives them; with them at zero the body is the 17-joint one (same IK, same surface), so
your own poses / IK need no change. Keep the reference's collar / spine2 / toe values unless the case needs
otherwise (a reach, a shrug, a toe push-off or a pointed foot lives in them).

"""


_SEEDED = """
make_spec.py was SEEDED by the host with perform(...) for every hard move below (the PRIOR_MOVES block): the
reference is your STARTING POINT, already on the plan's root, each move's strongest burst already on the plan's
beat (peak_at / peak_ref) when the plan gives one, mirrored when the host suggests it. Keep it where it reads
right; tune tempo / amplitude / peak_at / peak_ref / mirror per move in
PRIOR_MOVES (and the same knobs in motion_prior_edits.json); adapt only what the case needs (a wrist that aims the
held prop, an elbow that reaches, the chest toward a target) - with offset edits, not rebuilt poses. Your frame loops must begin from each track row's seeded pose in hard windows; assigning
a complete procedural pose to all rows discards every prior even while PRIOR_MOVES remains in the file. Retain
the useful leg/torso/arm rhythm and adapt local contact joints. Delete a move from PRIOR_MOVES only if the
reference is clearly the wrong move, and explain that decision.
"""


def _bursts_text(c) -> str:
    return " | ".join(f"burst {b['t0']:g}-{b['t1']:g}s peak {b['peak_s']:g}s ({b['lead'].replace('_', ' ')} "
                      f"leads)" for b in c["rhythm"]["bursts"]) or "no clear burst (steady)"


def card_text(c) -> str:
    """One reference card in full (the pre-compact Coder text; also what the prior_card tool returns)."""
    t0, t1 = c["interval_s"]
    rom = ", ".join(f"{g.replace('_', ' ')} {v}°" for g, v in c["range_of_motion_deg"].items())
    fc = c.get("foot_contacts")
    feet = (f"  feet planted: left {fc['left']:.0%}, right {fc['right']:.0%} of the window\n" if fc else "")
    prov = c.get("provenance") or {}
    return (f"- {c['actor_id']} / {c['motion_id']} [{t0:g},{t1:g}) s: \"{c['intent']}\"\n"
            + ("  class: LIVELINESS (a walk / step / retreat inside the performance, not a technique): keep its "
               "gait timing and weight shift; host default amplitude 0.85, never exaggerate it into a strut\n"
               if c.get("prior_class") == "loco" else "")
            + (f"  generated from: \"{prov['text']}\"\n" if prov.get("text") else "")
            + f"  rhythm: {_bursts_text(c)}\n"
            + (f"  plan beat (impact): {c['beat_s']:g} s\n" if c.get("beat_s") is not None else "")
            + _measured(c)
            + f"  range of motion (summed Euler change from its start pose): {rom}\n" + feet + _keyposes(c))


def _rig_text(cards) -> str:
    plus = sorted({c["actor_id"] for c in cards if c.get("rig") == "humanoid_plus"})
    pro = sorted({c["actor_id"] for c in cards if c.get("rig") == "humanoid_pro"})
    return ((_RIG_PRO + _RIG_PLUS_BODY).format(actors=", ".join(pro)) if pro
            else _RIG_PLUS.format(actors=", ".join(plus)) if plus else "")


def _hk(c) -> dict:
    """The host default knobs shown for a card: the clip-level ones (reference.host_knobs) when reference_block
    stamped them, else the card's own default_knobs."""
    from .reference import default_knobs

    return c["_host_knobs"] if "_host_knobs" in c else default_knobs(c)


_V2_NOTE = """
MOTION PRIOR v2 (this take):
- Priors exist only for the techniques and the run-up / landing that belongs to them. Each technique CHAIN is ONE
  generated clip (the card's provenance "group"); its cards are consecutive pieces of that clip and share one
  timing (host default: one "start" shift that puts the clip's impact on the plan's beat). Retime a chain as a
  whole - give every card of the group the same shift / tempo - or you cut the clip apart.
- Every other lively move (a walk, a run, steps, turning around) has NO prior: animate it yourself, and write its
  JOIN into / out of the clip: match the clip's first / last pose and speed (a run-up's stride phase, the
  weight dropping before a take-off, the recovery step after a landing). perform() knobs for the joins:
  ease_in / ease_out (s, smoothstep + rotation-domain blend from / to your own pose at the chain's ends) and
  blend (s, cross-fade into this move when it starts a DIFFERENT clip; both clips keep moving through it,
  0 = hard cut). The host default is a {blend:g} s cross-fade between clips.
- The root inside a prior window is the CLIP's (adopt_root, seeded when the plan is advice): its travel speed
  profile, take-off and flight height, anchored on the plan's window ends. Change it (xy="plan" keeps the
  plan's path, z=False keeps the plan's height) or move the ends themselves when the picture needs it.
"""


def reference_block(cards, seeded=False, compact=None, max_chars=None) -> str:
    """The MOTION PRIOR section. compact / max_chars default to [hy_motion].coder_block / .coder_block_chars;
    "full" (the default) is the original text, byte for byte. Under [motion_prior_v2] the cards show the clip-level
    host knobs and a v2 note is appended."""
    from .. import config

    if config.motion_prior_v2():
        from .reference import blend_s, host_knobs

        host = host_knobs(cards)
        cards = [{**c, "_host_knobs": host.get(c["motion_id"], {})} for c in cards]
        return _reference_block(cards, seeded, compact, max_chars) + _V2_NOTE.format(blend=blend_s())
    return _reference_block(cards, seeded, compact, max_chars)


def _reference_block(cards, seeded=False, compact=None, max_chars=None) -> str:
    mode, budget = coder_block_mode()
    compact = (mode == "compact") if compact is None else compact
    if compact:
        return _compact_block(cards, seeded, budget if max_chars is None else max_chars)
    return _REF_HEAD.format(seed=_SEEDED if seeded else "", cards="\n".join(card_text(c) for c in cards),
                            rig=_rig_text(cards))


def coder_block_mode() -> tuple:
    """([hy_motion].coder_block "full" | "compact", [hy_motion].coder_block_chars)."""
    from .. import config

    mode = str(config.setting("hy_motion", "coder_block", "full", "PVG_HY_CODER_BLOCK")).strip().lower()
    chars = int(config.setting("hy_motion", "coder_block_chars", 28000, "PVG_HY_CODER_BLOCK_CHARS"))
    return ("compact" if mode == "compact" else "full"), chars


# ---------------------------------------------------------------- compact cards (coder_block = "compact")
# Why: a case with many HY windows (2gnst: 44 cards, 39 of them loco) put 70-160k characters of cards into the
# Coder's round task - ~60% of it per-joint key-pose Euler angles - and the round died of context (provider 400
# after history trimming, 40k-token truncated replies, 900 s timeouts). The body is performed by the HOST
# (perform() + the post-make_spec recomposition), not from this text, so the compact cards keep what a DECISION
# needs (timing, beat, events, orientation, knobs, severe health, the peak pose's main joints) and leave the rest
# to prior_card(motion_id) / prior(mid).card / .pose(t).

_COMPACT_NOTE = """
COMPACT CARDS: the cards below keep what you decide with (timing, plan beat, clip events, orientation, default
knobs, the health problems, the peak pose's main joints). The FULL card of a move (generation prompt, range of
motion, every key pose) is one call away: the prior_card("<motion_id>") tool, or in make_spec.py
prior("<motion_id>").card / .pose(t) for exact angles at any time. The host performs every move on the body
whether or not you read its full card. Liveliness windows (walk / run / step / retreat inside the performance)
are one row each in the LIVELINESS table: keep their gait timing and weight shift (host default amplitude 0.85,
never exaggerate them into a strut); they need no adaptation unless a row shows a problem.
"""

PEAK_JOINTS = 6     # joints of the peak key pose shown on a compact hard card (largest change from the start pose)


def _strongest_t(c):
    ie = c.get("impact_event")
    if ie and ie.get("t") is not None:
        return float(ie["t"])
    bursts = (c.get("rhythm") or {}).get("bursts") or []
    if bursts:
        return float(max(bursts, key=lambda b: b.get("peak_speed_deg_s", 0.0))["peak_s"])
    return None


def _peak_pose(c, n=PEAK_JOINTS) -> str:
    """The key pose nearest the impact / strongest burst, its n joints that moved most from the window's start."""
    kp = c.get("keyposes") or []
    t = _strongest_t(c)
    if not kp or t is None:
        return ""
    k = min(kp, key=lambda k: abs(float(k["t"]) - t))
    start = kp[0]["pose"]
    moved = sorted(k["pose"].items(), key=lambda jv: -max(abs(a - b) for a, b in zip(jv[1], start.get(jv[0],
                                                                                                    [0, 0, 0]))))
    body = " ".join(f"{j}={[int(round(x)) for x in v]}" for j, v in moved[:n])
    return f"  peak pose t={float(k['t']):g}s (main joints, rig Euler deg): {body}\n" if body else ""


def _health_compact(c) -> list:
    hs = c.get("health")
    if hs == []:
        return ["  health: ok - keep the reference"]
    out = [f"  [{h['id']} {h['severity']}] {h['text']}" for h in hs or [] if h.get("severity") == "severe"]
    mild = [h["id"].split(":")[-1] for h in hs or [] if h.get("severity") != "severe"]
    if mild:
        out.append(f"  mild: {', '.join(mild)} (prior_card shows them)")
    return out


def _card_compact(c, level=0) -> str:
    """A hard move's compact card. level 1 drops the neighbouring windows' events, level 2 also the peak pose."""
    t0, t1 = c["interval_s"]
    keep = []
    for line in _measured(c).splitlines():
        if line.startswith("  [") or line.startswith("  health:"):
            continue                                   # health: severe in full, mild by id (below)
        if level >= 1 and line.startswith("  same clip, other windows:"):
            continue
        keep.append(line)
    return (f"- {c['actor_id']} / {c['motion_id']} [{t0:g},{t1:g}) s: \"{c['intent']}\"\n"
            + f"  rhythm: {_bursts_text(c)}\n"
            + (f"  plan beat (impact): {c['beat_s']:g} s\n" if c.get("beat_s") is not None else "")
            + "".join(x + "\n" for x in keep + _health_compact(c))
            + (_peak_pose(c) if level < 2 else ""))


def _loco_row(c, level=0) -> str:
    from .reference import default_knobs

    t0, t1 = c["interval_s"]
    intent = c["intent"] if level < 1 else c["intent"][:60] + ("..." if len(c["intent"]) > 60 else "")
    hs = c.get("health") or []
    sev = [h for h in hs if h.get("severity") == "severe"]
    mild = [h["id"].split(":")[-1] for h in hs if h.get("severity") != "severe"]
    health = "; ".join([f"[{h['id'].split(':')[-1]} severe] {h['text'] if level < 2 else h['text'][:140]}"
                        for h in sev] + ([f"mild {','.join(mild)}"] if mild else [])) or "ok"
    al = c.get("alignment") or {}
    mir = " mirrored" if c.get("mirror_default") else ""
    res = f", residual {al['residual_deg']:+d}°" if al.get("status") == "compared" and sev else ""
    return (f"  {c['motion_id']} ({c['actor_id']}) [{t0:g},{t1:g}) \"{intent}\"; knobs "
            f"{_hk(c) or '{}'}{mir}{res}; health {health}\n")


def _compact_block(cards, seeded, max_chars) -> str:
    hard = [c for c in cards if c.get("prior_class") != "loco"]
    loco = [c for c in cards if c.get("prior_class") == "loco"]
    rig = _rig_text(cards)
    seed = _SEEDED if seeded else ""
    text = ""
    for level in (0, 1, 2):
        rows = [_card_compact(c, level) for c in hard]
        if loco:
            rows.append("LIVELINESS windows (one row each; motion (actor) [window) \"intent\"; host default knobs; "
                        "health):\n" + "".join(_loco_row(c, level) for c in loco))
        text = _REF_HEAD.format(seed=seed + _COMPACT_NOTE, cards="\n".join(rows), rig=rig)
        if len(text) <= max_chars:
            return text
    return text + (f"\n(MOTION PRIOR above is {len(text)} chars, over the {max_chars} budget even when compact: "
                   f"{len(hard)} hard moves + {len(loco)} liveliness windows; read single cards with prior_card.)")


def _ev(e) -> str:
    if e["kind"] == "airborne":
        return f"airborne {e['t']:g}-{e.get('t1', e['t']):g}s (pelvis +{e.get('lift_m', 0):.2f} m)"
    if e["kind"] == "inversion":
        return (f"inversion (body upside down) peak {e['t']:g}s, until {e.get('t1', e['t']):g}s "
                f"(legs {e.get('legs_over_head_m', 0):.2f} m above the head)")
    size = f"ankle {e['height_m']:.2f} m" if "height_m" in e else f"wrist {e.get('speed_ms', 0):.1f} m/s"
    return f"{e['limb']} {e['kind']} {e['t']:g}s ({size})"


def _measured(c) -> str:
    """The card's measurements as Coder text: plan's techniques, clip events (this window + neighbours of the same
    generated clip), orientation, default knobs, health. Card time = world time at start = window start, tempo 1."""
    from .reference import default_knobs

    out = []
    exp = c.get("expected_events")
    if exp is not None:
        out.append("  plan asks: " + (", ".join(f"{x['limb'] or 'either side'} {x['kind']}" for x in exp)
                                      or "no strike / kick (a movement)"))
    mine = c.get("events") or []
    others = [e for e in c.get("group_events") or [] if e.get("motion_id") != c["motion_id"]]
    if c.get("events") is not None:
        out.append("  clip events here (card time, as played by default): "
                   + ("; ".join(_ev(e) for e in mine) or "none"))
        if others:
            out.append("  same clip, other windows: " + "; ".join(f"{_ev(e)} in {e['motion_id']}" for e in others))
    if c.get("impact_event"):
        ie = c["impact_event"]
        out.append(f"  impact: the {ie['limb']} {ie['kind']} at {ie['t']:g}s (card time) = the planned technique")
    al = c.get("alignment") or {}
    if "mirror_default" in c:
        txt = ("MIRRORED by default (the clip did the planned technique with the other side)"
               if c["mirror_default"] else "as generated")
        if al.get("status") == "compared":
            txt += (f"; travel {al['clip_travel_rel_deg']:+d} deg from facing vs plan {al['plan_travel_rel_deg']:+d} "
                    f"-> residual {al['residual_deg']:+d} deg (mirror would give "
                    f"{al.get('residual_other_mirror_deg', 0):+d})")
        out.append("  orientation: " + txt)
    lift = (c.get("root_in_clip") or {}).get("pelvis_lift_vs_standing_m")
    if lift:
        out.append(f"  pelvis vs standing height in the clip: {lift[0]:+.2f}..{lift[1]:+.2f} m")
    out.append(f"  host default knobs: {_hk(c) or 'none (start at the window, tempo 1)'}")
    for h in c.get("health") or []:
        out.append(f"  [{h['id']} {h['severity']}] {h['text']}")
    if c.get("health") == []:
        out.append("  health: no problem measured - keep the reference")
    return "".join(x + "\n" for x in out)


def prior_status(tr, root) -> str:
    """dry_run's PRIOR STATUS: per move, what the host composed (resolved knobs, where the impact lands vs the
    beat, offset / replace joints with their basis) and the kicks / strikes the performed body does."""
    from ..checks.motion_prior import _cards, trace_events

    rep_ = (tr.meta.get("motion_prior_compose") or {})
    actors = rep_.get("actors") or {}
    if not actors:
        return ""
    cards = {c["motion_id"]: c for c in _cards(Path(root))}
    knobs_ = rep_.get("knobs") or {}
    edits = [e for e in rep_.get("edits") or [] if isinstance(e, dict)]
    lines = ["PRIOR STATUS (host composition of the references with your knobs / edits; card times -> world)"]
    for aid, moves in actors.items():
        evs = trace_events(tr, aid)
        for mid, row in sorted(moves.items(), key=lambda kv: (kv[1].get("window_s") or [0])[0]):
            w0, w1 = row.get("window_s") or cards.get(mid, {}).get("interval_s") or (0, 0)
            bits = [f"- {aid}/{mid} plays [{w0:g},{w1:g}) s, knobs {knobs_.get(mid) or {}}"]
            hit = row.get("peak_ref_world_s") if row.get("peak_ref_world_s") is not None else row.get("burst_peak_s")
            if hit is not None:
                beat = row.get("beat_s")
                bits.append(f"impact at {hit:g} s" + (f" (beat {beat:g}, {hit - beat:+.2f})" if beat is not None
                                                       else ""))
            if row.get("offset_joints"):
                bits.append("offset " + ",".join(row["offset_joints"]))
            rp = [e for e in edits if e.get("motion_id") == mid and e.get("mode", "offset" if "offset" in e
                                                                          else "replace") == "replace"]
            if rp:
                bits.append("replace " + "; ".join(f"{','.join(e.get('joints') or [])} {e.get('interval_s')} "
                                                    f"basis={e.get('basis')} diag={e.get('diag')}" for e in rp))
            got = [e for e in evs if w0 <= e["t"] < w1]
            bits.append("body does: " + (", ".join(f"{e['limb']} {e['kind']} {e['t']:g}s" for e in got) or
                                          "no kick / strike / inversion"))
            exp = (cards.get(mid) or {}).get("expected_events")
            if exp is not None:
                bits.append("plan asks: " + (", ".join(f"{x['limb'] or 'either'} {x['kind']}" for x in exp)
                                             or "none"))
            lines.append("; ".join(bits))
    for w in rep_.get("warnings") or []:
        if isinstance(w, dict) and w.get("covers_inversion"):
            lines.append(f"! {w['actor_id']}/{w['motion_id']}: replace {w['joints']} {w['edit_interval_s']} covers "
                         f"the upside-down frames {w['covers_inversion']} - {w['why']}")
    return "\n".join(lines)


def _keyposes(card) -> str:
    """The card's key poses (start, end + the most distinct frames), joints within KEYPOSE_SHOW_DEG of rest left out."""
    from .reference import KEYPOSE_SHOW_DEG

    lines = []
    for k in card.get("keyposes") or []:
        js = {j: v for j, v in k["pose"].items() if max(abs(x) for x in v) >= KEYPOSE_SHOW_DEG}
        body = " ".join(f"{j}={[int(round(x)) for x in v]}" for j, v in js.items()) or "rest"
        lines.append(f"    t={k['t']:g}s {body}\n")
    return ("  key poses (rig Euler deg [rx,ry,rz], other joints near rest):\n" + "".join(lines)) if lines else ""


def round_block(p) -> str:
    """Reference mode: the MOTION PRIOR section for the Coder's round task (next to the control plan)."""
    from . import reference

    cards = reference.load_cards(p)
    return reference_block(cards, seeded=reference.seed_start()) if cards else ""


def prior_card_text(p, motion_ids: str) -> str:
    """The prior_card tool: full card text of up to 3 comma-separated motion ids of this take."""
    from . import reference

    cards = {c["motion_id"]: c for c in reference.load_cards(p)}
    want = [m.strip() for m in str(motion_ids or "").split(",") if m.strip()][:3]
    if not want:
        return "give a motion_id (comma-separate up to 3); known: " + ", ".join(cards)
    out = []
    for m in want:
        out.append(card_text(cards[m]) if m in cards else
                   f"- {m}: no reference card (known: {', '.join(list(cards)[:40])}{' ...' if len(cards) > 40 else ''})")
    return "\n".join(out)
