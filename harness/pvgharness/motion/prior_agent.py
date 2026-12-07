"""Agentic prior judge ([motion_router].mode = "agentic", the motion-prior-v2 default).

A tool-using agent ([llm].motion_router, run_agent) decides per planned move its difficulty tier, whether it needs a
HY-Motion prior, and how the prior moves are cut into HY clips (one clip = one continuous take). There is no time
threshold anywhere: the agent judges from the brief, the moves and the plan geometry; the host only validates the
structure (known ids, one actor, consecutive moves, no overlap, HY's 12 s limit, every hard move in a clip) and
sends the errors back until a submission is valid. Pieces that stage_compile cut out of ONE planned segment (same
intent, contiguous, ids X_1, X_2 ...) are shown as one move and decided together.

If the agent fails, the caller falls back to the v1 behaviour: the one-call tier judge, every lively move keeps its
prior (more priors are slower, too few breaks the motion). Cached on disk by content.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import time

from .. import config

VERSION = "prior-agent/0.3"   # 0.2: narrative + visible precondition, screen evidence, storyboard; 0.3: clipped body
#                                 span (close-ups), short-clip generator note
TIERS = ("easy", "loco", "medium", "hard")
CLIP_MAX_S = 12.0           # HY-Motion's longest generation (a generator limit, not a judgement)
CLIP_MIN_GEN_S = 1.0        # reference.MIN_GEN_S: HY generates >= 1 s; a shorter clip is played back faster
CHAIN_GAP_S = 0.05
MAX_STEPS = 16
HOT_CUES = {"airborne", "acrobatic", "strike", "technique"}   # rule-router cues worth a second look (never decide)

SYSTEM = """You are the motion-prior director of a 3D previs pipeline. A 3D animator (an LLM that writes joint
keyframes in code) animates every person of a planned take. For moves it cannot make look alive and physically
right on its own, the pipeline generates a reference performance with a text-to-motion model (HY-Motion) - a
MOTION PRIOR - and the animator fits it into the scene.

PRECONDITION - a move can get a prior only if BOTH hold:
- the person is a NARRATIVE character: a protagonist, or anyone who directly engages a protagonist (the opponent
  who blocks / strikes / gets hit / is thrown, a partner in a lift or a dance) - they make up the story. Extras,
  background enemies, crowds, bystanders never get a prior, however complex their move;
- the move is CLEARLY VISIBLE: the person is in frame and large enough that the limbs read. Each move carries
  "screen" evidence computed from the plan's cameras (shots it falls in, whether the shot lists the person as
  visible, share of its time in frame, the largest on-screen body height as a fraction of the frame height);
  the cameras may still change, so read it together with the storyboard. Exception: a protagonist's obvious
  airborne move (a leap, dive, flip, flying strike) keeps its prior even when the shot is wide.
A move failing the precondition gets prior = false (say why), whatever its tier - also a hard one.

You decide, for every planned move:

1. "tier" - how hard the move is for a video model:
   hard   = technical moves video generation gets WRONG: strikes, kicks, flying kicks, dodges, blocks, hit
            reactions, any strike exchange (+ the wind-up / recovery of the strike itself), martial-arts or weapon
            technique (staff / sword / spear swings, slams, thrusts), fast rotation (spins, flips, cartwheels,
            acrobatics), parkour / stunt technique (wall kicks, vaults, dives, precision leaps), choreographed dance,
            sport technique, moves whose limb-level detail the brief prescribes;
   loco   = inside a performance scene (fight, martial arts, parkour / stunt / chase, tactical action, dance, sport),
            a lively move that is not a technique: travel, run-up, chase run, steps, footwork, a jump / drop /
            landing, rising, crouched advance;
   medium = handling a prop in place, opening a door, sitting, kneeling, stairs, simple contact;
   easy   = still postures, standing, waiting, simple gestures; walking / running / turning OUTSIDE a performance
            scene.
2. "prior" (true / false) - does the ANIMATOR need a reference for it? Ask: without a reference, would a keyframe
   animator get the weight, timing and body mechanics visibly wrong, so the shot looks stiff or fake?
   NEEDS a prior: explosive or high-speed whole-body moves the shot features, take-offs, flights, landings and their
   absorption, leaps over gaps, dives, vaults, climbing over an edge, rolls, falls, wall kicks, fighting footwork and
   exchanges, a sprint or charge whose power the brief stresses, anything the brief calls spectacular / dynamic.
   NO prior: plain travel (walking, steady jogging or running from A to B), standing, idling, waiting, turning on the
   spot, simple gestures, aiming / holding a prop, sitting - the animator writes those well and joins them to the
   priors next to them. A prior costs generation time and must be fitted to the plan: do not give one to plain
   travel just because the scene is an action scene. Every "hard" move that passes the precondition MUST have
   prior = true.
3. "clips" - the prior moves of an actor, cut into HY clips. One clip = ONE continuous take the motion model
   performs in one go: the preparation (the run-up that builds momentum, the gather before a take-off), the action,
   and the recovery (the landing, the absorbing step, rising back to a stance) - so the motion has no seam inside
   it. A clip holds only CONSECUTIVE moves of one actor (none of theirs skipped) and every one of its moves gets
   the prior (set prior = true for each). Split clips where the body resets: a standoff, a guard held still, plain
   travel to a new place, a new target, a new beat. A clip may not exceed 12 s (the generator's limit). Every move
   with prior = true is in exactly one clip; a move with prior = false is in none. Generator facts: it makes at
   least 1 s per clip (a shorter clip is played back faster - a 0.5 s leap would play at double speed) and at most
   12 s. A leap, dive or flying strike reads only with its take-off strides and its landing: put the move that
   leads into it (the run-up, even a sprint) and the move out of it in the same clip unless that move is plainly
   unrelated travel - the animator cannot invent the momentum a cut-off clip lacks.

Work like this: read the brief, the storyboard and the moves in the task, decide who the narrative characters
are, call move_detail for any move you are unsure about,
call check with your draft (it validates and lists what to reconsider), fix what it reports, then submit. "reason"
(<= 25 words) explains both the tier and the prior decision. Moves may be in Chinese. Do not decide by camera,
scenery or duration alone."""


# --------------------------------------------------------------------------------------------- moves
_PIECE = re.compile(r"^(.+)_(\d+)$")


def _geometry(m: dict) -> dict:
    """Plan geometry of one IR motion: travel (m), mean speed (m/s), lift (m above its start / end ground), turn."""
    keys = [k["value"] for k in ((m.get("root_path") or {}).get("keys") or []) if isinstance(k.get("value"), list)]
    t0, t1 = m["interval"]
    dur = max(t1 - t0, 1e-6)
    travel = sum(math.dist(a[:2], b[:2]) for a, b in zip(keys, keys[1:])) if len(keys) > 1 else 0.0
    lift = 0.0
    if keys and all(len(k) > 2 for k in keys):
        lift = max(0.0, max(k[2] for k in keys) - min(keys[0][2], keys[-1][2]))
    yaws = [k["value"] for k in ((m.get("root_orientation") or {}).get("keys") or [])
            if isinstance(k.get("value"), (int, float))]
    turn = sum(abs(b - a) for a, b in zip(yaws, yaws[1:]))
    return {"travel_m": round(travel, 2), "speed_mps": round(travel / dur, 2), "lift_m": round(lift, 2),
            "turn_deg": round(turn, 1)}


def moves_of(ir: dict) -> list:
    """Person motions -> moves (time order per actor). Contiguous pieces X_1, X_2 ... of one actor with the same
    intent (stage_compile's split of ONE planned segment) are one move."""
    persons = {e["id"] for e in ir["entities"] if e["category"] == "person"}
    ids = {m["id"] for m in ir["motions"]}
    ms = sorted((m for m in ir["motions"] if m["actor_id"] in persons), key=lambda m: (m["actor_id"], m["interval"][0]))
    out = []
    for m in ms:
        g = out[-1] if out else None
        pm = _PIECE.match(m["id"])
        if (g and pm and g["actor_id"] == m["actor_id"] and g["_parent"] == pm.group(1)
                and (g["_intent"] == (m.get("intent") or "")) and m["interval"][0] <= g["window_s"][1] + CHAIN_GAP_S):
            g["pieces"].append(m["id"])
            g["window_s"][1] = max(g["window_s"][1], m["interval"][1])
            g["_ms"].append(m)
            continue
        out.append({"move_id": m["id"], "actor_id": m["actor_id"], "pieces": [m["id"]],
                    "window_s": list(m["interval"]), "_parent": pm.group(1) if pm else None,
                    "_intent": m.get("intent") or "", "_ms": [m]})
    for g in out:
        if len(g["pieces"]) > 1 and g["_parent"] not in ids:
            g["move_id"] = g["_parent"]
        geos = [_geometry(m) for m in g["_ms"]]
        dur = max(g["window_s"][1] - g["window_s"][0], 1e-6)
        travel = sum(x["travel_m"] for x in geos)
        g["plan"] = {"travel_m": round(travel, 2), "speed_mps": round(travel / dur, 2),
                     "peak_piece_speed_mps": max(x["speed_mps"] for x in geos),
                     "lift_m": max(x["lift_m"] for x in geos), "turn_deg": round(sum(x["turn_deg"] for x in geos), 1)}
        g["actions"] = sorted({m.get("action") for m in g["_ms"] if m.get("action")})
        g["beats_s"] = [m["beat_s"] for m in g["_ms"] if m.get("beat_s") is not None]
        g["window_s"] = [round(g["window_s"][0], 3), round(g["window_s"][1], 3)]
    return out


def _public(g: dict, rules: dict, full: bool = False) -> dict:
    ev = [rules.get(p, {}) for p in g["pieces"]]
    order = {t: i for i, t in enumerate(TIERS)}
    rule_tier = max((e.get("rule_tier") for e in ev if e.get("rule_tier")), key=lambda t: order.get(t, 0),
                    default=None)
    cues = sorted({c for e in ev for c in e.get("cues", [])})
    g["_cues"] = set(cues)
    d = {"move_id": g["move_id"], "actor_id": g["actor_id"], "window_s": g["window_s"], "actions": g["actions"],
         "intent": g["_intent"][:1200 if full else 300], "plan": g["plan"], "rule_tier": rule_tier, "cues": cues}
    if g["beats_s"]:
        d["beats_s"] = g["beats_s"]
    if g.get("screen"):
        d["screen"] = g["screen"]
    if full:
        d["pieces"] = g["pieces"]
    return d


# --------------------------------------------------------------------------------------------- screen evidence
def _at(track, t):
    ks = (track or {}).get("keys") or []
    if not ks:
        return None
    if t <= ks[0]["t"]:
        return ks[0]["value"]
    for a, b in zip(ks, ks[1:]):
        if a["t"] <= t <= b["t"]:
            w = (t - a["t"]) / max(b["t"] - a["t"], 1e-9)
            va, vb = a["value"], b["value"]
            return [x + (y - x) * w for x, y in zip(va, vb)] if isinstance(va, list) else va + (vb - va) * w
    return ks[-1]["value"]


def _project(cam, t, p):
    """World point -> (x px, y px, W, H) through the plan camera at t (pinhole, z up), or None behind it."""
    c, lk = _at(cam["extrinsics"]["position"], t), _at(cam["extrinsics"]["look_at"], t)
    f = [b - a for a, b in zip(c, lk)]
    n = math.sqrt(sum(x * x for x in f)) or 1.0
    f = [x / n for x in f]
    r = [f[1], -f[0], 0.0]
    n = math.sqrt(r[0] ** 2 + r[1] ** 2) or 1.0
    r = [x / n for x in r]
    u = [r[1] * f[2] - r[2] * f[1], r[2] * f[0] - r[0] * f[2], r[0] * f[1] - r[1] * f[0]]
    d = [a - b for a, b in zip(p, c)]
    zc = sum(a * b for a, b in zip(d, f))
    if zc <= 0.1:
        return None
    intr = cam["intrinsics"]
    foc = _at(intr["focal"], t) if isinstance(intr.get("focal"), dict) else float(intr.get("focal", 35.0))
    w, h = intr.get("resolution", [1920, 1080])
    sw, sh = (intr.get("sensor") or [36, 24])[:2]
    s = foc / sw * w if w >= h else foc / sh * h
    return (w / 2 + s * sum(a * b for a, b in zip(d, r)) / zc, h / 2 - s * sum(a * b for a, b in zip(d, u)) / zc, w, h)


def screen_of(ir: dict, ms: list, samples: int = 9):
    """How visible the person is during these motions in the PLAN's cameras: {"shots", "listed" (every shot lists the
    person as visible), "in_frame" (share of samples where some of the body - feet to head - is in frame),
    "body_h_max" (largest feet-to-head height / frame height; > 1 = a close-up showing part of the body)}; None
    without cameras / shots."""
    shots, cams = ir.get("shots") or [], {c["id"]: c for c in ir.get("cameras") or []}
    if not shots or not cams:
        return None
    heights = {e["id"]: float(e.get("height") or 1.75) for e in ir["entities"]}
    seen, listed, inside, hmax, n = set(), True, 0, 0.0, 0
    try:
        for m in ms:
            t0, t1 = m["interval"]
            for k in range(samples):
                t = t0 + (t1 - t0) * (k + 0.5) / samples
                sh = next((s for s in shots if s["output_interval"][0] <= t < s["output_interval"][1]), None)
                if sh is None or sh.get("camera_id") not in cams:
                    continue
                n += 1
                seen.add(sh["id"])
                listed = listed and m["actor_id"] in (sh.get("visible_entities") or [])
                p = list(_at(m.get("root_path"), t) or [0.0, 0.0, 0.0])
                p += [0.0] * (3 - len(p))
                cam = cams[sh["camera_id"]]
                hh = heights.get(m["actor_id"], 1.75)
                pts = [_project(cam, t, [p[0], p[1], p[2] + hh * k]) for k in (0.0, 0.25, 0.5, 0.75, 1.0)]
                pts = [q for q in pts if q is not None]
                if len(pts) < 2:
                    continue
                w, h = pts[0][2], pts[0][3]
                ys = [q[1] for q in pts]
                xs = [q[0] for q in pts]
                if max(ys) >= 0 and min(ys) <= h and max(xs) >= 0 and min(xs) <= w:   # the body span meets the frame
                    inside += 1
                    hmax = max(hmax, min(3.0, (max(ys) - min(ys)) / h))
    except (KeyError, TypeError, ValueError, IndexError):
        return None
    if not n:
        return None
    return {"shots": sorted(seen), "listed": listed, "in_frame": round(inside / n, 2), "body_h_max": round(hmax, 2)}


# --------------------------------------------------------------------------------------------- validation
def validate(moves: list, draft: dict) -> tuple:
    """-> (errors, warnings, normalised draft). Structure only; the judgement is the agent's."""
    by = {g["move_id"]: g for g in moves}
    order = {}
    for g in moves:
        order.setdefault(g["actor_id"], []).append(g["move_id"])
    errs, warns = [], []
    items = {}
    for it in draft.get("moves") or []:
        mid = str(it.get("move_id"))
        if mid not in by:
            errs.append(f"unknown move_id {mid!r}")
            continue
        if mid in items:
            errs.append(f"{mid}: decided twice")
        tier = str(it.get("tier") or "").strip().lower()
        if tier not in TIERS:
            errs.append(f"{mid}: tier must be one of {'|'.join(TIERS)}, got {it.get('tier')!r}")
        prior = it.get("prior")
        if not isinstance(prior, bool):
            errs.append(f"{mid}: prior must be true or false")
        if tier == "hard" and prior is False:
            warns.append(f"{mid}: hard move with prior = false - only right if the person is not a narrative character "
                         "or the move is not clearly visible (say which in the reason)")
        reason = " ".join(str(it.get("reason") or "").split())
        if not reason:
            errs.append(f"{mid}: reason is empty")
        items[mid] = {"tier": tier, "prior": prior, "reason": reason[:240]}
    missing = [m for m in by if m not in items]
    if missing:
        errs.append(f"no decision for {len(missing)} move(s): {', '.join(missing[:30])}")
    clips, taken = [], {}
    for k, c in enumerate(draft.get("clips") or []):
        ids = [str(x) for x in (c.get("move_ids") or [])]
        name = f"clip {k + 1} {ids}"
        unknown = [x for x in ids if x not in by]
        if not ids or unknown:
            errs.append(f"{name}: unknown / empty move ids {unknown}")
            continue
        actors = {by[x]["actor_id"] for x in ids}
        if len(actors) != 1 or len(set(ids)) != len(ids):
            errs.append(f"{name}: moves of one actor, each once")
            continue
        seq = order[by[ids[0]]["actor_id"]]
        idx = sorted(seq.index(x) for x in ids)
        ids = [seq[i] for i in idx]
        if idx != list(range(idx[0], idx[-1] + 1)):
            skipped = [seq[i] for i in range(idx[0], idx[-1] + 1) if i not in idx]
            errs.append(f"{name}: not consecutive - skips {skipped} (include them or split the clip)")
            continue
        gaps = [(a, b) for a, b in zip(ids, ids[1:]) if by[b]["window_s"][0] > by[a]["window_s"][1] + CHAIN_GAP_S]
        if gaps:
            errs.append(f"{name}: time gap between {gaps[0][0]} and {gaps[0][1]} (not one continuous take)")
            continue
        t0, t1 = by[ids[0]]["window_s"][0], by[ids[-1]]["window_s"][1]
        if t1 - t0 > CLIP_MAX_S + 1e-6:
            errs.append(f"{name}: {t1 - t0:.2f} s, the generator's limit is {CLIP_MAX_S:g} s - split it where the "
                        "body resets")
        for x in ids:
            if x in taken:
                errs.append(f"{x}: in clip {taken[x] + 1} and clip {k + 1}")
            taken[x] = k
            if items.get(x, {}).get("prior") is False:
                errs.append(f"{x}: in {name} but prior = false (every move of a clip gets the prior)")
        if t1 - t0 < CLIP_MIN_GEN_S - 1e-6:
            warns.append(f"{name}: {t1 - t0:.2f} s - the generator makes >= {CLIP_MIN_GEN_S:g} s, so this clip plays "
                         f"{CLIP_MIN_GEN_S / max(t1 - t0, 1e-6):.1f}x fast; include the move leading into / out of it "
                         "(run-up, landing) or confirm")
        clips.append({"actor_id": by[ids[0]]["actor_id"], "move_ids": ids, "why": " ".join(
            str(c.get("why") or "").split())[:240], "window_s": [t0, t1]})
    for mid, it in items.items():
        if it["prior"] is True and mid not in taken:
            errs.append(f"{mid}: prior = true but in no clip")
    for mid, it in items.items():          # what to reconsider (never blocks)
        g = by[mid]
        sc = g.get("screen")
        if it["prior"] is True and sc:
            small = []
            if not sc["listed"]:
                small.append("the shot does not list this person as visible")
            if sc["in_frame"] < 0.5:
                small.append(f"in frame {sc['in_frame']:.0%} of the time")
            if sc["body_h_max"] < 0.15:
                small.append(f"at most {sc['body_h_max']:.0%} of the frame height")
            if small:
                warns.append(f"{mid} (prior = true): " + "; ".join(small) + " - keep only for a narrative character's "
                             "clearly visible move or a protagonist's obvious airborne move")
        if it["prior"] is not False:
            continue
        why = [w for w, on in (("plan lifts the root %.2f m (a flight?)" % g["plan"]["lift_m"], g["plan"]["lift_m"] >= 0.2),
                               ("plan speed %.1f m/s" % g["plan"]["peak_piece_speed_mps"],
                                g["plan"]["peak_piece_speed_mps"] >= 4.0),
                               ("rule cues %s" % ", ".join(sorted(g.get("_cues", set()) & HOT_CUES)),
                                bool(g.get("_cues", set()) & HOT_CUES))) if on]
        nb = [order[g["actor_id"]][i] for i in (order[g["actor_id"]].index(mid) - 1,
                                               order[g["actor_id"]].index(mid) + 1)
              if 0 <= i < len(order[g["actor_id"]])]
        if any(n in taken for n in nb):
            why.append("it joins a clip (%s): is it the run-up / landing / recovery of that take?"
                       % ", ".join(n for n in nb if n in taken))
        if why:
            warns.append(f"{mid} (prior = false): " + "; ".join(why))
    out = {"case_kind": str(draft.get("case_kind") or "other")[:40], "items": items, "clips": clips}
    return errs, warns, out


def _summary(moves, out) -> str:
    n = sum(1 for it in out["items"].values() if it["prior"])
    by_actor = {}
    for c in out["clips"]:
        by_actor.setdefault(c["actor_id"], []).append("[" + ", ".join(c["move_ids"]) + "]")
    return (f"{n} of {len(moves)} moves with a prior, {len(out['clips'])} clip(s): "
            + "; ".join(f"{a}: {' '.join(cs)}" for a, cs in by_actor.items()))


class Tools:
    def __init__(self, moves: list, rules: dict, log=None):
        self.moves, self.rules, self.log = moves, rules, log
        self.by = {g["move_id"]: g for g in moves}
        self.accepted = None
        self.checks = self.submits = 0
        self.last_errors: list = []

    def _parse(self, decisions):
        d = json.loads(decisions) if isinstance(decisions, str) else decisions
        if not isinstance(d, dict):
            raise ValueError("decisions must be a JSON object {case_kind, moves, clips}")
        return d

    def move_detail(self, move_id: str) -> str:
        """Full detail of one move: the whole intent, its pieces, plan geometry, rule evidence and its neighbours.

        Args:
            move_id: a move_id from the task.
        """
        g = self.by.get(str(move_id))
        if g is None:
            return f"ERROR: unknown move_id {move_id!r}"
        seq = [x for x in self.moves if x["actor_id"] == g["actor_id"]]
        i = seq.index(g)
        nb = {k: {"move_id": x["move_id"], "window_s": x["window_s"], "intent": x["_intent"][:200]}
              for k, x in (("previous", seq[i - 1] if i else None), ("next", seq[i + 1] if i + 1 < len(seq) else None))
              if x is not None}
        return json.dumps({**_public(g, self.rules, full=True), **nb}, ensure_ascii=False)

    def check(self, decisions: str) -> str:
        """Validate a draft without submitting: structural errors to fix and moves to reconsider.

        Args:
            decisions: JSON {"case_kind": fight|martial|acrobatic|parkour|dance|sport|locomotion|everyday|other,
                "moves": [{"move_id", "tier": easy|loco|medium|hard, "prior": true|false, "reason"}],
                "clips": [{"actor_id", "move_ids": [... consecutive, time order], "why"}]}.
        """
        self.checks += 1
        errs, warns, out = validate(self.moves, self._parse(decisions))
        self.last_errors = errs
        if self.log:
            self.log("prior agent check", errors=len(errs), warnings=len(warns))
        lines = [("ERRORS (fix before submit):" if errs else "No structural errors.")] + [f"- {e}" for e in errs[:40]]
        if warns:
            lines += ["RECONSIDER (your call; keep the decision if your reason holds):"] + [f"- {w}" for w in warns[:40]]
        if not errs:
            lines.append(_summary(self.moves, out))
        return "\n".join(lines)

    def submit(self, decisions: str) -> str:
        """Submit the final decisions (same JSON as check). Rejected with the errors if the structure is invalid.

        Args:
            decisions: JSON {"case_kind", "moves": [...], "clips": [...]} as for check.
        """
        self.submits += 1
        errs, warns, out = validate(self.moves, self._parse(decisions))
        self.last_errors = errs
        if errs:
            return "REJECTED:\n" + "\n".join(f"- {e}" for e in errs[:40])
        self.accepted = out
        return "ACCEPTED. " + _summary(self.moves, out) + " You are done."

    def tools(self) -> list:
        from ..llm.base import Tool

        return [Tool.from_callable(f) for f in (self.move_detail, self.check, self.submit)]


# --------------------------------------------------------------------------------------------- entry
def request(ir: dict, brief: str = "", storyboard: str = "") -> tuple:
    from .router_agent import _rule_evidence

    moves = moves_of(ir)
    for g in moves:
        g["screen"] = screen_of(ir, g["_ms"])
    rules = _rule_evidence(ir, brief)
    persons = [e for e in ir["entities"] if e["category"] == "person"]
    req = {"brief": (brief or "")[:6000], "storyboard": (storyboard or "")[:8000],
           "actors": [{"id": e["id"], "note": (e.get("note") or "")[:300]} for e in persons],
           "props": [e["id"] for e in ir["entities"] if e["category"] != "person"][:20],
           "moves": [_public(g, rules) for g in moves]}
    return moves, rules, req


def expand(moves: list, out: dict) -> dict:
    """Move-level decisions -> the router's per-motion judge shape (items per IR motion id, clips of motion ids)."""
    by = {g["move_id"]: g for g in moves}
    items = {p: dict(it) for mid, it in out["items"].items() for p in by[mid]["pieces"]}
    clips = [{"actor_id": c["actor_id"], "motion_ids": [p for mid in c["move_ids"] for p in by[mid]["pieces"]],
              "why": c["why"]} for c in out["clips"]]
    return {"case_kind": out["case_kind"], "items": items, "clips": clips}


def timeout_s() -> float:
    return float(config.setting("motion_router", "agent_timeout_s", 480.0, "PVG_MOTION_ROUTER_AGENT_TIMEOUT_S"))


def judge(ir: dict, brief: str = "", log=None, storyboard: str = "") -> dict | None:
    """-> the router judge dict ({"case_kind", "items": {motion_id: {tier, reason, prior}}, "clips", "agentic": True,
    "source", "key", "moves"}) or, if the agent fails, router_agent.judge's one-call tiers marked fallback = "v1"
    (the router then keeps every lively move's prior), or None (no person motion / both failed)."""
    moves, rules, req = request(ir, brief, storyboard)
    if not moves:
        return None
    key = hashlib.sha256(json.dumps({"v": VERSION, "sys": SYSTEM, "req": req}, sort_keys=True,
                                    ensure_ascii=False).encode()).hexdigest()
    f = config.OUTPUT_ROOT / "_motion_router_cache" / key[:2] / f"{key}.agentic.json"
    try:
        got = json.loads(f.read_text())
        if {p for g in moves for p in g["pieces"]} == set(got["items"]):
            return {**got, "source": "cache", "key": key}
    except (OSError, ValueError, KeyError):
        pass
    from ..llm import LLMQuotaError
    from ..llm.registry import backend_for

    tools = Tools(moves, rules, log)
    session: dict = {}
    t0 = time.monotonic()
    task = ("Decide tier, prior and clips for every move of this take, then submit.\n"
            + json.dumps(req, ensure_ascii=False, indent=1))
    error = None
    try:
        backend_for("motion_router").run_agent(SYSTEM, task, tools.tools(), session=session, max_steps=MAX_STEPS,
                                               timeout=timeout_s())
    except LLMQuotaError:
        raise
    except Exception as exc:  # noqa: BLE001 — a failed agent falls back to v1
        error = f"{type(exc).__name__}: {exc}"[:400]
    if tools.accepted is None:
        if log:
            log("prior agent failed: v1 fallback", error=error or "no accepted submission",
                validation_errors=tools.last_errors[:10], checks=tools.checks, submits=tools.submits)
        from .router_agent import judge as one_call

        v = one_call(ir, brief, log=log, with_clips=False)
        return {**v, "fallback": "v1"} if v else None
    got = {"version": VERSION, **expand(moves, tools.accepted), "agentic": True,
           "moves": [{"move_id": g["move_id"], "pieces": g["pieces"]} for g in moves if len(g["pieces"]) > 1],
           "agent": {"checks": tools.checks, "submits": tools.submits, "seconds": round(time.monotonic() - t0, 1),
                     "session_id": session.get("session_id")}}
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(got, ensure_ascii=False, indent=1))
    return {**got, "source": "llm", "key": key}
