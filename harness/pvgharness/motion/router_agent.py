"""Agentic difficulty judge for the motion router ([motion_router].mode = "agent").

One LLM call ([llm].motion_router) reads the brief and every person motion of the plan and returns a tier per
motion. The rule router (router.classify) still runs: its cues / blockers stay in the route doc as audit evidence
and it is the fallback when the judge is unavailable. Cached on disk by content, so reruns of one plan are stable.
"""
from __future__ import annotations

import hashlib
import json

from .. import config

JUDGE_VERSION = "router-judge/0.4"  # loco covers fight bounce / jumps / drops / prop-carrying moves in action scenes
TIERS = ("easy", "loco", "medium", "hard")

SYSTEM = """You judge, per planned motion, how hard a human movement is for a text/image-to-video model, so the
pipeline knows where to spend a 3D motion prior (HY-Motion clip the 3D animator then adapts).

hard  = technical moves video generation commonly gets WRONG (limbs tangle, timing mushes, physics breaks):
        - fast fighting ACTIONS: punches, kicks, flying/jump kicks, dodges/ducks, blocks/parries, hit reactions,
          any strike exchange between people, plus the wind-up / chamber / recovery immediately before / after
          the strike itself (as one continuous technique);
        - difficult martial-arts or weapon technique: taiji / kung-fu forms, staff/sword/spear swings, slams,
          thrusts, chambered or side kicks, stances held on one leg;
        - fast rotation: spins, turning kicks, pirouettes, flips, cartwheels, acrobatics, breakdance;
        - choreographed dance, sport techniques with precise limb timing;
        - any move where the brief explicitly prescribes limb-level detail the model must get right
          (which hand goes where, knee height, foot placement within a technique).
First decide whether the take is a PERFORMANCE SCENE: fight, sparring, martial arts, weapon practice, parkour /
stunt / chase, tactical action (breach, cover-and-move), choreographed dance, sport play. Everyday life (commute,
chores, carrying luggage, a survival game walking around a cabin / ship) and plain travel (walk, run, swim, float,
fly through a portal) are NOT performance scenes.

easy  = a STILL posture or a general whole-body motion video models already do well, with NO emphasis on limb
        detail: standing, watching, waiting, a held crouch, simple gestures, and - OUTSIDE a performance scene -
        walking, running, jogging, swimming, floating, turning. Limb words that just describe how such a body moves
        (arms swing while walking, legs kick while swimming) stay easy.
loco  = INSIDE a performance scene, every LIVELY move that is not a technique: the body travels, turns, changes
        level, jumps, drops, lands, or keeps a fighting rhythm. This includes a fighter's guard with bounce / sway
        / footwork, stepping in, backing away, retreating steps, sidesteps, circling, rising from a crouch, a
        crouched tactical advance, a run-up or chase run, a jump off a ledge, a fall and its landing. It stays loco
        even when the person carries / holds a prop or touches the environment while moving: the rhythm, weight
        shift and continuity are what must look alive. Only a still hold (feet planted, no bounce) stays easy.
medium= OUTSIDE a performance scene, or a still / in-place body inside one: handling a prop in place, opening a
        door, sitting, kneeling, climbing stairs, carrying luggage, simple contact with the environment or another
        person (handshake, hug). A technique window still beats medium.
A window that STARTS with the retraction / recovery of a strike, kick or slam is part of that technique (hard),
even if it then settles into a stance.

Judge each motion INDIVIDUALLY. Do not promote an entire sequence just because one motion in it is hard. A regex
rule router already ran; its tier and evidence ("cues") are given per motion_id. If your tier differs from the
rule, the "reason" field MUST explain why the rule is wrong for this motion. Motions may be in Chinese. Do not
upgrade for camera, speed of the camera, or scenery. Return JSON {"case_kind": one of
fight|martial|acrobatic|dance|sport|locomotion|everyday|other, "items": [{"motion_id", "tier":
easy|loco|medium|hard, "reason": <= 20 words}]} with exactly one item per motion_id."""


# [motion_router].clips = "agent" (motion-prior-v2): the same call also cuts each actor's moves into HY clips. Appended
# to SYSTEM only then, so the judge's cache key (and answer) of the old configuration is unchanged.
SYSTEM_CLIPS = """

ALSO group the moves into HY CLIPS ("clips"): one clip = ONE continuous technique chain of one actor that a
motion generator should perform in a single take - its preparation, the technique(s), and its recovery. A
clip:
- contains at least one "hard" move, and only CONSECUTIVE moves of that actor (no move of theirs skipped);
- takes in the "loco" / "easy" / "medium" moves that physically belong to the technique: the run-up or steps
  that build momentum into a jump / kick / strike, the gather before a take-off, the landing, the recovery
  step, a short pause INSIDE a combination (e.g. a 0.3 s hold between two strikes);
- ends where the body resets: a standoff, a guard held still for about a second or more, a walk to a new
  place, a new target, a new beat of the story; the next technique then starts a new clip;
- is 2-6 s long as a rule (never over 12 s); a long walk or run before the technique stays OUT except its
  last 1-2 s (the Coder animates the rest and joins it to the clip).
A "loco" move in no clip is animated by the 3D animator without a motion prior - that is the normal case for
travel that is not part of a technique. Every "hard" move must be in exactly one clip. Add to the JSON:
"clips": [{"actor_id", "motion_ids": [... in time order], "why": <= 20 words}]."""


def clips_mode() -> str:
    """[motion_router].clips (PVG_MOTION_ROUTER_CLIPS): "agent" = the judge also cuts HY clips | "off". "auto" /
    unset = "agent" under [motion_prior_v2], else "off"."""
    m = str(config.v2_setting("motion_router", "clips", "off", "agent", "PVG_MOTION_ROUTER_CLIPS")).strip().lower()
    return m if m in ("agent", "off") else "off"


class _Schema:
    model = None
    clips = None


def _schema(with_clips: bool = False):
    if _Schema.model is None:
        from typing import Literal

        from pydantic import BaseModel

        class Item(BaseModel):
            motion_id: str
            tier: Literal["easy", "loco", "medium", "hard"]
            reason: str

        class Out(BaseModel):
            case_kind: str
            items: list[Item]

        class Clip(BaseModel):
            actor_id: str
            motion_ids: list[str]
            why: str = ""

        class OutClips(Out):
            clips: list[Clip] = []

        _Schema.model, _Schema.clips = Out, OutClips
    return _Schema.clips if with_clips else _Schema.model


def mode() -> str:
    """``agent`` (v1 default): one LLM call judges the tiers; ``agentic`` (motion-prior-v2 default): the tool-using
    prior agent (prior_agent) decides tier, prior and clips per move; ``rules``: the regex router alone. "auto" /
    unset follows [motion_prior_v2]."""
    m = str(config.v2_setting("motion_router", "mode", "agent", "agentic", "PVG_MOTION_ROUTER_MODE")).strip().lower()
    return m if m in ("agent", "agentic", "rules") else "agent"


def _rule_evidence(ir: dict, brief: str) -> dict:
    from .router import route_segments

    try:
        segs = route_segments(ir, brief=brief)["segments"]
    except Exception:  # noqa: BLE001 — evidence is optional; the judge still sees the intents
        return {}
    return {s["motion_id"]: {"rule_tier": s["rule_tier"], "cues": [str(c)[:60] for c in (s.get("cues") or [])][:8]}
            for s in segs}


def request(ir: dict, brief: str = "") -> dict:
    persons = [e for e in ir["entities"] if e["category"] == "person"]
    ids = {e["id"] for e in persons}
    rules = _rule_evidence(ir, brief)
    return {"brief": (brief or "")[:6000],
            "actors": [{"id": e["id"], "note": (e.get("note") or "")[:300]} for e in persons],
            "props": [e["id"] for e in ir["entities"] if e["category"] != "person"][:20],
            "motions": [{"motion_id": m["id"], "actor_id": m["actor_id"], "window_s": m["interval"],
                         "action": m.get("action"), "intent": (m.get("intent") or "")[:600],
                         **rules.get(m["id"], {})}
                        for m in sorted(ir["motions"], key=lambda m: (m["actor_id"], m["interval"][0]))
                        if m["actor_id"] in ids]}


def judge(ir: dict, brief: str = "", log=None, with_clips: bool | None = None) -> dict | None:
    """-> {"case_kind", "items": {motion_id: {"tier", "reason"}}, "source": llm|cache, "key"} or None (no person
    motion, or the judge failed / returned an incomplete answer -> the caller keeps the rule tiers)."""
    req = request(ir, brief)
    if not req["motions"]:
        return None
    with_clips = clips_mode() == "agent" if with_clips is None else with_clips
    system = SYSTEM + (SYSTEM_CLIPS if with_clips else "")
    key = hashlib.sha256(json.dumps({"v": JUDGE_VERSION, "sys": system, "req": req}, sort_keys=True,
                                    ensure_ascii=False).encode()).hexdigest()
    f = config.OUTPUT_ROOT / "_motion_router_cache" / key[:2] / f"{key}.json"
    want = {m["motion_id"] for m in req["motions"]}
    try:
        got = json.loads(f.read_text())
        if set(got["items"]) == want and (not with_clips or "clips" in got):
            return {**got, "source": "cache", "key": key}
    except (OSError, ValueError, KeyError):
        pass
    from ..llm import LLMQuotaError
    from ..llm.registry import backend_for

    for attempt in range(2):     # one retry: a single malformed item (e.g. tier "hit") would drop every HY span
        try:
            out = backend_for("motion_router").chat(system, json.dumps(req, ensure_ascii=False, indent=1),
                                                    schema=_schema(with_clips))
            items = {it.motion_id: {"tier": it.tier, "reason": " ".join(it.reason.split())[:200]}
                     for it in out.items if it.motion_id in want}
            if set(items) != want:
                raise ValueError(f"missing motion ids {sorted(want - set(items))}")
            break
        except LLMQuotaError:        # quota used up: pause the production, do not route by rules
            raise
        except Exception as exc:  # noqa: BLE001 — no judge = rule tiers, recorded by the caller
            if log:
                log("judge failed", error=f"{type(exc).__name__}: {exc}"[:400], attempt=attempt + 1)
            if attempt:
                return None
    got = {"version": JUDGE_VERSION, "case_kind": out.case_kind, "items": items}
    if with_clips:      # validated by router.apply_clips (an invalid clip falls back to the loco rule)
        got["clips"] = [{"actor_id": c.actor_id, "motion_ids": [str(m) for m in c.motion_ids],
                         "why": " ".join(str(c.why or "").split())[:200]} for c in (getattr(out, "clips", None) or [])]
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(got, ensure_ascii=False, indent=1))
    return {**got, "source": "llm", "key": key}
