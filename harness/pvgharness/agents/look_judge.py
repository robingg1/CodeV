"""White-model look judge ([coder].white_model_tint = "auto").

One LLM call reads the brief and the storyboard (its Cast table first) and decides the look of a white-model take:
"white" (one subject: plain clay grey) or "tint" (several subjects the viewer must tell apart: one pale body tint per
subject, renderer "shading": "tint"). Cached on disk by content, so reruns of one board are stable; the producer pins
the answer on the Production per storyboard version. No answer -> fallback(): tint when the Cast lists >= 2 rows.
"""
from __future__ import annotations

import hashlib
import json
import os

from .. import config

JUDGE_VERSION = "look-judge/0.1"

SYSTEM = """You decide the look of a white-model previs proxy. The proxy is a white-grey clay model; a downstream video
model paints it from the prompt and the reference pictures. Decide whether its SUBJECTS need a pale colour tint each
so they can be told apart:

tint  = two or more SUBJECTS appear in the video: two characters, a person and an animal, a hero and a group (a squad
        of soldiers, a crowd that acts), two animals, a character and a creature / robot / vehicle that acts in the
        story. Count the subjects of the whole video, not of one shot.
white = a single subject: one person / animal / creature alone, or with only props, scenery and effects. Unnamed
        background passers-by that the brief does not mention and that do nothing in the story do not make a second
        subject.
Props, furniture, buildings, scenery vehicles and effects are never subjects. The brief may be in Chinese.
Return JSON {"look": "tint" | "white", "subjects": [{"id": the Cast id or a short name, "kind": person | animal |
creature | robot | vehicle | group, "role": main | marginal}], "reason": <= 25 words}."""


class _Schema:
    model = None


def _schema():
    if _Schema.model is None:
        from typing import Literal

        from pydantic import BaseModel

        class Subject(BaseModel):
            id: str
            kind: str = "person"
            role: str = "main"

        class Out(BaseModel):
            look: Literal["tint", "white"]
            subjects: list[Subject] = []
            reason: str = ""

        _Schema.model = Out
    return _Schema.model


def request(brief: str, storyboard: str) -> dict:
    from ..storyboard import cast

    return {"brief": (brief or "")[:6000],
            "cast": [{k: c.get(k) for k in ("id", "name", "appearance")} for c in cast(storyboard or "")],
            "storyboard": (storyboard or "")[:8000]}


def fallback(storyboard: str) -> str:
    from ..storyboard import cast

    return "tint" if len(cast(storyboard or "")) >= 2 else "white"


def _backend():
    from ..llm.registry import create_backend, spec_for

    spec = os.environ.get("PVG_LLM_LOOK_JUDGE") or config.file_config().get("llm", {}).get("look_judge") \
        or spec_for("motion_router")
    return create_backend(spec)


def judge(brief: str, storyboard: str, log=None) -> dict | None:
    """-> {"look", "subjects", "reason", "source": llm|cache, "key"} or None (the judge failed: caller falls back)."""
    req = request(brief, storyboard)
    key = hashlib.sha256(json.dumps({"v": JUDGE_VERSION, "sys": SYSTEM, "req": req}, sort_keys=True,
                                    ensure_ascii=False).encode()).hexdigest()
    f = config.OUTPUT_ROOT / "_look_judge_cache" / key[:2] / f"{key}.json"
    try:
        got = json.loads(f.read_text())
        if got.get("look") in ("tint", "white"):
            return {**got, "source": "cache", "key": key}
    except (OSError, ValueError):
        pass
    for attempt in range(2):
        try:
            out = _backend().chat(SYSTEM, json.dumps(req, ensure_ascii=False, indent=1), schema=_schema())
            break
        except Exception as exc:  # noqa: BLE001 — incl. quota: the Coder round right after pauses the take anyway
            if log:
                log("judge failed", error=f"{type(exc).__name__}: {exc}"[:400], attempt=attempt + 1)
            if attempt:
                return None
    got = {"version": JUDGE_VERSION, "look": out.look, "reason": " ".join(out.reason.split())[:200],
           "subjects": [{"id": s.id, "kind": s.kind, "role": s.role} for s in out.subjects][:40]}
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(got, ensure_ascii=False, indent=1))
    return {**got, "source": "llm", "key": key}
