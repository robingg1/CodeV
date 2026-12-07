"""Body Inspector: a light visual check of the PEOPLE's motion before a take is rendered.

One VLM look at a few frames of the current scene code (the Coder's preview renderer, no full render), picked
inside the motions that carry a motion prior (hard techniques / lively loco moves): window start, the fastest
hand / foot frame, window end. The agent only answers "does this body move like a human body?" (facing vs the
direction of travel or roll, support under the body, limbs bending the wrong way, one action done twice, a move
far too exaggerated) and how to change it. No numeric gates: the numbers only choose WHERE to look.

Used twice: as the Coder's ``inspect_body()`` tool, and by the harness at the end of a Coder round (one follow-up
turn in the same session when it finds something to fix), so a broken body is fixed before the take renders.

[body_inspector] enabled (PVG_BODY_INSPECTOR, default on) / scope "prior" (only takes with a motion prior) |
"people" (any take with a moving person); model = [llm].body_inspector (PVG_LLM_BODY_INSPECTOR).

Never runs on a simple-proxy take ([proxy_simple], shot_code/simple_proxy.json mode "pure" / "mixed"): the host
freezes the body to the rest pose before the bake, and in "pure" draws it as a box, so there is no human motion
to judge - it only produced "A1 is a rigid red box, not a body" findings and a plan issue (d82r7...).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import List, Literal, Optional

import numpy as np
from pydantic import BaseModel, Field

from .. import config
from ..checks import Trace

MAX_FRAMES = 12
END_EFFECTORS = ("wrist.L", "wrist.R", "ankle.L", "ankle.R")

SYSTEM = """You are a movement coach checking a 3D previs before it is rendered. The people are plain white
proxy bodies; ignore looks, lighting, camera and set. Judge ONLY whether each person's body moves like a real
human body doing what the plan says, frame to frame:
- facing / travel: the body faces and leans the way it moves; a roll, dive, turn or kick goes in the planned
  direction (a forward roll goes head-first along the travel, not backwards or sideways);
- support: a body that is not jumping has a foot (or hands / back in a roll) under it; no legs floating in the
  air while the pelvis stays at standing height;
- anatomy: elbows and knees bend the natural way, no twisted spine / neck, no limb through the body;
- one action once: a single kick / punch / swing is not performed twice, no stray extra limb burst;
- not exaggerated: the move fits the scene (a football kick is not a flying martial-arts kick, a step back is
  not a leap), timing is not jerky.
Small imperfections of a proxy (stiff hands, simple feet) are fine. Report only what a viewer would see as
wrong. For each problem give the time, the person, what is wrong and a concrete fix the 3D animator can apply
(e.g. "lower amplitude of S1_runup to 0.6", "turn the roll to follow -Y", "keep the left foot planted
1.8-2.2 s"). ok = true when nothing needs fixing."""


class Finding(BaseModel):
    actor: str
    t: float = Field(description="seconds")
    problem: str
    fix: str
    severity: Literal["fix", "minor"] = Field(description="fix = a viewer sees it as wrong; minor = could be better")


class Verdict(BaseModel):
    ok: bool
    findings: List[Finding] = Field(default_factory=list)


def enabled() -> bool:
    return bool(config.setting("body_inspector", "enabled", True, "PVG_BODY_INSPECTOR"))


def scope() -> str:
    s = str(config.setting("body_inspector", "scope", "prior", "PVG_BODY_INSPECTOR_SCOPE")).strip().lower()
    return s if s in ("prior", "people") else "prior"


def windows(prod) -> List[dict]:
    """The motions to look at: prior-bearing ones (hard / loco), or every person motion with scope=people."""
    f = Path(prod.ir_dir) / "motion_routes.json"
    if not f.exists():
        return []
    try:
        segs = json.loads(f.read_text()).get("segments", [])
    except (OSError, ValueError):
        return []
    want_all = scope() == "people"
    out = [s for s in segs if want_all or s.get("prior_class") or s.get("tier") == "hard"
           or (s.get("tier") == "loco" and not s.get("loco_demoted"))]
    return sorted(out, key=lambda s: (0 if s.get("tier") == "hard" else 1, s["interval_s"][0]))


def simple_proxy_mode(prod) -> str:
    """The case's simple-proxy mode ("" when the host wrote no sidecar): its spans are frozen to the rest pose
    and, in "pure", the body is a box - "does this body move like a human body?" has no subject to judge."""
    from ..motion import simple

    code_dir = getattr(prod, "code_dir", None)
    if code_dir is None:
        return ""
    try:
        doc = simple.load(code_dir)
    except (OSError, ValueError):          # a stale / foreign sidecar: inspect as usual
        return ""
    return (doc or {}).get("mode") or ""


def applies(prod) -> bool:
    return enabled() and bool(windows(prod)) and simple_proxy_mode(prod) not in ("pure", "mixed")


def pick_frames(tr: Trace, wins: List[dict], max_frames: int = MAX_FRAMES) -> List[int]:
    """Start / fastest hand-or-foot frame / end of each window (hard windows first), thinned to max_frames."""
    last = tr.n_frames - 1
    picks: List[int] = []
    for w in wins:
        f0 = max(0, int(round(w["interval_s"][0] * tr.fps)))
        f1 = min(last, int(round(w["interval_s"][1] * tr.fps)))
        if f1 <= f0:
            continue
        peak = (f0 + f1) // 2
        joints = (tr.actors.get(w["actor_id"]) or {}).get("joints") or {}
        sp = None
        for j in END_EFFECTORS:
            if j in joints:
                P = np.asarray(joints[j], float)[f0:f1 + 1]
                if len(P) > 1:
                    v = np.linalg.norm(np.diff(P, axis=0), axis=1)
                    sp = v if sp is None else np.maximum(sp, v)
        if sp is not None and len(sp):
            peak = f0 + int(np.argmax(sp)) + 1
        picks += [peak, f0, f1]                  # the peak first: it survives thinning
    seen, out = set(), []
    for f in picks:
        if f not in seen and all(abs(f - g) > 1 for g in out):
            seen.add(f)
            out.append(f)
        if len(out) >= max_frames:
            break
    return sorted(out)


def _plan_text(prod, wins: List[dict]) -> str:
    try:
        ir = json.loads(Path(prod.ir_path).read_text())
        intents = {m["id"]: (m.get("intent") or m.get("action") or "") for m in ir.get("motions", [])}
        travel = {}
        for m in ir.get("motions", []):
            keys = (m.get("root_path") or {}).get("keys") or []
            if len(keys) >= 2:
                d = np.asarray(keys[-1]["value"][:2], float) - np.asarray(keys[0]["value"][:2], float)
                if np.linalg.norm(d) > 0.2:
                    travel[m["id"]] = f"travels {np.linalg.norm(d):.1f} m toward ({d[0]:+.1f}, {d[1]:+.1f}) in world XY"
    except (OSError, ValueError, KeyError, TypeError):
        intents, travel = {}, {}
    rows = []
    for w in wins:
        mid = w["motion_id"]
        rows.append(f"- {w['actor_id']} {mid} [{w['interval_s'][0]:g}-{w['interval_s'][1]:g} s] ({w.get('tier')}): "
                    f"{intents.get(mid, '')[:300]}" + (f"; {travel[mid]}" if mid in travel else ""))
    return "\n".join(rows)


def inspect(prod, renderer, llm=None, tag: str = "", log=None) -> Optional[dict]:
    """-> {"ok", "findings", "image", "text"} or None when it does not apply / cannot run (never raises)."""
    from ..runtime.preview import build_mosaic

    log = log or (lambda *a, **k: None)
    wins = windows(prod)
    if not wins or not getattr(renderer, "supports_preview", False):
        return None
    t0 = time.time()
    out = Path(prod.logs_dir) / "body_inspector" / (tag or f"r{prod.round}")
    try:
        dry = renderer.run(prod.code_dir, out / "dry", render=False, timeout=300)
        if not dry.ok:
            return None                           # the Coder's own dry_run reports code errors
        tr = Trace(out / "dry" / "trace.json")
        frames = pick_frames(tr, wins)
        r, pframes = renderer.preview(prod.code_dir, out / "frames", frames, timeout=240)
        if not r.ok:
            return None
        png, lines = build_mosaic(Trace(out / "frames" / "trace.json"), pframes, out / "mosaic.png", ["shaded"])
        if llm is None:
            from ..llm.registry import backend_for
            llm = backend_for("body_inspector")
        prompt = ("PLANNED MOVES (world: +Z up; the floor is z = 0):\n" + _plan_text(prod, wins)
                  + "\n\nFRAMES (one image; each tile is labelled with frame / time):\n" + "\n".join(lines)
                  + "\n\nIs every person's body motion humanly plausible and true to the plan? Return the verdict.")
        v = llm.chat(SYSTEM, prompt, images=[str(png)], schema=Verdict)
        if isinstance(v, str):
            v = Verdict.model_validate_json(v)
    except Exception as exc:  # noqa: BLE001 — an inspector failure must never cost the round
        log("body_inspector", "failed", error=f"{type(exc).__name__}: {exc}"[:500])
        return None
    fix = [f for f in v.findings if f.severity == "fix"]
    res = {"ok": bool(v.ok and not fix), "findings": [f.model_dump() for f in v.findings], "image": str(png),
           "frames": frames}
    res["text"] = format_verdict(res)
    (out / "verdict.json").write_text(json.dumps(res, indent=1))
    log("body_inspector", "ok" if res["ok"] else f"{len(fix)} to fix", started=t0, frames=frames,
        findings=res["findings"][:8])
    return res


def format_verdict(res: dict) -> str:
    if res["ok"]:
        return "BODY INSPECTOR: OK — the people's motion reads as humanly plausible." + (
            "\n" + "\n".join(f"- (minor) {f['actor']} @{f['t']:.2f}s: {f['problem']} -> {f['fix']}"
                             for f in res["findings"]) if res["findings"] else "")
    return "BODY INSPECTOR: FIX BEFORE RENDER\n" + "\n".join(
        f"- [{f['severity']}] {f['actor']} @{f['t']:.2f}s: {f['problem']}\n  fix: {f['fix']}" for f in res["findings"])
