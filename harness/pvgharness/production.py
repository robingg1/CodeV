"""agno Workflow wiring the previs crew:

Roles talk to models only through ``pvgharness.llm`` backends (codebuddy / agno / openai / http,
chosen per role) and to the engine only through a ``pvgharness.render`` backend (blender, …).

    storyboard (Director) → spec (Verifier; in a background thread while the Coder starts)
    Loop until approved / out of Coder rounds / out of time:
        Condition: director issues / user notes → Director revises storyboard → Verifier refreshes spec
        Condition: verifier issues (broken tests) → Verifier fixes spec
        Condition: code needed (first take, coder issues, render error, storyboard changed) → Coder
        Condition: code changed since the last render → render (Artist)
        review  (Verifier: numeric spec on engine trace + VLM dailies review → routed issues;
                 a spec-only pass re-checks the SAME dailies and reuses the visual verdict)

Time budget ([production].time_budget, seconds; 0 = off): every model call gets a timeout that keeps
``reserve`` seconds for render + review; a round is only started if it can finish; when time is up the
best take so far is delivered.
    deliver (final/ from the best dailies, retention policy, logs/llm transcripts, README / manifest)

Every run writes into ONE output folder (layout: pvgharness/output.py).

LLM steps are not retried by agno (max_retries=0): a retry would silently re-run a long agent
session; failures surface instead (the Coder already tolerates a timeout of its own session).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Union

from agno.db.sqlite import SqliteDb
from agno.workflow import Condition, Loop, Step, Workflow
from agno.workflow.types import StepInput, StepOutput

from . import config
from . import output as out
from .agents.artist import Artist, Dailies
from .agents.coder import Coder
from .agents.director import Director, parse_entry
from .agents.verifier import Verifier
from .agents.workspace import Production
from .llm import LLMBackend, LLMQuotaError, create_backend, spec_for
from .llm.registry import with_options
from .render import get_render_backend


# a Coder plan issue the LEGACY host fixer ([plan_assist].fixer, default off) may answer without an LLM replan
KINEMATIC_ISSUE = re.compile(r"m/s|speed|pace|velocity|速度|掉速|deg/s|angular|角速度|turn rate|whip|out of frame|"
                             r"in frame|framing|出框|visible|可见", re.I)
_WS_SECTION = re.compile(r"(?ims)^##\s*world\s*state\b[^\n]*\n.*?(?=^##\s|\Z)")


def plan_input_digest(p) -> Optional[str]:
    """What the plan is derived from, as a digest: the Lite Planner's stage (the Director's structured Cast / Set /
    Blocking / Shot tables, minus world_state) when this run plans lite and the stage exists, else the storyboard
    text minus its ## World State section (whitespace-normalised). None without a storyboard."""
    if not p.storyboard.exists():
        return None
    if getattr(p, "planner_mode", None) == "lite" and p.stage_path.exists():
        try:
            st = json.loads(p.stage_path.read_text())
        except (OSError, ValueError):
            st = None
        if isinstance(st, dict):
            st = {k: v for k, v in st.items() if k not in ("_storyboard_version", "world_state")}
            return "stage:" + hashlib.sha256(json.dumps(st, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    text = " ".join(_WS_SECTION.sub("", p.read(p.storyboard)).split())
    return "text:" + hashlib.sha256(text.encode()).hexdigest()


class PVGProduction:
    paused: Optional[str] = None             # LLM quota used up (set by _pause); class default for bare instances

    def __init__(self, prod: Production, llm: Optional[Dict[str, Union[str, LLMBackend]]] = None,
                 visual_review: bool = True):
        """llm: optional per-role override {"director"|"coder"|"verifier": spec string or backend};
        unspecified roles use PVG_LLM_<ROLE> / PVG_LLM / pvg.toml [llm] / "codebuddy"."""
        self.prod = prod
        if prod.ir_enabled is None or "PVG_IR" in os.environ:
            prod.ir_enabled = config.ir_enabled()
        if prod.ir_allow_unverified is None or "PVG_IR_ALLOW_UNVERIFIED" in os.environ:
            prod.ir_allow_unverified = config.ir_allow_unverified()
        if prod.ir_enabled:
            prod.max_rounds = min(prod.max_rounds, 3)
        if prod.ref_grounder_enabled is None or "PVG_REF_GROUNDER" in os.environ:
            prod.ref_grounder_enabled = config.ref_grounder_enabled()
        if prod.motion_router_enabled is None or "PVG_MOTION_ROUTER" in os.environ:
            prod.motion_router_enabled = config.motion_router_enabled()
        if prod.hy_motion_enabled is None or "PVG_HY_MOTION" in os.environ:
            prod.hy_motion_enabled = config.hy_motion_enabled()
        if prod.planner_mode is None or "PVG_IR_PLANNER" in os.environ:
            prod.planner_mode = config.planner_mode()
        # [motion_prior_v2]: every "auto" setting under it reads the switch from config - pin it to this run's choice
        # so a resumed run keeps the behaviour it started with
        v2_env = "PVG_MOTION_PRIOR_V2" in os.environ and not os.environ.get("_PVG_MOTION_PRIOR_V2_PINNED")
        if prod.motion_prior_v2 is None or v2_env:
            prod.motion_prior_v2 = config.motion_prior_v2()
        os.environ["PVG_MOTION_PRIOR_V2"] = "1" if prod.motion_prior_v2 else "0"
        os.environ["_PVG_MOTION_PRIOR_V2_PINNED"] = "1"
        user_env = "PVG_IR_CAMERA_OWNER" in os.environ and not os.environ.get("_PVG_CAMERA_OWNER_PINNED")
        if prod.camera_owner is None or user_env:
            prod.camera_owner = config.camera_owner()
        # the gate (ir.compiler), the seed and the Coder read the switch from config: pin it to this run's choice so
        # a resumed run keeps the owner it started with (the marker tells a later run in this process it was us)
        os.environ["PVG_IR_CAMERA_OWNER"] = prod.camera_owner
        os.environ["_PVG_CAMERA_OWNER_PINNED"] = "1"
        if prod.white_model_look:                  # [coder].white_model_tint = auto: a resume keeps the judged look
            os.environ["_PVG_WHITE_MODEL_LOOK"] = prod.white_model_look["look"]
        else:
            os.environ.pop("_PVG_WHITE_MODEL_LOOK", None)
        from .motion import simple as _simple_proxy

        if not (prod.ir_enabled and prod.motion_router_enabled and _simple_proxy.enabled()):
            stale = prod.code_dir / "simple_proxy.json"   # a resumed run may have turned the switch off
            if stale.exists():
                stale.unlink()
        self.hold_reasons: List[str] = []             # grounder: why the delivered take may not be approved
        self.overridden_holds: List[str] = []         # grounder: bookkeeping holds recorded as advisory (visual approved)
        prod.state_dir.mkdir(parents=True, exist_ok=True)
        self.db = SqliteDb(db_file=str(prod.state_dir / "pvg.db"))
        backends = {}
        self.grounder_on = bool(prod.ref_grounder_enabled and prod.images)   # Grounder agent: switch on AND pictures
        for role in ("director", "coder", "verifier") + (("planner",) if prod.ir_enabled else ()) \
                + (("grounder",) if self.grounder_on else ()):
            b = (llm or {}).get(role) or spec_for(role)
            if role == "director" and isinstance(b, str) and prod.planner_lite:
                b = with_options(b, **config.lite_director_options())   # the stage JSON needs more effort / time
            backends[role] = create_backend(b) if isinstance(b, str) else b
            prod.llm[role] = backends[role].spec
        prod.save()
        self.backends = backends
        self.renderer = get_render_backend(prod.renderer)
        if prod.entry and hasattr(self.renderer, "entry_override"):
            self.renderer.entry_override = prod.entry
        self.director = Director(backends["director"], prod, entry_choice=self._entry_choice())
        self.coder = Coder(backends["coder"], prod, self.renderer)
        self.coder_llm = backends["coder"]              # as configured; _sync_coder_effort may swap in a high-effort copy
        self.planner = None
        if prod.ir_enabled:                            # imported only when on: the default path never loads the IR
            from .agents.planner import Planner

            self.planner = Planner(backends["planner"], prod)
        self.verifier = Verifier(backends["verifier"], prod, visual_review=visual_review,
                                 naming=getattr(self.renderer, "trace_naming", lambda: "")())
        self.artist = Artist(self.renderer, mode=prod.mode, prod=prod,
                             ir_enabled=prod.ir_enabled, ir_allow_unverified=prod.ir_allow_unverified)
        self.dailies: Optional[Dailies] = None          # latest successful render
        self.last_review: Optional[dict] = None
        self.render_error = ""
        self.render_fallback: Optional[dict] = None     # this round's take is the last dry-run-clean code
        self.last_render_ok = False
        self.rendered_hash: Optional[str] = None     # hash of shot_code at the last successful render
        self.reviewed_dailies: Optional[str] = None  # dailies dir the last visual verdict refers to
        self.last_visual_storyboard_version: Optional[int] = None  # storyboard version the cached visual verdict was judged against
        self.coded_storyboard = 0                    # storyboard version the code was last aligned with
        self.coded_ir = prod.ir_version              # plan version the code was last aligned with
        self.takes: list = []                        # [(score, dailies, review)] — deliver picks the best
        self.spec_parallel = bool(config.setting("production", "spec_in_parallel", True))
        self._spec_thread: Optional[threading.Thread] = None
        self._spec_error: Optional[BaseException] = None
        self._spec_includes_precheck = False
        self._auto_budget, self._rounds_explicit, self._kind, self._t_start = False, False, "shoot", time.time()
        self.deliver_only = False                    # resume --rounds 0: no model calls, re-deliver from disk
        self.paused: Optional[str] = None            # LLM quota used up: no more model calls this run (why)
        self.workflow = self._build()

    # ------------------------------------------------------------------ LLM quota pause
    def _pause(self, where: str, exc: BaseException) -> None:
        """The LLM quota is used up: stop calling models. Nothing half-written is rendered or reviewed; the run
        delivers what it has (status paused_quota) and ``pvg shoot --output RUN --resume`` continues once the quota is back."""
        p = self.prod
        if self.paused is None:
            self.paused = f"{where}: {type(exc).__name__}: {exc}"[:600]
            p.log("producer", "paused: LLM quota used up", where=where, error=str(exc)[:600], round=p.round)
        p.result = {**(p.result or {}), "paused": {"reason": "llm_quota", "where": where, "round": p.round,
                                                   "error": str(exc)[:400]}}
        p.save()

    # ------------------------------------------------------------------ scene-code entry
    def _entry_choice(self) -> list:
        """Entries the Director may choose from: threejs with [render.threejs].entry = auto -> both; a fixed
        policy / an entry already chosen for this production -> that one; other backends -> theirs."""
        r = self.renderer
        if self.prod.entry:
            return [self.prod.entry]
        policy = getattr(r, "entry_policy", None)
        if policy is None:
            return [r.entry_file]
        e = policy()
        return ["make_spec.py", "main.js"] if e == "auto" else [e]

    _SWARM = re.compile(r"\b(swarm|bats?|birds?|flock)\b|蝙蝠|鸟群", re.I)

    def _decide_entry(self, storyboard: str) -> None:
        """After the first storyboard: fix the entry for this production (Coder prompt / API doc / naming)."""
        p, r = self.prod, self.renderer
        choice = self._entry_choice()
        if p.entry or not hasattr(r, "entry_override"):
            return
        e = parse_entry(storyboard) if len(choice) > 1 else choice[0]
        if e not in choice:      # no / invalid Engine line: swarms need pvgkit, everything else gets the DSL
            e = "main.js" if self._SWARM.search(storyboard) else "make_spec.py"
        p.entry, r.entry_override = e, e
        self.verifier.naming = r.trace_naming()
        p.log("producer", "scene entry", entry=e, choice=choice, declared=parse_entry(storyboard))

    def _sync_world_state(self) -> None:
        """Director's ## World State (or the Planner's validated copy in the IR) -> shot_code/world_state.json."""
        from . import worldstate

        try:
            worldstate.sync(self.prod)
        except Exception as e:  # noqa: BLE001 — a bad declaration must not stop the production
            self.prod.log("producer", "world state sync failed", error=f"{type(e).__name__}: {e}"[:1000])

    # ------------------------------------------------------------------ steps
    def _ground_refs(self, step_input: StepInput) -> StepOutput:
        """Reference-intent grounder (opt-in; only in the workflow when on): detect + deterministic sidecar parse
        into 00_intent/ before the storyboard. Never raises, never calls a model."""
        from .intent.ground import DETECT_FILE, INTENT_DIR, ground_refs

        p = self.prod
        if (p.root / INTENT_DIR / DETECT_FILE).exists() and not self.grounder_on:
            return StepOutput(content="reference intent kept")
        res = ground_refs(p, refresh=self.grounder_on)
        return StepOutput(content=f"reference intent: {res['decision']} ({res['status']})")

    def _ground_agent(self, step_input: StepInput) -> StepOutput:
        """Grounder agent (switch on + pictures; the detector is only a hint): 00_intent/grounding.json before the
        storyboard. Never raises; a failure is status=unavailable (a hold reason), never a fabricated reading."""
        from .intent.grounder_agent import ground_agent

        if self.deliver_only:
            return StepOutput(content="grounding: deliver only (no model call)")
        res = ground_agent(self.prod, self.backends["grounder"])
        return StepOutput(content=f"grounding: {res['status']}" + (" (kept)" if res.get("reused") else "")
                                  + (f" ({res.get('reason')})" if res.get("reason") else ""))

    def _ground_on_request(self, step_input: StepInput) -> StepOutput:
        """[ref_grounder].agent_gate = "director": ground only the pictures the storyboard's PICTURE USES lines flag
        (+ sidecar / detector pictures), then one Director revision against the reading. Runs once per production
        (00_intent/grounder_request.json "done"); never raises."""
        from .intent.grounder_agent import ground_agent, load_grounding, write_not_requested
        from .intent.request import decide, load_request, mark_revised, request_path

        p = self.prod
        if self.deliver_only or not p.storyboard.exists():
            return StepOutput(content="grounding on request: skipped")
        old = load_request(p)
        if old and old.get("done"):
            return StepOutput(content=f"grounding on request: kept ({old.get('status')})")
        req = decide(p)
        if not req["selected"]:
            write_not_requested(p, req)
            res = {"status": "not_requested"}
        else:
            res = ground_agent(p, self.backends["grounder"])
            doc = load_grounding(p) or {}
            if res.get("status") == "ok" and doc.get("digest") and req.get("revised_for_digest") != doc["digest"]:
                self.director.revise_with_grounding()
                mark_revised(p, doc["digest"])
                self._sync_world_state()
        req = load_request(p) or req
        req["done"] = True
        request_path(p).write_text(json.dumps(req, indent=1, ensure_ascii=False))
        return StepOutput(content=f"grounding on request: {res.get('status')} (pictures {req['selected'] or 'none'})"
                                  + (f" ({res.get('reason')})" if res.get("reason") else ""))

    def _storyboard(self, step_input: StepInput) -> StepOutput:
        if self.grounder_on and self.deliver_only:
            return StepOutput(content="deliver only: storyboard kept (no model call)")
        p = self.prod
        if not p.storyboard.exists():
            sb = self.director.write_storyboard()
            self._decide_entry(sb)
            self._apply_auto_budget()
            self._sync_world_state()
            return StepOutput(content=f"storyboard v{p.storyboard_version} written (entry {p.entry or '-'})")
        if p.feedback:
            self.director.revise_storyboard([], p.feedback)
            p.feedback = []
            p.save()
            self._sync_world_state()
            return StepOutput(content=f"storyboard revised from user notes → v{p.storyboard_version}")
        return StepOutput(content="storyboard kept")

    # ------------------------------------------------------------------ control plan (IR, opt-in)
    MAX_PLAN_CONFLICTS = 1   # Planner -> Director round trips per production
    IR_PLAN_SECONDS = 240    # added to the auto time budget: the Planner must not eat the Coder's rounds

    def _needs_plan(self, step_input: StepInput) -> bool:
        p = self.prod
        if p.ir_enabled and p.storyboard.exists() and p.ir_path.exists() and p.ir_storyboard_version < p.storyboard_version:
            self._keep_plan_if_input_unchanged()
        return bool(p.ir_enabled) and not self.deliver_only and not self.paused and p.storyboard.exists() and (
            not p.ir_path.exists() or p.ir_storyboard_version < p.storyboard_version or bool(p.plan_issues)
            or (getattr(self, "grounder_on", False) and self._grounding_stale()))

    def _keep_plan_if_input_unchanged(self) -> bool:
        """A storyboard revision that leaves the plan's input unchanged (only ## World State / prose wording changed)
        keeps the plan: the plan, its motion routes and the HY clips are not redone. The plan's input is the Lite
        Planner's stage (minus world_state) or, without one, the storyboard text minus ## World State; the new World
        State is then rendered from the storyboard (worldstate.effective) - its binding targets must already be plan
        entities, else the plan is redone."""
        p = self.prod
        if p.plan_issues or not p.ir_plan_input or plan_input_digest(p) != p.ir_plan_input:
            return False
        from . import worldstate

        ws, _ = worldstate.parse_storyboard(p.read(p.storyboard))
        try:
            ents = {e["id"] for e in json.loads(p.ir_path.read_text()).get("entities") or []}
        except (OSError, ValueError, KeyError, TypeError):
            return False
        targets = {str(b.get("target") or "").split(".")[0] for b in (ws or {}).get("bindings") or []}
        missing = sorted(t for t in targets if t and t != worldstate.WORLD_TARGET and t not in ents)
        if missing:
            p.log("host", "storyboard revision touches only World State, but a binding target is not in the plan: "
                          "replan", missing=missing)
            return False
        old = p.ir_storyboard_version
        p.ir_storyboard_version = p.storyboard_version
        plan_stage = p.ir_dir / "stage.json"
        try:
            st = json.loads(plan_stage.read_text())
            if isinstance(st, dict) and st.get("_storyboard_version") == old:
                st["_storyboard_version"] = p.storyboard_version     # later patches still apply to this board
                plan_stage.write_text(json.dumps(st, indent=1, ensure_ascii=False))
        except (OSError, ValueError):
            pass
        p.save()
        p.log("host", "plan kept: storyboard revision leaves the plan input unchanged",
              storyboard_version=p.storyboard_version, plan_from=old)
        self._sync_world_state()
        return True

    def _grounding_stale(self) -> bool:
        """The plan was bound against another grounding (resume after the pictures / prompt / model changed)."""
        from .intent.binding import load_valid

        doc = load_valid(self.prod)
        try:
            prov = (json.loads(self.prod.ir_path.read_text()).get("provenance") or {}).get("reference_grounding") or {}
        except (OSError, ValueError):
            return False
        return (doc or {}).get("digest") != prov.get("digest") and bool(doc or prov)

    def _plan_ir(self, step_input: StepInput) -> StepOutput:
        p = self.prod
        if not self._needs_plan(step_input):
            self._audit_routes_safe()
            return StepOutput(content="plan kept" if p.ir_enabled else "IR disabled")
        if p.camera_by_coder and p.plan_issues:
            # camera_owner = coder: a camera-only issue is the Coder's to fix in code, not a replan (A6)
            from .agents.coder import camera_only_issue

            cam = [i for i in p.plan_issues if camera_only_issue(f"{i.get('description', '')} {i.get('evidence', '')}")]
            if cam:
                p.plan_issues = [i for i in p.plan_issues if i not in cam]
                p.log("host", "camera plan issues dropped (camera_owner=coder)", n=len(cam),
                      descriptions=[str(i.get("description", ""))[:200] for i in cam])
                p.save()
                if not self._needs_plan(step_input):
                    self._audit_routes_safe()
                    return StepOutput(content="plan kept (camera issues are the Coder's)")
        reason = "; ".join(f"{i['description']} ({i.get('evidence', '')})" for i in p.plan_issues)[:3000]
        if p.plan_issues and all(KINEMATIC_ISSUE.search(f"{i.get('description', '')} {i.get('evidence', '')}")
                                 for i in p.plan_issues) and self._host_fix_plan("coder plan issues", once=True):
            # [plan_assist].fixer: the Coder's plan issue was pace / camera / framing and the host repaired it
            # deterministically; the LLM replan runs only if the same kind of issue comes back
            p.plan_issues = []
            p.save()
            self._audit_routes_safe()
            self._sync_world_state()
            return StepOutput(content="control plan repaired by the host fixer (no replan)")
        if not reason and p.ir_version:
            reason = f"storyboard revised to v{p.storyboard_version}"
        p.plan_issues = []
        try:
            res = self.planner.plan(reason=reason)
        except LLMQuotaError:      # a half-written plan must be planned again on resume, not kept
            p.plan_issues = [{"owner": "planner", "category": "plan", "shot": None,
                              "description": "the previous planning session was cut off by the LLM quota: "
                                             "re-check the whole plan and finish it",
                              "evidence": reason[:1500] or "(first planning session)"}]
            p.save()
            raise
        self._host_fix_plan("after planning")
        if self._director_self_check():
            res = self.planner.plan(reason="storyboard revised by the Director's self-check (board facts)")
            self._host_fix_plan("after planning")
            self._board_facts_after_check()
        p.ir_plan_input = plan_input_digest(p)
        if res.get("deviations"):
            p.log("planner", "numeric deviations accepted (not sent to the Director)",
                  deviations=[d["description"][:300] for d in res["deviations"]])
            try:
                f = p.ir_dir / "accepted_deviations.json"
                old = json.loads(f.read_text()) if f.exists() else []
                f.write_text(json.dumps(old + res["deviations"], ensure_ascii=False, indent=1))
            except (OSError, ValueError):
                pass
        if res["conflicts"] and p.ir_conflicts < self.MAX_PLAN_CONFLICTS:
            p.ir_conflicts += 1
            p.issues += [{"owner": "director", "category": "storyboard", "shot": None,
                          "description": "Planner: " + c["description"], "evidence": c["evidence"]}
                         for c in res["conflicts"]]
        p.save()
        self._audit_routes_safe()
        self._sync_world_state()
        gate = "pass" if res["release_gate"] else "BLOCKED: " + "; ".join(res.get("failures", []))[:800]
        return StepOutput(content=f"control plan v{p.ir_version} (IR rev {res['revision']}), static gate {gate}"
                                  + (f", {len(res['conflicts'])} storyboard conflicts" if res["conflicts"] else ""))

    def _director_self_check(self) -> bool:
        """[director].self_check (lite planner): bake the plan seed, measure the board on its own cameras
        (ir/board_facts.py) and, when a shot is FLAGGED, give the Director one pass to fix or keep the board - before
        the HY prior is generated. -> True when the Director revised the storyboard (the caller recompiles)."""
        p = self.prod
        passes = config.director_self_check()
        if not (p.planner_lite and p.ir_path.exists() and passes):
            return False
        from .ir import board_facts

        t0 = time.time()      # every plan of a new board is measured (~1 s): the Coder's staging risks stay current
        facts = board_facts.run(p, self.renderer, f"v{p.storyboard_version}")
        if not facts.get("ok"):
            p.log("host", "board facts unavailable: no Director self-check", started=t0, error=facts.get("error"))
            return False
        p.log("host", "board facts", started=t0, flagged=facts["flagged"], storyboard_version=p.storyboard_version)
        self._write_staging_risks(facts)
        if not facts["flagged"] or p.director_self_checks >= passes:
            return False
        p.director_self_checks += 1
        p.save()
        revised = self.director.self_check(facts["text"])
        if not revised:
            self._write_staging_risks(facts, kept=self.director.kept_reasons)
        return revised

    def _board_facts_after_check(self) -> None:
        """The facts of the revised board, for the record and the Coder's staging risks (no second Director pass)."""
        p = self.prod
        from .ir import board_facts

        t0 = time.time()
        facts = board_facts.run(p, self.renderer, f"v{p.storyboard_version}")
        p.log("host", "board facts after the self-check", started=t0, flagged=facts.get("flagged"),
              error=facts.get("error"), storyboard_version=p.storyboard_version)
        if facts.get("ok"):
            self._write_staging_risks(facts)

    def _write_staging_risks(self, facts: dict, kept: str = "") -> None:
        """01_storyboard/staging_risks.md: the flagged shots of the current board (+ the Director's KEEP reasons) -
        the Coder reads them as candidates for a storyboard deviation. Removed when the board is clean."""
        from .ir import board_facts

        p = self.prod
        f = p.storyboard_dir / "staging_risks.md"
        rows = board_facts.flagged(facts.get("shots") or [])
        if not rows:
            f.unlink(missing_ok=True)
            return
        f.write_text(f"storyboard v{p.storyboard_version}\n" + board_facts.format_facts(rows, only_flags=True)
                     + (f"\nDirector kept these: {kept}" if kept else ""))

    def _judge_look(self) -> None:
        """[coder].white_model_tint = "auto": plain white model (one subject) or one pale tint per subject (several),
        judged once per storyboard version and pinned on the Production (a resume keeps it)."""
        if not (config.white_model() and config.white_model_tint_mode() == "auto"):
            return
        p = self.prod
        cur = p.white_model_look or {}
        if cur.get("storyboard_version") != p.storyboard_version:
            from .agents import look_judge

            sb = p.read(p.storyboard)
            t0 = time.time()
            v = look_judge.judge(p.prompt, sb, log=lambda what, **kw: p.log("look_judge", what, **kw))
            if v is None:
                v = {"look": look_judge.fallback(sb), "source": "fallback", "reason": "judge unavailable: Cast rows"}
            p.white_model_look = {k: v.get(k) for k in ("look", "source", "reason", "subjects")} \
                | {"storyboard_version": p.storyboard_version}
            p.log("look_judge", v["look"], started=t0, source=v.get("source"), reason=v.get("reason"),
                  subjects=v.get("subjects"))
            p.save()
        os.environ["_PVG_WHITE_MODEL_LOOK"] = p.white_model_look["look"]

    def _audit_routes_safe(self) -> None:
        """Motion routing + HY references after a plan. A crash here used to kill the whole plan step silently
        (no routes, no prior, no world-state sync): now it is recorded loudly and the take goes on without a
        prior (an LLM quota error still pauses the production)."""
        p = self.prod
        try:
            self._audit_motion_routes()
            if (p.result or {}).get("motion_routes_error"):
                p.result.pop("motion_routes_error", None)
                p.save()
        except LLMQuotaError:
            raise
        except Exception as e:
            import traceback

            err = {"error": f"{type(e).__name__}: {e}"[:600], "traceback": traceback.format_exc()[-3000:],
                   "round": p.round}
            p.log("motion_router", "ROUTING FAILED: no motion prior this plan", **err)
            p.result = {**(p.result or {}), "motion_routes_error": err}
            p.save()
        try:                     # the Coder's plan amendments survive a replan (unless the Planner changed them)
            if p.ir_enabled and config.coder_amend() and (p.ir_dir / "coder_amendments.json").exists():
                from .ir import amend

                amend.reapply(p, log=lambda what, **kw: p.log("coder", what, **kw))
        except Exception as e:  # noqa: BLE001 — an amendment problem must never stop the production
            p.log("coder", "plan amendments could not be re-applied", error=f"{type(e).__name__}: {e}"[:600])

    def _host_fix_plan(self, why: str, once: bool = False) -> bool:
        """[plan_assist].fixer on the saved IR: -> True if a repair was kept (IR rewritten, revision + 1).
        once: at most one host-only repair of Coder-raised issues per run (then the LLM replans)."""
        from .ir import kinematics as K

        p = self.prod
        if not (K.plan_assist("fixer") and p.ir_path.exists()):
            return False
        rec_f = p.ir_dir / "host_fix.json"
        try:
            rec = json.loads(rec_f.read_text())
        except (OSError, ValueError):
            rec = {"runs": []}
        if once and any(r.get("why") == why and r.get("kept") for r in rec["runs"]):
            return False
        try:
            ir = json.loads(p.ir_path.read_text())
            fixed, applied, residual = K.fix(ir)
        except Exception as e:  # noqa: BLE001 — the fixer must never stop the production
            p.log("plan_fixer", "failed", why=why, error=f"{type(e).__name__}: {e}"[:400])
            return False
        kept = [a for a in applied if a.get("kept")]
        if not applied and not residual:          # a clean plan leaves no trace (the run dir stays as before)
            return False
        rec["runs"].append({"why": why, "revision": ir.get("revision"), "kept": [a["finding"] for a in kept],
                            "reverted": [a for a in applied if not a.get("kept")],
                            "residual": [r["id"] for r in residual]})
        rec_f.write_text(json.dumps(rec, ensure_ascii=False, indent=1))
        if not kept:
            return False
        fixed["revision"] = int(ir.get("revision") or 0) + 1
        fixed["provenance"] = {**(fixed.get("provenance") or {}),
                               "host_fix": {"why": why, "repairs": [a["finding"] for a in kept]}}
        p.ir_path.write_text(json.dumps(fixed, indent=2, ensure_ascii=False, allow_nan=False))
        p.log("plan_fixer", "repaired", why=why, repairs=[a["finding"] for a in kept],
              residual=[r["id"] for r in residual] or None)
        return True

    def _audit_motion_routes(self) -> None:
        p = self.prod
        hy = bool(getattr(p, "hy_motion_enabled", False))
        if not hy and p.ir_path.exists() and (p.ir_dir / "hy_motion" / "catalog.json").is_file():
            from .motion import bind     # only a run that used HY before has host state; never-HY runs skip this

            if bind.strip(p, json.loads(p.ir_path.read_text())):
                p.log("hy_motion", "off: host-owned HY pose bindings removed from the IR (manual poses kept)")
                self._reseed_plan()
        if hy and not (p.ir_enabled and p.motion_router_enabled):
            p.log("producer", "hy_motion inactive: requires IR and the motion router (--ir --motion-router)")
        if not (p.ir_enabled and p.motion_router_enabled and p.ir_path.exists()):
            return
        from .motion.router import route_segments

        override_path = p.inputs_dir / "motion_routes_override.json"
        override = json.loads(override_path.read_text()) if override_path.exists() else None
        ir = json.loads(p.ir_path.read_text())
        if config.coder_amend():
            from .ir import amend

            # routes / HY see the Planner's plan: a Coder amendment (a shifted segment) must not re-tier a segment
            # or regenerate a clip; amend.reapply re-aligns their files to the amended plan afterwards
            ir = amend.planner_ir(p, ir)
        if hy:          # imported only when on; routes see the plan without the host's own pose bindings
            from .motion import bind

            ir = bind.base_ir(p, ir)
        from .motion import router_agent

        force = str(config.setting("motion_router", "force_tier", "", "PVG_MOTION_ROUTER_FORCE_TIER")).strip().lower()
        verdict = None
        rmode = router_agent.mode()
        if rmode in ("agent", "agentic") and not force:
            from .motion import prior_agent

            mlog = lambda what, *more, **kw: p.log("motion_router", what, **({**kw, "detail": " ".join(map(str, more))} if more else kw))  # noqa: E731
            if rmode == "agentic":
                verdict = prior_agent.judge(ir, p.prompt, log=mlog, storyboard=p.read(p.storyboard))
            else:
                verdict = router_agent.judge(ir, p.prompt, log=mlog)
        routes = route_segments(ir, p.read(p.storyboard), p.prompt, override, force_tier=force, judge=verdict)
        if force:
            p.log("motion_router", "forced", tier=force)
        elif verdict:
            p.log("motion_router", "agent", case_kind=verdict["case_kind"], source=verdict["source"],
                  hard=sum(s["tier"] == "hard" for s in routes["segments"]), total=len(routes["segments"]),
                  changed=[f"{s['motion_id']}:{s['rule_tier']}->{s['tier']}" for s in routes["segments"]
                           if s["rule_tier"] != s["tier"]][:40] or None)
            if verdict.get("agentic") or verdict.get("fallback"):
                p.log("motion_router", "prior agent", fallback=verdict.get("fallback"), agent=verdict.get("agent"),
                      priors=sum(1 for s in routes["segments"] if s.get("prior_class")),
                      clips=[sp["motion_ids"] for sp in routes["hard_spans"]][:20],
                      rejected=(routes.get("clips") or {}).get("rejected") or None)
        elif rmode in ("agent", "agentic"):
            p.log("motion_router", "agent unavailable: rule tiers kept")
        if hy:
            routes, changed = bind.apply(p, ir, routes, log=lambda what, *more, **kw: p.log("hy_motion", what, **({**kw, "detail": " ".join(map(str, more))} if more else kw)))
            spans = routes["hy_motion"]["spans"]
            broken = sorted({s["reason"] for s in spans if s["status"] not in ("bound", "reference")
                             and str(s.get("reason") or "").startswith(("reference_failed", "hy_failed"))})
            if broken:      # visible in the case log and the manifest, not only in the event stream
                import logging

                logging.getLogger("pvg.producer").warning("HY motion prior FAILED for %d span(s): %s",
                                                          len(spans), broken[0][:300])
                p.result = {**(p.result or {}), "motion_prior_errors": broken[:5]}
                p.save()
            elif (p.result or {}).get("motion_prior_errors"):
                p.result.pop("motion_prior_errors", None)
                p.save()
            p.log("hy_motion", "spans", mode=routes["hy_motion"].get("mode", "lock"),
                  bound=sum(s["status"] in ("bound", "reference") for s in spans),
                  unresolved=[f"{s['actor_id']}{s['interval_s']}: {s['reason']}"[:300]
                              for s in spans if s["status"] not in ("bound", "reference")] or None,
                  ir_changed=changed)
            if changed:
                self._reseed_plan()
        path = p.ir_dir / "motion_routes.json"
        text = json.dumps(routes, indent=2, ensure_ascii=False)
        if not path.exists() or path.read_text() != text:
            path.write_text(text)
        self._sync_simple_proxy(routes)

    def _sync_simple_proxy(self, routes: dict) -> None:
        """Easy-routed spans -> shot_code/simple_proxy.json, the host-owned instruction the renderer applies
        to the Coder's scene.json before the bake. Off: no file at all, so the DSL path is untouched."""
        from . import config
        from .motion import simple

        p = self.prod
        totals = simple.tier_totals(routes)
        mode = simple.decide_mode(routes, config.simple_proxy_mixed_ratio())
        if simple.enabled() and not (p.ir_enabled and p.motion_router_enabled):
            p.log("producer", "simple_proxy inactive: requires IR and the motion router (--ir --motion-router)")
        try:
            doc = simple.write(p, routes)
        except (OSError, ValueError) as e:      # a bad plan must never stop the production
            p.log("simple_proxy", "sidecar failed", error=f"{type(e).__name__}: {e}"[:500])
            return
        if doc:
            p.log("simple_proxy", "sidecar", mode=doc["mode"], detail=doc["detail"],
                  easy_s=round(totals["easy_s"], 1), medium_s=round(totals["medium_s"], 1),
                  actors=sorted({s["actor_id"] for s in doc["spans"]}),
                  spans=[f"{s['actor_id']} {s['interval_s']} ({s['motion_id']})" for s in doc["spans"]][:12])
        else:
            p.log("simple_proxy", "no sidecar", case_mode=mode, easy_s=round(totals["easy_s"], 1),
                  medium_s=round(totals["medium_s"], 1), hard_s=round(totals["hard_s"], 1))

    def _reseed_plan(self) -> None:
        """The Coder's lowered plan (shot_code/ir_plan.json) follows a host-side pose (un)binding."""
        p = self.prod
        if not (p.code_dir / "ir_plan.json").exists():
            return
        from .ir.skeleton import seed

        try:
            seed(p.ir_path, p.code_dir)
        except Exception as e:  # noqa: BLE001 — the next Coder round re-seeds; never stop the production
            p.log("hy_motion", "plan re-seed failed", error=f"{type(e).__name__}: {e}"[:500])

    def _spec(self, step_input: StepInput) -> StepOutput:
        if self.grounder_on and self.deliver_only:
            return StepOutput(content="deliver only: spec kept (no model call)")
        p = self.prod
        if p.spec.exists() and p.spec_version >= p.storyboard_version:
            self._spec_includes_precheck = False
            return StepOutput(content="spec kept")
        from . import assist

        with_precheck = bool(self.spec_parallel and assist.enabled("precheck"))
        self._start_spec(run_precheck=with_precheck)
        return StepOutput(content="spec (and pre-check) being written in parallel with the Coder"
                          if with_precheck else "spec being written in parallel with the Coder")

    def _start_spec(self, reason: str = "", run_precheck: bool = False) -> None:
        """Write / fix spec_test.py — in a background thread (spec_in_parallel) so the Coder can work
        at the same time; anything that needs the spec (review, the next fix) joins it first.
        When ``run_precheck`` is set, the IR seed pre-check runs right after write_spec inside the same
        background thread so the workflow does not block Coder round 1 waiting for spec_test.py."""
        self._join_spec()
        self._spec_includes_precheck = bool(run_precheck and self.spec_parallel)

        def work():
            try:
                self.verifier.write_spec(reason=reason)
                if run_precheck:
                    self._run_spec_precheck(join=False)
            except BaseException as e:  # noqa: BLE001 — re-raised in _join_spec
                self._spec_error = e

        if not self.spec_parallel:
            work()
            self._join_spec()
            return
        self._spec_thread = threading.Thread(target=work, name="pvg-spec", daemon=True)
        self._spec_thread.start()

    def _spec_precheck(self, step_input: StepInput) -> StepOutput:
        """[assist].precheck: bake the IR seed, run the spec on it, and send plan-vs-spec conflicts back to the
        spec author once — before the Coder spends a round on a test the plan cannot pass. Off: no-op."""
        if getattr(self, "_spec_includes_precheck", False) and getattr(self, "_spec_thread", None) is not None:
            return StepOutput(content="spec pre-check running in parallel with the Coder")
        return self._run_spec_precheck(join=True)

    def _run_spec_precheck(self, join: bool = True) -> StepOutput:
        from . import assist

        if not assist.enabled("precheck"):
            return StepOutput(content="spec pre-check off")
        p = self.prod
        if join:
            self._join_spec()
        # once per (run, spec content): a resumed run must not re-ask (and pay) for a spec it already checked
        mark = p.spec_dir / "precheck.sent.json"
        try:
            done = json.loads(mark.read_text()).get("spec_sha")
        except (OSError, ValueError):
            done = None
        spec_sha = hashlib.sha1(p.spec.read_bytes()).hexdigest() if p.spec.exists() else None
        if done and done == spec_sha:
            return StepOutput(content="spec pre-check: already done for this spec")
        from .ir import precheck

        rep = precheck.run(p, self.renderer)
        try:
            mark.write_text(json.dumps({"spec_sha": spec_sha, "at": rep.get("stage")}))
        except OSError:
            pass
        p.log("precheck", "spec vs seed", ok=rep.get("ok"), stage=rep.get("stage"), spec=rep.get("spec"),
              plan_conflicts=[x["test"] for x in rep.get("plan_conflicts") or []],
              coder_owned=(rep.get("coder_owned") or [])[:8], error=rep.get("error"))
        why = precheck.reason(rep)
        if not why:
            return StepOutput(content=f"spec pre-check: {rep.get('stage')} "
                                      f"({(rep.get('spec') or {}).get('passed')}/{(rep.get('spec') or {}).get('total')} pass on the seed)")
        p.log("precheck", "sending plan conflicts to the spec author",
              conflicts=[x["test"] for x in rep["plan_conflicts"]][:10])
        try:
            self.verifier.write_spec(reason=why)
        except BaseException as e:  # noqa: BLE001 — the pre-check must never stop the production
            p.log("precheck", "spec rewrite failed", error=f"{type(e).__name__}: {e}"[:600])
        return StepOutput(content=f"spec pre-check: {len(rep['plan_conflicts'])} plan-vs-spec conflict(s) sent "
                                  f"to the spec author")

    def _join_spec(self) -> None:
        if self._spec_thread is not None:
            self._spec_thread.join()
            self._spec_thread = None
        self._spec_includes_precheck = False
        if self._spec_error is not None:
            e, self._spec_error = self._spec_error, None
            raise e

    def _needs_director(self, step_input: StepInput) -> bool:
        return not self.deliver_only and not self.paused and bool(self.prod.issues_for("director") or self.prod.feedback)

    def _director_revise(self, step_input: StepInput) -> StepOutput:
        self._join_spec()
        p = self.prod
        from . import worldstate as _wsm
        from .checks import authority as _auth

        ws_note = _wsm.deviation_report(p, _auth.in_force(p))
        # context, not an issue: an issue would trigger a revision on its own (_needs_director)
        notes = [{"owner": "director", "category": "world_state", "shot": None,
                  "description": "For information - the Coder's world state differs from your ## World State; "
                                 "adopt what is right for the brief, keep yours where the Coder is wrong",
                  "evidence": ws_note[:2500]}] if ws_note else []
        self.director.revise_storyboard(p.issues_for("director") + notes, p.feedback)
        p.issues = [i for i in p.issues if i["owner"] != "director"]
        p.feedback = []
        p.save()
        self._sync_world_state()
        return StepOutput(content=f"storyboard v{p.storyboard_version}")

    def _spec_refresh(self, step_input: StepInput) -> StepOutput:
        self._start_spec(reason="storyboard revised")
        return StepOutput(content="spec being refreshed in parallel with the Coder")

    def _needs_spec_fix(self, step_input: StepInput) -> bool:
        return not self.deliver_only and not self.paused and bool(self.prod.issues_for("verifier")) and \
            self.prod.time_left() > self.MIN_SPEC_FIX

    def _spec_fix(self, step_input: StepInput) -> StepOutput:
        self._join_spec()
        p = self.prod
        reason = "; ".join(f"{i['description']}: {i.get('evidence', '')}" for i in p.issues_for("verifier"))
        p.issues = [i for i in p.issues if i["owner"] != "verifier"]
        p.disputed = {}          # cleared before the fix starts: new disputes raised meanwhile survive
        p.save()                 # (coder authority: the dispute ledger 02_spec/disputes.json is not touched)
        from .checks.authority import coder_mode

        if coder_mode():
            reason += (" || CHECK AUTHORITY: a disputed test already counts as passed; rewrite it only if it is wrong "
                       "(the rewrite closes the dispute and is judged again), keep it if it only needs the picture")
        self._start_spec(reason="these tests are wrong — " + reason[:3000])
        return StepOutput(content="spec being fixed in parallel with the Coder")

    # ------------------------------------------------------------------ round planning
    MIN_CODE_ROUND = 90      # seconds a Coder round needs at least to be worth starting
    MIN_SPEC_FIX = 45

    def _code_hash(self, d: Optional[Path] = None) -> str:
        d = d or self.prod.code_dir
        h = hashlib.sha1()
        for f in sorted(d.rglob("*")):
            if f.is_file() and "__pycache__" not in f.parts and not f.name.startswith("."):
                h.update(f.relative_to(d).as_posix().encode())
                h.update(f.read_bytes())
        return h.hexdigest()

    def _restore(self) -> None:
        """resume / reshoot: pick up the successful dailies (+ their reviews, code hash of the latest) from disk,
        so an interrupted run is not re-rendered from scratch and still delivers its best take."""
        p = self.prod
        rounds = sorted((d for d in p.root.glob("04_dailies/r*") if d.name[1:].isdigit()), key=lambda x: int(x.name[1:]))
        for d in rounds:
            try:
                dd = json.loads((d / "dailies.json").read_text())
            except (OSError, ValueError):
                continue
            if not dd.get("ok") or not Path(dd.get("trace") or "").exists():
                continue
            self.dailies, self.last_render_ok, self.last_review = Dailies(**dd), True, None
            snap = p.code_root / d.name
            self.rendered_hash = self._code_hash(snap) if snap.exists() else None
            rechecks = sorted(p.reviews_dir.glob(f"{d.name}-recheck*.json"),
                              key=lambda f: int(f.stem.rsplit("recheck", 1)[1] or 0))
            rj = rechecks[-1] if rechecks else p.reviews_dir / f"{d.name}.json"     # the latest verdict on d
            if rj.exists():
                self.last_review = json.loads(rj.read_text())
                self._add_take(self.dailies, self.last_review)
        if self.dailies is not None:
            self.coded_storyboard = p.storyboard_version
            p.log("producer", "restored dailies", dailies=Path(self.dailies.out_dir).name,
                  takes=[Path(t[1].out_dir).name for t in self.takes])

    def _coder_work(self) -> bool:
        """Open coder issues worth a round. Coder authority: advisory ones (undisputed L1 measurements) only when
        the take is not approved anyway - an approved take is not reopened for a number."""
        p = self.prod
        mine = p.issues_for("coder")
        from .checks.authority import blocking, coder_mode

        if not coder_mode() or not mine:
            return bool(mine)
        lr = self.last_review or {}
        # "reused": a spec-only recheck carrying the picture verdict judged on these same dailies
        judged = lr.get("visual_approved") is not None and str(lr.get("visual") or "").startswith(("fresh", "reused"))
        # a blocking issue always gets a round; advisory ones (undisputed L1 measurements) only until the take is
        # approved BY A PICTURE - with no visual verdict they are the only evidence, so keep working on them
        return bool(blocking(mine)) or not (bool(lr.get("approved")) and judged)

    def _wants_code(self) -> bool:
        p = self.prod
        return (self.dailies is None or self._coder_work() or bool(self.render_error)
                or p.storyboard_version > self.coded_storyboard
                or bool(p.ir_enabled and p.ir_version > self.coded_ir))

    def _needs_code(self, step_input: StepInput) -> bool:
        if (self.grounder_on and self.deliver_only) or self.paused:
            return False
        p = self.prod
        if p.counted_rounds >= p.max_rounds or p.time_left() < p.reserve + self.MIN_CODE_ROUND:
            return self.dailies is None and p.round == 0     # never deliver nothing
        return self._wants_code()

    def _needs_render(self, step_input: StepInput) -> bool:
        if (self.grounder_on and self.deliver_only) or self.paused:      # paused: never render half-written code
            return False
        return self.dailies is None or self._code_hash() != self.rendered_hash

    def _done(self, outputs) -> bool:
        done = self._done_base(outputs)
        if done and getattr(self.prod, "ref_grounder_enabled", False):
            self._hold_open_items()
        return done

    def _hold_open_items(self) -> None:
        """Grounder on: open plan issues (incl. unbound required intents) and undecided user items at the end of
        the loop are kept and make the take not approved (it is still delivered as a preview).
        Under [ref_grounder].hold_mode = 'advise_if_visual_ok' (auto under motion_prior_v2 / coder authority),
        grounding bookkeeping holds (grounding_open / intent_coverage / grounding_gate) do not retroactively veto
        a take that already passed L0 and received fresh visual approval from the Verifier; they are recorded as
        advisories instead."""
        from .intent.ground import hold_mode, hold_reasons, refresh_actual_report, split_visual_overridable

        p = self.prod
        rep = refresh_actual_report(p, getattr(self.dailies, "ir_report", None), getattr(self.dailies, "trace", None))
        if rep is not None and rep.get("refreshed") and self.dailies is not None:
            self.dailies.ir_report = rep        # finalize's advisory report reads the same (current-plan) verdict
            p.log("producer", "actual contract re-run against the current plan (plan revised after the take)")
        reasons = hold_reasons(p, ir_report=rep) if getattr(self, "grounder_on", False) else hold_reasons(p)
        self.overridden_holds = []
        lr = self.last_review or {}
        visual_ok = bool(p.approved and lr.get("visual_approved") is True
                         and str(lr.get("visual") or "").startswith(("fresh", "reused")))
        if reasons and visual_ok and hold_mode() == "advise_if_visual_ok":
            hard, soft = split_visual_overridable(reasons)
            if soft:
                self.overridden_holds = soft
                p.log("producer", "grounding holds recorded as advisory (visual + L0 approved)",
                      advisory_holds=soft, remaining_hard_holds=hard or None)
            reasons = hard
        self.hold_reasons = reasons
        if not self.hold_reasons:
            return
        kinds = sorted({r.split(":", 1)[0] for r in self.hold_reasons})
        p.log("producer", "not approved: " + ", ".join(f"not_approved:{k}" for k in kinds),
              reasons=self.hold_reasons, open_plan_issues=list(p.plan_issues) or None, was_approved=p.approved)
        p.approved = False
        p.save()

    def _done_base(self, outputs) -> bool:
        p = self.prod
        if p.approved or self.deliver_only or self.paused:
            return True
        if p.time_left() < p.reserve:
            return True
        if self._wants_code() and (p.counted_rounds >= p.max_rounds or p.time_left() < p.reserve + self.MIN_CODE_ROUND):
            return not (p.issues_for("verifier") and p.time_left() > self.MIN_SPEC_FIX + 30 and
                        not p.issues_for("coder") and not p.issues_for("director"))
        return False

    MAX_FREE_ROUNDS = 2      # render-repair rounds that do not count against max_rounds
    MIN_ROUND_CAP = 300      # a Coder round may use at most max(this, ROUND_SHARE x the time left) …
    ROUND_SHARE = 0.6        # … while more rounds remain, so one round cannot eat the whole budget

    def _sync_coder_effort(self) -> None:
        """[motion_router].hard_coder_high: a case with any hard-routed motion (motion_routes.json) codes at
        effort=high; otherwise (switch off, no routes, no hard span) the configured backend is used. Never lowers."""
        import copy

        p, base = self.prod, self.coder_llm
        path = p.ir_dir / "motion_routes.json"
        hard = config.hard_coder_high() and p.ir_enabled and p.motion_router_enabled and path.exists() \
            and any(s.get("tier") == "hard" for s in json.loads(path.read_text()).get("segments") or [])
        want = "high" if hard and base.opt("effort") not in ("high", "xhigh") else base.opt("effort")
        if self.coder.llm.opt("effort") == want:
            return
        if want == base.opt("effort"):
            self.coder.llm = base
        else:                       # a copy: the configured backend object may be shared with other roles
            self.coder.llm = copy.copy(base)
            self.coder.llm.options = {**base.options, "effort": want}
        p.log("coder", "effort", effort=want, configured=base.opt("effort"), hard_case=bool(hard))

    def _code(self, step_input: StepInput) -> StepOutput:
        p = self.prod
        self._sync_world_state()
        self.coded_storyboard = p.storyboard_version
        self.coded_ir = p.ir_version
        # a round whose only job is to repair code the Artist could not render (syntax / runtime error) is free
        aborted = len((p.result or {}).get("aborted_llm_rounds") or [])     # also free, but not repair rounds
        repair = not p.ir_enabled and bool(self.render_error) and self.dailies is not None \
            and p.free_rounds - aborted < self.MAX_FREE_ROUNDS \
            and all(i.get("description", "").startswith("Artist could not render") for i in p.issues_for("coder"))
        p.round += 1
        if repair:
            p.free_rounds += 1
        p.save()
        cap = None
        if p.deadline and p.max_rounds - p.counted_rounds > 0:
            cap = max(self.MIN_ROUND_CAP, self.ROUND_SHARE * (p.time_left() - p.reserve))
        spec_txt = self.last_review["spec_text"] if self.last_review else ""
        self._sync_coder_effort()
        self._judge_look()
        try:
            summary = self.coder.code_round(p.issues_for("coder"), spec_txt, self.render_error, time_cap=cap)
        except LLMQuotaError as e:
            # aborted_llm: the round is not rendered, not reviewed and does not count against max_rounds; its
            # half-written code stays on disk for the next Coder round (--resume)
            p.free_rounds += 1
            p.result = {**(p.result or {}), "aborted_llm_rounds":
                        sorted(set((p.result or {}).get("aborted_llm_rounds", [])) | {p.round})}
            p.log("coder", "round aborted_llm", round=p.round, error=str(e)[:600])
            self._pause(f"coder round {p.round}", e)
            return StepOutput(content=f"round {p.round} aborted (LLM quota)")
        return StepOutput(content=summary)

    def _render(self, step_input: StepInput) -> StepOutput:
        p, t0 = self.prod, time.time()
        self._sync_world_state()
        code_hash = self._code_hash()
        # Last chance (no code round will follow): a plan-gate block must not leave the run without a video.
        # The take renders UNVERIFIED (never approved) and the report says why.
        last = p.counted_rounds >= p.max_rounds or p.time_left() < p.reserve + self.MIN_CODE_ROUND
        force = last and self.artist.ir_enabled and not self.artist.ir_allow_unverified
        if force:
            self.artist.ir_allow_unverified = True
            p.log("producer", "last round: plan gate downgraded to unverified so the take still renders")
        self.render_fallback = None
        try:
            d = self.artist.render(p.code_dir, p.dailies())
            if not d.ok:
                d = self._render_dry_ok(d, code_hash) or d
                code_hash = self._code_hash()
        finally:
            if force:
                self.artist.ir_allow_unverified = False
        if d.ok:
            self.dailies = d
            self.rendered_hash = code_hash
            if not (p.code_root / f"r{p.round}").exists():     # e.g. code left by an interrupted Coder round
                out.snapshot_code(p, p.round)
        self.last_render_ok = d.ok
        self.render_error = "" if d.ok else d.error
        p.log("artist", "render ok" if d.ok else "render failed", started=t0, engine_seconds=round(d.elapsed, 1))
        if not d.ok:
            p.issues = [{"owner": "coder", "category": "scene", "shot": None,
                         "description": "Artist could not render the scene", "evidence": d.error[-3000:]}]
            p.approved = False
            p.save()
            return StepOutput(content="render failed:\n" + d.error[-1500:])
        return StepOutput(content=f"rendered {len(d.videos)} shots in {d.elapsed:.0f}s → {d.reel}")

    def _render_dry_ok(self, failed, code_hash: str):
        """The round's final code did not render, but a dry run earlier in the round baked cleanly (03_code/.dry_ok):
        the Coder edited after its last check and handed in code that does not bake (live 2026-11-01: d4 / d86l /
        d8lv r1 - a missing first key 'pos', a forbidden pose['pelvis'], a prior without timed root keys), and the
        whole round was lost. Render that clean code instead; on success it becomes the current code (the video
        and the delivered code stay the same thing), the broken edits are kept in 03_code/r<N>_unbaked/ and the
        next round is told. None = nothing to fall back to, or it failed too."""
        p = self.prod
        src = out.dry_ok_dir(p)
        if not (src / self.renderer.entry_file).exists() or self._code_hash(src) == code_hash:
            return None
        p.log("artist", "render failed - rendering the round's last dry-run-clean code", error=failed.error[-600:])
        d = self.artist.render(src, p.dailies())
        p.log("artist", "fallback render " + ("ok" if d.ok else "failed"), error=None if d.ok else d.error[-600:])
        if not d.ok:
            return None
        kept = p.code_root / f"r{p.round}_unbaked"
        if kept.exists():
            shutil.rmtree(kept)
        shutil.copytree(p.code_dir, kept, ignore=shutil.ignore_patterns("__pycache__", ".*"))
        shutil.rmtree(p.code_dir)
        shutil.copytree(src, p.code_dir)
        out.snapshot_code(p, p.round)
        self.render_fallback = {"round": p.round, "error": failed.error[-1500:], "kept": kept.name}
        return d

    def _review(self, step_input: StepInput) -> StepOutput:
        self._join_spec()
        p = self.prod
        if self.paused:
            return StepOutput(content="paused (LLM quota): no review")
        if not self.last_render_ok:
            return StepOutput(content="nothing to review (render failed)")
        if self.deliver_only:
            if self.last_review is not None and self._code_hash() == self.rendered_hash:
                return StepOutput(content="deliver only: restored reviews kept (no model call)")
            self.verifier.visual_review = False      # unreviewed dailies: numeric spec only, still no model call
        reuse = None
        if self.reviewed_dailies == self.dailies.out_dir and self.verifier.last_visual is not None \
                and self.last_visual_storyboard_version == p.storyboard_version:
            # same pixels AND same storyboard as the last review (only the spec changed): keep its visual
            # findings, drop the spec-ownership issues that the spec fix addressed. If the storyboard version
            # moved on (a director-owned issue was just revised) the pixels may still be identical, but the
            # verdict must not be reused blindly — a storyboard-only fix (e.g. a composition/size label
            # rewritten to match a locked camera) can resolve a director issue with no re-render at all, so we
            # fall through and let the fresh VLM pass below re-judge against the current storyboard text.
            old = self.verifier.last_visual
            keep = [i for i in old.issues if i.owner != "verifier"]
            reuse = old.model_copy(update={"issues": keep, "approved": not keep})
        self.verifier.quota_hit = None
        rv = self.verifier.review(self.dailies, reuse_visual=reuse)
        if self.verifier.quota_hit:          # numeric-only verdict this time; no further model calls
            self._pause(f"review of round {p.round}", LLMQuotaError(self.verifier.quota_hit))
        self.last_visual_storyboard_version = p.storyboard_version
        self.reviewed_dailies = self.dailies.out_dir
        self.last_review = rv
        self._add_take(self.dailies, rv)
        p.issues, p.approved = rv["issues"], rv["approved"]
        fb = getattr(self, "render_fallback", None)
        if fb and fb.get("round") == p.round:     # the next round must know its last edits were rolled back
            p.issues = [{"owner": "coder", "category": "scene", "shot": None, "advisory": True,
                         "description": "Your final code did not bake; this take is your last dry-run-clean code of "
                                        f"the round (now 03_code/current). The unbaked edits are in 03_code/"
                                        f"{fb['kept']}: re-apply what you still need and dry_run before you stop.",
                         "evidence": fb["error"]}] + list(p.issues)
        p.save()
        head = "APPROVED" if rv["approved"] else f"{len(rv['issues'])} issues"
        return StepOutput(content=f"round {p.round}: {head}\n{rv['spec_text']}")

    @staticmethod
    def take_score(review: dict) -> tuple:
        """Best take = approved, then most spec tests passed (share), then fewest open issues."""
        sp = review.get("spec") or {}
        return (bool(review.get("approved")), (sp.get("passed") or 0) / max(sp.get("total") or 1, 1),
                -len(review.get("issues") or []))

    def _add_take(self, dailies: Dailies, review: dict) -> None:
        self.takes = [t for t in self.takes if t[1].out_dir != dailies.out_dir]
        self.takes.append((self.take_score(review), dailies, review))

    def rescore(self, dailies: Dailies, review: dict) -> tuple:
        """(score, review) of a take judged by the CURRENT spec + built-in tests: its own review may come from an
        older spec / storyboard version (rally_lab4 v4: r1 16/16 on spec v1 vs r3 17/19 on spec v2 — pass counts
        of different specs are not comparable). The spec is re-run on the take's trace (<1 s); the take keeps its
        pixel-based findings (VLM + visibility issues, not spec-derived ones). Score = (approved under the current
        spec, current pass share, -visual issues); verifier-owned issues (complaints about the spec) are kept in the
        review but not counted against the take. Falls back to the stored score when the spec does not load."""
        from .agents.verifier import _auto_issues
        from .checks import Trace
        from .checks.runner import format_report, run_spec

        p = self.prod
        try:
            rep = run_spec(p.spec, Trace(dailies.trace), builtins=p.builtin_tests())
        except Exception as e:  # noqa: BLE001 — unreadable trace: keep the stored verdict
            p.log("producer", "rescore failed", dailies=Path(dailies.out_dir).name, error=f"{type(e).__name__}: {e}")
            return self.take_score(review), review
        if rep.get("load_error") or not rep.get("total"):
            return self.take_score(review), review
        names = {r["name"] for r in rep["results"]} | {r["name"] for r in (review.get("spec") or {}).get("results") or []}
        kept = [i for i in review.get("issues") or [] if ((i.get("description") or "").split() or [""])[0] not in names]
        visual = [i for i in kept if i.get("owner") != "verifier"]     # verifier issues criticise the spec, not the take
        from .checks import authority as auth

        disputed, reinst = auth.in_force(p), auth.reinstated_map(p)
        spec_names = set(auth.spec_tests(p)) if auth.coder_mode() else None
        auto = [i.model_dump() for i in _auto_issues(rep, disputed, reinst, spec_names)]
        vis_ok = review.get("visual_approved")
        if auth.coder_mode():                    # same rule as the review: no picture -> undisputed L1 decide
            vis_ok = auth.visual_verdict(vis_ok, rep, disputed, kept)
        elif vis_ok is None:                     # reviews written before visual_approved was recorded
            vis_ok = bool(review.get("approved")) or not visual
        ir_ok = not dailies.ir_report or (dailies.ir_report.get("release_gate") and not dailies.unverified)
        advice = config.plan_advice()
        if advice and dailies.ir_report and not auth.ir_l0_failures(dailies.ir_report):
            ir_ok = True                         # [ir].plan_role = advice: a plan difference is information only
        why = None
        if auth.coder_mode():                    # same verdict as the review: L0 + picture + blocking issues
            approved, why = auth.approval(rep, bool(vis_ok), kept + auto, dailies.ir_report, ir_ok_legacy=bool(ir_ok))
            visual = auth.blocking(visual)
        else:
            approved = bool(rep.get("all_passed")) and bool(vis_ok) and ir_ok \
                and not [i for i in kept if not (advice and i.get("advisory"))]
        old = review.get("spec") or {}
        new = {**review, "spec": rep, "spec_text": format_report(rep, disputed=disputed, reinstated=reinst),
               "issues": kept + auto,
               **({"authority": {"mode": "coder", **why, "disputes": auth.summary(p)}} if why is not None else {}),
               "rescored": {"spec_revision": p.spec_revision, "storyboard_version": p.storyboard_version,
                            "approved": approved, "was": {"passed": old.get("passed"), "total": old.get("total"),
                                                          "approved": review.get("approved")}}}
        return (approved, rep["passed"] / max(rep["total"], 1), -len(visual)), new

    def _rescue_render(self) -> None:
        """Every run delivers a video, however bad: when no take rendered, try the current code with the plan
        gate downgraded to unverified, then the current code and each earlier round's snapshot (newest first)
        without the plan gate. The first one that renders is delivered, never approved."""
        p, a = self.prod, self.artist
        snaps = sorted((d for d in p.code_root.glob("r*") if d.is_dir() and d.name[1:].isdigit()),
                       key=lambda d: int(d.name[1:]), reverse=True)
        tries = [(p.code_dir, True, "current code, plan gate unverified")] if a.ir_enabled else []
        tries += [(p.code_dir, False, "current code, no plan gate")]
        tries += [(d, False, f"snapshot {d.name}, no plan gate") for d in snaps]
        saved = (a.ir_enabled, a.ir_allow_unverified)
        for i, (code, gated, what) in enumerate(tries):
            if not (code / self.renderer.entry_file).exists():
                continue
            a.ir_enabled, a.ir_allow_unverified = gated, True
            out_dir = p.root / "04_dailies" / f"rescue{i}"
            try:
                d = a.render(code, out_dir)
            except Exception as exc:  # noqa: BLE001 — a rescue attempt must not crash delivery
                p.log("producer", "rescue render crashed", attempt=what, error=f"{type(exc).__name__}: {exc}")
                continue
            finally:
                a.ir_enabled, a.ir_allow_unverified = saved
            p.log("producer", "rescue render " + ("ok" if d.ok else "failed"), attempt=what,
                  error=None if d.ok else d.error[-800:])
            if d.ok:
                d.unverified = True
                self.dailies, self.last_render_ok = d, True
                vis = self.verifier.visual_review
                self.verifier.visual_review = False      # numeric spec only: no model call on a rescue take
                try:
                    self.last_review = self.verifier.review(d)
                except Exception as exc:  # noqa: BLE001
                    p.log("producer", "rescue review failed", error=f"{type(exc).__name__}: {exc}")
                    self.last_review = None
                finally:
                    self.verifier.visual_review = vis
                p.approved = False
                p.result = {**(p.result or {}), "rescue_render": what}
                p.save()
                return

    def _pe_fix(self) -> None:
        """PE fixer after every delivery (approved or not) when the job row carries pe_result_online."""
        p = self.prod
        try:
            from .llm.registry import create_backend, spec_for
            from .pe.fixer import draft_pe, fix_run, job_row

            if not (p.root / "inputs" / "source.json").is_file() or draft_pe(job_row(p.root)) is None:
                return
            res = fix_run(p.root, create_backend(spec_for("pe_fixer")), log=lambda *a, **k: p.log(*a, **k))
            p.result["pe_fix"] = {k: res.get(k) for k in ("status", "reason", "submissions", "error")}
            p.result["pe_fix"]["not_in_white_model"] = [x.get("act") for x in res.get("not_in_white_model") or []]
            if res.get("style"):
                p.result["pe_fix"]["style"] = {k: res["style"].get(k) for k in ("status", "reason", "submissions", "error")}
            p.log("pe_fixer", "done", **p.result["pe_fix"])
        except LLMQuotaError:
            raise
        except Exception as e:  # noqa: BLE001 — the PE fix never breaks a delivery
            p.result["pe_fix"] = {"status": "error", "error": f"{type(e).__name__}: {e}"[:300]}

    def _deliver(self, step_input: StepInput) -> StepOutput:
        p, t0 = self.prod, time.time()
        if self.dailies is None:
            self._rescue_render()
        if self.dailies is None:
            p.status = "paused_quota" if self.paused else "failed"
            p.save()
            return StepOutput(content="no successful render to deliver", success=False)
        dailies, review = self.dailies, self.last_review
        if self.takes and not p.approved:
            self._join_spec()
            scored = [(*self.rescore(d, rv), d) for _, d, rv in self.takes]
            best = max(range(len(scored)), key=lambda k: (
                scored[k][0][0],
                bool((scored[k][1].get("spec") or {}).get("l0_passed", True)),
                scored[k][0][1],
                scored[k][0][2],
                _round_of(scored[k][2]),
            ))   # approved > L0 clean > spec pass share > fewest visual issues > latest
            dailies, review = scored[best][2], scored[best][1]
            p.log("producer", "best take", dailies=Path(dailies.out_dir).name, spec_revision=p.spec_revision,
                  scores={Path(d.out_dir).name: [s[0], round(s[1], 3), s[2]] for s, _, d in scored})
        carry = {k: v for k, v in (p.result or {}).items()
                 if k in ("paused", "aborted_llm_rounds", "rescue_render", "step_errors",
                          "motion_routes_error", "motion_prior_errors")}   # finalize rewrites result
        out.finalize(p, dailies, review)
        p.result.update(carry)
        if getattr(p, "ref_grounder_enabled", False) and self.hold_reasons:
            p.result["not_approved_reasons"] = [f"not_approved:{r}" for r in self.hold_reasons]
            p.result["open_plan_issues"] = list(p.plan_issues)
        from .checks import authority as auth

        if auth.coder_mode():    # [checks].authority = "coder": the verdict's reasons + the dispute ledger, on record
            lr = review or {}
            p.result["check_authority"] = {**(lr.get("authority") or {"mode": "coder"}), "disputes": auth.summary(p),
                                           "advisory_issues": [i.get("description") for i in lr.get("issues") or []
                                                               if i.get("advisory")][:30]}
        try:     # [world_state].role = advice: what the Coder changed against the storyboard's suggestion, on record
            from . import worldstate as _wsm

            if _wsm.role() == "advice":
                seed = _wsm.load_seed(p.code_dir)
                devs = _wsm.deviations(_wsm._strip(seed), _wsm.load(p.code_dir))
                reasons = auth.in_force(p)
                if devs or (seed or {}).get("dropped"):
                    p.result["world_state"] = {
                        "role": "advice",
                        "deviations": [{"item": f"{x['group']}:{x['id']}", "change": x["change"],
                                        "reason": reasons.get(_wsm.follows_test_name(x["group"], x["id"]))}
                                       for x in devs],
                        "dropped_from_storyboard": (seed or {}).get("dropped") or []}
        except Exception as e:  # noqa: BLE001 - bookkeeping must not break delivery
            p.log("producer", "world state record failed", error=f"{type(e).__name__}: {e}"[:300])
        if getattr(p, "ref_grounder_enabled", False) and p.images:
            try:     # what the grounding hold did NOT veto (assumed defaults, soft gate rows): on the record
                from .intent.ground import grounding_advisories

                adv = grounding_advisories(p, ir_report=getattr(dailies, "ir_report", None))
                if getattr(self, "overridden_holds", None):
                    adv = list(adv) + [{"kind": "hold_overridden_by_visual", "reason": r}
                                       for r in self.overridden_holds]
                if adv:
                    p.result["grounding_advisory"] = adv
            except Exception as e:  # noqa: BLE001 — a report line must not break delivery
                p.log("producer", "grounding advisory failed", error=f"{type(e).__name__}: {e}"[:300])
        kept = out.apply_retention(p, Path(dailies.out_dir))
        self._pe_fix()
        p.status = "approved" if p.approved else "not_approved"
        if self.paused:
            p.approved = False
            p.status = "paused_quota"
            if (p.result or {}).get("rescue_render", "").startswith("current code") and self.coder.aborted:
                p.result["coder_incomplete_llm"] = self.coder.aborted[:400]     # a half-written round, unverified
        p.log("producer", "delivered", started=t0, approved=p.approved, retention=kept)
        return StepOutput(content=f"{'APPROVED' if p.approved else 'NOT APPROVED'} after {p.round} rounds → "
                                  f"{p.final_dir}")

    # ------------------------------------------------------------------ workflow
    NO_PAUSE_SKIP = ("deliver", "review")       # still run while paused (review returns at once; deliver ships)

    def _guard(self, name: str, fn):
        """Step executor wrapper. agno logs a failing step as a WARNING and goes on (a Condition swallows it), so
        a crash would silently drop that step's work (no motion routes, no prior). Here: LLM quota -> pause the
        production (no further model calls, deliver what exists); any other exception -> recorded in the event
        log and manifest (result.step_errors) with its traceback, then re-raised as before."""
        def run(step_input: StepInput) -> StepOutput:
            if self.paused and name not in self.NO_PAUSE_SKIP:
                return StepOutput(content=f"{name}: paused (LLM quota)")
            try:
                return fn(step_input)
            except LLMQuotaError as e:
                self._pause(name, e)
                return StepOutput(content=f"{name}: paused (LLM quota)", success=False)
            except Exception as e:
                import traceback

                p = self.prod
                err = {"step": name, "round": p.round, "error": f"{type(e).__name__}: {e}"[:600],
                       "traceback": traceback.format_exc()[-3000:]}
                p.log("producer", "STEP FAILED", **err)
                p.result = {**(p.result or {}), "step_errors": ((p.result or {}).get("step_errors") or []) + [err]}
                p.save()
                raise
        run.__name__ = getattr(fn, "__name__", name)
        return run

    def _build(self) -> Workflow:
        ground = [Step(name="ground_refs", executor=self._guard("ground_refs", self._ground_refs), max_retries=0)] \
            if getattr(self.prod, "ref_grounder_enabled", False) else []
        after_board = []
        if self.grounder_on:
            from .intent.request import agent_gate

            if agent_gate() == "director":      # the Director picks the pictures after the storyboard, then revises
                after_board.append(Step(name="ground_on_request", max_retries=0,
                                        executor=self._guard("ground_on_request", self._ground_on_request)))
            else:
                ground.append(Step(name="ground_agent", executor=self._guard("ground_agent", self._ground_agent),
                                   max_retries=0))
        return Workflow(
            name="pvg_production",
            description="Previs crew: Director → Coder → Artist → Verifier",
            db=self.db,
            steps=[
                *ground,
                Step(name="storyboard", executor=self._guard("storyboard", self._storyboard), max_retries=0),
                *after_board,
                Step(name="plan_ir", executor=self._guard("plan_ir", self._plan_ir), max_retries=0),
                Step(name="spec", executor=self._guard("spec", self._spec), max_retries=0),
                Step(name="spec_precheck", executor=self._guard("spec_precheck", self._spec_precheck), max_retries=0),
                Loop(
                    name="dailies",
                    max_iterations=2 * (self.prod.max_rounds + 3 + self.MAX_FREE_ROUNDS) + 2,
                    end_condition=self._done,
                    steps=[
                        Condition(name="director_revision", evaluator=self._needs_director, steps=[
                            Step(name="revise_storyboard", executor=self._guard("revise_storyboard", self._director_revise), max_retries=0),
                            Step(name="refresh_spec", executor=self._guard("refresh_spec", self._spec_refresh), max_retries=0),
                        ]),
                        Condition(name="replan_needed", evaluator=self._needs_plan, steps=[
                            Step(name="replan_ir", executor=self._guard("replan_ir", self._plan_ir), max_retries=0),
                        ]),
                        Condition(name="spec_fix", evaluator=self._needs_spec_fix, steps=[
                            Step(name="fix_spec", executor=self._guard("fix_spec", self._spec_fix), max_retries=0),
                        ]),
                        Condition(name="code_needed", evaluator=self._needs_code, steps=[
                            Step(name="code", executor=self._guard("code", self._code), max_retries=0),
                        ]),
                        Condition(name="render_needed", evaluator=self._needs_render, steps=[
                            Step(name="render", executor=self._guard("render", self._render), max_retries=0),
                        ]),
                        Step(name="review", executor=self._guard("review", self._review), max_retries=0),
                    ],
                ),
                Step(name="deliver", executor=self._guard("deliver", self._deliver), max_retries=0),
            ],
        )

    # ------------------------------------------------------------------ adaptive budget
    AUTO_BOOT = 900          # deadline until the storyboard exists (time_budget = "auto")

    @staticmethod
    def plan_budget(storyboard: str, duration_sec: float = 0.0) -> tuple:
        """(seconds, max_rounds) for time_budget = "auto", from the storyboard's complexity: shots, cast,
        clip length. rally_lab4 (6 shots, 4 people, 15 s) -> ~1400 s / 5 rounds; one-take bats -> ~780 s / 3."""
        from .agents.verifier import _actor_ids

        m = re.search(r"##\s*Shot list(.*?)(\n##\s|\Z)", storyboard, re.S | re.I)
        rows: list = []
        for ln in (m.group(1) if m else "").splitlines():     # the FIRST table only (camera-key tables follow)
            if ln.strip().startswith("|"):
                if not set(ln.replace("|", "").strip()) <= set("-: "):
                    rows.append(ln)
            elif rows:
                break
        n_shots = max(len(rows) - 1, 1)                     # minus the header row
        n_cast = len(_actor_ids(storyboard) - {"none"})
        dur = duration_sec or 12.0
        secs = 480 + 60 * n_shots + 90 * n_cast + 15 * dur
        secs = float(min(max(secs, 600), 1800))
        return secs, (3 if secs < 900 else 4 if secs < 1300 else 5)

    def _apply_auto_budget(self) -> None:
        p = self.prod
        if not self._auto_budget or not p.storyboard.exists():
            return
        secs, rounds = self.plan_budget(p.read(p.storyboard), p.duration_sec)
        if p.ir_enabled:
            secs += self.IR_PLAN_SECONDS
        p.deadline = self._t_start + secs
        if not self._rounds_explicit:
            p.max_rounds = max(p.max_rounds, p.round + rounds if self._kind != "shoot" else rounds)
            if p.ir_enabled:
                p.max_rounds = min(p.max_rounds, 3)
        self._auto_budget = False
        p.log("producer", "budget", time_budget=round(secs), max_rounds=p.max_rounds)

    def run(self, feedback: Optional[List[str]] = None, time_budget=None, kind: str = "shoot",
            rounds_explicit: bool = False, deliver_only: bool = False):
        """time_budget: seconds for this run, or "auto" (from the storyboard, see plan_budget); default
        pvg.toml [production].time_budget; 0 = unlimited."""
        p = self.prod
        budget = config.setting("production", "time_budget", "0", "PVG_TIME_BUDGET") if time_budget is None \
            else time_budget
        self._t_start, self._kind, self._rounds_explicit = time.time(), kind, rounds_explicit
        self.deliver_only = bool(deliver_only and not feedback)
        self._auto_budget = str(budget).strip().lower() == "auto"
        if kind != "shoot" and self.dailies is None:
            self._restore()
        if self._auto_budget:
            p.deadline = time.time() + self.AUTO_BOOT
            self._apply_auto_budget()                  # resume / reshoot: the storyboard already exists
        else:
            budget = float(budget or 0)
            p.deadline = time.time() + budget if budget else 0.0
        p.reserve = float(config.setting("production", "reserve", 75))
        if feedback:
            p.feedback.extend(feedback)
            p.approved = False
        t0 = time.time()
        rec = {"kind": kind, "started": out._now_iso(t0), "time_budget": budget, "notes": list(feedback or []),
               "llm": dict(p.llm), "round_at_start": p.round}
        p.runs.append(rec)
        if (p.result or {}).get("paused"):           # resumed after an LLM-quota pause
            rec["resumed_from_pause"] = p.result.pop("paused")
        p.status = "running"
        out.write_config(p, self.backends, budget)
        p.save()
        try:
            return self.workflow.run(input=p.prompt, session_id=p.root.name)
        except LLMQuotaError as e:
            # quota used up outside a Coder round (Director / Planner / router / HY prompts / spec): pause, deliver
            # whatever already rendered (or a no-model rescue render), and leave the rest to pvg shoot --resume
            self._spec_error = None
            self._pause("run", e)
            try:
                self._deliver(None)
            except Exception as exc:  # noqa: BLE001 — delivery on pause is best effort
                p.log("producer", "delivery on pause failed", error=f"{type(exc).__name__}: {exc}"[:600])
            p.status = "paused_quota"
            p.save()
            return None
        except BaseException:
            p.status = "failed"
            raise
        finally:
            try:
                try:
                    self._join_spec()
                except LLMQuotaError as e:      # the parallel spec author ran out of quota
                    self._pause("spec", e)
                    if p.status in ("running", "approved", "not_approved"):
                        p.status = "paused_quota"
            finally:
                if p.status == "running":
                    p.status = "failed"
                rec.update(finished=out._now_iso(), seconds=round(time.time() - t0, 1), status=p.status,
                           rounds=p.round)
                p.log("producer", "run finished", started=t0, status=p.status)
                _write_json(p.logs_dir / "timing.json", out.timing_report(p))
                out.copy_llm_logs(p, self.backends.values())
                out.write_readme(p)


def _round_of(dailies: Dailies) -> int:
    n = Path(dailies.out_dir).name[1:]
    return int(n) if n.isdigit() else 0


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False))


timing_report = out.timing_report


def new_run_dir(name: Optional[str] = None) -> Path:
    """Default output folder: <[output].root>/<name or timestamp>."""
    return (config.OUTPUT_ROOT / (name or time.strftime("%Y%m%d-%H%M%S"))).resolve()


def shoot(prompt: str, images: Optional[List[str]] = None, output: Optional[Path] = None, mode: Optional[str] = None,
          max_rounds: Optional[int] = None, renderer: Optional[str] = None, llm: Optional[Dict[str, str]] = None,
          time_budget: Optional[float] = None, duration_sec: float = 0.0, source: Optional[dict] = None) -> Production:
    """New generation written into ``output`` (the run folder itself; default new_run_dir()).
    duration_sec: target clip length (jsonl jobs) — enforced by a built-in spec test; source: job provenance."""
    prod = Production.create(prompt, Path(output) if output else new_run_dir(), images=images or [],
                             mode=mode or config.setting("render", "mode", "preview"),
                             max_rounds=max_rounds or config.setting("production", "max_rounds", 3),
                             renderer=renderer or config.RENDERER, duration_sec=float(duration_sec or 0.0),
                             source=dict(source or {}))
    with out.tee_run_log(prod.root):
        PVGProduction(prod, llm=llm, visual_review=config.vision_enabled()).run(
            time_budget=time_budget, rounds_explicit=max_rounds is not None)
    return prod


def resume(root: Path, max_rounds: Optional[int] = None, llm: Optional[Dict[str, str]] = None,
           time_budget: Optional[float] = None) -> Production:
    """Continue an interrupted / unapproved generation in its own folder (max_rounds = extra Coder rounds;
    0 = deliver only: no model calls — restore the takes, re-score them on the current spec, re-deliver)."""
    prod = Production.load(root)
    prod.max_rounds = prod.counted_rounds + (config.setting("production", "max_rounds", 3) if max_rounds is None
                                             else max_rounds)       # --rounds 0: no more Coder rounds, just deliver
    with out.tee_run_log(prod.root):
        PVGProduction(prod, llm=llm, visual_review=config.vision_enabled()).run(
            time_budget=time_budget, kind="resume", rounds_explicit=max_rounds is not None,
            deliver_only=max_rounds == 0)
    return prod


def reshoot(root: Path, notes: List[str], max_rounds: Optional[int] = None,
            llm: Optional[Dict[str, str]] = None, time_budget: Optional[float] = None) -> Production:
    """Multi-turn edit: new user notes on an existing generation (same folder; versions and round numbers
    continue; max_rounds = extra Coder rounds)."""
    prod = Production.load(root)
    prod.max_rounds = prod.counted_rounds + (config.setting("production", "max_rounds", 3) if max_rounds is None
                                             else max_rounds)       # --rounds 0: no more Coder rounds, just deliver
    with out.tee_run_log(prod.root):
        PVGProduction(prod, llm=llm, visual_review=config.vision_enabled()).run(
            feedback=notes, time_budget=time_budget, kind="reshoot", rounds_explicit=max_rounds is not None)
    return prod
