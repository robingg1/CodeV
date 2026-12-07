"""Lite Planner ([ir].planner = "lite"): the Director's stage is compiled by code, the LLM only patches and grounds.

    stage (01_storyboard/stage.json, written with the board)  --ir/stage_compile.py-->  control IR + report
        report clean and no plan issue  -> done, no LLM call
        otherwise                       -> a short agent session with patch_stage / grounding / check_plan tools

Every patch recompiles the whole stage into a fresh plan (the same PlannerTools, so the IR format, ids and gate are
the full Planner's). The LLM's grounding decisions, assumptions and intended findings are folded back into the stage
before each recompile, so nothing it decided is lost. The working stage is saved as 01_ir/stage.json.

plan_lite() returns None when there is nothing to compile (no stage for this board, a stage that cannot even be
loaded): the caller then runs the full Planner, exactly as without the switch.
"""
from __future__ import annotations

import copy
import functools
import json
import logging
import time
from typing import List, Optional

from ..ir.stage_board import TABLES, _drop
from ..ir.stage_compile import compile_stage, grounding_from_state, normalize
from ..llm import LLMError, LLMQuotaError
from ..render.scene_dsl.pvgdsl.frame_axis import DEFAULT_FPS, n_frames_of
from .planner import PROMPTS, PlannerTools

log = logging.getLogger("pvg.planner.lite")
MAX_STEPS = 40
LISTS = ("cast", "set", "blocking", "carry", "object_paths", "shots", "constraints")
PLAN_STAGE = "stage.json"           # in 01_ir/: the working stage the current plan was compiled from


def _load(path, version: int) -> Optional[dict]:
    try:
        st = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(st, dict) or st.pop("_storyboard_version", None) != version:
        return None
    return st


def _replan_reason(reason: str) -> bool:
    """A reason that asks for changes (plan issues / a quota cut), not the bare 'storyboard revised to vN'."""
    return bool(reason) and not reason.startswith("storyboard revised to v")


def report_text(rep: dict, limit: int = 7000) -> str:
    lines = [f"COMPILE: {'clean' if rep['ok'] else 'NOT clean'} — {rep['ops']} tool replays, "
             f"{len(rep['errors'])} rejected rows"]
    lines += [f"- {op} {oid}: {msg}" for op, oid, msg in rep["errors"][:40]]
    if rep["notes"]:
        lines.append("NOTES (what the compiler decided): " + "; ".join(rep["notes"][:30]))
    lines.append("CHECK_PLAN:\n" + (rep.get("check") or "(not run)"))
    text = "\n".join(lines)
    return text if len(text) <= limit else text[:limit] + "\n… (truncated; call check_plan())"


class LiteTools:
    """The Lite Planner's tool surface over a stage that is recompiled into a fresh PlannerTools on every patch."""

    def __init__(self, prod, stage: dict, resolution: List[int], base_revision: int = 0):
        self.prod, self.resolution, self.base_revision = prod, list(resolution), int(base_revision or 0)
        st = normalize(stage)
        if not stage.get("cameras"):
            st.pop("cameras", None)          # keep deriving the cameras from the shots
        self.stage = st
        self.conflicts: List[dict] = []
        self.deviations: List[dict] = []
        self.patches: List[dict] = []
        self.t: Optional[PlannerTools] = None
        self.report: dict = {}
        self._rebuild()

    # ------------------------------------------------------------------ plumbing
    def _rebuild(self) -> dict:
        p = self.prod
        p.ir_dir.mkdir(parents=True, exist_ok=True)
        if p.ir_path.exists():
            p.ir_path.unlink()
        t = PlannerTools(p, p.ir_path, self.resolution)
        t.conflicts, t.deviations = self.conflicts, self.deviations      # shared across rebuilds
        self.t = t
        self.report = compile_stage(self.stage, t)
        if t.ir_tools is not None and self.base_revision:               # revisions stay monotonic across plans
            t.ir_tools.ir.revision += self.base_revision
            t.ir_tools.ir.save(p.ir_path)
        return self.report

    def capture(self) -> None:
        """Fold what the LLM decided through the delegated tools back into the stage."""
        t = self.t
        if t is None:
            return
        if t.binder:
            self.stage["grounding"] = grounding_from_state(t.binder.state())
        self.stage["assumptions"] = copy.deepcopy(t.assumptions)
        self.stage["intended"] = copy.deepcopy(t.intended)
        if t.intent_doc:
            self.stage["intent_unplannable"] = dict(t.intent_unplannable)

    def _item(self, group: str, key: str):
        rows = self.stage.setdefault(group, [])
        if key.lstrip("-").isdigit():
            i = int(key)
            return rows, (i if -len(rows) <= i < len(rows) else None)
        for i, r in enumerate(rows):
            if str(r.get("id", r.get("object"))) == key:
                return rows, i
        return rows, None

    def _delegate(self, name: str):
        fn = getattr(PlannerTools, name)

        @functools.wraps(fn)
        def call(*a, **kw):
            return getattr(self.t, name)(*a, **kw)

        return call

    # ------------------------------------------------------------------ tools
    def show_stage(self, section: str = "") -> str:
        """The working stage (pvg-stage/1) the plan is compiled from, as JSON.

        Args:
            section: one of cast / set / blocking / carry / object_paths / shots / constraints / grounding /
                assumptions; empty = the whole stage.
        """
        v = self.stage.get(section) if section else self.stage
        return json.dumps(v, ensure_ascii=False, indent=1)

    def patch_stage(self, path: str, value: str) -> str:
        """Change one value of the stage, then recompile the whole plan from it (returns the new compile report).

        The compiler does the deterministic part (chaining, root actions, constant-speed splits, camera seeds,
        carries, world state): patch the stage's numbers / words, never retype the plan.

        Args:
            path: "<list>.<id>.<field>" (e.g. "blocking.A1_02.to", "shots.shot3.must_show", "cast.A2.pos",
                "set.table.size"), "<list>.<id>" for a whole row, "<list>.+" to append a row; <id> may be a row
                index. Lists: cast, set, blocking, carry, object_paths, shots, constraints.
            value: the new value as JSON ("[1.5, 0]", "\"lunge forward, right arm extends\"", "2.4", "{...}");
                "null" deletes the field / row.
        """
        parts = [x for x in str(path).strip().split(".") if x]
        if not parts or parts[0] not in LISTS or len(parts) < 2:
            return f"ERROR: path must start with one of {', '.join(LISTS)} and name a row ('blocking.A1_02.to')"
        try:
            val = json.loads(value) if isinstance(value, str) else value
        except ValueError as e:
            return f"ERROR: value is not JSON: {e}"
        self.capture()
        before = json.dumps(self.stage, sort_keys=True)
        group, key, fields = parts[0], parts[1], parts[2:]
        rows, i = self._item(group, key)
        if key == "+":
            if not isinstance(val, dict):
                return "ERROR: an appended row is a JSON object"
            if group == "blocking" and not val.get("id"):
                val["id"] = f"{val.get('actor', 'X')}_p{len(self.patches) + 1}"
            rows.append(val)
        elif i is None:
            return f"ERROR: no row {key!r} in {group} (ids: {[r.get('id', r.get('object')) for r in rows][:40]})"
        elif not fields:
            if val is None:
                rows.pop(i)
            elif isinstance(val, dict):
                rows[i] = val
            else:
                return "ERROR: a whole row is a JSON object (or null to delete it)"
        else:
            node = rows[i]
            for f in fields[:-1]:
                node = node.setdefault(f, {})
                if not isinstance(node, dict):
                    return f"ERROR: {'.'.join(parts[:-1])} is not an object"
            if val is None:
                node.pop(fields[-1], None)
            else:
                node[fields[-1]] = val
        if json.dumps(self.stage, sort_keys=True) == before:
            return "unchanged (the stage already has this value)\n" + report_text(self.report, 2000)
        self.patches.append({"path": path, "value": val})
        self.stage.setdefault("assumptions", []).append(
            {"topic": f"stage patch {path}", "value": json.dumps(val, ensure_ascii=False)[:300],
             "source": "planner_assumption"})
        return report_text(self._rebuild())

    def bind_intent(self, intent_id: str, target: str, theta_deg: float = 0.0, translation: list = None) -> str:
        res = self.t.bind_intent(intent_id, target, theta_deg, translation)
        if str(res).startswith("ok"):
            rows = [b for b in self.stage.get("intent_bindings", []) if b.get("intent_id") != intent_id]
            self.stage["intent_bindings"] = rows + [{"intent_id": intent_id, "target": target, "theta_deg": theta_deg,
                                                     "translation": translation}]
        return res

    bind_intent.__doc__ = PlannerTools.bind_intent.__doc__

    def tools(self) -> list:
        t = self.t
        names = ["check_plan", "show_plan", "note_assumption", "declare_intended", "report_storyboard_conflict"]
        if t.binder:
            names += ["list_grounding", "show_grounding_item", "set_frame_map", "bind_symbol",
                      "bind_grounding_intent", "declare_intent"]
        if t.intent_doc:
            names += ["list_intents", "report_intent_unplannable"]
        out = [self.show_stage, self.patch_stage] + [self._delegate(n) for n in names]
        return out + ([self.bind_intent] if t.intent_doc else [])


def plan_lite(planner, reason: str = "") -> Optional[dict]:
    """One Lite Planner session (see the module doc); None = no usable stage, run the full Planner."""
    p, t0 = planner.prod, time.time()
    director = _load(p.stage_path, p.storyboard_version) if p.stage_path.exists() else None
    if director is None:
        p.log("planner", "lite planner: no stage for this storyboard, full planner",
              storyboard_version=p.storyboard_version)
        return None
    p.ir_dir.mkdir(parents=True, exist_ok=True)
    plan_stage_path = p.ir_dir / PLAN_STAGE
    previous = None
    if plan_stage_path.exists():
        try:
            previous = json.loads(plan_stage_path.read_text())
        except (OSError, ValueError):
            previous = None
    same_board = bool(previous) and previous.get("_storyboard_version") == p.storyboard_version
    if same_board and _replan_reason(reason):
        stage = {k: v for k, v in previous.items() if k != "_storyboard_version"}   # keep the earlier patches
    else:
        stage = copy.deepcopy(director)
        for k in ("grounding", "intent_bindings", "intent_unplannable"):            # carry decisions over a revision
            if previous and previous.get(k) and not stage.get(k):
                stage[k] = copy.deepcopy(previous[k])
    backup = p.ir_path.read_bytes() if p.ir_path.exists() else None
    revising = backup is not None and p.ir_version > 0
    base_rev = 0
    if backup is not None:
        try:
            base_rev = int(json.loads(backup).get("revision") or 0)
        except ValueError:
            base_rev = 0
    try:
        lt = LiteTools(p, stage, planner._resolution(), base_rev)
    except LLMQuotaError:
        raise
    except Exception as e:  # noqa: BLE001 — the compiler must never cost the run its plan: full Planner instead
        log.exception("lite planner compile failed")
        if backup is not None:
            p.ir_path.write_bytes(backup)
        elif p.ir_path.exists():
            p.ir_path.unlink()
        p.log("planner", "lite planner: stage compile crashed, full planner", started=t0,
              error=f"{type(e).__name__}: {e}"[:1000])
        return None
    first = lt.report
    session: dict = {}
    refs: list = []
    summary, error, model = "compiled from the stage (no LLM call)", None, "host:stage_compile"
    need_llm = _replan_reason(reason) or not first["ok"]
    if need_llm:
        model = None
        refs = p.image_paths_small(1024) if p.images and planner.can_see else []
        parts = [f"BRIEF (the user's prompt):\n{p.prompt}"]
        if p.duration_sec:
            parts.append(f"TARGET LENGTH (fixed by the harness): {p.duration_sec!r} s @ {DEFAULT_FPS:g} fps; "
                         f"{n_frames_of(p.duration_sec)} frames.")
        parts.append(f"OUTPUT RESOLUTION: {lt.resolution[0]}x{lt.resolution[1]}.")
        parts.append(f"\nSTORYBOARD v{p.storyboard_version} (its Cast / Set / Blocking / Shot list tables are the "
                     f"STAGE below):\n{_drop(p.read(p.storyboard), TABLES).strip()}")
        parts.append("\nSTAGE (pvg-stage/1, what the plan is compiled from):\n"
                     + json.dumps(lt.stage, ensure_ascii=False, separators=(",", ":")))
        parts.append("\n" + report_text(first))
        if _replan_reason(reason):
            parts.append(f"\nWHY THIS SESSION: {reason}\nFix that by patching the stage (or report a storyboard "
                         "conflict if it cannot be planned).")
        if lt.t.binder:
            parts.append(f"\nREFERENCE GROUNDING (digest {lt.t.binder.digest[:12]}): call list_grounding(); "
                         "set_frame_map for each plan picture, bind_symbol every symbol the stage builds, then give "
                         "EVERY open intent a disposition (bind_grounding_intent or declare_intent). Follow a "
                         "grounding's default_candidate for open user items and note_assumption(source="
                         "\"reference_grounding\").")
        if lt.t.intent_doc:
            parts.append("\nREFERENCE INTENT: list_intents(); bind_intent every bound waypoint intent "
                         "(report_intent_unplannable if one cannot be planned).")
        if refs:
            parts.append(f"\nREFERENCE PICTURES attached (image 1 … image {len(refs)}).")
        parts.append("\nFinish when check_plan() passes (or a conflict is reported), then write a short summary.")
        system = (PROMPTS / "planner_lite.md").read_text()
        try:
            kw = {"images": refs} if refs else {}
            summary = planner.llm.run_agent(system, "\n".join(parts), lt.tools(), session=session, max_steps=MAX_STEPS,
                                            timeout=p.budget_for(keep=p.reserve + 240, floor=120), **kw)
        except LLMQuotaError:
            raise
        except LLMError as e:
            error = summary = f"{type(e).__name__}: {e}"
        except Exception as e:  # noqa: BLE001 — keep the plan compiled so far
            log.exception("lite planner session failed")
            error = summary = f"{type(e).__name__}: {e}"
        lt.capture()
    plan_stage_path.write_text(json.dumps({**lt.stage, "_storyboard_version": p.storyboard_version},
                                          ensure_ascii=False, indent=1))
    extra = {"planner_mode": "lite", "stage": f"{p.ir_dir.name}/{PLAN_STAGE}",
             "stage_compile": {"ops": lt.report["ops"], "rejected": len(lt.report["errors"]),
                               "notes": lt.report["notes"][:30]},
             "stage_patches": lt.patches[:60]}
    return planner._finish(lt.t, t0, revising, reason, summary, error, session, refs, model=model, extra_prov=extra,
                           log_extra={"planner_mode": "lite", "llm_session": need_llm,
                                      "first_compile_clean": first["ok"], "n_patches": len(lt.patches)})
