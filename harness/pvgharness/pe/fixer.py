"""PE fixer agent: pe_result_online (the online PE written from the user prompt alone) -> a PE that agrees with the
delivered white-model take (cuts, cameras, blocking, timing) in the proxy ("B") format with <Video 1>.

Runs after every delivery (approved or not) when the job row has pe_result_online; `pvg pe-fix RUN_DIR` re-runs it.
Never reads task_caption. Writes 06_pe/{facts.json, shots/, pe_fixed.txt, pe_report.json} and final/pe_fixed.json.
When the row also has style_transfer (or a style is passed), the accepted PE is then restyled by pe/style.py into
final/pe_styled.json; pe_fixed.json keeps its meaning (the unstyled, white-model-consistent PE).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional

from ..llm.base import Tool, ToolOutput
from .facts import build_facts, shot_sheets
from .validate import check

PROMPT = Path(__file__).resolve().parents[1] / "agents" / "prompts" / "pe_fixer.md"
PE_DIR = "06_pe"
MAX_SUBMITS = 8
MAX_STEPS = 40
TIMEOUT_S = 1200
VERSION = "pe-fixer/1.0"


def job_row(root: Path, jsonl: Optional[str] = None) -> Optional[dict]:
    """The run's jsonl row (inputs/source.json: jsonl + package_id), or None."""
    from ..sources import find_row, read_rows

    src = json.loads((Path(root) / "inputs" / "source.json").read_text())
    path = jsonl or src.get("jsonl")
    if not path or not Path(path).is_file():
        return None
    try:
        return find_row(read_rows(path), src.get("package_id") or src.get("asset_id"))
    except (KeyError, ValueError):
        return None


def draft_pe(row: Optional[dict]) -> Optional[str]:
    pe = (row or {}).get("pe_result_online") or {}
    if not isinstance(pe, dict) or pe.get("ok") is False:
        return None
    return (pe.get("prompt") or "").strip() or None


def facts_text(facts: dict) -> str:
    L = [f"Take: {facts['duration_ts']} ({facts['duration_s']} s), {len(facts['shots'])} shots, "
         f"{facts.get('resolution')}. A shot = one uninterrupted camera take: the camera CUTS only between shots."]
    for s in facts["shots"]:
        c = s["camera"]
        lens = f"{c['lens_mm'][0]:g}" + (f"->{c['lens_mm'][1]:g}" if abs(c['lens_mm'][1] - c['lens_mm'][0]) >= 1 else "")
        L.append(f"[Shot {s['k']}] {s['t0_ts']}-{s['t1_ts']} | {c.get('size') or '-'} | {c['angle']} "
                 f"(pitch {c['pitch_deg'][0]}->{c['pitch_deg'][1]}°) | 运镜: {'、'.join(c['moves'])} | {lens} mm")
        if s.get("segments"):
            L.append("    ONE continuous take (no cut inside), the camera in order: " + "；".join(
                f"{g['t0_ts']}-{g['t1_ts']} {g.get('size') or '-'} {'、'.join(g['moves'])}" for g in s["segments"]))
        for a, p in s["people"].items():
            if not p["appears"]:
                L.append(f"    {p['name']} (<Picture {p['picture']}>): NOT in frame")
                continue
            def tech(m):
                tm = m.get("technique_measured") or {}
                return "".join(f" [MEASURED: {k} {'performed' if ok else 'NOT performed - the body never does it'}]"
                               for k, ok in tm.items())
            mv = "; ".join(f"{m['id']} {m['interval_s'][0]:g}-{m['interval_s'][1]:g}s {m['action']}: "
                           f"{m['intent'][:160]}{tech(m)}" for m in p["motions"])
            ev = ", ".join(f"{e['kind']} {e['t']:g}s" for e in p["body_events"] if e["kind"] != "strike")
            L.append(f"    {p['name']} (<Picture {p['picture']}>): in frame {p['on_screen_share']:.0%}, screen "
                     f"{p.get('screen')}, faces camera: {p.get('facing_camera')} | plan: {mv or '-'}"
                     + (f" | measured: {ev}" if ev else ""))
    rv = facts["review"]
    if not rv["approved"]:
        L.append("Review: NOT approved. Failed checks: " + "; ".join(
            f"{x['doc']} ({x['detail'][:120]})" for x in rv["failed_tests"][:8]))
        L += [f"  issue [{i.get('shot')}]: {i['description'][:200]}" for i in rv["issues"][:8]]
    return "\n".join(L)


class PEFixerTools:
    def __init__(self, root: Path, draft: str, facts: dict, sheets: dict, log=None):
        self.root, self.draft, self.facts, self.sheets = root, draft, facts, sheets
        self.accepted = None
        self.submits = 0
        self.last = {"pe": None, "report": None, "errors": [], "warnings": []}
        self.log = log or (lambda *a, **k: None)

    def show_facts(self, shot: int = 0) -> str:
        """Full measured facts of one white-model shot (cut times, camera, every person: on-screen share, screen
        position, facing, planned motions with intents, measured body events); 0 = the whole take + review.

        Args:
            shot: shot number (1-based) or 0.
        """
        if not shot:
            return json.dumps({k: v for k, v in self.facts.items() if k != "shots"}, ensure_ascii=False)[:20000]
        s = next((x for x in self.facts["shots"] if x["k"] == int(shot)), None)
        return json.dumps(s, ensure_ascii=False) if s else f"ERROR: shots are 1..{len(self.facts['shots'])}"

    def view_shot(self, shot: int):
        """Frames of one white-model shot (4 evenly spaced frames, labelled with the time).

        Args:
            shot: shot number (1-based).
        """
        p = self.sheets.get(int(shot))
        if not p:
            return f"ERROR: no frames for shot {shot}"
        return ToolOutput(f"[Shot {shot}] frames attached", [str(p)])

    def submit_pe(self, pe: str, report: dict) -> str:
        """Submit the complete fixed PE text and the report; the reply is ACCEPTED or the errors to fix.

        Args:
            pe: the whole PE (all sections, the draft's headers and order).
            report: {"user_actions": [{"act", "shot", "in_white_model", "note"}], "changes": [{"section", "what", "evidence"}]}.
        """
        if self.submits >= MAX_SUBMITS:
            return f"REJECTED: submission budget exhausted ({MAX_SUBMITS}); stop."
        self.submits += 1
        if isinstance(report, str):
            try:
                report = json.loads(report)
            except ValueError as e:
                return f"REJECTED: report is not JSON: {e}"
        pe = (pe or "").strip()
        errs, warns = check(pe, self.draft, self.facts, report or {})
        self.last = {"pe": pe, "report": report, "errors": errs, "warnings": warns}
        self.log("pe_fixer", "submission", n=self.submits, errors=len(errs))
        if errs:
            return (f"REJECTED ({len(errs)} errors, {MAX_SUBMITS - self.submits} submissions left):\n"
                    + "\n".join(f"- {e}" for e in errs[:40]))
        self.accepted = self.last
        return "ACCEPTED" + (" (warnings: " + "; ".join(warns[:6]) + ")" if warns else "") + ". Stop now."

    def tools(self) -> list:
        return [Tool.from_callable(f) for f in (self.show_facts, self.view_shot, self.submit_pe)]


def fix_run(root: Path, backend, jsonl: Optional[str] = None, log=None, style=None) -> dict:
    """Run the PE fixer on one delivered run. Returns the report dict (also written); never raises on agent errors.
    style: a style_transfer value overriding the row's (None = use the row's; the row has none = no styling)."""
    from ..llm.base import LLMQuotaError

    root, t0 = Path(root), time.time()
    out_dir = root / PE_DIR
    row = job_row(root, jsonl)
    draft = draft_pe(row)
    res = {"schema": VERSION, "status": None, "package_id": (row or {}).get("package_id")}
    if draft is None:
        return {**res, "status": "skipped", "reason": "the job row has no pe_result_online.prompt"}
    if not (root / "final" / "trace.json").is_file() or not (root / "final" / "video.mp4").is_file():
        return {**res, "status": "skipped", "reason": "no delivered take (final/trace.json + video.mp4)"}
    out_dir.mkdir(parents=True, exist_ok=True)
    facts = build_facts(root)
    (out_dir / "facts.json").write_text(json.dumps(facts, indent=1, ensure_ascii=False))
    sheets = shot_sheets(root, facts, out_dir / "shots")
    (out_dir / "pe_draft.txt").write_text(draft)
    pics = sorted(str(p) for p in (root / "inputs" / "images").glob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    tools = PEFixerTools(root, draft, facts, sheets, log)
    task = (f"USER PROMPT (the user's request; every action it names must be in the PE):\n{(row or {}).get('user_prompt')}\n\n"
            f"DRAFT PE (pe_result_online):\n{draft}\n\n"
            f"WHITE MODEL - measured facts (exact; cut times in the PE must equal these):\n{facts_text(facts)}\n\n"
            f"Attached: the reference pictures (<Picture 1>..), then one frame sheet per white-model shot "
            f"({', '.join(f'[Shot {k}]' for k in sorted(sheets))}). Rewrite the PE and submit_pe.")
    motion_guidance = (row or {}).get("render_motion_guidance")
    if motion_guidance:
        task += ("\n\nUSER REQUIREMENTS FOR GENERATED MOTION:\n" + str(motion_guidance)
                 + "\nWrite these as instructions to the final video model in summary and detailed_description. "
                 "For complex actions, add concrete shot-specific movement details. Distinguish requested "
                 "corrections from measured proxy facts and record proxy defects honestly in the report.")
    session: dict = {}
    error = None
    try:
        backend.run_agent(PROMPT.read_text(), task, tools.tools(), session=session, max_steps=MAX_STEPS,
                          timeout=TIMEOUT_S, images=pics + [str(sheets[k]) for k in sorted(sheets)])
    except LLMQuotaError:
        raise
    except Exception as e:  # noqa: BLE001 — the PE fixer never stops a delivery
        error = f"{type(e).__name__}: {e}"
    got = tools.accepted or tools.last
    res.update(status="ok" if tools.accepted else "failed", error=error, submissions=tools.submits,
               errors=got["errors"], warnings=got["warnings"], report=got["report"],
               not_in_white_model=[x for x in ((got["report"] or {}).get("user_actions") or [])
                                   if isinstance(x, dict) and x.get("in_white_model") is False],
               producer={"agent": "pe_fixer", "llm_spec": getattr(backend, "spec", ""),
                         "model_used": getattr(backend, "model_used", None), "session_id": session.get("session_id")},
               seconds=round(time.time() - t0, 1))
    if got["pe"]:
        (out_dir / ("pe_fixed.txt" if tools.accepted else "pe_fixed.rejected.txt")).write_text(got["pe"])
    (out_dir / "pe_report.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    if tools.accepted:
        (root / "final" / "pe_fixed.json").write_text(json.dumps(
            {"prompt": got["pe"], "version": VERSION, "status": "ok", "report": got["report"],
             "warnings": got["warnings"], "draft_version": ((row or {}).get("pe_result_online") or {}).get("version")},
            indent=1, ensure_ascii=False))
    from .style import row_style, style_run, style_spec

    spec = style_spec(style) if style is not None else row_style(row)
    if spec:
        if tools.accepted:
            try:
                res["style"] = style_run(root, backend, spec, (row or {}).get("user_prompt") or "", log)
            except LLMQuotaError:
                raise
            except Exception as e:  # noqa: BLE001 — styling never stops a delivery
                res["style"] = {"status": "error", "style": spec, "error": f"{type(e).__name__}: {e}"[:300]}
        else:
            res["style"] = {"status": "skipped", "style": spec, "reason": "pe_fixed not accepted"}
        (out_dir / "pe_report.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    return res
