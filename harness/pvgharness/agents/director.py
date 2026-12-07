"""Director: brief (+ reference images) → storyboard.md (all blocking, shots and assets)."""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import List, Optional

from .. import config
from ..llm import LLMBackend, LLMError, LLMQuotaError
from ..output import save_version
from ..render.scene_dsl.pvgdsl.frame_axis import DEFAULT_FPS, n_frames_of
from .workspace import Production

PROMPTS = Path(__file__).with_name("prompts")
SYSTEM = (PROMPTS / "director.md").read_text()
# [ir].planner = "lite": the Cast … Shot list table formats are replaced by the Stage block (director_stage.md)
_TABLES_START, _TABLES_END = "## Cast\n| id | name", "## Continuity\n"


def stage_system(system: str = SYSTEM) -> str:
    """director.md with the four table formats replaced by the Stage JSON block (lite planner)."""
    i, j = system.index(_TABLES_START), system.index(_TABLES_END)
    return system[:i] + (PROMPTS / "director_stage.md").read_text() + system[j:]


ENTRIES = ("make_spec.py", "main.js")


def parse_entry(storyboard: str) -> Optional[str]:
    """The `entry: …` line of the storyboard's Engine section (None if absent / unknown)."""
    m = re.search(r"##\s*Engine(.*?)(\n##\s|\Z)", storyboard, re.S | re.I)
    hit = re.search(r"entry\s*[:=]\s*`?\s*(make_spec\.py|main\.js)", m.group(1) if m else storyboard, re.I)
    return hit.group(1).lower() if hit else None


def brief_language(text: str) -> str:
    """'zh' when CJK characters make up >= 30 % of the brief's letters (headers the harness adds are English), else 'en'."""
    cjk = len(re.findall(r"[\u4e00-\u9fff]", text or ""))
    latin = len(re.findall(r"[A-Za-z]", text or ""))
    return "zh" if cjk and cjk >= 0.3 * (cjk + latin / 5.0) else "en"


class Director:
    role = "director"

    def __init__(self, llm: LLMBackend, prod: Production, entry_choice: Optional[Sequence[str]] = None):
        """entry_choice: scene-code entries the Director may pick from (Engine section); one entry = fixed."""
        self.llm, self.prod = llm, prod
        self.entry_choice = list(entry_choice or [])
        self.kept_reasons = ""          # the last self-check's KEEP reasons (passed to the Coder with the facts)

    def _images(self) -> Optional[List[str]]:
        if not config.vision_enabled() or not self.llm.supports_images:
            return None
        return self.prod.image_paths or None

    def _brief(self) -> str:
        p = self.prod
        lines = [f"BRIEF:\n{p.prompt}"]
        if p.duration_sec:
            lines.append(f"TARGET LENGTH (hard): {p.duration_sec!r} s = "
                         f"{n_frames_of(p.duration_sec)} frames @ {DEFAULT_FPS:g} fps — "
                         "the shots must cover exactly this; the harness tests it.")
        res = (p.source or {}).get("target_resolution") or []
        if len(res) == 2 and all(res):
            lines.append(f"TARGET RESOLUTION: {res[0]}x{res[1]} (the default ref_resolution of World State HUD rects).")
        if getattr(p, "ref_grounder_enabled", False):   # imported only when on; None = brief unchanged
            from ..intent.ground import director_block

            block = director_block(p)
            if block:
                lines.append(block)
        if p.images:
            lines.append(f"Attached: {len(p.images)} reference image(s), in order — image 1 … image {len(p.images)} "
                         "(the brief may call them <Picture N> / 第一张/第二张… 图片). Use them for identity (colours, build), "
                         "set layout and staging as the brief says; map every picture in the References section.")
            if getattr(p, "ref_grounder_enabled", False):
                from ..intent.request import DIRECTOR_NOTE, agent_gate

                if agent_gate() == "director":       # the Director picks what the Grounder reads
                    lines.append(DIRECTOR_NOTE)
        if re.search(r"(第[一二三四五六七八九十\d]+张|image\s*\d|picture\s*\d|图\s*\d)", p.prompt, re.I) \
                and len(p.images) == 0:
            lines.append("NOTE: the brief refers to reference images that were NOT provided. Design those places / "
                         "subjects yourself from the text, and list what you assumed under Assumptions.")
        if not p.images:
            lines.append("No reference images: design a simple set that serves the action.")
        if brief_language(p.prompt) == "zh":
            lines.append("LANGUAGE: the brief is Chinese — write the Cast `name` and `appearance` cells in Chinese "
                         "(中文，例如「黑色卷发，黑白条纹毛衣、灰色长裤，体型偏胖」); they go verbatim into the downstream "
                         "video-model prompt. Ids, numbers and the other sections stay as specified.")
        if len(self.entry_choice) == 1:
            lines.append(f"ENGINE: the scene-code entry is fixed to `{self.entry_choice[0]}` — write "
                         f"`entry: {self.entry_choice[0]}` in the Engine section and use its naming.")
        elif not self.entry_choice:
            lines.append("ENGINE: the render backend has a fixed entry; write `entry: make_spec.py` "
                         "(CWM DSL naming).")
        return "\n".join(lines)

    @property
    def lite(self) -> bool:
        return bool(getattr(self.prod, "planner_lite", False))

    def _ask(self, text: str, system: Optional[str] = None) -> str:
        # leave room for at least a short Coder round + render + review after the storyboard
        session = self.prod.session(self.role)
        out = self.llm.chat(system or SYSTEM, text, images=self._images(), session=session,
                            timeout=self.prod.budget_for(keep=self.prod.reserve + 150, floor=60))
        self.session_id = session.get("session_id")
        return _strip_fence(str(out))

    def _ask_board(self, text: str, t0: float) -> tuple:
        """-> (storyboard, stage or None). Default: one ask, as before. Lite: the Stage-block prompt, one retry on a
        backend error, one repair turn on a broken Stage block; still broken -> the classic table storyboard (the
        Lite Planner then falls back to the full Planner)."""
        if not self.lite:
            return self._ask(text), None
        from ..ir.stage_board import board_from_director

        system = stage_system()
        try:
            sb = self._ask(text, system)
        except LLMQuotaError:
            raise
        except LLMError as e:
            self.prod.log("director", "storyboard request failed, retrying once", error=str(e)[:500])
            sb = self._ask(text, system)
        board, stage, errs = board_from_director(sb)
        if errs:
            self.prod.log("director", "stage block rejected, asking for a fix", started=t0, errors=errs[:10])
            sb = self._ask(text + "\n\nYOUR PREVIOUS STORYBOARD (its Stage block was rejected):\n" + sb
                           + "\n\nSTAGE ERRORS:\n" + "\n".join(f"- {e}" for e in errs[:20])
                           + "\nOutput the full storyboard again with a corrected Stage block.", system)
            board, stage, errs = board_from_director(sb)
        if errs:
            self.prod.log("director", "stage block still invalid: classic storyboard, full planner", errors=errs[:10])
            return self._ask(text), None
        return board, stage

    def _save(self, sb: str, what: str, t0: float, note: str = "", stage: Optional[dict] = None, **extra) -> None:
        p = self.prod
        p.storyboard.write_text(sb)
        p.storyboard_version += 1
        save_version(p.storyboard, p.storyboard_dir, p.storyboard_version, ".md", note, ".notes.md")
        if self.lite:
            import json

            if stage is not None:   # the Lite Planner compiles this; tagged with the board version it belongs to
                text = json.dumps({**stage, "_storyboard_version": p.storyboard_version}, ensure_ascii=False, indent=1)
                p.stage_path.write_text(text)
                (p.storyboard_dir / f"stage_v{p.storyboard_version}.json").write_text(text)
                extra["stage"] = True
            elif p.stage_path.exists():
                p.stage_path.unlink()          # a stale stage must never be compiled against a newer board
        p.log("director", what, started=t0, version=p.storyboard_version, model=self.llm.model_used,
              session_id=self.session_id, llm_tag=f"director_storyboard_v{p.storyboard_version}", **extra)

    def write_storyboard(self) -> str:
        p, t0 = self.prod, time.time()
        sb, stage = self._ask_board(self._brief() + "\n\nWrite the storyboard.", t0)
        self._save(sb, "storyboard written", t0, stage=stage)
        return sb

    def revise_storyboard(self, issues: List[dict], feedback: Optional[List[str]] = None) -> str:
        p, t0 = self.prod, time.time()
        parts = [self._brief(), "\nCURRENT STORYBOARD:\n" + self._current_board()]
        if feedback:
            parts.append("\nNEW NOTES FROM THE USER (highest priority):\n" + "\n".join(f"- {f}" for f in feedback))
        if issues:
            parts.append("\nISSUES ROUTED TO YOU FROM DAILIES REVIEW:\n" +
                         "\n".join(f"- [{i.get('shot') or '-'}] {i['description']} (evidence: {i.get('evidence', '')})"
                                   for i in issues))
        parts.append("\nRevise the storyboard to resolve these. Keep everything that is unaffected identical "
                     "(names, numbers, shots). Output the full revised storyboard.")
        sb, stage = self._ask_board("\n".join(parts), t0)
        note = []
        if feedback:
            note += ["## 用户意见", *[f"- {f}" for f in feedback], ""]
        if issues:
            note += ["## 审片派给 Director 的问题", *[f"- [{i.get('shot') or '-'}] {i['description']}"
                                                + (f"（证据：{i['evidence']}）" if i.get("evidence") else "")
                                                for i in issues]]
        self._save(sb, "storyboard revised", t0, "\n".join(note), stage=stage, n_issues=len(issues))
        return sb

    SELF_CHECK = (
        "SELF-CHECK OF YOUR STAGING. The harness compiled your Stage block, put your own cameras on your own blocking "
        "(standing bodies, no motion prior yet) and measured every shot with the rulers the downstream checks and the "
        "dailies review use. A FLAG line is a declaration of yours (shot size, a must-show person on screen, a camera "
        "clear of the people) that your own numbers do not give. For every FLAG decide:\n"
        "- FIX the board: camera position / aim / focal / shot size / blocking marks / timing - together with every "
        "Acceptance line, composition cell or Assumption that locks the number you change (an Acceptance tolerance "
        "pinning an end mark the facts show cannot work changes with it); or\n"
        "- KEEP it when the measurement misses your intent (e.g. the ruler reads a deliberate foreground body): one "
        "line per kept FLAG saying why the picture still holds.\n"
        "Also read the layout lines (head positions, exits, people passing behind the lens, speeds) against your "
        "composition and Acceptance - who is above / left of whom, where people leave the frame. Do not change what "
        "the facts do not touch (ids, shots and cut times, story beats).\n"
        "REPLY FORMAT. Nothing changes: KEEP on the first line, then one line per kept FLAG. Otherwise reply with EDITS "
        "only - never the whole storyboard. One block per change:\n"
        "<<<<<<< OLD\n<an exact snippet copied from the CURRENT STORYBOARD, unique in it - a whole line or a whole "
        "JSON field is safest>\n=======\n<its replacement>\n>>>>>>> NEW\n"
        "Everything you do not edit stays exactly as it is - the move cells with their shakes / whips / zooms, the "
        "effects, the notes - so edit only the text the fix needs; when you touch a cell, keep what it said that "
        "the fix does not change (a camera move that gets new numbers keeps its shake).")

    def self_check(self, facts: str) -> bool:
        """One look at the board facts (ir/board_facts.py) in the Director's own session -> True if revised (saved as
        the next storyboard version; the caller recompiles the plan). KEEP / a broken reply keeps the board."""
        p, t0 = self.prod, time.time()
        self.kept_reasons = ""
        system = stage_system() if self.lite else SYSTEM
        text = "\n".join([self._brief(), "\nCURRENT STORYBOARD:\n" + self._current_board(),
                          "\nBOARD FACTS (measured by the host):\n" + facts, "\n" + self.SELF_CHECK])
        try:
            out = self._ask(text, system)
        except LLMQuotaError:
            raise
        except LLMError as e:
            p.log("director", "self-check failed, board kept", started=t0, error=str(e)[:500])
            return False
        current = self._current_board()
        board = stage = None
        for attempt in (0, 1):
            if out.lstrip().upper().startswith("KEEP"):
                p.log("director", "self-check: board kept", started=t0, reasons=out[:2000])
                self.kept_reasons = out.strip()[4:].strip(" :\n")[:2000]
                return False
            edits = parse_edits(out)
            text, errs = apply_edits(current, edits)
            if not errs and self.lite:
                from ..ir.stage_board import board_from_director

                board, stage, errs = board_from_director(text)
                errs = [f"stage after your edits: {e}" for e in errs]
            elif not errs:
                board = text
            if not errs:
                break
            p.log("director", "self-check edits rejected" + (", asking for a fix" if not attempt else ": board kept"),
                  started=t0, errors=errs[:10])
            if attempt:
                return False
            try:
                out = self._ask("YOUR SELF-CHECK REPLY could not be applied to the CURRENT STORYBOARD:\n"
                                + "\n".join(f"- {e}" for e in errs[:20])
                                + "\nReply again with the complete set of EDITS blocks (or KEEP), each OLD copied "
                                  "exactly from the CURRENT STORYBOARD above.", system)
            except LLMQuotaError:
                raise
            except LLMError as e:
                p.log("director", "self-check fix failed, board kept", started=t0, error=str(e)[:500])
                return False
        log = "\n".join(f"- OLD: {o[:300]!r}\n  NEW: {n[:300]!r}" for o, n in edits)
        self._save(board, "storyboard revised by self-check", t0,
                   "## Director 自查修订（board facts）\n\n" + facts + "\n\n### edits\n" + log,
                   stage=stage, edits=len(edits))
        return True

    def revise_with_grounding(self) -> str:
        """agent_gate = "director": one revision against the Grounder's reading of the pictures it flagged (the
        REFERENCE GROUNDING block of the brief)."""
        t0 = time.time()
        parts = [self._brief(), "\nCURRENT STORYBOARD:\n" + self._current_board(),
                 "\nThe REFERENCE GROUNDING above is the grounding pass you asked for (only the pictures you marked "
                 "needs_grounding: yes, plus any the harness always grounds). Revise the storyboard so the layout, "
                 "routes, cameras and timing agree with what it reads (its intents and picture uses); where it marks an "
                 "item OPEN, keep your choice and list it under Assumptions. Keep everything it does not touch "
                 "identical (names, numbers, shots) and keep the PICTURE USES lines. Output the full revised storyboard."]
        sb, stage = self._ask_board("\n".join(parts), t0)
        self._save(sb, "storyboard revised against the grounding", t0, "## 按 grounding 修订", stage=stage)
        return sb

    def _current_board(self) -> str:
        """The board to revise. Lite with a stage of this board: as the Director wrote it (tables -> Stage block)."""
        p = self.prod
        sb = p.read(p.storyboard)
        if self.lite and p.stage_path.exists():
            import json

            from ..ir.stage_board import director_view

            try:
                st = json.loads(p.stage_path.read_text())
                if st.pop("_storyboard_version", None) == p.storyboard_version:
                    return director_view(sb, st)
            except (OSError, ValueError):
                pass
        return sb


_EDIT_RX = re.compile(r"<{7} OLD[ \t]*\n(.*?)\n={7}[ \t]*\n(.*?)>{7} NEW", re.S)


def parse_edits(reply: str) -> List[tuple]:
    """SEARCH / REPLACE blocks of a Director reply -> [(old, new)]."""
    out = []
    for m in _EDIT_RX.finditer(reply):
        new = m.group(2)
        out.append((m.group(1), new[:-1] if new.endswith("\n") else new))
    return out


def apply_edits(board: str, edits: List[tuple]) -> tuple:
    """-> (edited board, errors). Every OLD must match the board exactly once; text outside the edits is kept."""
    if not edits:
        return board, ["no EDITS blocks (<<<<<<< OLD / ======= / >>>>>>> NEW) and no KEEP in the reply"]
    errs = []
    for i, (old, new) in enumerate(edits, 1):
        n = board.count(old) if old else 0
        if n != 1:
            errs.append(f"edit {i}: OLD {'is empty' if not old else 'not found' if not n else f'matches {n} places'}"
                        f": {old[:160]!r}")
            continue
        board = board.replace(old, new, 1)
    return board, errs


def _strip_fence(text: str) -> str:
    m = re.match(r"^\s*```(?:markdown|md)?\s*\n(.*)\n```\s*$", text, re.S)
    return m.group(1) if m else text.strip()
