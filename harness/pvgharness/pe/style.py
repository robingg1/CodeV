"""PE stylist: the accepted pe_fixed PE -> the same PE in the rendering style the job asks for (jsonl
`style_transfer`). Scope "render" only: art style, materials, light and colour change; subjects' identity / outfit
design, layout, shots, cuts, cameras, blocking, actions, dialogue and sound stay exactly as in pe_fixed (checked by
validate.check_style). The reference pictures are not repainted: the PE says they give identity only.

`style_transfer` in the job row: a string ("吉卜力手绘动画风，水彩背景") or {"style": ..., "scope": "render",
"notes": ...}. Absent / empty -> nothing happens (pe_fixed.json is never touched by this module).
Writes 06_pe/style/<key>/{style.json, pe_base.txt, pe_styled.txt | pe_styled.rejected.txt, report.json} and
final/pe_styled.json (the latest request; "prompt" only when status is ok, base_sha256 = sha256 of the pe_fixed
prompt it was made from, so a consumer can tell a stale file after pe_fixed was redone).
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Optional, Union

from ..llm.base import Tool
from .validate import check_style

PROMPT = Path(__file__).resolve().parents[1] / "agents" / "prompts" / "pe_stylist.md"
STYLE_DIR = "style"
SCOPES = ("render",)
MAX_SUBMITS = 6
MAX_STEPS = 24
TIMEOUT_S = 900
VERSION = "pe-stylist/1.0"


def style_spec(value: Union[None, str, dict]) -> Optional[dict]:
    """The job row's style_transfer (or --style) -> {"style", "scope", "notes"}; None when not asked for."""
    if isinstance(value, str):
        value = {"style": value}
    if not isinstance(value, dict):
        return None
    style = str(value.get("style") or "").strip()
    if not style:
        return None
    return {"style": style, "scope": str(value.get("scope") or "render").strip(), "notes": str(value.get("notes") or "").strip()}


def row_style(row: Optional[dict]) -> Optional[dict]:
    return style_spec((row or {}).get("style_transfer"))


def sha(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def style_key(spec: dict) -> str:
    return sha(json.dumps(spec, ensure_ascii=False, sort_keys=True))[:10]


def styled_prompt(root: Path) -> Optional[str]:
    """final/pe_styled.json's prompt when it is ok AND made from the current final/pe_fixed.json, else None."""
    root = Path(root)
    fp, sp = root / "final" / "pe_fixed.json", root / "final" / "pe_styled.json"
    if not fp.is_file() or not sp.is_file():
        return None
    st = json.loads(sp.read_text())
    if st.get("status") != "ok" or st.get("base_sha256") != sha((json.loads(fp.read_text()).get("prompt") or "").strip()):
        return None
    return (st.get("prompt") or "").strip() or None


class PEStylistTools:
    def __init__(self, base: str, facts: dict, base_report: dict, log=None):
        self.base, self.facts, self.base_report = base, facts, base_report or {}
        self.accepted = None
        self.submits = 0
        self.last = {"pe": None, "report": None, "errors": [], "warnings": []}
        self.log = log or (lambda *a, **k: None)

    def show_base(self) -> str:
        """The accepted pe_fixed PE you restyle (its structure, dialogue and sound are checked against this text)."""
        return self.base

    def submit_styled(self, pe: str, report: dict) -> str:
        """Submit the complete styled PE and the report; the reply is ACCEPTED or the errors to fix.

        Args:
            pe: the whole PE (every section of pe_fixed, same headers and order).
            report: {"style": {"keywords": [...], "removed_terms": [...]}, "changes": [{"section", "what"}]}.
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
        errs, warns = check_style(pe, self.base, self.facts, report or {}, self.base_report)
        self.last = {"pe": pe, "report": report, "errors": errs, "warnings": warns}
        self.log("pe_stylist", "submission", n=self.submits, errors=len(errs))
        if errs:
            return (f"REJECTED ({len(errs)} errors, {MAX_SUBMITS - self.submits} submissions left):\n"
                    + "\n".join(f"- {e}" for e in errs[:40]))
        self.accepted = self.last
        return "ACCEPTED" + (" (warnings: " + "; ".join(warns[:6]) + ")" if warns else "") + ". Stop now."

    def tools(self) -> list:
        return [Tool.from_callable(f) for f in (self.show_base, self.submit_styled)]


def style_run(root: Path, backend, spec: dict, user_prompt: str = "", log=None, reuse: bool = False) -> dict:
    """Restyle one run's accepted final/pe_fixed.json. Returns the report (also written); never raises on agent
    errors (LLMQuotaError does propagate, like the fixer)."""
    from ..llm.base import LLMQuotaError
    from .facts import build_facts

    root, t0 = Path(root), time.time()
    res = {"schema": VERSION, "status": None, "style": spec}
    fixed = root / "final" / "pe_fixed.json"
    if not spec:
        return {**res, "status": "skipped", "reason": "no style_transfer"}
    if spec["scope"] not in SCOPES:
        return {**res, "status": "skipped", "reason": f"scope {spec['scope']!r} not supported (only {list(SCOPES)})"}
    if not fixed.is_file():
        return {**res, "status": "skipped", "reason": "no accepted final/pe_fixed.json"}
    fx = json.loads(fixed.read_text())
    base = (fx.get("prompt") or "").strip()
    if fx.get("status") not in (None, "ok") or not base:
        return {**res, "status": "skipped", "reason": "final/pe_fixed.json is not an accepted PE"}
    out = root / "final" / "pe_styled.json"
    if reuse and out.is_file():
        old = json.loads(out.read_text())
        if old.get("status") == "ok" and old.get("style") == spec and old.get("base_sha256") == sha(base):
            return {**res, "status": "ok", "reused": True}
    d = root / "06_pe" / STYLE_DIR / style_key(spec)
    d.mkdir(parents=True, exist_ok=True)
    (d / "style.json").write_text(json.dumps(spec, indent=1, ensure_ascii=False))
    (d / "pe_base.txt").write_text(base)
    fp = root / "06_pe" / "facts.json"
    facts = json.loads(fp.read_text()) if fp.is_file() else build_facts(root)
    pics = sorted(str(p) for p in (root / "inputs" / "images").glob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    tools = PEStylistTools(base, facts, fx.get("report") or {}, log)
    task = (f"TARGET STYLE (scope: render - only the look changes):\n{spec['style']}"
            + (f"\nNotes: {spec['notes']}" if spec["notes"] else "")
            + (f"\n\nUSER PROMPT (context only):\n{user_prompt}" if user_prompt else "")
            + f"\n\nPE TO RESTYLE (pe_fixed, accepted against the white model):\n{base}\n\n"
            f"Attached: the reference pictures (<Picture 1>..) in their ORIGINAL style. Restyle the PE and submit_styled.")
    session: dict = {}
    error = None
    try:
        backend.run_agent(PROMPT.read_text(), task, tools.tools(), session=session, max_steps=MAX_STEPS,
                          timeout=TIMEOUT_S, images=pics)
    except LLMQuotaError:
        raise
    except Exception as e:  # noqa: BLE001 — styling never stops a delivery
        error = f"{type(e).__name__}: {e}"
    got = tools.accepted or tools.last
    res.update(status="ok" if tools.accepted else "failed", error=error, submissions=tools.submits,
               errors=got["errors"], warnings=got["warnings"], report=got["report"], dir=str(d),
               producer={"agent": "pe_stylist", "llm_spec": getattr(backend, "spec", ""),
                         "model_used": getattr(backend, "model_used", None), "session_id": session.get("session_id")},
               seconds=round(time.time() - t0, 1))
    if got["pe"]:
        (d / ("pe_styled.txt" if tools.accepted else "pe_styled.rejected.txt")).write_text(got["pe"])
    (d / "report.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    rec = {"version": VERSION, "status": res["status"], "style": spec, "base": "final/pe_fixed.json",
           "base_sha256": sha(base), "dir": str(d.relative_to(root))}
    if tools.accepted:
        rec.update(prompt=got["pe"], report=got["report"], warnings=got["warnings"])
    else:
        rec.update(errors=got["errors"][:20], error=error)
    out.write_text(json.dumps(rec, indent=1, ensure_ascii=False))
    return res
