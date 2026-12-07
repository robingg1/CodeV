"""`pvg pe-fix RUN... [--jsonl F] [--out OUT.jsonl] [--style S] [--style-only]`: run the PE fixer (and, when a
style is asked for by --style or the row's style_transfer, the PE stylist) on delivered runs and export the rows."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Optional


def _runs(paths: List[str]) -> List[Path]:
    out = []
    for p in map(Path, paths):
        if (p / "final").is_dir():
            out.append(p)
        elif p.is_dir():
            out += sorted(c for c in p.iterdir() if (c / "final").is_dir() and (c / "inputs" / "source.json").is_file())
    return out


def pe_fix_main(paths: List[str], jsonl: Optional[str], out: Optional[str], reuse: bool, workers: int,
                style: Optional[str] = None, style_only: bool = False) -> int:
    from ..llm.registry import create_backend, spec_for
    from .fixer import fix_run, job_row
    from .style import row_style, style_run, style_spec, styled_prompt

    runs = _runs(paths)
    if not runs:
        print("no delivered runs found")
        return 1

    def one(root: Path):
        done = root / "final" / "pe_fixed.json"
        try:
            if style_only or (reuse and done.is_file()):
                res = ({"status": "ok", "reused": True} if done.is_file()
                       else {"status": "skipped", "reason": "no final/pe_fixed.json"})
                row = job_row(root, jsonl) if (style is None or done.is_file()) else None
                spec = style_spec(style) if style is not None else row_style(row)
                if spec and done.is_file():
                    res["style"] = style_run(root, create_backend(spec_for("pe_fixer")), spec,
                                             (row or {}).get("user_prompt") or "", reuse=reuse)
                elif style_only and not spec:
                    res = {**res, "status": "skipped", "reason": "--style-only but no --style / style_transfer"}
                return root, res
            return root, fix_run(root, create_backend(spec_for("pe_fixer")), jsonl, style=style)
        except Exception as e:  # noqa: BLE001 — one bad run does not stop the batch
            return root, {"status": "error", "error": f"{type(e).__name__}: {e}"}

    with ThreadPoolExecutor(max(1, workers)) as ex:
        results = list(ex.map(one, runs))
    rows = []
    for root, res in results:
        miss = [x.get("act") for x in res.get("not_in_white_model") or []]
        st = res.get("style") or {}
        print(f"{res.get('status'):8s} {root}" + (f"  errors={len(res.get('errors') or [])}" if res.get("errors") else "")
              + (f"  not_in_white_model={miss}" if miss else "") + (f"  {res.get('reason') or res.get('error') or ''}")
              + (f"  style={st.get('status')}" + (f" ({st.get('reason') or st.get('error') or len(st.get('errors') or [])})"
                                                  if st.get("status") != "ok" else "") if st else ""))
        if out:
            row = job_row(root, jsonl)
            if row is None:
                continue
            fixed = root / "final" / "pe_fixed.json"
            row["pe_result_fixed"] = (json.loads(fixed.read_text()) if fixed.is_file()
                                      else {"status": res.get("status"), "errors": res.get("errors"),
                                            "reason": res.get("reason") or res.get("error")})
            row["pe_result_fixed"]["run_dir"] = str(root.resolve())
            sp = root / "final" / "pe_styled.json"
            if sp.is_file():   # only when a style was ever asked for: rows without one stay as before
                rec = json.loads(sp.read_text())
                rec["current"] = styled_prompt(root) is not None   # made from today's pe_fixed and accepted
                rec["run_dir"] = str(root.resolve())
                row["pe_result_styled"] = rec
            rows.append(row)
    if out:
        Path(out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        print(f"wrote {len(rows)} rows -> {out}")
    ok = ("ok", "skipped")
    return 0 if all(r.get("status") in ok and (r.get("style") or {}).get("status", "ok") in ok for _, r in results) else 2
