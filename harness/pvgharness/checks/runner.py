"""Execute a spec_test.py against a trace and return a structured report."""

from __future__ import annotations

import importlib.util
import json
import re
import traceback
from pathlib import Path
from typing import Optional, Sequence, Union

from .base import CheckFailed, take_relaxations
from .trace import Trace

CATEGORIES = ("motion", "camera", "continuity", "scene")


def category_of(name: str) -> str:
    parts = name.split("_")
    return parts[1] if len(parts) > 1 and parts[1] in CATEGORIES else "scene"


def run_spec(spec_path: Union[str, Path], trace: Union[str, Path, Trace], builtins: Optional[Sequence] = None) -> dict:
    """builtins: extra test functions the harness always runs (e.g. the job's target duration)."""
    tr = trace if isinstance(trace, Trace) else Trace(trace)
    spec_path = Path(spec_path)
    report = {"spec": str(spec_path), "passed": 0, "failed": 0, "errors": 0, "results": [], "relaxations": []}
    try:
        spec = importlib.util.spec_from_file_location(f"pvg_spec_{abs(hash(spec_path))}", spec_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    except Exception as e:  # noqa: BLE001
        report["errors"] = 1
        report["load_error"] = f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=3)}"
        return report
    tests = [(n, f) for n, f in vars(mod).items() if n.startswith("test_") and callable(f)]
    tests += [(f.__name__, f) for f in builtins or () if f.__name__ not in dict(tests)]
    for name, fn in tests:
        r = {"name": name, "category": category_of(name), "doc": (fn.__doc__ or "").strip()}
        try:
            out = fn(tr)
            r.update(status="pass", detail=_fmt(out))
            report["passed"] += 1
        except CheckFailed as e:
            r.update(status="fail", detail=str(e))
            report["failed"] += 1
        except AssertionError as e:
            r.update(status="fail", detail=str(e) or traceback.format_exc(limit=2))
            report["failed"] += 1
        except Exception as e:  # noqa: BLE001 — broken test or missing entity in trace
            r.update(status="error", detail=f"{type(e).__name__}: {e}")
            report["errors"] += 1
        for x in take_relaxations():      # a widened threshold is part of the verdict, not a footnote
            x["test"] = x["test"] or name
            r.setdefault("relaxations", []).append(x)
            report["relaxations"].append(x)
        report["results"].append(r)
    report["total"] = len(tests)
    report["all_passed"] = report["failed"] == 0 and report["errors"] == 0 and len(tests) > 0
    from .authority import coder_mode, tag_tiers

    if coder_mode():                      # [checks].authority = "coder": L0 / L1 per result (legacy: untouched)
        tag_tiers(report)
    return report


def _fmt(v):
    try:
        json.dumps(v)
        return v
    except TypeError:
        return repr(v)[:300]


def _format_tiered(rep: dict, failures_only: bool, disputed: dict, notes: dict, reinstated: dict) -> str:
    """Coder-mode report: L0 failures veto; L1 failures are evidence; disputed L1 tests count as passed until the
    Verifier reinstates them with frames."""
    res = rep["results"]
    l0 = [r for r in res if r["status"] != "pass" and r.get("tier") == 0]
    l1 = [r for r in res if r["status"] != "pass" and r.get("tier") == 1 and r["name"] not in disputed]
    dis = [r for r in res if r["status"] != "pass" and r.get("tier") == 1 and r["name"] in disputed]
    lines = [f"spec: {rep['passed']}/{rep.get('total', 0)} passed | L0 failing {len(l0)} (each one vetoes the take) | "
             f"L1 failing {len(l1)} (evidence for the Verifier, not a veto) | disputed {len(dis)} (count as passed)"]
    for x in rep.get("relaxations") or []:
        lines.append(f"  [RELAXED] {x['test']}: {x['what']} {x['old']} → {x['new']} — {x['reason']}")
    for r in res:
        name, ok = r["name"], r["status"] == "pass"
        if failures_only and ok:
            continue
        if not ok and name in disputed:
            lines.append(f"  [DISPUTED - counts as passed] ({r['category']}) {name}: {disputed[name]}")
            continue
        note = notes.get(name) if not ok else None
        if ok:
            mark = "PASS"
        elif name in reinstated:
            v = reinstated[name]
            mark = f"REINSTATED by the Verifier {v.get('shot')} f{v.get('frames')}: {str(v.get('why'))[:200]}"
        else:
            mark = ("FAIL L0" if r.get("tier") == 0 else "FAIL L1") if r["status"] == "fail" else \
                ("ERR L0" if r.get("tier") == 0 else "ERR L1")
        lines.append(f"  [{note[0] if note else mark}] ({r['category']}) {name}: "
                     f"{r['detail'] if not ok else r['doc']}")
        if note:
            lines.append(f"      -> {note[1]}")
        for x in r.get("relaxations") or []:
            lines.append(f"      [relaxed] {x['what']}: {x['old']} → {x['new']} — {x['reason']}")
    return "\n".join(lines)


# KeyError: 'x'  /  KeyError: "unknown target 'x'; ..."  /  KeyError: "unknown actor point 'A.x'; ..."
_KEY = re.compile(r"""^KeyError: ["'](?:unknown (?:target|actor point) ')?([^"';]+)""")


def crash_kind(detail: str, tr: Trace) -> str:
    """Who a crashed test (status "error") belongs to. "missing_entity": a bare KeyError naming an id the trace has
    no actor / prop / swarm / camera / joint for -- the take may simply not have built it yet (the Coder's job).
    "test_bug": anything else -- a wrong joint or key on an entity that exists (KeyError 'A_kw.wrist.R' read as an
    actor), a wrong type, a bad call inside spec_test.py (the Verifier's job)."""
    m = _KEY.match(detail or "")
    if not m or "unknown actor point" in detail:     # the actor exists, the part name is wrong
        return "test_bug"
    key = m.group(1)
    known = set(tr.actors) | set(tr.props) | set(tr.swarms) | set(tr.cameras)
    joints = {j for a in tr.actors.values() for j in a.get("joints", {})}
    if key in known or key.split(".")[0] in known or key in joints:
        return "test_bug"
    return "missing_entity"


def format_report(rep: dict, failures_only: bool = False, disputed=None, notes=None, reinstated=None) -> str:
    """failures_only: list only failing/erroring tests (compact, for agent loops).
    disputed: {test_name: reason} — tests the Coder reported as wrong; shown as DISPUTED.
    notes: {test_name: (LABEL, advice)} — the harness's attribution of a non-passing test (TEST BUG, FAILS ON PLAN
    SEED, ...): replaces the FAIL / ERR mark and adds the advice under it."""
    if rep.get("load_error"):
        return f"spec_test.py failed to load:\n{rep['load_error']}"
    if "l0_passed" in rep:                # [checks].authority = "coder"
        return _format_tiered(rep, failures_only, disputed or {}, notes or {}, reinstated or {})
    disputed, notes = disputed or {}, notes or {}
    lines = [f"spec: {rep['passed']}/{rep.get('total', 0)} passed, {rep['failed']} failed, {rep['errors']} errors"]
    for x in rep.get("relaxations") or []:
        lines.append(f"  [RELAXED] {x['test']}: {x['what']} {x['old']} → {x['new']} — {x['reason']}")
    for r in rep["results"]:
        if r["name"] in disputed and r["status"] != "pass":
            lines.append(f"  [DISPUTED] ({r['category']}) {r['name']}: {disputed[r['name']]}")
            continue
        if failures_only and r["status"] == "pass":
            continue
        mark = {"pass": "PASS", "fail": "FAIL", "error": "ERR "}[r["status"]]
        note = notes.get(r["name"]) if r["status"] != "pass" else None
        lines.append(f"  [{note[0] if note else mark}] ({r['category']}) {r['name']}: "
                     f"{r['detail'] if r['status'] != 'pass' else r['doc']}")
        if note:
            lines.append(f"      -> {note[1]}")
        for x in r.get("relaxations") or []:
            lines.append(f"      [relaxed] {x['what']}: {x['old']} → {x['new']} — {x['reason']}")
    return "\n".join(lines)
