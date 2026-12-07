"""Who decides when a check fails: [checks].authority (PVG_CHECKS_AUTHORITY).

"legacy" (default): every failing test - harness built-in or spec_test.py - vetoes the take, and so does every open
issue; a Coder dispute only re-routes the failure to the Verifier.

"coder" (CHECKS_AUTHORITY_PLAN.md): the Coder decides HOW the take is made, the Verifier decides from the PICTURE
whether it reads right, hard-coded code only vetoes what is broken without any interpretation:
  * L0 tests (L0_TESTS) - broken take: always veto, cannot be disputed;
  * L1 tests (everything else, incl. every test of spec_test.py) - measured and reported as evidence. A failing L1
    test the Coder did not dispute is an ADVISORY coder issue; one it disputed (with evidence) counts as passed at
    once, until the Verifier reinstates it with the frames that show the problem (02_spec/disputes.json);
  * approved = every L0 passes and the Verifier approves the picture and no blocking coder / director issue is
    open (verifier-owned issues criticise the spec, not the take);
  * [checks].plan_gate = "advise" (default in this mode): an IR plan / contract gate failure renders the take and is
    advisory unless one of its failing rows is L0 (IR_L0_PREFIXES: the plan does not resolve).
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

MODES = ("legacy", "coder")

# a take with one of these failing is broken, whatever anyone thinks of the picture
L0_TESTS = frozenset({
    "test_scene_target_duration",          # wrong length
    "test_camera_clear_of_set",            # camera inside a set piece / prop / under the floor
    "test_camera_smooth_within_shots",     # a jump inside a shot
    "test_camera_lens_params_recorded",    # lens record missing
    "test_motion_no_ground_penetration",   # body under the floor
    "test_motion_root_height_continuous",  # a body teleports
    "test_motion_no_hyperextension",       # a limb bent backwards
    "test_scene_world_state_keys",         # the declared world state is incomplete
})
# IR rows whose failure is a broken take: the plan does not resolve (ids, frames, units, DAG). Every other plan /
# contract row (paths, regions, facing, windows, framing) is plan geometry = L1
IR_L0_PREFIXES = ("resolve",)

LEDGER = "disputes.json"
MIN_EVIDENCE = 12            # characters: a dispute must say what was measured / seen
HEAVY = 6                    # disputes per round above which the report flags dispute_heavy
FINAL_AFTER = 2              # reinstatements of the same test version that end the argument


def authority() -> str:
    from .. import config

    # "auto" / unset: "coder" under [motion_prior_v2], else "legacy" (config.v2_setting)
    v = str(config.v2_setting("checks", "authority", "legacy", "coder", "PVG_CHECKS_AUTHORITY")).strip().lower()
    return v if v in MODES else "legacy"


def coder_mode() -> bool:
    return authority() == "coder"


def plan_gate_advises() -> bool:
    """[checks].plan_gate (PVG_CHECKS_PLAN_GATE): "advise" | "veto"; default "advise" in coder mode. With
    [ir].plan_role = "advice" (motion-prior-v2) the plan is a suggestion: always "advise", in either authority mode
    (only a plan that does not resolve - IR_L0_PREFIXES - still blocks)."""
    from .. import config

    if config.plan_advice():
        return True
    if not coder_mode():
        return False

    return str(config.setting("checks", "plan_gate", "advise", "PVG_CHECKS_PLAN_GATE")).strip().lower() != "veto"


def tier_of(name: str) -> int:
    return 0 if name in L0_TESTS else 1


def tag_tiers(rep: dict) -> dict:
    """Add r["tier"] to every result and l0_passed / l1_failed to the report (in place; returns it)."""
    l1 = []
    l0_ok = not rep.get("load_error") and bool(rep.get("total", len(rep.get("results") or [])))
    for r in rep.get("results") or []:
        r["tier"] = tier_of(r["name"])
        if r["status"] != "pass":
            if r["tier"] == 0:
                l0_ok = False
            else:
                l1.append(r["name"])
    rep["l0_passed"], rep["l1_failed"] = l0_ok, l1
    return rep


# ----------------------------------------------------------------------------- the dispute ledger

def ledger_path(prod) -> Path:
    return Path(prod.spec_dir) / LEDGER


def load(prod) -> List[dict]:
    f = ledger_path(prod)
    try:
        rows = json.loads(f.read_text()) if f.exists() else []
    except ValueError:
        rows = []
    return rows if isinstance(rows, list) else []


def save(prod, rows: List[dict]) -> None:
    f = ledger_path(prod)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(rows, indent=1, ensure_ascii=False))


def spec_tests(prod) -> Dict[str, str]:
    """{test name: sha1 of its source} for the tests of spec_test.py (absent file -> {})."""
    try:
        src = Path(prod.spec).read_text()
        tree = ast.parse(src)
    except (OSError, SyntaxError, ValueError):
        return {}
    out = {}
    for n in tree.body:
        if isinstance(n, ast.FunctionDef) and n.name.startswith("test_"):
            seg = ast.get_source_segment(src, n) or n.name
            out[n.name] = hashlib.sha1(seg.encode()).hexdigest()[:16]
    return out


def test_hash(prod, name: str, specs: Optional[Dict[str, str]] = None) -> str:
    specs = spec_tests(prod) if specs is None else specs
    if name in specs:
        return specs[name]
    from .. import worldstate as wsm

    return wsm.test_hash(prod.code_dir, name) or f"builtin:{name}"


def refresh(prod, rows: Optional[List[dict]] = None) -> List[dict]:
    """Close disputes whose test was rewritten (another source hash) or removed from spec_test.py."""
    rows = load(prod) if rows is None else rows
    specs = spec_tests(prod)
    changed = False
    for r in rows:
        if r.get("status") not in ("open", "upheld", "reinstated") or r["hash"].startswith("builtin:"):
            continue
        now = test_hash(prod, r["test"], specs) if r["hash"].startswith("ws:") else specs.get(r["test"])
        if now != r["hash"]:                 # spec test rewritten / world-state item changed (either side)
            r["status"], r["closed"] = "closed_by_rewrite", time.time()
            changed = True
    if changed:
        save(prod, rows)
    return rows


def _current(rows: List[dict], test: str) -> Optional[dict]:
    live = [r for r in rows if r["test"] == test and r.get("status") != "closed_by_rewrite"]
    return live[-1] if live else None


def effective(prod, rows: Optional[List[dict]] = None) -> Dict[str, str]:
    """{test: reason} of the disputes in force (open / upheld): they count as passed."""
    rows = refresh(prod, rows)
    out = {}
    for r in rows:
        cur = _current(rows, r["test"])
        if cur is r and r.get("status") in ("open", "upheld"):
            out[r["test"]] = r["reason"]
    return out


def in_force(prod) -> Dict[str, str]:
    """The disputes to apply: the ledger's in coder mode, prod.disputed (this round's, cleared by a spec fix) else."""
    return effective(prod) if coder_mode() else dict(getattr(prod, "disputed", {}) or {})


def reinstated_map(prod) -> Dict[str, dict]:
    return {r["test"]: r.get("verifier") or {} for r in reinstated(prod)} if coder_mode() else {}


def reinstated(prod, rows: Optional[List[dict]] = None) -> List[dict]:
    rows = load(prod) if rows is None else rows
    return [r for r in rows if r.get("status") == "reinstated" and _current(rows, r["test"]) is r]


def dispute(prod, test: str, reason: str, evidence: str) -> Tuple[bool, str]:
    """The Coder disputes a test (coder mode). (accepted, message for the Coder)."""
    test, reason, evidence = str(test or "").strip(), str(reason or "").strip(), str(evidence or "").strip()
    if not test.startswith("test_"):
        return False, f"REJECTED: {test!r} is not a test name (test_...)."
    if tier_of(test) == 0:
        return False, (f"REJECTED: {test} is an L0 check (a broken take: wrong length, camera inside the set, a jump, "
                       "a body under the floor / teleporting / bent backwards, missing lens or world-state record). "
                       "It cannot be disputed; fix the scene.")
    if len(evidence) < MIN_EVIDENCE:
        return False, ("REJECTED: give evidence - what you measured or saw (numbers, shot / frame) that shows the "
                       "test is wrong for this take, not just that it fails.")
    rows = refresh(prod)
    h = test_hash(prod, test)
    cur = _current(rows, test)
    if cur is not None and cur["hash"] == h:
        if cur.get("status") in ("open", "upheld"):
            return True, f"already disputed and in force: {test} counts as passed."
        if cur.get("status") == "reinstated":
            if cur.get("reinstated_count", 1) >= FINAL_AFTER:
                return False, (f"REJECTED: the Verifier reinstated {test} twice with frame evidence "
                               f"({cur['verifier'].get('why', '')[:200]}); that is final for this version of the test.")
            if evidence == cur.get("evidence"):
                return False, (f"REJECTED: the Verifier reinstated {test} with frames {cur['verifier'].get('frames')} "
                               f"({cur['verifier'].get('why', '')[:200]}). Dispute again only with NEW evidence.")
    row = {"test": test, "tier": 1, "round": getattr(prod, "round", 0), "reason": reason[:600],
           "evidence": evidence[:800], "hash": h, "status": "open", "t": time.time(),
           "reinstated_count": (cur or {}).get("reinstated_count", 0) if cur and cur["hash"] == h else 0,
           "spec_test": not h.startswith("builtin:")}
    rows.append(row)
    save(prod, rows)
    n_round = sum(1 for r in rows if r.get("round") == row["round"] and r.get("t", 0) and r["status"] == "open")
    prod.log("coder", "disputed test", test=test, reason=reason[:500], evidence=evidence[:500], tier=1,
             **({"dispute_heavy": n_round} if n_round > HEAVY else {}))
    return True, (f"recorded: {test} counts as PASSED from now on (dry runs and review). The Verifier can reinstate "
                  "it only by pointing at the shot / frames where the picture shows the problem.")


def settle_review(prod, rep: dict, reinstate: Iterable, fresh: bool) -> List[dict]:
    """After a review: apply the Verifier's reinstatements (each needs a disputed test, a shot and frames and a
    reason) and, when the picture was actually judged (fresh), mark the remaining open disputes upheld.
    Returns the reinstated rows (they become blocking coder issues)."""
    rows = refresh(prod)
    out, rejected = [], []
    for x in reinstate or []:
        x = x.model_dump() if hasattr(x, "model_dump") else dict(x)
        cur = _current(rows, str(x.get("test") or ""))
        frames = [int(f) for f in x.get("frames") or [] if str(f).lstrip("-").isdigit()]
        why = str(x.get("why") or "").strip()
        if cur is None or cur.get("status") not in ("open", "upheld") or not frames or not x.get("shot") \
                or len(why) < MIN_EVIDENCE:
            rejected.append({"test": x.get("test"), "why": "not a disputed test in force, or no shot / frames / reason"})
            continue
        cur.update(status="reinstated", reinstated_count=cur.get("reinstated_count", 0) + 1,
                   verifier={"round": getattr(prod, "round", 0), "shot": x.get("shot"), "frames": frames[:12],
                             "why": why[:600]})
        out.append(cur)
    if fresh:
        for r in rows:
            if r.get("status") == "open" and _current(rows, r["test"]) is r:
                r["status"] = "upheld"
    save(prod, rows)
    if out or rejected:
        prod.log("verifier", "disputes settled", reinstated=[r["test"] for r in out], rejected=rejected or None)
    return out


def summary(prod) -> dict:
    rows = load(prod)
    by = {}
    for r in rows:
        by[r.get("status")] = by.get(r.get("status"), 0) + 1
    rounds = {}
    for r in rows:
        rounds[r.get("round")] = rounds.get(r.get("round"), 0) + 1
    return {"disputes": len(rows), **{k: v for k, v in by.items()},
            "dispute_heavy_rounds": sorted(k for k, v in rounds.items() if v > HEAVY)}


# ----------------------------------------------------------------------------- the verdict

def ir_l0_failures(ir_report: Optional[dict]) -> List[str]:
    """Failing IR rows that are a broken take (IR_L0_PREFIXES) in the plan / actual reports, or a freeze error."""
    if not ir_report:
        return []
    out = []
    for key in ("plan_report", "contract_report", "post_raster_report"):
        rep = ir_report.get(key) or (ir_report.get("manifest") or {}).get(key) or {}
        for r in rep.get("constraint_results") or []:
            if r.get("verdict") not in ("pass", None) and str(r.get("id", "")).startswith(IR_L0_PREFIXES):
                out.append(f"{key}:{r.get('id')}")
    if ir_report.get("stage") == "ir_freeze" and ir_report.get("error"):
        out.append("ir_freeze:" + str(ir_report["error"])[:120])
    return out


def strip_advisory(issues: Iterable) -> List:
    """The review's own issues with advisory cleared: only the harness may call an issue advisory (an undisputed
    L1 measurement); the review schema carries the field, so a model must not wave away its own findings."""
    out = []
    for i in issues:
        if isinstance(i, dict):
            i = {**i, "advisory": False}
        elif getattr(i, "advisory", False):
            i.advisory = False
        out.append(i)
    return out


_TEST_NAME = re.compile(r"\btest_\w+")


def _get(i, k, default=None):
    return i.get(k, default) if isinstance(i, dict) else getattr(i, k, default)


def _set(i, **kw):
    if isinstance(i, dict):
        i.update(kw)
    else:
        for k, v in kw.items():
            setattr(i, k, v)


def named_tests(i) -> set:
    return set(_TEST_NAME.findall(f"{_get(i, 'description', '')} {_get(i, 'evidence', '')}"))


def merge_issues(review_issues: Iterable, auto: Iterable, disputed: Dict[str, str]) -> List:
    """The review's issues (advisory already stripped) + the harness's auto issues, in coder mode.
    * a coder issue of the review that names a disputed test in force is advisory: overturning a dispute takes a
      `reinstate` (shot + frames, recorded in the ledger, final after two) - naming the test in an issue is not one;
    * an auto issue is displaced only by a review issue of the same owner that names its test and blocks at least
      as much: a blocking auto issue (L0, a reinstated dispute) is never dropped for a verifier / advisory one."""
    out = list(review_issues)
    for i in out:
        if _get(i, "owner") == "coder" and not _get(i, "advisory") and named_tests(i) & set(disputed):
            hit = ", ".join(sorted(named_tests(i) & set(disputed)))
            _set(i, advisory=True, evidence=(_get(i, "evidence", "") or "")
                 + f" [advisory: names disputed test(s) {hit} - reinstate with shot + frames to make it blocking]")
    for a in auto:
        test = (_get(a, "description", "") or "").split()[0] if _get(a, "description") else ""
        a_blocks = bool(blocking([a]))
        if not any(test in named_tests(i) and _get(i, "owner") == _get(a, "owner")
                   and (bool(blocking([i])) or not a_blocks) for i in out):
            out.append(a)
    return out


def is_visibility(i) -> bool:
    """A subject-visibility measurement (checks/visibility.py: label pass), routed as an advisory coder issue."""
    return _get(i, "owner") == "coder" and str(_get(i, "evidence", "") or "").startswith("label pass")


def visual_verdict(picture: Optional[bool], rep: dict, disputed: Iterable, issues: Iterable = ()) -> bool:
    """The picture's verdict; with none (visual review off / failed) the measurements are the only evidence there
    is, so they decide: no undisputed L1 failure and no subject-visibility issue among `issues`. The picture's
    verdict displaces them, not its absence."""
    if picture is not None:
        return bool(picture)
    if "l1_failed" not in rep:
        tag_tiers(rep)
    disputed = set(disputed)
    return not [n for n in rep["l1_failed"] if n not in disputed] and not any(is_visibility(i) for i in issues)


def blocking(issues: Iterable) -> List:
    """Issues that block approval in coder mode: coder (not advisory) and director ones."""
    out = []
    for i in issues:
        d = i if isinstance(i, dict) else i.model_dump()
        if d.get("owner") == "director" or (d.get("owner") == "coder" and not d.get("advisory")):
            out.append(i)
    return out


def approval(rep: dict, visual_ok: bool, issues: Iterable, ir_report: Optional[dict] = None,
             ir_ok_legacy: bool = True) -> Tuple[bool, dict]:
    """Coder-mode verdict + its reasons (for the record)."""
    tag_tiers(rep)
    ir_l0 = ir_l0_failures(ir_report) if plan_gate_advises() else ([] if ir_ok_legacy else ["ir_gate"])
    blk = blocking(issues)
    why = {"l0_passed": rep["l0_passed"], "visual_approved": bool(visual_ok), "blocking_issues": len(blk),
           "ir_l0": ir_l0, "l1_failed": rep["l1_failed"]}
    return bool(rep["l0_passed"] and visual_ok and not blk and not ir_l0), why
