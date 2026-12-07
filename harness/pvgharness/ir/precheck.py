"""Spec pre-check: run the spec against the IR SEED before the first Coder round.

The Coder used to spend its first rounds on tests the plan itself cannot pass: a spec written from the
storyboard asked for a full shot while the Planner put the camera 8 m away, so every round the Coder was
told "framing is wrong" for something it must not change, and the test kept coming back. The seed is
deterministic and cheap to bake (no pixels), so the host can ask the question first:

    seed -> make_spec.py -> bake trace (no render) -> run spec_test.py -> who is wrong?

A failure is a *plan-vs-spec conflict* when the quantity it measures is IR-owned (camera position / aim /
lens, shot boundaries, a person's root path / timing, an object's path) and the seed already satisfies the
plan. Those go back to the spec author ONCE, with the storyboard and the seed trace in hand. Everything
else (poses, props, a look) is the Coder's job and stays.

Also routed to the spec author: tests that CRASH inside the test code on the seed (checks.runner.crash_kind). The
seed trace stays in logs/precheck/ so the Coder's dry_run can mark a failure "FAILS ON PLAN SEED" (seed_failures).
With [ir].camera_owner = "coder" the camera tests are the Coder's, not the plan's (only the lens stays gated).

[assist].precheck (on in pvg.toml). Off = no step, no extra spec revision, no file.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Dict, List, Optional

from .. import assist
from ..checks.runner import crash_kind, run_spec
from ..checks.trace import Trace

SCHEMA = "pvg-spec-precheck/0.1"
SEED_MARKER = "Scene code seeded from the control IR"
# which failures the seed trace can attribute to the plan rather than to the Coder (checks/lens.py, the
# root/timing gates, duration/cuts): those are exactly the tests the plan alone must satisfy
PLAN_OWNED = ("test_camera_", "test_shot_", "test_duration", "test_cut", "test_time_", "test_root_",
              "test_path_", "test_timeline")
# a person vs set-geometry collision on the seed is plan vs plan: both the root path and the set are placed by it
PLAN_OWNED_ANYWHERE = ("collision",)
# with [ir].camera_owner = "coder" the cameras are the Coder's (held to the Shot list by the shot contract); only
# the lens stays gated to the plan
CODER_CAMERA = ("test_camera_", "test_shot_")
GATED_LENS = ("focal",)
# f-stop / focus / shutter / WB are recorded by the Coder's camera code, never by the seed (unless [assist].optics)
CODER_ALWAYS = ("lens_params",)
MAX_SHOWN = 6


def plan_owned(name: str, camera_by_coder: bool = False) -> bool:
    """A test whose failure on the seed the plan owns (the seed has nothing of the Coder's in it)."""
    if any(k in name for k in CODER_ALWAYS):
        return False
    if camera_by_coder and name.startswith(CODER_CAMERA) and not any(k in name for k in GATED_LENS):
        return False
    return name.startswith(PLAN_OWNED) or any(k in name for k in PLAN_OWNED_ANYWHERE)


def _ir_revision(p) -> Optional[int]:
    try:
        return json.loads(Path(p.ir_path).read_text()).get("revision")
    except (OSError, ValueError, AttributeError):
        return None


def seed_trace(p) -> Path:
    return Path(p.root) / "logs" / "precheck" / "bake" / "trace.json"


def seed_failures(p) -> Dict[str, str]:
    """{test: seed detail} of the CURRENT spec's plan-owned tests that fail on the seed the pre-check baked. Empty
    when there is no pre-check of the current plan revision (off, not run yet, or the plan was revised since)."""
    try:
        rep = json.loads((Path(p.root) / "02_spec" / "precheck.json").read_text())
    except (OSError, ValueError):
        return {}
    if rep.get("stage") != "done" or rep.get("ir_revision") != _ir_revision(p) or not seed_trace(p).exists() \
            or not Path(p.spec).exists():
        return {}
    sr = run_spec(p.spec, Trace(seed_trace(p)), builtins=p.builtin_tests())
    cam = bool(getattr(p, "camera_by_coder", False))
    return {x["name"]: str(x.get("detail", "")) for x in sr["results"]
            if x["status"] == "fail" and plan_owned(x["name"], cam)}


def enabled() -> bool:
    return assist.enabled("precheck")


def _seed_only(src: Path, dst: Path, p=None) -> None:
    """A throwaway shot_code with just the plan + the host seed (never the Coder's current work). With ``p`` and
    no seed entry in ``src``: build the seed the Coder will get (lens rows, prior seed) here, not in code_dir."""
    dst.mkdir(parents=True, exist_ok=True)
    entry = src / "make_spec.py"
    if p is not None and not (entry.exists() and SEED_MARKER in entry.read_text()[:4000]):
        _host_seed(p, dst)
        return
    for name in ("ir_plan.json", "control_ir.json"):
        if (src / name).exists():
            shutil.copy2(src / name, dst / name)
    entry = src / "make_spec.py"
    if entry.exists() and SEED_MARKER in entry.read_text()[:4000]:
        shutil.copy2(entry, dst / "make_spec.py")


def _host_seed(p, dst: Path) -> None:
    from ..ir.skeleton import seed
    from ..storyboard import shot_lens

    lens = []
    if assist.enabled("optics") and p.storyboard.exists():
        lens = shot_lens(p.storyboard.read_text(), fps=float(json.loads(p.ir_path.read_text()).get("fps") or 24.0))
    seed(p.ir_path, dst, lens=lens)
    if getattr(p, "hy_motion_enabled", False):
        from ..motion import reference

        import shutil

        reference.sync_code(p)                       # host-owned copies into code_dir, then into the probe dir
        code = Path(p.code_dir)
        if (code / "motion_prior.py").exists():
            shutil.copy2(code / "motion_prior.py", dst / "motion_prior.py")
        if (code / reference.CURVES_DIR).is_dir():
            shutil.copytree(code / reference.CURVES_DIR, dst / reference.CURVES_DIR, dirs_exist_ok=True)
        if reference.seed_start() and reference.load_cards(p):
            e = dst / "make_spec.py"
            e.write_text(reference.seed_entry(p, e.read_text()))


def run(p, renderer, log_path: Optional[Path] = None) -> dict:
    """-> report {ok, stage, spec: {passed, total}, plan_conflicts: [...], coder_owned: [...]}. Never raises."""
    rep: Dict = {"schema": SCHEMA, "ok": False, "stage": "start"}
    try:
        if not (p.spec.exists() and p.ir_path.exists()):
            rep["stage"] = "no spec or plan"
            return rep
        work = Path(p.root) / "logs" / "precheck"
        code = work / "shot_code"
        if code.exists():
            shutil.rmtree(code)
        _seed_only(Path(p.code_dir), code, p)
        if not (code / "make_spec.py").exists():
            rep["stage"] = "no host seed to check"
            return rep
        rep["stage"] = "bake"
        # a backend clears its output dir first: baking into work/ itself deleted the seed code in work/shot_code
        r = renderer.run(code, seed_trace(p).parent, mode="preview", render=False)
        if not r.ok:
            rep.update(stage="seed does not bake", error=(r.error_report or "")[:1000])
            return rep
        tr = Trace(seed_trace(p))
        rep["stage"] = "spec"
        sr = run_spec(p.spec, tr, builtins=p.builtin_tests())
        rep["spec"] = {"passed": sr["passed"], "total": sr.get("total"), "failed": sr["failed"],
                       "errors": sr["errors"]}
        rep["ir_revision"] = _ir_revision(p)
        cam = rep["camera_by_coder"] = bool(getattr(p, "camera_by_coder", False))
        bad = [x for x in sr["results"] if x["status"] != "pass"]
        # a crash inside the test code is the spec author's on any trace; a crash on an id the seed has not built
        # yet (a prop the Coder adds) is not
        bugs = [x for x in bad if x["status"] == "error" and crash_kind(str(x.get("detail", "")), tr) == "test_bug"]
        plan = [x for x in bad if x["status"] == "fail" and plan_owned(x["name"], cam)]
        rep["test_bugs"] = [{"test": x["name"], "detail": str(x.get("detail", ""))[:600]} for x in bugs]
        rep["plan_conflicts"] = [{"test": x["name"], "detail": str(x.get("detail", ""))[:600]} for x in plan]
        rep["coder_owned"] = [x["name"] for x in bad if x not in plan and x not in bugs]
        rep["ok"] = True
        rep["stage"] = "done"
        return rep
    except Exception as e:  # noqa: BLE001 — a pre-check must never stop the production
        rep.update(stage="error", error=f"{type(e).__name__}: {e}"[:1000])
        return rep
    finally:
        try:
            (Path(p.root) / "02_spec").mkdir(parents=True, exist_ok=True)
            (Path(p.root) / "02_spec" / "precheck.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))
        except OSError:
            pass
        if log_path is not None:
            log_path.write_text(json.dumps(rep, ensure_ascii=False, indent=1))


def reason(rep: dict) -> str:
    """The reason handed to the spec author ("" when there is nothing plan-owned or broken to report)."""
    plan, bugs = rep.get("plan_conflicts") or [], rep.get("test_bugs") or []
    if not plan and not bugs:
        return ""
    out = []
    if bugs:
        out.append("PRE-CHECK: these test(s) CRASH inside the test code on the IR seed (an entity that exists, read with "
                   "a wrong joint / key / call) — fix them:\n"
                   + "\n".join(f"- {x['test']}: {x['detail'][:300]}" for x in bugs[:MAX_SHOWN]))
    if not plan:
        return "\n\n".join(out)
    lines = "\n".join(f"- {x['test']}: {x['detail'][:300]}" for x in plan[:MAX_SHOWN])
    out.append(
        "PRE-CHECK against the IR seed (the plan lowered with NO scene code of its own): these "
        f"{len(plan)} test(s) fail on a take that already satisfies the plan, so they measure something the "
        "plan owns (lens, shot boundaries, root path / timing, set placement"
        + ("" if rep.get("camera_by_coder") else ", camera position / aim") + ") and conflict with it:\n"
        f"{lines}\n"
        "For each: if the STORYBOARD really demands it, keep some tolerance that a plan-faithful take can "
        "meet (or mark it as a noted deviation) — do not ask the Coder to move the roots"
        + ("" if rep.get("camera_by_coder") else " or the camera") + ", they are gated to the plan. If it was a "
        "transcription slip, fix the test."
        + (" Use planning-level tolerances: position 0.3 m, time 0.3 s, angle 15 deg, a prop in the hand 0.25 m — "
           "the proxy plans the video, it is not a millimetre match." if assist.enabled("planning_tol") else ""))
    return "\n\n".join(out)
