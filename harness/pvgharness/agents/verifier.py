"""Verifier: (1) storyboard acceptance table → spec_test.py; (2) dailies review = numeric spec
on the engine trace + VLM look at contact sheets → approval or routed issues."""

from __future__ import annotations

import importlib.util
import json
import re
import time
from pathlib import Path
from typing import List, Literal, Optional

from pydantic import BaseModel, Field

from ..checks import Trace
from ..checks.runner import format_report, run_spec
from ..checks.summary import summarize
from ..checks import visibility as vis_mod
from ..sources import bench_gt
from .. import config
from ..llm import LLMBackend, LLMError
from .artist import Dailies
from ..output import review_markdown, review_paths, save_version
from .workspace import Production, WorkspaceTools

PROMPTS = Path(__file__).with_name("prompts")

# A failure no scene change can fix: the board's own numbers contradict each other (the gap between two
# props is smaller than the walk plus the body's half-width; a declared hold tighter than the proxy limbs).
# Kept as its own category so it is not re-routed to the coder every round as if it were disobedience.
INFEASIBLE_SPEC = "infeasible_spec"


class Issue(BaseModel):
    owner: Literal["coder", "director", "verifier"]
    category: str = Field(description="motion | camera | continuity | scene | visual | infeasible_spec")
    shot: Optional[str] = None
    description: str
    evidence: str = ""
    advisory: bool = False      # [checks].authority = "coder": an undisputed L1 test failure - evidence, not a veto


class Review(BaseModel):
    approved: bool
    summary: str
    issues: List[Issue] = Field(default_factory=list)
    notes: List[str] = Field(default_factory=list)


class Reinstate(BaseModel):
    test: str = Field(description="the disputed test's name, as in DISPUTES")
    shot: str = Field(description="the shot whose picture shows the problem, e.g. shot2")
    frames: List[int] = Field(description="contact-sheet frame numbers that show it")
    why: str = Field(description="what the picture shows that makes the Coder's dispute wrong")


class ReviewCoderAuthority(Review):
    """[checks].authority = "coder": the review may reinstate a disputed test, with the frames that show why."""
    reinstate: List[Reinstate] = Field(default_factory=list)


# ----------------------------------------------------------------------------- helpers


# actor body points / joints accepted by Trace.point (keep in sync with checks/trace.py + render kits)
BODY_POINTS = {"", "center", "hips", "root", "feet", "head", "top", "spine", "chest", "neck",
               "shoulder.L", "shoulder.R", "elbow.L", "elbow.R", "wrist.L", "wrist.R",
               "hip.L", "hip.R", "knee.L", "knee.R", "ankle.L", "ankle.R"}


def gt_layout_block(source: dict) -> str:
    """The bench's per-shot standing order as a spec-writing instruction — so the constraint does not
    depend on the Director remembering it.

    rally's spec asserted it by hand ("screen x order A4 < A2 < A1 < A3") and passed; plaza's never wrote
    it and shipped a subject 0.34 m on the wrong side. The harness also checks it as a built-in; this
    block makes the LLM-written spec carry it too, in the same pairwise screen-x style."""
    gt = bench_gt(source or {})
    layouts = [l for l in (gt.get("layout") or []) if isinstance(l, dict) and l]
    if not layouts:
        return ""
    lines = ["", "STANDING ORDER (from the bench, per shot in story order — write one "
             "`test_continuity_shot<k>_order` per shot, in this style):",
             "    def test_continuity_shot1_order(tr):",
             "        t0, t1 = tr.shot_span('shot1'); t = (t0 + t1) / 2",
             "        xs = [tr.screen(<shot camera>, a, t)[0] for a in ('A4', 'A2', 'A1', 'A3')]",
             "        assert all(xs[i] < xs[i+1] for i in range(3)), f'screen x {xs}'",
             "(the camera is the shot's; the time is the shot's midpoint frame — an ordinal relation is what "
             "one camera sees at one frame). Relations to enforce:"]
    for k, lay in enumerate(layouts, 1):
        lines.append(f"- shot{k}: " + "; ".join(f"{s} {rel.replace('_', ' ')}" for s, rel in lay.items()))
    lines.append("Skip a shot only when the board says its subjects are off screen at that moment, and say "
                 "so in the test's docstring.")
    return "\n".join(lines)


def lint_targets(src: str, actor_ids) -> list:
    """Flag "<actor>.<part>" target strings whose part is not a valid body point/joint."""
    bad = []
    for m in re.finditer(r"""["']([A-Za-z][\w-]*)\.([\w.]+)["']""", src):
        actor, part = m.group(1), m.group(2)
        if actor in actor_ids and part not in BODY_POINTS:
            bad.append(f"{actor}.{part}")
    return sorted(set(bad))


def _actor_ids(storyboard: str) -> set:
    """Actor ids from the storyboard's Cast table (first column)."""
    m = re.search(r"##\s*Cast(.*?)(\n##\s|\Z)", storyboard, re.S)
    ids = set()
    for line in (m.group(1) if m else "").splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) > 1 and cells[0] and not set(cells[0]) <= set("-: ") and cells[0].lower() != "id":
            ids.add(cells[0])
    return ids


def _signature_errors(mod, tests) -> list:
    """Every test is called as test_x(tr): exactly one required positional parameter."""
    import inspect

    out = []
    for n in tests:
        try:
            ps = [p for p in inspect.signature(getattr(mod, n)).parameters.values()
                  if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD, p.VAR_POSITIONAL)]
        except (TypeError, ValueError):
            continue
        need = [p for p in ps if p.default is p.empty and p.kind != p.VAR_POSITIONAL]
        if not ps or len(need) > 1:
            out.append(f"{n}{inspect.signature(getattr(mod, n))}: a test takes exactly one argument, the trace: "
                       f"def {n}(tr):")
    return out


def _undefined_names(mod, tests) -> list:
    """Global names a test (or a helper / lambda / comprehension inside it) reads that the module never defines
    (a missing `import math`) - they would only fail when that line runs."""
    import builtins
    import dis
    import types

    known = set(vars(mod)) | set(dir(builtins))
    seen, out = set(), []

    def walk(code, test):
        for ins in dis.get_instructions(code):
            if ins.opname == "LOAD_GLOBAL" and isinstance(ins.argval, str):
                if ins.argval not in known and (test, ins.argval) not in seen:
                    seen.add((test, ins.argval))
                    out.append(f"{test}: name '{ins.argval}' is not defined (import it or define it)")
        for c in code.co_consts:
            if isinstance(c, types.CodeType):
                walk(c, test)

    helpers = {n: f for n, f in vars(mod).items() if isinstance(f, types.FunctionType)
               and getattr(f, "__module__", None) == mod.__name__}
    for n in tests:
        f = getattr(mod, n)
        if isinstance(f, types.FunctionType):
            walk(f.__code__, n)
    for n, f in helpers.items():
        if n not in tests:
            walk(f.__code__, n)
    return out


def _trial_run(prod: Production, tests: set) -> list:
    """Run the spec on the latest rendered trace (if any): a test that CRASHES (not one that fails - the take
    may really be wrong) is a test bug: wrong entity / joint / key names, wrong types."""
    traces = sorted((d / "trace.json" for d in (prod.root / "04_dailies").glob("r*")
                     if d.name[1:].isdigit() and (d / "trace.json").exists()),
                    key=lambda f: int(f.parent.name[1:]))
    if not traces:
        return []
    try:
        rep = run_spec(prod.spec, traces[-1])
    except Exception as e:  # noqa: BLE001 — the trial is advisory
        return [f"trial run on {traces[-1].parent.name} crashed: {type(e).__name__}: {e}"[:400]]
    return [f"{r['name']} crashes on the {traces[-1].parent.name} trace: {r['detail']}"[:500]
            for r in rep.get("results", []) if r.get("status") == "error" and r.get("name") in tests]


def validate_spec_file(prod: Production) -> str:
    """Import spec_test.py and list its tests (catches syntax/import errors and bad names)."""
    if not prod.spec.exists():
        return "ERROR: spec_test.py does not exist yet"
    try:
        spec = importlib.util.spec_from_file_location("pvg_spec_check", prod.spec)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    except Exception as e:  # noqa: BLE001
        return f"ERROR importing spec_test.py: {type(e).__name__}: {e}"
    tests = [n for n, f in vars(mod).items() if n.startswith("test_") and callable(f)]
    bad = [n for n in tests if n.split("_")[1] not in ("motion", "camera", "continuity", "scene")]
    errors = _signature_errors(mod, tests) + _undefined_names(mod, tests)
    if errors:
        return ("ERROR: spec_test.py has test bugs (fix them before finishing):\n- " + "\n- ".join(errors[:30])
                + ("\n(every test is called as test_x(tr) with the trace; names it uses must be imported or "
                   "defined in the file)"))
    msg = f"OK: {len(tests)} tests: " + ", ".join(tests)
    crashes = _trial_run(prod, set(tests))
    if crashes:
        msg += ("\nWARNING: tests that CRASH on the latest take's trace (a failing assertion would be fine; a crash "
                "is not). A wrong joint / entity / key name, a wrong type or a missing import is your bug - fix "
                "it; an entity the take simply has not built yet is not - keep the test:\n- "
                + "\n- ".join(crashes[:20]))
    if bad:
        msg += f"\nWARNING: bad category in {bad} (use test_<motion|camera|continuity|scene>_…)"
    wrong = lint_targets(prod.spec.read_text(), _actor_ids(prod.read(prod.storyboard)))
    if wrong:
        msg += (f"\nERROR: invalid actor point names {wrong}. Valid parts after '<actor>.': "
                + ", ".join(sorted(p for p in BODY_POINTS if p)) + " (joints use .L/.R suffix).")
    return msg


def _auto_issues(rep: dict, disputed: Optional[dict] = None, reinstated: Optional[dict] = None,
                 spec_names: Optional[set] = None) -> List[Issue]:
    disputed = disputed or {}
    if "l0_passed" in rep and not rep.get("load_error"):
        return _auto_issues_tiered(rep, disputed, reinstated or {}, spec_names)
    if rep.get("load_error"):
        return [Issue(owner="verifier", category="scene", description="spec_test.py failed to load",
                      evidence=rep["load_error"][:1500])]
    out = []
    for r in rep["results"]:
        if r["status"] != "pass" and r["name"] in disputed:
            out.append(Issue(owner="verifier", category=r["category"],
                             description=f"{r['name']} disputed by the Coder as a wrong test",
                             evidence=f"Coder: {disputed[r['name']]} | test output: {r['detail']}"))
        elif r["status"] == "fail":
            out.append(Issue(owner="coder", category=r["category"], description=f"{r['name']} failed",
                             evidence=r["detail"]))
        elif r["status"] == "error":
            out.append(Issue(owner="verifier", category=r["category"],
                             description=f"{r['name']} crashed (test bug or missing entity)", evidence=r["detail"]))
    return out


_AUTH_SPEC_NOTE = """
CHECK AUTHORITY ([checks].authority = "coder"): your tests are L1 - MEASUREMENTS the Coder and the review are judged
with, not the judge. They do not veto a take: the Coder may dispute one with evidence and it then counts as passed
until a review reinstates it with the frames that show the problem. So write tests that MEASURE what the storyboard
declares (each docstring: what it protects in the picture), never a camera position / look-at tolerance, and never a
test whose only meaning is a number the picture cannot show.
"""

AUTHORITY_REVIEW_NOTE = """
CHECK AUTHORITY ([checks].authority = "coder"): the Coder decides how the take is made; YOU decide from the picture
whether it reads right; code only vetoes a broken take.
- L0 failures (wrong length, camera inside the set / under the floor, a jump inside a shot, a body under the floor /
  teleporting / bent backwards, missing lens / world-state record) veto - they are already coder issues.
- L1 failures (shot size / angle / subjects-in-frame numbers, continuity, contact, prior, every spec_test.py test)
  are MEASUREMENTS: evidence for your judgement, not a veto. If the picture shows the problem the number points at,
  raise it as your own issue with the shot and frames; if the picture reads right, approve.
- DISPUTES: the Coder disputed these tests with evidence; they count as passed. To overturn one, add it to
  "reinstate" with the shot, the contact-sheet frame numbers and what the picture shows - "the test fails" is not a
  reason. Leaving it out upholds the dispute. Naming a disputed test in an issue does NOT overturn it (such an
  issue is recorded as advisory): use "reinstate".
- Subject-visibility numbers (label pass) are measurements too: if the picture shows the subject hidden, raise it
  as your own issue with the shot."""


PLAN_ADVICE_NOTE = (
    "\nTHE CONTROL PLAN IS A SUGGESTION ([ir].plan_role = advice): the Coder may move / re-time / re-face people, "
    "lift a jump off the ground or re-route a prop where the picture reads better. Judge the PICTURE against the "
    "brief and the storyboard; a difference from the plan is never by itself an issue (the Coder's summary says "
    "what it changed and why). Raise an issue only when what you SEE contradicts the brief / storyboard.")


EXTRAS_REVIEW_NOTE = (
    "\nDETAIL GOES TO THE STORY ([motion_prior_v2].simplify_extras): narrative characters - the protagonists and "
    "whoever directly engages them - are judged in full. Minor side characters and extras that stay small on screen "
    "(far away, at the frame edge, in a crowd) only need the right place, size, silhouette, main colours and normal "
    "motion (no frozen / floating / sliding body): never raise an issue for their missing costume, face, prop or "
    "limb detail.")


STORYBOARD_ADVICE_REVIEW_NOTE = (
    "\nTHE STORYBOARD IS A SUGGESTION ([storyboard].role = advice): the BRIEF is the contract. The Coder may leave a Shot "
    "list declaration (size, angle, side, focal, composition, move) or an Acceptance number when the board does not "
    "work, and logs each deviation in STORYBOARD DEVIATIONS below. Judge the picture against the BRIEF and the shot's "
    "purpose: a logged deviation that keeps what the brief asks for is not an issue - never ask to go back to the "
    "board's number for its own sake. Raise an issue (coder) when a deviation loses or contradicts what the brief asks "
    "for, or when the picture leaves the board without a logged reason and reads worse for it (name the shot and the "
    "declaration). A shot that cannot hold the board is the Coder's to solve by deviating, not the Director's.")
# camera review paragraphs that lock the board's focal / angle / size, rewritten under [storyboard].role = advice
_STORYBOARD_REVIEW = (
    ("The\n  focal length is locked; any other camera fix is allowed - dolly in / out, raise / lower, truck, move to "
     "another\n  position, re-aim - as long as the declarations hold.",
     "Any\n  camera fix is allowed - dolly in / out, raise / lower, truck, move to another position, re-aim, another "
     "focal -\n  as long as the declarations hold or the Coder logged why one is left (STORYBOARD DEVIATIONS)."),
    ("  If no camera can satisfy the declarations together (arithmetic), route it to \"director\" as infeasible_spec.",
     "  If no camera can satisfy the declarations together, the Coder gives one up and logs it: ask the coder for that,\n"
     "  naming the declaration the brief needs least - \"director\" only when the BRIEF itself cannot be shot."),
)
_PINNED_STORYBOARD_REVIEW = (
    "The storyboard's focal lengths,\n  camera angle and shot size are the starting design: ask first for staging or "
    "a camera position / distance\n  that delivers the shot; another focal / angle / size is fine when the Coder "
    "logged why (STORYBOARD DEVIATIONS)\n  and the picture still serves the brief.")


def storyboard_review_rules(text: str) -> str:
    for a, b in _STORYBOARD_REVIEW:
        text = text.replace(a, b)
    return text


def storyboard_deviations(p) -> str:
    """The Coder's STORYBOARD DEVIATIONS block for the review (shot_code/STORYBOARD_DEVIATIONS.md)."""
    from .coder import DEVIATIONS_FILE

    try:
        text = (p.code_dir / DEVIATIONS_FILE).read_text().strip()
    except OSError:
        text = ""
    return f"\nSTORYBOARD DEVIATIONS (shot_code/{DEVIATIONS_FILE}, the Coder's):\n" + (text[:3000] or "(none logged)")


# [coder].white_model: the review judges a white-grey clay proxy - shapes, not looks (default prompt unchanged)
_WHITE_MODEL_REVIEW = (
    ("recognisable by its colour / build,", "recognisable by its build / height / silhouette,"),
    ("Characters are recognised by colour, build, hair and a signature piece or two",
     "Characters are recognised by build and height (a hair shape or signature piece is optional)"),
    ("silhouette, main colours and normal", "silhouette and normal"),                  # EXTRAS_REVIEW_NOTE
)
WHITE_MODEL_REVIEW_NOTE = (
    "\nWHITE MODEL TAKE ([coder].white_model; overrides every colour / look criterion above and in the notes): the "
    "proxy is deliberately a plain white-grey clay model - the downstream video model takes colours, materials, "
    "costumes, faces and the lighting from the prompt and the reference pictures. Never raise an issue (and never ask "
    "for a spec test) about colours, materials, textures, lighting mood, costume / face / decor detail, or people "
    "being the same grey. Judge identity by build, height and place. " + "Height and build should follow the Cast table / brief / references and stay the same across shots: a clearly "
    "wrong one (a child as tall as an adult, the brief's heavy brute as slim as the rest, a person changing size "
    "between shots) is a \"coder\" issue; small differences go in notes. " + "A silhouette piece (hair shape, cape) is optional - "
    "never ask for one. A held prop is optional too, except one the story needs (used in an action or triggering the "
    "plot): that one must be modelled and in the hand - missing, it is a blocking \"coder\" issue; a merely decorative "
    "held item may be absent. Judge "
    "the set and props by shape, size and placement against the reference pictures. Everything else (composition, "
    "poses, motion, props in hands, occlusion, continuity, cameras) is judged as usual. A proxy still painted in "
    "colours goes in notes, not issues.")


# [coder].white_model_tint: the white model with one pale body tint per subject
_TINT_MODEL_REVIEW = (
    ("recognisable by its colour / build,", "recognisable by its body tint / build / silhouette,"),
    ("Characters are recognised by colour, build, hair and a signature piece or two",
     "Characters are recognised by their one pale body tint, build and height (a hair shape or signature piece is "
     "optional)"),
    ("silhouette, main colours and normal", "silhouette, the shared tint of their type and normal"),   # EXTRAS note
)
TINT_MODEL_REVIEW_NOTE = (
    "\nTINTED WHITE MODEL TAKE ([coder].white_model_tint; overrides every colour / look criterion above and in the "
    "notes): the proxy is deliberately a white-grey clay model in which each SUBJECT (person, animal, creature, a "
    "vehicle the story follows) carries ONE pale colour over its whole body; props, set, effects and ground stay "
    "grey. The downstream video model takes every other colour, material, costume, face and the lighting from the "
    "prompt and the reference pictures.\n"
    "- Blocking \"coder\" issues: two MAIN characters (or two different kinds of subject) in the same or a hardly "
    "distinguishable tint; a subject whose tint contradicts the colour the BRIEF names for it (the brief says a red "
    "coat, the body is pale blue) - cite the brief's words; a subject left untinted grey.\n"
    "- Notes only, never issues: a tint not pale enough, a hue a little off the reference picture, a subject showing "
    "two colours or colour detail (clothing / pattern), props or set that are tinted.\n"
    "- Expected, never an issue (and never a spec test): repeated or marginal subjects of one kind (soldiers, a "
    "crowd, extras, a flock) sharing one tint; grey props, set and ground; no costume / face / material / lighting "
    "detail; no silhouette piece (hair shape, cape) - it is optional, never ask for one. Judge identity by tint, build, "
    "height and place. " + "Height and build should follow the Cast table / brief / references and stay the same across shots: a clearly "
    "wrong one (a child as tall as an adult, the brief's heavy brute as slim as the rest, a person changing size "
    "between shots) is a \"coder\" issue; small differences go in notes. " + "A held prop is optional too, except one the story needs (used in an action or triggering the "
    "plot): that one must be modelled and in the hand - missing, it is a blocking \"coder\" issue; a merely decorative "
    "held item may be absent. Judge "
    "everything else (composition, poses, motion, props in hands, occlusion, continuity, cameras) as usual.")


# [coder].primitive_props (experiment): objects are deliberately basic primitives (default prompts unchanged)
PRIMITIVE_REVIEW_NOTE = (
    "\nPRIMITIVE OBJECTS TAKE ([coder].primitive_props): every object that is not a subject (furniture, props, held "
    "objects, set pieces, buildings) is deliberately ONE basic primitive (a box cabinet / sofa / bed, a cylinder lamp "
    "/ cup, a sphere fish tank), a few more only where the story uses its shape (a chair = seat + back, a table someone "
    "sits at = top + sides), and the structural masses of an object whose specific, complex structure the brief / storyboard "
    "/ a reference picture prescribes (a gate's two towers and arch, a multi-level stage), one primitive per mass. "
    "Never raise an issue (and never ask for a spec test) about a common object's crude shape, missing detail or its "
    "likeness to the real object or the reference picture beyond size, proportion and placement. Judge objects by "
    "presence, size, position, contact (in the hand, on the table), occlusion and motion as usual. Blocking only: a "
    "story-critical object missing, at the wrong size / place, a used function that the shape breaks (no open space "
    "under a table someone hides under, no seat where someone sits), or a prescribed structure whose named masses are "
    "missing. An object still built in detail goes in notes, not issues.")
PRIMITIVE_SPEC_NOTE = (
    "\n- PRIMITIVE OBJECTS ([coder].primitive_props): the Coder builds every object as one (at most 3) basic primitive. "
    "Never test an object's sub-parts, their names or count; test the whole entity (position, size, motion, attach, "
    "contact) - except a part the control plan itself names (an attach / grip target, a door leaf that turns).\n")


def white_model_review_rules(text: str, tint: bool = False) -> str:
    for a, b in (_TINT_MODEL_REVIEW if tint else _WHITE_MODEL_REVIEW):
        text = text.replace(a, b)
    return text


def _simplify_extras() -> bool:
    from .coder import simplify_extras

    return simplify_extras()


def _plan_advice() -> bool:
    from .. import config

    return config.plan_advice()


def _spec_simple_note(p) -> str:
    """The SIMPLE PROXY note for the spec author when the host already wrote the sidecar (no joint tests there)."""
    try:
        from ..motion import simple

        doc = simple.load(p.code_dir)
    except (OSError, ValueError):
        return ""
    note = simple.agent_note(doc, "verifier", _duration(p))
    return "\n\n" + note if note else ""


def _duration(p):
    try:
        return float(json.loads((p.ir_dir / "control_ir.json").read_text())["world_duration"])
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def auth_blocks(rep: dict, disputed: dict) -> str:
    l1 = [r for r in rep.get("results") or [] if r["status"] != "pass" and r.get("tier") == 1
          and r["name"] not in disputed]
    dis = [r for r in rep.get("results") or [] if r["status"] != "pass" and r["name"] in disputed]
    out = ["\nMEASUREMENTS (L1, evidence not veto):"] + [f"- {r['name']}: {str(r['detail'])[:400]}" for r in l1] \
        if l1 else ["\nMEASUREMENTS (L1): none failing."]
    out += (["DISPUTES (count as passed unless you reinstate one with frames):"]
            + [f"- {r['name']}: Coder: {disputed[r['name']]} | test output: {str(r['detail'])[:300]}" for r in dis]
            if dis else ["DISPUTES: none."])
    return "\n".join(out)


def _auto_issues_tiered(rep: dict, disputed: dict, reinstated: dict, spec_names: Optional[set]) -> List[Issue]:
    """[checks].authority = "coder": L0 failures -> blocking coder issues; L1 failures -> advisory coder issues,
    blocking only when the Verifier reinstated a dispute; disputed L1 tests -> no take issue (a disputed test of
    spec_test.py still goes to the Verifier to fix, non-blocking); crashed tests -> the Verifier's (non-blocking)."""
    out = []
    for r in rep["results"]:
        name, tier = r["name"], r.get("tier", 1)
        if r["status"] == "pass":
            continue
        if r["status"] == "error" and tier == 1:
            out.append(Issue(owner="verifier", category=r["category"],
                             description=f"{name} crashed (test bug or missing entity)", evidence=r["detail"]))
            continue
        if tier == 1 and name in disputed:
            if spec_names is None or name in spec_names:
                out.append(Issue(owner="verifier", category=r["category"],
                                 description=f"{name} disputed by the Coder as a wrong test",
                                 evidence=f"Coder: {disputed[name]} | test output: {r['detail']}"))
            continue
        if tier == 1 and name in reinstated:
            v = reinstated[name]
            out.append(Issue(owner="coder", category=r["category"], shot=v.get("shot"),
                             description=f"{name} failed (dispute reinstated by the Verifier)",
                             evidence=f"Verifier, {v.get('shot')} frames {v.get('frames')}: {v.get('why')} | "
                                      f"test output: {r['detail']}"))
            continue
        out.append(Issue(owner="coder", category=r["category"],
                         description=f"{name} failed" + (" (L0: the take is broken)" if tier == 0 else ""),
                         evidence=r["detail"], advisory=tier == 1))
    return out


# ----------------------------------------------------------------------------- role


class Verifier:
    role = "verifier"
    quota_hit: Optional[str] = None
    SPEC_SYSTEM = (PROMPTS / "verifier_spec.md").read_text().replace(
        "{CHECKS_API}", (PROMPTS / "checks_api.md").read_text())
    REVIEW_SYSTEM = (PROMPTS / "verifier_review.md").read_text()

    # [assist].planning_tol: planning-level tolerances -- the proxy plans the video, it is not a millimetre match,
    # and a spec written at hand-solved IK precision makes the Coder burn rounds on centimetres.
    PLANNING_TOL = """
- TOLERANCES: this take is a PLANNING proxy for a video model, not a final render. Where the storyboard does
  not give a tighter number, use planning-level tolerances: a position 0.3 m, a time 0.3 s, an angle 15 deg,
  "the prop is in the hand" 0.25 m, a joint's flexion only when it reads as broken (> 10 deg the wrong way).
  Tighter (centimetres) only when the storyboard itself states the number, and then say why in the docstring.
- The camera position / aim / lens, the shot boundaries, every person's root path and the object paths are
  IR-OWNED: the take is gated to the plan, so a test that asks for anything else can never pass. If the
  storyboard and the plan disagree there, keep the plan and record the deviation in the docstring.
"""

    # [ir].camera_owner = "coder": the shot contract (checks/shot_contract.py) is added to every run as builtins,
    # and a hand-written duplicate measures with a cruder ruler (all-joints-in-frame on a declared close-up).
    CODER_CAMERA = """
- THE CODER OWNS THE CAMERA in this take (this overrides "camera ... IR-OWNED" above), and the harness already adds the SHOT CONTRACT to every run: every
  shot's must-show people on screen and the focus subject's head in frame (size-aware: a close-up needs the
  head, not the body), shot size within one class of the Shot list, high/low/level angle and front/side/back
  azimuth, camera clear of set geometry and below-ground, no one-frame camera jump inside a shot. Do NOT write
  tests for any of these (no per-shot "subject in frame", shot size, angle, camera-clear or smoothness tests);
  test only what the Shot list states beyond them (a framing at a specific moment, an orbit / pan amount, a
  subject's screen position, a camera relative to an actor). The Shot list's camera coordinates are a seed the
  Coder may leave: never test the camera position / look-at against them.
"""

    # [ir].camera_owner = "coder", review side: the pinned-camera paragraph of verifier_review.md is swapped for
    # CODER_CAMERA_REVIEW so the review judges the contract the Coder was given (coder.CAMERAS_YOURS): board camera
    # coordinates are a seed, the Shot list's declarations are the contract (batch 2026-10-29: 19/37 VLM camera issues
    # asked to move the camera back to board coordinates the Coder had measured to be wrong)
    _PINNED_CAMERA_REVIEW = "The storyboard's focal lengths\n  are locked: ask for a different camera position / distance to fix a framing, never for another focal.\n  The storyboard's camera ANGLE (eye-level / high / low, its tilt and camera height) and SHOT SIZE are locked\n  too. When a subject is occluded or unreadable, fix the STAGING first — move / turn / re-pose the people or\n  move the occluding prop (e.g. the person stands in this shot and sits after the cut) — or slide the camera\n  sideways (truck) at the same height and subject distance. Never ask to raise / lower the camera, tilt it, or\n  change the size (wrong: turning an eye-level wide shot into an 18° high angle so a seated actor shows).\n  If only an angle change can work, route it to \"director\"."
    CODER_CAMERA_REVIEW = """THE CODER OWNS THE CAMERA in this take.
  The Shot list's camera position / look-at / start coordinates are only a SEED: never ask to move the camera back to
  them, never cite them as the criterion, never ask for a camera-position / look-at coordinate test. Judge the
  DECLARATIONS: shot size, angle (eye-level / high / low), azimuth side (front / side / back of the subject), who
  must be on screen, subject screen placement, headroom, the declared move (static / push / orbit / pan). The
  focal length is locked; any other camera fix is allowed - dolly in / out, raise / lower, truck, move to another
  position, re-aim - as long as the declarations hold. Say WHAT is wrong in the frame (with shot / frame) and the
  declared target, e.g. "shot4 f107-117: grass_fg covers the cat's head; declared MS front-left of the cat", and
  leave the coordinates to the coder. If the coder's notes explain why it left the board position (a measured
  azimuth / clearance conflict) and you disagree, rebut with the frame or the number, not with the board.
  If no camera can satisfy the declarations together (arithmetic), route it to "director" as infeasible_spec."""

    def __init__(self, llm: Optional[LLMBackend], prod: Production, visual_review: bool = True, naming: str = ""):
        """llm=None: numeric-only verification (spec must already exist, no VLM review).
        naming: how shot / camera / actor names appear in the trace for this production's entry."""
        self.llm, self.prod = llm, prod
        self.naming = naming
        self.visual_review = visual_review and llm is not None and config.verifier_enabled()
        self.workspace = WorkspaceTools(prod.root, writable=["spec_test.py"], view=prod.agent_view())
        self.last_visual: Optional[Review] = None
        self.quota_hit: Optional[str] = None    # the visual review hit the LLM quota (the producer pauses)

    # ------------------------------------------------------------------ spec
    def validate_spec(self) -> str:
        """Import spec_test.py and list its tests (catches syntax/import errors and bad names)."""
        return validate_spec_file(self.prod)

    def write_spec(self, reason: str = "") -> str:
        p, t0 = self.prod, time.time()
        if not config.verifier_enabled():       # [verifier].enabled = false: stub spec, built-in tests only
            if not p.spec.exists():
                p.spec.parent.mkdir(parents=True, exist_ok=True)
                p.spec.write_text('"""[verifier].enabled = false (PVG_VERIFIER=0): no acceptance tests; '
                                  'only the harness built-in tests run."""\n')
            p.spec_version = p.storyboard_version
            p.log("verifier", "spec skipped (verifier off)", started=t0, reason=reason[:300] or None)
            return "verifier off: spec stub"
        if self.llm is None:
            raise RuntimeError("Verifier has no LLM backend: cannot write spec_test.py")
        msg = ("Read storyboard.md and write spec_test.py." if not p.spec.exists() else
               f"Update spec_test.py. Reason: {reason or 'the storyboard was revised'} — re-read storyboard.md.")
        msg += gt_layout_block(p.source)        # the standing order the board must not forget to hold
        session = p.session("verifier_spec")
        from .. import assist

        from ..checks import authority as _auth

        system = self.SPEC_SYSTEM + (self.PLANNING_TOL if assist.enabled("planning_tol") else "") \
            + (_AUTH_SPEC_NOTE if _auth.coder_mode() else "") \
            + (self.CODER_CAMERA if p.camera_by_coder else "") + ("\n\n" + self.naming if self.naming else "") \
            + _spec_simple_note(p) + (PRIMITIVE_SPEC_NOTE if config.primitive_props() else "")
        try:
            out = self.llm.run_agent(system, msg, self.workspace.tools() + [self.validate_spec],
                                     session=session, max_steps=15, timeout=p.budget_for(keep=p.reserve, floor=30))
        except LLMError as exc:
            # Match provider-specific step-limit messages.
            msg = str(exc).lower()
            if not any(k in msg for k in ("step budget", "max turns", "max_turns")):
                raise
            # The agent often wrote spec_test.py before its tool loop ran out of steps. Keep that
            # on-disk spec instead of throwing the whole round away; only repair if it is unusable.
            kept = validate_spec_file(p)
            if kept.startswith("OK:") and "\nERROR:" not in kept:
                p.log("verifier", "spec step budget hit; kept on-disk spec",
                      report=kept[:1500], reason=reason[:300] or None)
                out = f"[step budget hit; kept on-disk spec] {kept[:300]}"
            else:
                p.log("verifier", "spec step budget hit with invalid spec; short repair",
                      report=kept[:1500])
                out = self.llm.run_agent(
                    system, "Your previous turn hit the step budget and spec_test.py is invalid:\n"
                    + kept[:6000] + "\nFix it with as few tool calls as possible, then stop.",
                    self.workspace.tools() + [self.validate_spec], session=session, max_steps=6,
                    timeout=p.budget_for(keep=p.reserve, floor=30))
                if not validate_spec_file(p).startswith("OK:"):
                    raise
        check = validate_spec_file(p)
        if check.startswith("ERROR") or "\nWARNING: tests that CRASH" in check:
            # one follow-up in the same session: the author fixes what the harness measured (or keeps a test
            # whose crash is only a not-yet-built entity, as the warning says)
            p.log("verifier", "spec check found test bugs", report=check[:1500])
            out += "\n" + self.llm.run_agent(
                system, "validate_spec() on the file you wrote reports:\n" + check[:6000]
                + "\nFix every ERROR; for each crash WARNING decide as it says. Then validate_spec() once more.",
                self.workspace.tools() + [self.validate_spec], session=session, max_steps=8,
                timeout=p.budget_for(keep=p.reserve, floor=30))
        p.spec_version = p.storyboard_version   # storyboard version this spec was derived from
        p.spec_revision += 1
        save_version(p.spec, p.spec_dir, p.spec_revision, ".py",
                     f"storyboard v{p.storyboard_version}\n\n{reason}" if reason else "", ".reason.md")
        p.log("verifier", "spec written", started=t0, version=p.spec_version, revision=p.spec_revision,
              summary=out[:1000], model=self.llm.model_used, session_id=session.get("session_id"),
              llm_tag=f"verifier_spec_v{p.spec_revision}")
        return out

    # ------------------------------------------------------------------ dailies review
    def review_system(self) -> str:
        text = self._review_system()
        return white_model_review_rules(text, config.white_model_tint()) if config.white_model() else text

    def _review_system(self) -> str:
        advice = config.storyboard_advice()
        if not self.prod.camera_by_coder:
            return self.REVIEW_SYSTEM.replace(self._PINNED_CAMERA_REVIEW, _PINNED_STORYBOARD_REVIEW) if advice \
                else self.REVIEW_SYSTEM
        cam = storyboard_review_rules(self.CODER_CAMERA_REVIEW) if advice else self.CODER_CAMERA_REVIEW
        if self._PINNED_CAMERA_REVIEW not in self.REVIEW_SYSTEM:   # prompt edited: still override, loudly
            return self.REVIEW_SYSTEM + "\n\nCAMERA (overrides any camera-locked rule above): " + cam
        return self.REVIEW_SYSTEM.replace(self._PINNED_CAMERA_REVIEW, cam)

    def review(self, d: Dailies, reuse_visual: Optional[Review] = None) -> dict:
        """reuse_visual: a visual verdict for these same dailies from an earlier pass (spec-only re-check)."""
        p, t0 = self.prod, time.time()
        tr = Trace(d.trace)
        rep = run_spec(p.spec, tr, builtins=p.builtin_tests())
        from ..checks import authority as auth

        coder_auth = auth.coder_mode()
        disputed = auth.in_force(p)
        reinst = auth.reinstated_map(p)
        spec_names = set(auth.spec_tests(p)) if coder_auth else None
        spec_txt = format_report(rep, disputed=disputed, reinstated=reinst)
        auto = _auto_issues(rep, disputed, reinst, spec_names)
        sb = p.read(p.storyboard)
        aux = Path(d.out_dir) / "aux"
        try:                                     # occlusion: label pass pixels per required subject and shot
            vis = vis_mod.subject_visibility(tr, aux)      # + swarms, so an actor-less scene is not an empty set
        except Exception as e:  # noqa: BLE001 — a measurement bug must not block the review
            vis = {}
            visibility_error = f"{type(e).__name__}: {e}"
        else:
            visibility_error = None
        try:                                     # effects hiding people: label pass, effect pixels in front
            fx_occ = vis_mod.format_fx_occlusion(vis_mod.fx_occlusion(tr, aux))
        except Exception as e:  # noqa: BLE001
            fx_occ = f"effects in front of people: measurement failed ({type(e).__name__}: {e})"
        required = vis_mod.required_subjects(sb, tr.shots, tr.actors, extras=list(tr.swarms)) if vis else {}
        if vis and p.camera_by_coder:   # + must-show people named by cast name ("Xia, door, Li"), as the shot contract reads them
            try:
                from ..checks.shot_contract import declarations

                for decl in declarations(sb, tr):
                    row = required.setdefault(decl.shot, [])
                    row += [a for a, k in decl.must.items() if k == "full" and a not in row]
            except Exception:  # noqa: BLE001 — the id-only map above still applies
                pass
        # coder authority: a label-pass measurement is L1 evidence, not a veto - the picture decides
        vis_issues = [Issue(**i, advisory=coder_auth)
                      for i in vis_mod.visibility_issues(vis, required, camera_free=p.camera_by_coder)] if vis else []
        amend_txt = ""
        if p.ir_enabled and (p.ir_dir / "coder_amendments.json").exists():
            from ..ir import amend

            amend_txt = amend.summary(p)
        from .. import worldstate as _wsm

        ws_txt = _wsm.deviation_report(p, disputed)
        from ..motion import simple as _simple

        simple_note = _simple.agent_note(tr.meta.get("simple_proxy"), "verifier")
        rv: Optional[Review] = reuse_visual
        review_session: dict = {}
        visual_note = "reused" if reuse_visual is not None else ""
        if rv is None and self.visual_review:
            see = config.vision_enabled() and self.llm.supports_images
            refs = p.image_paths_small(1024) if (see and p.images) else []
            prompt = "\n".join([
                "STORYBOARD:\n" + sb,
                "\nAUTOMATIC SPEC REPORT (engine trace):\n" + spec_txt,
                *(["\n" + vis_mod.format_visibility(vis)] if vis else []),
                *(["\n" + fx_occ] if fx_occ else []),
                *([("\nAUTOMATIC VISIBILITY MEASUREMENTS (routed to the coder as advisory - raise your own issue if "
                    "the picture shows the subject hidden):\n" if coder_auth
                    else "\nAUTOMATIC VISIBILITY ISSUES (already routed to the coder):\n")
                   + "\n".join(f"- [{i.shot}] {i.description}" for i in vis_issues)] if vis_issues else []),
                *([f"\n{amend_txt}\n(The take follows the amended plan: judge it against the storyboard, and "
                   "name an amendment the storyboard does not support.)"] if amend_txt else []),
                *([PLAN_ADVICE_NOTE] if _plan_advice() else []),
                *([STORYBOARD_ADVICE_REVIEW_NOTE, storyboard_deviations(p)] if config.storyboard_advice() else []),
                *([f"\n{ws_txt}\n(Judge each world-state difference against the BRIEF, not the storyboard's table: "
                   "a change that keeps what the brief asks for is fine; one that loses or contradicts it is a "
                   + ("dispute to reinstate - its test_scene_world_state_follows_storyboard__* test, with the shot "
                      "and frames that show it" if coder_auth else "coder issue naming that test")
                   + ". An item the storyboard has invalid is the Director's, never a coder issue.)"] if ws_txt else []),
                *(["\n" + simple_note] if simple_note else []),
                *([white_model_review_rules(EXTRAS_REVIEW_NOTE, config.white_model_tint()) if config.white_model()
                   else EXTRAS_REVIEW_NOTE] if _simplify_extras() else []),
                *([TINT_MODEL_REVIEW_NOTE if config.white_model_tint() else WHITE_MODEL_REVIEW_NOTE]
                  if config.white_model() else []),
                *([PRIMITIVE_REVIEW_NOTE] if config.primitive_props() else []),
                "\nTRACE SUMMARY:\n" + summarize(tr),
                "\nContact sheets attached, one per shot: " + ", ".join(d.sheets),
                *([f"\nThen the {len(refs)} reference pictures (<Picture 1> … <Picture {len(refs)}>, see the "
                   "storyboard's References): judge identity ("
                   + {"white": "build / silhouette - a white model, not colours",
                      "tint": "each subject's main colour as one pale tint / build / silhouette",
                      }.get(config.white_model_look(), "colours / build")
                   + "), set layout and props against them."]
                  if refs else []),
                *([AUTHORITY_REVIEW_NOTE, auth_blocks(rep, disputed)] if coder_auth else []),
                ("\nReview the dailies. Approve when the picture reads right and every L0 check passes."
                 if coder_auth else "\nReview the dailies. Approve only if the spec passes and nothing visual blocks."),
            ])
            imgs = (list(d.sheets.values()) + refs) if see else None
            try:
                rv = self.llm.chat(self.review_system(), prompt, images=imgs,
                                   schema=ReviewCoderAuthority if coder_auth else Review, session=review_session,
                                   timeout=p.budget_for(keep=5, floor=30))
                visual_note = "fresh"
            except Exception as e:  # noqa: BLE001 — out of time / bad JSON: decide on the numeric spec alone
                visual_note = f"skipped ({type(e).__name__}: {str(e)[:120]})"
                from ..llm import LLMQuotaError

                if isinstance(e, LLMQuotaError):    # the producer pauses after this numeric-only review
                    self.quota_hit = f"{type(e).__name__}: {e}"
        self.last_visual = rv
        if coder_auth:      # the Verifier's frame-backed reinstatements; an untouched dispute is upheld by a fresh look
            back = auth.settle_review(p, rep, getattr(rv, "reinstate", None) or [], fresh=visual_note == "fresh")
            if back:
                disputed, reinst = auth.in_force(p), auth.reinstated_map(p)
                spec_txt = format_report(rep, disputed=disputed, reinstated=reinst)
                auto = _auto_issues(rep, disputed, reinst, spec_names)
        issues = list(rv.issues) if rv else []
        if coder_auth:      # only the harness may call an issue advisory; a dispute is overturned only by reinstate
            issues = auth.merge_issues(auth.strip_advisory(issues), auto, disputed)
        else:               # spec failures are always issues; the reviewer may re-own a failing test (e.g. a test bug)
            for a in auto:
                test = a.description.split()[0]
                if not any(test in (i.description + i.evidence) for i in issues):
                    issues.append(a)
        issues += vis_issues
        infeasible = [i for i in issues if i.category == INFEASIBLE_SPEC]
        ir_blocked = bool(d.ir_report and (d.unverified or not d.ir_report.get("release_gate")))
        ir_l0 = auth.ir_l0_failures(d.ir_report) if coder_auth else []
        if ir_blocked:      # coder mode + plan_gate "advise": a plan-geometry gate is evidence, an L0 row still vetoes
            # [ir].plan_role = advice: the same in either authority mode (the plan is a suggestion)
            advise = (coder_auth or _plan_advice()) and auth.plan_gate_advises() and not auth.ir_l0_failures(d.ir_report)
            issues.append(Issue(owner="coder", category="scene", description="IR pre-raster gate not verified",
                                evidence=("unverified override" if d.unverified else "IR release gate blocked")
                                + (" (plan geometry: advisory under [checks].plan_gate = advise)" if advise else ""),
                                advisory=advise))
        authority_why = None
        if coder_auth:
            visual_ok = auth.visual_verdict(rv.approved if rv is not None else None, rep, disputed, issues)
            approved, authority_why = auth.approval(rep, visual_ok, issues, d.ir_report,
                                                    ir_ok_legacy=not ir_blocked)
        elif _plan_advice():    # legacy authority + plan advice: an advisory plan difference never vetoes
            approved = rep.get("all_passed", False) and (rv.approved if rv else True) \
                and not [i for i in issues if not getattr(i, "advisory", False)]
        else:
            approved = rep.get("all_passed", False) and (rv.approved if rv else True) and not issues
        result = {
            "round": p.round, "approved": approved, "spec": rep, "spec_text": spec_txt,
            "summary": rv.summary if rv else ("spec passed" if approved else "spec failures"),
            "issues": [i.model_dump() for i in issues], "notes": rv.notes if rv else [], "visual": visual_note,
            "visual_approved": rv.approved if rv else None,
            "relaxations": rep.get("relaxations") or [],
            "infeasible_spec": [i.model_dump() for i in infeasible],
            **({"authority": {"mode": "coder", **authority_why, "disputes": auth.summary(p)}} if coder_auth else {}),
            "visibility": vis, **({"visibility_error": visibility_error} if visibility_error else {}),
            **({"unverified": d.unverified, "ir": d.ir_report} if d.ir_report else {}),
        }
        p.reviews_dir.mkdir(exist_ok=True)
        fj, fm = review_paths(p, p.round)
        result["dailies"] = d.out_dir
        fj.write_text(json.dumps(result, indent=2, ensure_ascii=False))
        fm.write_text(review_markdown(result))
        p.log("verifier", "review", started=t0, approved=approved, passed=rep.get("passed"), total=rep.get("total"),
              n_issues=len(issues), model=self.llm.model_used if self.visual_review else None, visual=visual_note,
              session_id=review_session.get("session_id"), llm_tag=f"verifier_{fj.stem.replace('r', 'review_r', 1)}")
        return result
