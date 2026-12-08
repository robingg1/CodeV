"""Coder: storyboard → shot_code/ (scene code for the production's render backend), self-debugging
via the dry_run tool and LOOKING at its own frames via the preview tool. The authoring API in its prompt
comes from the render backend (and the entry the Director chose).

Speed controls (pvg.toml [production]):
  dry_run_budget     max dry_run calls per round; afterwards dry_run tells the Coder to stop
  preview_budget     max preview calls per round (each = a few frames rendered + one mosaic image)
  coder_new_session  start every round with a fresh conversation (bounded context)
  coder_refs         attach the reference pictures (shrunk) to every round's task (vision on)
  coder_inline_files a fresh conversation gets the files it always reads first + a baseline dry run inlined
dry_run output is compact (failing tests + a short trace summary) to keep the context small.
The Coder can dispute a test it believes is wrong (report_spec_issue); disputed tests are
routed to the Verifier instead of being "fixed" by bending the scene.
"""

from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path
from typing import Dict, List, Optional

from .. import assist, config
from ..checks import Trace
from ..checks.runner import crash_kind, format_report, run_spec
from ..checks.summary import summarize
from ..llm import LLMBackend, LLMError, LLMQuotaError
from ..llm.base import Tool, ToolOutput
from ..render import RenderBackend
from ..output import clear_dry_ok, save_dry_ok, snapshot_code
from .workspace import Production, WorkspaceTools

log = logging.getLogger("pvg.coder")
PROMPTS = Path(__file__).with_name("prompts")

# [ir].camera_owner = "coder": the two coder.md rules that pin the camera are replaced (default prompt unchanged)
_PINNED_CAMERA = ("- Keep the storyboard's camera height and tilt: an occluded or unreadable subject is fixed by staging "
                  "(move /\n  re-pose the person or the occluder) or a sideways camera slide, not by raising / tilting the "
                  "camera.\n")
CAMERAS_YOURS = (
    "- CAMERAS are yours. The plan's / storyboard's camera position and aim are a starting point only; each shot\n"
    "  must deliver what its Shot list row DECLARES: the \"must show\" people on screen (the focus subject's head in\n"
    "  frame from MLS to ECU), the shot size (±1 class; a two-shot / group / OTS reads by its nearest member, ±2),\n"
    "  high / low / level, front / side / back (azimuth vs the subject's facing: 0 front, +90 its left, 180 behind),\n"
    "  the focal (exact) and the move. Frame with pvgdsl.camhelp — frame(subject_xyz, size, azimuth, elevation,\n"
    "  focal, height, subject_yaw) / two_shot / over_shoulder return (pos, look_at) with the same size ruler the\n"
    "  checks use; aim at where the subject IS at each key (people move). dry_run's SHOT CHECK table shows declared\n"
    "  vs measured per shot; the shot-contract builtin tests fail on every ✗. Keep the camera ≥ 0.15 m out of every\n"
    "  set box, no one-frame jump inside a shot, same side of the action axis. A camera problem is never a plan\n"
    "  issue: fix it in your code (report_spec_issue only if the row contradicts itself).\n")


# camera_owner = coder: a plan issue that is only about the camera is the Coder's own job (A6). Conservative: any
# non-camera topic (path, timing, reach, prop ...) in the text keeps it a plan issue.
_CAMERA_WORDS = re.compile(r"camera|\bcam_|framing|out of (?:the )?frame|in frame|出框|构图|机位|镜头|"
                           r"visible|可见|occlu|遮挡|\baim|look_at|tilt|pitch|俯|仰|close-?up|特写|shot size|景别|"
                           r"composition|\bfocal\b|焦距|(?-i:\b(?:E?CU|MCU|MS|WS|FS)\b)", re.I)
_PLAN_WORDS = re.compile(r"root|path|walk|\bruns? (?:into|across|to)|through|collid|penetrat|reach|够不到|timing|segment|interval|beat|"
                         r"speed|pace|m/s|速度|carry|grip|grab|hand\b|contact|prop|pose|穿|路径|时序|occupan|overlap|"
                         r"\border|手", re.I)


def camera_only_issue(text: str) -> bool:
    """A plan issue whose text is about the camera / framing only (no path, timing, reach, prop topic)."""
    return bool(_CAMERA_WORDS.search(text or "")) and not _PLAN_WORDS.search(text or "")


_SPEC_ISSUE_STEP = """4. Fix and repeat until dry_run is clean and the spec passes. If you are certain a failing test is
   itself wrong (bad name/key, impossible or contradictory criterion, wrong sign/units vs the
   storyboard), call report_spec_issue(test, reason) once and move on — never distort the scene
   to satisfy a broken test."""
_AUTHORITY_STEP = """4. Fix and repeat until dry_run is clean of L0 failures and the take reads right. AUTHORITY: you decide
   how the take is made; the Verifier judges the PICTURE; code only vetoes a broken take.
   - L0 checks (wrong length, camera inside the set / under the floor, a jump inside a shot, a body under the
     floor / teleporting / bent backwards, missing lens / world-state record) must pass - fix the scene.
   - L1 checks (shot size / angle / subjects-in-frame numbers, continuity, contact, prior, every spec_test.py
     test) are MEASUREMENTS. Fix what they point at when the picture is wrong. When a number contradicts the
     picture the storyboard wants, do NOT bend the picture to make the number pass (wrong: pulling a declared
     reverse shot out to the room's far corner because the size ruler read the foreground actor's back as CU);
     call report_spec_issue(test, reason, evidence) with what you measured / saw. A disputed L1 test counts as
     passed at once; the Verifier can reinstate it only with the frames that show the problem."""


def authority_rules(text: str) -> str:
    """[checks].authority = "coder": the coder prompt's spec step says who decides."""
    return text.replace(_SPEC_ISSUE_STEP, _AUTHORITY_STEP) if _SPEC_ISSUE_STEP in text \
        else text + "\n\n" + _AUTHORITY_STEP



# [storyboard].role = "advice" (config.storyboard_advice; follows [ir].plan_role): the coder.md / CAMERAS lines that
# lock the Shot list's numbers (focal exact, size at the locked focal, "follow the storyboard's numbers exactly") say
# the board is the starting point instead, and STORYBOARD_ADVICE_TEXT is appended (default prompt unchanged).
# 2hc9zinhlvk0 (2026-11-02): an MCU at 15 m on 35 mm with a foreground over-the-shoulder, and an Acceptance end mark
# beside the lens - no camera could hold the board, the Coder had no way out and the review charged it every round.
DEVIATIONS_FILE = "STORYBOARD_DEVIATIONS.md"
_STORYBOARD_ADVICE = (
    ("Shot list's focal mm exactly (harness test ±1 mm)",
     "Shot list's focal mm as its starting value (another focal is allowed when the shot needs it - log it)"),
    ("— reframe with camera\nposition, never by changing the focal.",
     "— reframe with camera\nposition first; change the focal when no position gives the picture (log it)."),
    ("at the locked focal.", "at the board's focal."),
    ("say so in your summary — do not change focal or tilt.",
     "say so in your summary — or change the focal / height when that is what the shot needs (log it)."),
    ("say so in your summary — do not change focal.",
     "say so in your summary — or change the focal / height when that is what the shot needs (log it)."),
    ("Follow the storyboard's numbers exactly (positions, distances, angles, timings, focal\nlengths, shot windows, "
     "shot names, actor ids, camera ids).",
     "Start from the storyboard's numbers (positions, distances, angles, timings, focal\nlengths) and keep its shot "
     "windows, shot names, actor ids and camera ids exactly."),
    ("  the focal (exact) and the move.", "  the focal (the row's value unless you log a deviation) and the move."),
)
STORYBOARD_ADVICE_TEXT = (
    "\n\nTHE STORYBOARD IS A SUGGESTION TOO ([storyboard].role = advice). The BRIEF is the contract. The Shot list rows "
    "(shot size, angle, side, focal, composition, move), the blocking marks and the Acceptance numbers (end marks, "
    "tolerances, exit edges, screen order) are the Director's best design and the seed follows them - but they can "
    "contradict each other or the geometry (a size the declared focal cannot give at the staged distance, an end mark "
    "beside the lens, a foreground body that covers the subject). When one does, change it in your code - another "
    "focal, size, angle, camera position, a moved mark - so the picture delivers what the BRIEF and the shot's purpose "
    "need. Not yours to change: who is in the take, what each person does, the story beats and their order, the shots "
    "and their cut points, the duration, ids. Where the board holds, follow it: deviate because it does not work, "
    "not by taste.\n"
    f"Log every deviation in shot_code/{DEVIATIONS_FILE}, one line each, kept current across rounds (delete a line "
    "when you go back to the board): `shotN | board: <the declaration / Acceptance line> | take: <what you did> | why: "
    "<the dry_run number / preview frame that shows the board cannot hold, or what reads better for the brief>`. The "
    "Verifier reads that file next to the storyboard and judges the picture against the BRIEF: a logged deviation "
    "that keeps what the brief asks for is fine; an unlogged one, or one that loses what the brief asks for, is "
    "your issue. A built-in / spec test that measures a declaration you left: report_spec_issue citing the deviation "
    "line. STAGING RISKS in the round task (when present) are the shots whose board numbers already missed their own "
    "declarations before you started.\n")


def storyboard_rules(text: str) -> str:
    """Prompt text with the storyboard as a suggestion ([storyboard].role = advice)."""
    for a, b in _STORYBOARD_ADVICE:
        text = text.replace(a, b)
    return text + STORYBOARD_ADVICE_TEXT


def staging_risks(p) -> str:
    """01_storyboard/staging_risks.md of the CURRENT board version (the host's board facts, ir/board_facts.py)."""
    f = p.storyboard_dir / "staging_risks.md"
    try:
        text = f.read_text()
    except OSError:
        return ""
    head, _, body = text.partition("\n")
    return body.strip() if head.strip() == f"storyboard v{p.storyboard_version}" else ""


def camera_rules(text: str) -> str:
    """coder.md with the camera handed to the Coder (camera_owner = coder)."""
    return text.replace(_PINNED_CAMERA, CAMERAS_YOURS).replace("do not change focal or tilt.", "do not change focal.")
# [assist].coder-flash (formerly small_steps): coder.md's "think it all through, write it in one go" rules are
# replaced (default prompt unchanged when off). A request's latency tracks output/thinking tokens (~13.5 s per 1k),
# not input tokens; working in small verified steps avoids 20-50k token hidden-thinking spikes before one edit.
_BATCH_RULE = "dry_run budget — think before you run; batch several fixes into one edit pass.\n"
CODER_FLASH_RULE = ("dry_run budget, but a dry_run is cheap (seconds) and long silent deliberation is not: work in\n"
                    "   small steps (see CODER FLASH / WORK IN SMALL STEPS below).\n")
SMALL_STEPS_RULE = CODER_FLASH_RULE
_ONE_GO_RULE = ("Speed matters (the take has a time budget): write the complete scene in ONE write_file (or edits to the seed),\n"
                "use pvgkit\nhelpers instead of hand-rolled maths, loop over procedural set pieces, and fix several failures per\n"
                "edit pass. Never spend more than one dry_run on cosmetic tweaks.\n")
CODER_FLASH = (
    "CODER FLASH / WORK IN SMALL STEPS (the take has a time budget, and your time is what you think and write, ~13 s per\n"
    "1000 tokens; a dry_run takes seconds). Do not plan the whole scene in your head before the first tool call:\n"
    "- Start with a call: read what you need, then make the FIRST change (the main person's performance in the first\n"
    "  shot, the set boxes, ...) and dry_run it. Then the next part. One part per write_file / edit_batch / edit_file —\n"
    "  keep each under ~150 lines (a new module grows by edit_batch/edit_file, not by one 20 KB write_file); one dry_run\n"
    "  per part.\n"
    "- Let dry_run do the arithmetic: put a value in, read the trace / SHOT CHECK / spec result, adjust. Do not\n"
    "  derive geometry, frame numbers or camera angles at length in your head when a dry_run measures them.\n"
    "- On failures: fix the first error / the most important failing test, dry_run, look again — do not try to\n"
    "  pre-solve every failure in one pass.\n"
    "- report_spec_issue / report_plan_issue: 2-4 sentences — what is wrong, the dry_run numbers that show it, what\n"
    "  would be right. Report what you see and continue; do not re-derive the plan.\n"
    "- Use pvgkit helpers instead of hand-rolled maths, loop over procedural set pieces, and never spend more than one\n"
    "  dry_run on cosmetic tweaks.\n")
SMALL_STEPS = CODER_FLASH
CODER_FLASH_DRY_RUNS = 12      # minimum dry_run budget per round under coder-flash
SMALL_STEPS_DRY_RUNS = CODER_FLASH_DRY_RUNS
_TIME_ONE_GO = "Write the whole scene in one go, dry_run, fix in batches — be fast."
_TIME_SMALL = "Small steps: one part, dry_run, next part — be fast."


def _amend_summary(p) -> str:
    from ..ir import amend

    s = amend.summary(p)
    return "\n\n" + s if s else ""


# [ir].coder_amend: the prompt lines that send a plan fix to report_plan_issue offer amend_plan instead (default
# prompt unchanged). Applied to the system prompt (coder.md + the MOTION PRIOR block) and the round's prior block.
_AMEND = (
    ("  diag). Never turn the body against the plan's root yaw yourself; if the plan's direction is wrong,\n"
     "  report_plan_issue.",
     "  diag). Never turn the body against the plan's root yaw; if the plan's direction is wrong, fix the plan's\n"
     "  yaw with amend_plan (root_path) — or report_plan_issue when that is outside amend_plan's scope."),
    ("call report_plan_issue to move the\nroot, or report_spec_issue",
     "move the root with amend_plan\n(root_path), or report_spec_issue"),
    ("set dressing are the\nplan's in every case.",
     "set dressing are the\nplan's in every case (root path / yaw / timing can be amended with amend_plan; a prior "
     "segment only shifts)."),
    ("timing; ask with report_plan_issue if the plan itself is what is wrong.",
     "timing; if the plan itself is what is wrong, amend_plan (root path / yaw / when a segment happens) or\n"
     "report_plan_issue for anything outside that scope."),
)


# [ir].plan_role = "advice" (motion-prior-v2): the prompt lines that bind the Coder to the plan's root / yaw / timing
# say the plan is a suggestion instead (default prompt unchanged). Applied before amend_rules (system prompt + the
# round's prior block); a line amend_rules would rewrite is already gone then.
_ADVICE = (
    ("  diag). Never turn the body against the plan's root yaw yourself; if the plan's direction is wrong,\n"
     "  report_plan_issue.",
     "  diag). The plan's root path / yaw is a SUGGESTION: turn or move the body yourself (the track rows in\n"
     "  make_spec.py) when the brief, the storyboard or the prior reads better that way, and say why in your summary."),
    ("call report_plan_issue to move the\nroot, or report_spec_issue",
     "move the root yourself (the plan is a\nsuggestion), or report_spec_issue"),
    ("Root path, yaw, timing, camera and set dressing are the\nplan's in every case.",
     "Root path, yaw, timing, camera and set dressing are the\nplan's SUGGESTION: change them in your code when the picture needs it."),
    ("timing; ask with report_plan_issue if the plan itself is what is wrong.",
     "timing; change those in your code if the plan itself is what is wrong."),
    ("millimetre-exact. Root path / yaw stay the plan's.",
     "millimetre-exact. Root path / yaw / timing are the plan's SUGGESTION: move, re-time or re-face the body\n"
     "when the picture needs it (adopt_root gives a window the clip's own root)."),
    ("- or ask the Planner to move the root\n(report_plan_issue) - not the prop.",
     "- or move the root yourself\n(the plan is a suggestion) - not the prop."),
    ("if the PLAN's direction is what is wrong, report_plan_issue with the numbers.\n"
     "     Never turn the body against the plan's root yaw yourself.",
     "if the PLAN's direction is what is wrong, turn the root yourself\n"
     "     (track yaw in make_spec.py) and say why in your summary."),
)


def advice_rules(text: str) -> str:
    """Prompt text with the plan as a suggestion ([ir].plan_role = advice)."""
    for a, b in _ADVICE:
        text = text.replace(a, b)
    return text


PLAN_ADVICE_TEXT = (
    "THE PLAN IS A SUGGESTION ([ir].plan_role = advice). It gives a starting point - where people start / end, "
    "which way they face, when segments happen, rough heights, object paths - and the seed already reproduces it. "
    "You and the Verifier decide what the take needs: follow the BRIEF and the storyboard, and change root paths, "
    "yaw, timing, heights (a jump leaves the ground), prop paths and staging directly in your code when the picture "
    "reads better that way - no report needed; say what you changed and why in your summary. dry_run lists where "
    "your scene differs from the plan (PLAN DIFF) for information only; it never blocks the take. Only a plan that "
    "does not resolve (unknown ids, frames, units) blocks. report_plan_issue is for what your code cannot change. "
    "Do not spend dry_runs or thinking on reproducing plan numbers. ")


def amend_rules(text: str) -> str:
    """Prompt text with amend_plan offered (coder_amend on)."""
    for a, b in _AMEND:
        text = text.replace(a, b)
    return text


# motion-prior-v2 ([motion_prior_v2].simplify_extras): detail goes to the narrative characters; inserted after the
# baseline bullet of coder.md (the default prompt is unchanged when off).
_BASELINE_RULE = ("  polish (decor, fingers, extra parts) only once that passes — never spend dry_runs on detail before.\n")
EXTRAS_RULE = (
    "- Spend detail where the story is. NARRATIVE characters - the protagonists and whoever directly engages them\n"
    "  (the opponent who blocks / strikes / is hit, a partner) - get the full treatment. Minor side characters and\n"
    "  extras that stay small on screen (far away, at the frame edge, in a crowd) are kept SIMPLE: right body size,\n"
    "  silhouette and main colours, normal believable motion (walk / run / stand / turn / climb as plain procedural\n"
    "  movement) - no costume, face or prop detail, no fingers, no hand-tuned limb choreography. Do not spend\n"
    "  dry_runs or thinking on them; touch them again only when a test fails or they read wrong (wrong place, wrong\n"
    "  colour, frozen, floating, sliding).\n")


def extras_rules(text: str) -> str:
    """coder.md with the narrative-focus rule (simplify extras) after the baseline bullet."""
    return text.replace(_BASELINE_RULE, _BASELINE_RULE + EXTRAS_RULE, 1)


# [coder].white_model (config.white_model): the Coder builds a white-grey clay proxy; coder.md's colour / look lines
# are swapped for shape ones and WHITE_MODEL_RULE goes after the baseline bullet (default prompt unchanged).
_WHITE_MODEL = (
    ("people that look identical", "people that cannot be told apart by build / height / silhouette"),
    ("every character in its own colour /\nbuild (Cast table)",
     "every character told apart by its\nbuild / height / silhouette (Cast table; a white model, no colours)"),
    ("pick what makes them recognisable (their height / build, a clothing colour,\na hair shape, horns, a cape, a bow, "
     "the held prop); none of these is required",
     "keep their HEIGHT and BUILD as the Cast table / brief / reference pictures\ngive them (a child small, a brute heavy), "
     "the same in every shot; the rest - a hair shape, horns, a cape, a held prop - is optional, except a held prop the "
     "story needs, which is always modelled and attached;"),
    ("normal-size head (ears, a snout tip) and the colours.", "normal-size head (ears, a snout tip)."),
    ("silhouette and main colours, normal", "silhouette, normal"),                     # EXTRAS_RULE
    ("(wrong place, wrong\n  colour, frozen", "(wrong place, wrong\n  size, frozen"),  # EXTRAS_RULE
)
WHITE_MODEL_RULE = (
    "- WHITE MODEL TAKE: the proxy is a plain white-grey clay model. The downstream video model takes every colour,\n"
    "  material, costume and the lighting from the prompt and the reference pictures; the proxy gives shapes, staging,\n"
    "  motion and cameras only. Set `spec[\"shading\"] = \"clay\"` in the scene entry, right before the json.dump: every\n"
    "  colour then renders as a near-white clay grey (labels unchanged), so spend no effort on colours - leave the\n"
    "  seed's as they are and pick none yourself. No \"pvg_lights\", no painted\n"
    "  patterns, faces, logos or costume pieces that carry no shape; keep the set pieces the storyboard lists, skip\n"
    "  decor whose only job is the look. Keep each person's height and build as the Cast table / brief / references give\n"
    "  them, the same in every shot, and tell people apart by them; a silhouette piece (a hair shape, horns,\n"
    "  a cape) is optional - add one only where it helps, shaped close to the body (no flat slabs hanging off limbs).\n"
    "  A held prop is optional too, EXCEPT one the story needs - it is used in an action or triggers the plot (the\n"
    "  sword that strikes, the book put down, the blanket thrown, the phone answered): that one MUST be modelled and\n"
    "  attached to the hand for its whole holding window. Never spend a dry_run or a preview on the look.\n")


# [coder].white_model_tint: the white model with ONE pale body tint per subject (renderer "shading": "tint")
_TINT_MODEL = (
    ("people that look identical", "people that cannot be told apart by body tint / build / silhouette"),
    ("every character in its own colour /\nbuild (Cast table)",
     "every main character in its own pale\nbody tint / build (Cast table; one tint per subject, no colour detail)"),
    ("pick what makes them recognisable (their height / build, a clothing colour,\na hair shape, horns, a cape, a bow, "
     "the held prop); none of these is required",
     "keep their HEIGHT and BUILD as the Cast table / brief / reference pictures\ngive them (a child small, a brute heavy), "
     "the same in every shot; the rest - a hair shape, horns, a cape, a held prop - is optional, except a held prop the "
     "story needs, which is always modelled and attached;"),
    ("normal-size head (ears, a snout tip) and the colours.", "normal-size head (ears, a snout tip) and the body tint."),
    ("silhouette and main colours, normal", "silhouette, the shared tint of their type, normal"),   # EXTRAS_RULE
    ("(wrong place, wrong\n  colour, frozen", "(wrong place, wrong\n  tint, frozen"),               # EXTRAS_RULE
)
TINT_MODEL_RULE = (
    "- TINTED WHITE MODEL TAKE: the proxy is a white-grey clay model in which every SUBJECT (a person, an\n"
    "  anthropomorphic or real animal, a creature, a robot, a vehicle the story follows) carries ONE pale body tint.\n"
    "  The downstream video model takes every other colour, material, costume detail and the lighting from the prompt\n"
    "  and the reference pictures. Set `spec[\"shading\"] = \"tint\"` in the scene entry right before the json.dump:\n"
    "  everything renders clay grey (labels unchanged) except entities with `\"tint\": True`, which render their own\n"
    "  `color` on the WHOLE body (rig limbs and every part included).\n"
    "  * Each subject's colour: the colour the BRIEF / user prompt names for it (clothing, fur, a creature's skin) first,\n"
    "    else the dominant colour of its reference picture, else the Cast table's colour - then made PALE: mixed at least\n"
    "    half with white (c -> 255 - (255 - c) * 0.5 or lighter; blue [60, 90, 200] -> [158, 172, 228]).\n"
    "  * The same `color` and `\"tint\": True` go on the subject's entity AND on every entity attached to its body\n"
    "    (hair, ears, snout, tail, cape, armour); a part's own colour is ignored on a tinted entity. Held props, set\n"
    "    pieces, effects and the ground get no tint (they stay clay grey).\n"
    "  * Different kinds of subject and different main characters get clearly different hues (not two blues);\n"
    "    repeated or marginal subjects of one kind (a squad of soldiers, a crowd, background passers-by, a flock)\n"
    "    share ONE tint.\n"
    "  * One colour per subject: no clothing / pattern / face / logo colours, no two-tone costume, no \"pvg_lights\".\n"
    "    Keep the set pieces the storyboard lists, skip decor whose only job is the look. Keep each person's height\n"
    "    and build as the Cast table / brief / references give them, the same in every shot, and tell people apart by\n"
    "    tint, height and build; a silhouette piece (a hair shape, horns, a cape) is optional - add one only where it\n"
    "    helps, shaped close to the body (no flat slabs hanging off limbs).\n"
    "  * A held prop is optional too, EXCEPT one the story needs - it is used in an action or triggers the plot (the\n"
    "    sword that strikes, the book put down, the blanket thrown, the phone answered): that one MUST be modelled\n"
    "    and attached to the hand for its whole holding window (clay grey, no tint). Never spend a dry_run or a\n"
    "    preview on the look beyond checking the tints.\n")


def white_model_rules(text: str, tint: bool = False) -> str:
    """coder.md (after extras_rules) with the white-model rules ([coder].white_model; tint = [coder].white_model_tint)."""
    for a, b in (_TINT_MODEL if tint else _WHITE_MODEL):
        text = text.replace(a, b)
    return text.replace(_BASELINE_RULE, _BASELINE_RULE + (TINT_MODEL_RULE if tint else WHITE_MODEL_RULE), 1)


# [coder].primitive_props (config.primitive_props, experiment): objects are basic primitives; inserted after the
# baseline bullet of coder.md (default prompt unchanged).
PRIMITIVE_PROPS_RULE = (
    "- PRIMITIVE OBJECTS TAKE: every object that is not a subject - furniture, props, held objects, set pieces,\n"
    "  buildings, parked / scenery vehicles - is built from basic primitives only (box, cylinder, sphere / ellipsoid,\n"
    "  cone, capsule, wedge), ONE primitive per object by default, at the object's full size: a cabinet / wardrobe /\n"
    "  fridge / bed / sofa / desk / counter = one box, a lamp / bottle / cup / pillar / trunk = one cylinder, a ball /\n"
    "  bush = a sphere, a roof = a wedge, a sword / stick = a thin box or capsule. A COMMON object stays one primitive\n"
    "  even when that is crude (a fish tank may be a sphere): the video model completes it. More primitives only in\n"
    "  two cases:\n"
    "  * the story uses the shape (as few as the use needs): a chair someone sits on = seat box + back box; a table\n"
    "    someone sits at or hides under = top box + 2 side boxes (the space under it stays open); a door / lid /\n"
    "    drawer that opens = its own box that turns or slides; a part the plan or the spec names (an attach / grip\n"
    "    target) or that moves.\n"
    "  * the BRIEF, the storyboard or a reference picture prescribes a specific, complex STRUCTURE for an object (a\n"
    "    gate with two towers and an arch, a multi-level stage, a bridge on pylons, a mech, a ship with masts): build\n"
    "    the structural masses it names or shows, one primitive per mass - as few as still show that structure.\n"
    "  Never handles, knobs, legs, cushions, frames, trim, bevels or decor parts. Positions and sizes stay the\n"
    "  storyboard's / the plan's; a seeded compound object (parts) is collapsed to that form. People and animals are\n"
    "  not objects: build them as usual. Never spend a dry_run or a preview on object detail.\n")


def primitive_rules(text: str) -> str:
    """coder.md with the primitive-objects rule after the baseline bullet ([coder].primitive_props)."""
    return text.replace(_BASELINE_RULE, _BASELINE_RULE + PRIMITIVE_PROPS_RULE, 1)


def simplify_extras() -> bool:
    """[motion_prior_v2].simplify_extras (PVG_CODER_SIMPLIFY_EXTRAS; "auto" = on under motion-prior-v2)."""
    return bool(config.v2_setting("motion_prior_v2", "simplify_extras", False, True, "PVG_CODER_SIMPLIFY_EXTRAS"))


def _simple_note(p, ir) -> str:
    """The host's SIMPLE PROXY rewrite of this case, told to the Coder (so it does not animate what is overwritten)."""
    try:
        from ..motion import simple

        doc = simple.load(p.code_dir)
    except (OSError, ValueError):
        return ""
    note = simple.agent_note(doc, "coder", getattr(ir, "world_duration", None))
    return "\n\n" + note if note else ""


def coder_flash_rules(text: str) -> str:
    """coder.md with the one-go / batch rules replaced by small verified steps ([assist].coder-flash)."""
    return text.replace(_BATCH_RULE, CODER_FLASH_RULE).replace(_ONE_GO_RULE, CODER_FLASH)


coder_speed_rules = coder_flash_rules
small_steps_rules = coder_flash_rules


MAX_STEPS = 60
REF_SIDE = 1024
INLINE_CODE_MAX = 40_000   # chars of shot_code/ put into the round task (larger: the Coder reads files itself)


class Coder:
    role = "coder"
    aborted: Optional[str] = None

    def __init__(self, llm: LLMBackend, prod: Production, renderer: RenderBackend):
        self.llm, self.prod, self.renderer = llm, prod, renderer
        self.workspace = WorkspaceTools(prod.root, writable=["shot_code/*", "shot_code/**/*"],
                                        view=prod.agent_view(), read_cache=True)
        self.budget = int(config.setting("production", "dry_run_budget", 10, "PVG_DRY_RUN_BUDGET"))
        if assist.enabled("coder-flash"):
            self.budget = max(self.budget, CODER_FLASH_DRY_RUNS)
        self.preview_budget = int(config.setting("production", "preview_budget", 4, "PVG_PREVIEW_BUDGET"))
        self.inspect_budget = int(config.setting("body_inspector", "coder_budget", 2, "PVG_BODY_INSPECTOR_BUDGET"))
        self.inspections = 0
        self.body_ok_hash = ""          # code hash the Body Inspector last found OK (skip the end-of-round look)
        self.new_session = bool(config.setting("production", "coder_new_session", False, "PVG_CODER_NEW_SESSION"))
        self.send_refs = bool(config.setting("production", "coder_refs", True))
        self.inline_files = bool(config.setting("production", "coder_inline_files", False, "PVG_CODER_INLINE_FILES"))
        self.dry_runs = 0
        self.previews = 0
        self.round_deadline = 0.0
        self.aborted: Optional[str] = None   # the last round was cut off by the LLM quota (LLMQuotaError text)

    @property
    def system(self) -> str:
        """Built per round: the entry (and so the API doc) can be chosen by the Director after __init__."""
        r = self.renderer
        from ..motion.coderblock import prior_block

        text = (PROMPTS / "coder.md").read_text() \
            .replace("{ENTRY}", r.entry_file).replace("{LANGUAGE}", r.language) \
            .replace("{RENDER_API}", r.api_doc()) \
            .replace("{MOTION_PRIOR}", prior_block(self.prod))
        if assist.enabled("coder-flash"):
            text = coder_flash_rules(text)
        if config.plan_advice():
            text = advice_rules(text)
        if simplify_extras():
            text = extras_rules(text)
        if config.white_model():
            text = white_model_rules(text, config.white_model_tint())
        if config.primitive_props():
            text = primitive_rules(text)
        if self.amend_on:
            text = amend_rules(text)
        text = camera_rules(text) if self.prod.camera_by_coder else text
        if config.storyboard_advice():
            text = storyboard_rules(text)
        from ..checks.authority import coder_mode

        return authority_rules(text) if coder_mode() else text

    @property
    def can_see(self) -> bool:
        return config.vision_enabled() and bool(getattr(self.llm, "supports_images", False))

    def _round_left(self) -> float:
        return self.round_deadline - time.time() if self.round_deadline else float("inf")

    # ------------------------------------------------------------------ tools
    def dry_run(self) -> str:
        """Execute the scene code in the render engine WITHOUT rendering. Returns the error
        traceback if the code fails, otherwise a compact summary of the evaluated scene (actor
        positions/yaw over time, camera pose and framing at each shot's start/end) plus the
        spec_test.py results (failing tests only)."""
        p = self.prod
        if self.dry_runs >= self.budget:
            return (f"DRY RUN BUDGET EXHAUSTED ({self.budget} runs this round). Do not call dry_run again: "
                    "stop now and write your final summary (what is fixed, what still fails and why).")
        if p.time_left() < p.reserve + 30 or self._round_left() < 30:
            return ("TIME BUDGET EXHAUSTED: the take is being rendered with the code as it is now. Do not edit "
                    "further; stop and write your final summary.")
        self.dry_runs += 1
        return self._dry_report(f"{self.budget - self.dry_runs} dry runs left")

    def _dry_report(self, note: str) -> str:
        """One dry run (no budget check): the report dry_run() returns. note goes in the OK / FAILED header."""
        p = self.prod
        from ..motion.coderblock import rebake          # a Coder's knob edits take effect on this dry run
        if getattr(p, "hy_motion_enabled", False):
            rebake(p, log=lambda what, **kw: p.log("coder", what, **kw))
        out = p.dryrun_dir
        r = self.renderer.run(p.code_dir, out, render=False, timeout=300)
        if not r.ok:
            hint = ""
            if not (out / "scene.json").exists():
                hint = ('NO SCENE WAS WRITTEN: the script stopped before '
                        'json.dump(spec, open(os.environ["PVG_CWM_SCENE_OUT"], "w")). Move every raise / sys.exit / '
                        'debug dump AFTER that line (never use raise to print information - use print()).\n\n')
            else:
                hint = ('THE SCENE WAS WRITTEN, but the script still ended in an error - everything after '
                        'json.dump(spec, ...) is dead code to the renderer. If that error is your own raise / '
                        "debug dump, DELETE it (use print()): a debug raise fails the render and every rescue "
                        "attempt of the round repeats the same failure.\n\n")
            return f"DRY RUN FAILED ({note})\n" + hint + r.error_report[-4000:]
        try:     # the code this dry run baked cleanly: the render falls back to it if later edits break the bake
            save_dry_ok(p)
        except OSError as e:
            log.warning("could not keep the dry-run-clean code: %s", e)
        tr = Trace(out / "trace.json")
        txt = f"DRY RUN OK ({note})\n" + summarize(tr, compact=True)
        try:
            from ..checks.summary import scene_lints

            lint = scene_lints(out / "scene.json")
        except Exception:  # noqa: BLE001 — a lint line must never break a dry run
            lint = ""
        if lint:
            txt += "\n" + lint
        try:
            from ..motion.coderblock import prior_status

            st = prior_status(tr, p.root)
        except Exception as e:  # noqa: BLE001 — a status line must never break a dry run
            st = f"PRIOR STATUS unavailable ({type(e).__name__}: {e})"
        if st:
            txt += "\n\n" + st
        if self.ir_on:
            txt += "\n\n" + self._ir_report(tr)
        shots = self._shot_check(tr)
        if shots:
            txt += "\n\n" + shots
        if p.spec.exists():
            rep = run_spec(p.spec, tr, builtins=p.builtin_tests())
            from ..checks.authority import in_force, reinstated_map

            txt += "\n\n" + format_report(rep, failures_only=True, disputed=in_force(p),
                                           notes=self._attribution(rep, tr), reinstated=reinstated_map(p))
        return txt[-7000:]

    def _attribution(self, rep: dict, tr: Trace) -> dict:
        """The harness's own verdict on whose a non-passing test is, so the Coder does not have to reverse-engineer
        it: a crash inside the test code (TEST BUG), a crash on an id the scene lacks (MISSING ENTITY), a failure
        the plan as given already has (FAILS ON PLAN SEED, from the [assist].precheck seed trace)."""
        try:
            seed = self._seed_failures()
        except Exception as e:  # noqa: BLE001 — an attribution must never break a dry run
            log.warning("seed failures unavailable: %s", e)
            seed = {}
        notes = {}
        for r in rep.get("results", []):
            name, detail = r["name"], str(r.get("detail", ""))
            if r["status"] == "error":
                notes[name] = (("TEST BUG", "the test code itself crashes on an entity your scene has (wrong joint / "
                                "key / call in spec_test.py). It is the Verifier's: it goes to them after this round "
                                "and does not count against you — do not debug or work around it.")
                               if crash_kind(detail, tr) == "test_bug" else
                               ("MISSING ENTITY", "the test reads an id your scene does not have: build it under that "
                                "id if the storyboard / plan has it; if they do not, report_spec_issue."))
            elif r["status"] == "fail" and name in seed:
                notes[name] = ("FAILS ON PLAN SEED",
                               f"the plan as given fails it too (seed: {seed[name][:160]}). The plan and this test "
                               "disagree: check which one the storyboard supports — a wrong test: report_spec_issue; "
                               + ("a wrong plan: fix it yourself with amend_plan when it is a root path, a segment's "
                                  "timing or an object (reason + evidence), else report_plan_issue." if self.amend_on
                                  else "a wrong plan: report_plan_issue with the fix (the Planner revises it before "
                                  "your next round)."))
        return notes

    def _seed_failures(self) -> dict:
        from ..ir import precheck

        p = self.prod
        key = (p.spec.stat().st_mtime_ns if p.spec.exists() else None, precheck._ir_revision(p))
        if getattr(self, "_seed_key", None) != key:       # once per (spec, plan revision), not per dry run
            self._seed_key, self._seed = key, precheck.seed_failures(p)
        return self._seed

    @property
    def ir_on(self) -> bool:
        p = self.prod
        return bool(p.ir_enabled if p.ir_enabled is not None else config.ir_enabled())

    @property
    def amend_on(self) -> bool:
        """[ir].coder_amend: the Coder may amend the plan (amend_plan); off = report_plan_issue only."""
        return self.ir_on and config.coder_amend()

    def _ir_report(self, tr: Trace) -> str:
        """The pre-raster gate's verdict on this dry run (same contract check, no render)."""
        p = self.prod
        if not p.ir_path.exists():
            return "CONTROL PLAN GATE: no control plan exists — the take will be blocked."
        try:
            from ..ir.compiler import contract_check
            from ..ir.model import ControlIR
            from ..ir.skeleton import aliases

            ir = ControlIR.load(p.ir_path)
            rep = contract_check(ir, tr, aliases(ir))
        except Exception as e:  # noqa: BLE001
            return f"CONTROL PLAN GATE: could not evaluate ({type(e).__name__}: {e})"
        bad = [r for r in rep["constraint_results"] if r["verdict"] != "pass"]
        if not bad:
            return f"CONTROL PLAN GATE: PASS ({len(rep['constraint_results'])} checks against IR rev {ir.revision})"
        lines = []
        for r in bad[:25]:
            m = r.get("measured")
            lines.append(f"- {r['id']}: {r['verdict']} {r.get('message', '')}"
                         + (f" measured={json.dumps(m, default=str)[:160]}" if m is not None else "")
                         + (f" tol={r.get('tolerance')}" if r.get("tolerance") is not None else ""))
        from ..checks.authority import ir_l0_failures, plan_gate_advises

        if config.plan_advice() and not ir_l0_failures({"contract_report": rep}):
            return (f"PLAN DIFF (information only - the plan is a suggestion, the take renders; keep a difference "
                    f"the picture needs, no report): {len(bad)} of {len(rep['constraint_results'])} plan rows of IR "
                    f"rev {ir.revision} differ" + (", first 10:\n" if len(bad) > 10 else ":\n") + "\n".join(lines[:10]))
        if plan_gate_advises() and not ir_l0_failures({"contract_report": rep}):
            return (f"CONTROL PLAN GATE: ADVISORY ({len(bad)} of {len(rep['constraint_results'])} checks against IR rev "
                    f"{ir.revision} differ; [checks].plan_gate = advise: the take renders and these are evidence, not "
                    "a veto - follow the plan where the picture allows, and say in your summary why you left it):\n"
                    + "\n".join(lines))
        return (f"CONTROL PLAN GATE: BLOCKED ({len(bad)} of {len(rep['constraint_results'])} checks against IR rev "
                f"{ir.revision}) — these are the plan-owned quantities your scene does not reproduce:\n" + "\n".join(lines))

    def _shot_check(self, tr: Trace) -> str:
        """camera_owner=coder: the SHOT CHECK table (Shot list declaration vs this dry run's cameras)."""
        p = self.prod
        if not (p.camera_by_coder and p.storyboard.exists()):
            return ""
        try:
            from ..checks.shot_contract import shot_table

            return shot_table(tr, p.read(p.storyboard))
        except Exception as e:  # noqa: BLE001 — a table must never break a dry run
            return f"SHOT CHECK unavailable ({type(e).__name__}: {e})"

    def report_plan_issue(self, description: str, evidence: str) -> str:
        """The control plan (control_ir.json) itself is wrong or contradicts the brief / storyboard (e.g. the
        plan's camera cannot see what the shot must show, a planned root path walks through a set piece, a
        segment's timing contradicts the storyboard). It goes back to the Planner before your next round. Do NOT
        use it to avoid reproducing a correct plan.

        Args:
            description: what is wrong in the plan (name the IR ids).
            evidence: storyboard line / brief text / dry-run numbers that show it.
        """
        p = self.prod
        if p.camera_by_coder and camera_only_issue(f"{description} {evidence}"):
            p.log("coder", "camera plan issue declined (camera_owner=coder)", description=description[:500])
            return ("not recorded: with camera_owner=coder the camera is yours — re-place / re-aim it in your code "
                    "(pvgdsl.camhelp) until dry_run's SHOT CHECK is all ✓. Report a plan issue only for what you "
                    "cannot change: root paths, timing, reach, props (say which IR ids).")
        p.plan_issues.append({"description": description, "evidence": evidence[:1500], "round": p.round})
        p.log("coder", "plan issue", description=description[:500])
        return "recorded: the Planner revises the plan before the next round"

    def preview(self, frames: str = "keyframes", channels: str = ""):
        """Render a few frames of the CURRENT code and LOOK at them: returns one mosaic image (per frame:
        shaded | semantic [| depth] tiles labelled with shot / frame / time) plus the visible-pixel share of
        every actor. Use it after dry_run is clean to check what the camera really sees — composition,
        occlusion (actor or hands hidden behind set pieces), poses, props in hands, colours vs the reference
        pictures — then fix and preview again. Costs a few seconds; limited per round.

        Args:
            frames: "keyframes" (first/middle/last of every shot), shot names ("shot2" or "S1,S3"),
                "review:shot4" (all 8 frames of shot4 the Verifier's contact sheet shows — use it to check a
                shot's framing / occlusion over its whole length), frame numbers ("0,40,128") or times
                ("t=3.5,t=7"). At most 12 frames; shot-based picks use the Verifier's frames.
            channels: comma list of shaded, semantic, depth (default: "shaded,semantic" for up to 6 frames,
                "shaded" above that so the tiles stay legible).
        """
        from ..runtime.preview import build_mosaic, review_note, select_frames

        p = self.prod
        if self.previews >= self.preview_budget:
            return (f"PREVIEW BUDGET EXHAUSTED ({self.preview_budget} this round): fix what you saw, dry_run, "
                    "and finish.")
        if p.time_left() < p.reserve + 45 or self._round_left() < 60:
            return "TIME BUDGET EXHAUSTED: no more previews; stop and write your final summary."
        dry = p.dryrun_dir / "trace.json"
        try:
            tr = Trace(dry) if dry.exists() else None
            if tr is None:
                return "Call dry_run() first (preview needs a clean dry run of the current code)."
            fr = select_frames(tr, frames)
        except Exception as e:  # noqa: BLE001
            return f"ERROR: {e}"
        self.previews += 1
        k = self.previews
        out = p.logs_dir / "preview" / f"r{p.round}_{k}"
        t0 = time.time()
        r, pframes = self.renderer.preview(p.code_dir, out, fr, timeout=240)
        if not r.ok:
            return f"PREVIEW FAILED (render): {r.error_report[-3000:]}"
        tr = Trace(out / "trace.json")
        chans = [c.strip() for c in (channels or ("shaded,semantic" if len(fr) <= 6 else "shaded")).split(",")
                 if c.strip()]
        try:
            png, lines = build_mosaic(tr, pframes, p.logs_dir / "preview" / f"r{p.round}_{k}.png", chans)
        except Exception as e:  # noqa: BLE001
            return f"PREVIEW FAILED (mosaic): {type(e).__name__}: {e}"
        p.log("coder", "preview", started=t0, frames=fr, image=str(png.relative_to(p.root)))
        left = self.preview_budget - self.previews
        note = review_note(tr, fr)
        text = (f"PREVIEW of {len(fr)} frames ({left} previews left this round) — image attached.\n" + "\n".join(lines)
                + (f"\n{note}" if note else "")
                + "\nCheck: is every subject the storyboard's shot row must show clearly visible (not hidden, not "
                  "cropped), do poses / props read, " + {
                      "white": "do builds / silhouettes and the layout match the reference pictures (white model: no "
                               "colours)?",
                      "tint": "does every subject carry one pale tint (main characters told apart, repeated extras "
                              "sharing one) and do builds and the layout match the reference pictures?",
                  }.get(config.white_model_look(), "do colours and layout match the reference pictures?"))
        return ToolOutput(text, [str(png)])

    def _code_hash(self) -> str:
        import hashlib

        h, d = hashlib.sha1(), self.prod.code_dir
        for f in sorted(d.rglob("*")):
            if f.is_file() and "__pycache__" not in f.parts and not f.name.startswith("."):
                h.update(f.relative_to(d).as_posix().encode())
                h.update(f.read_bytes())
        return h.hexdigest()

    def _inspect(self, tag: str):
        from . import body_inspector

        p = self.prod
        res = body_inspector.inspect(p, self.renderer, tag=tag, log=lambda *a, **kw: p.log(*a, **kw))
        if res is not None and res["ok"]:
            self.body_ok_hash = self._code_hash()
        return res

    def inspect_body(self):
        """Ask the Body Inspector (a movement coach) to LOOK at the people's motion in the current code: a few
        frames inside the moves that carry a motion prior (start / fastest hand-or-foot frame / end). It says
        whether each body moves like a real human doing the planned move (facing vs travel / roll direction,
        support under the body, elbows / knees bending the natural way, one action done once, not exaggerated)
        and gives concrete fixes. Call it after dry_run is clean; items marked [fix] must be fixed before you
        finish. Limited per round."""
        if self.inspections >= self.inspect_budget:
            return f"INSPECT BUDGET EXHAUSTED ({self.inspect_budget} this round): apply the fixes you have and finish."
        if self._round_left() < 90:
            return "TIME BUDGET EXHAUSTED: no more inspections; stop and write your final summary."
        self.inspections += 1
        res = self._inspect(f"r{self.prod.round}_tool{self.inspections}")
        if res is None:
            return "Body Inspector not available for this take (no prior-bearing person motion, or dry run failed)."
        return ToolOutput(res["text"], [res["image"]])

    def _body_followup(self, session: dict, tools: list, timeout) -> str:
        """End of round: if the current code was not already found OK, look once; on [fix] findings give the
        same Coder session one bounded follow-up turn (capped steps, dry_runs, wall time, and total follow-ups
        per production so it cannot expand 3 rounds into 6 full rounds)."""
        from . import body_inspector

        p = self.prod
        max_followups = int(config.setting("body_inspector", "followup_max_per_run", 1,
                                           "PVG_BODY_INSPECTOR_MAX_FOLLOWUPS"))
        done_followups = sum(1 for h in (p.history or [])
                             if h.get("who") == "coder" and h.get("what") == "body inspector follow-up")
        if max_followups <= 0 or done_followups >= max_followups:
            return ""
        if not body_inspector.applies(p) or self.body_ok_hash == self._code_hash() or self._round_left() < 240:
            return ""
        res = self._inspect(f"r{p.round}_gate")
        if res is None or res["ok"]:
            return ""
        max_steps = max(4, int(config.setting("body_inspector", "followup_max_steps", 15,
                                              "PVG_BODY_INSPECTOR_FOLLOWUP_STEPS")))
        extra_dry = max(1, int(config.setting("body_inspector", "followup_dry_runs", 2,
                                              "PVG_BODY_INSPECTOR_FOLLOWUP_DRY_RUNS")))
        max_sec = max(60.0, float(config.setting("body_inspector", "followup_timeout", 300,
                                                 "PVG_BODY_INSPECTOR_FOLLOWUP_TIMEOUT")))
        p.log("coder", "body inspector follow-up", findings=res["findings"][:8],
              followup_n=done_followups + 1, max_followups=max_followups,
              max_steps=max_steps, extra_dry_runs=extra_dry, max_seconds=max_sec)
        task = (res["text"] + f"\n\nThe take is NOT rendered yet. Fix every [fix] item above in shot_code/ "
                f"(targeted patches, prefer edit_batch; do not rewrite what works). Budget: at most {extra_dry} "
                f"dry_run(s) and {max_steps} steps — dry_run until clean, then write your final summary.")
        saved = (self.budget, self.preview_budget, self.inspect_budget)
        try:
            self.budget = min(self.budget, self.dry_runs + extra_dry)
            self.preview_budget = self.previews
            self.inspect_budget = min(self.inspect_budget, self.inspections + 1)
            return self.llm.run_agent(self.system, task, tools, session=session, max_steps=max_steps,
                                      timeout=max(60.0, min(timeout or 1e9, self._round_left() - 30, max_sec)),
                                      images=[res["image"]])
        except Exception as e:  # noqa: BLE001 — the code on disk is still rendered and reviewed
            return f"(body follow-up stopped: {type(e).__name__}: {e})"
        finally:
            self.budget, self.preview_budget, self.inspect_budget = saved

    def amend_plan(self, changes: list, reason: str) -> str:
        """Change the control plan yourself when it is wrong in your scope: a person's root path / yaw, WHEN a motion
        segment happens and how it joins its neighbours, an object's placement / path / carry intervals. The batch
        applies completely or not at all; the harness checks it (ids, times, the plan checks: no root jump at a join,
        no overlap) and regenerates shot_code/ir_plan.json - the gate then checks your take against the AMENDED plan.
        Not allowed: what an action is (action, intent, motion prior / pose lock), cameras, shots / cuts, duration.
        A segment with a motion prior only SHIFTS (same length), together with every segment of its HY clip.
        Be sure first: the storyboard / brief must support the change. Anything else: report_plan_issue.

        Args:
            changes: list of ops, e.g. [{"op": "retime", "motion": "<motion id>", "interval": [t0, t1]}, {"op": "root_path", "motion": "<motion id>", "path": [[t, x, y, z], ...], "yaw": [[t, deg], ...]} (keys from the segment's start to its end; path and / or yaw), {"op": "object", "object": "<entity id>", "position": [x, y, z], "yaw": deg, "path": [[t, x, y, z], ...] ([] removes it), "attachment": [{"to": "<person>.<joint>", "interval": [t0, t1], "offset": [x, y, z]}]}]. Moving a segment usually means moving its neighbour's end / start in the same batch.
            reason: what the plan gets wrong and the storyboard line / brief / dry_run numbers that show it.
        """
        if isinstance(changes, str):
            try:
                changes = json.loads(changes)
            except ValueError as e:
                return f"NOT APPLIED (nothing changed): changes is not a JSON list ({e})"
        from ..ir import amend           # IR-only: a harness without IR never imports pvgharness.ir

        return amend.apply(self.prod, changes, reason)

    def report_spec_issue(self, test: str, reason: str) -> str:
        """Dispute an acceptance test you are certain is wrong (wrong name/key, impossible or
        contradictory criterion, wrong sign/units vs the storyboard). The test is then handed to
        the Verifier to fix and no longer counts against you. Do NOT use it for tests that merely
        fail because the scene is not right yet.

        Args:
            test: the test function name, e.g. "test_motion_wave_gesture".
            reason: one or two sentences: what is wrong with the test and what it should check.
        """
        p = self.prod
        p.disputed[test] = reason
        p.log("coder", "disputed test", test=test, reason=reason[:500])
        return f"recorded: {test} will be sent to the Verifier"

    def dispute_test(self, test: str, reason: str, evidence: str) -> str:
        """Dispute a test whose number contradicts what the take should be ([checks].authority = "coder").
        You decide how the take is made; a hard-coded or spec test is a measurement, not the judge. A disputed L1
        test counts as PASSED at once (dry runs and review); the Verifier can reinstate it only by pointing at the
        shot / frames where the picture shows the problem. L0 tests (wrong length, camera inside the set / under
        the floor, a jump inside a shot, a body under the floor / teleporting / bent backwards, missing lens or
        world-state record) cannot be disputed - fix the scene. Never bend a good picture to make a number pass
        (e.g. pulling a reverse shot to the room's far corner because the size ruler read the foreground back).

        Args:
            test: the test function name, e.g. "test_shot_size_matches_declared".
            reason: what is wrong with the test for this take, and what the picture should be judged on.
            evidence: what you measured or saw that shows it (numbers, shot / frame), not just that it fails.
        """
        from ..checks.authority import dispute

        return dispute(self.prod, test, reason, evidence)[1]

    def prior_card(self, motion_id: str) -> str:
        """The FULL HY-Motion reference card of a move (generation prompt, rhythm, events, orientation, health,
        range of motion, every key pose in rig Euler degrees). The MOTION PRIOR section shows compact cards; read
        a full one before adapting a move's joints by hand. Read-only, no budget.

        Args:
            motion_id: a motion id of the MOTION PRIOR section (comma-separate up to 3).
        """
        from ..motion.coderblock import prior_card_text

        return prior_card_text(self.prod, motion_id)

    def _prior_card_on(self) -> bool:
        if not getattr(self.prod, "hy_motion_enabled", False):
            return False
        from ..motion import reference
        from ..motion.coderblock import coder_block_mode

        return coder_block_mode()[0] == "compact" and bool(reference.load_index(self.prod))

    def tools(self) -> list:
        from ..checks.authority import coder_mode

        dispute = Tool.from_callable(self.dispute_test, name="report_spec_issue") if coder_mode() \
            else self.report_spec_issue
        tools = self.workspace.tools() + [self.dry_run, dispute]
        if self._prior_card_on():
            tools.append(self.prior_card)
        if self.ir_on:
            tools.append(self.report_plan_issue)
            if self.amend_on:
                tools.append(self.amend_plan)
        if self.can_see and getattr(self.renderer, "supports_preview", False) and self.preview_budget > 0:
            tools.append(self.preview)
            from . import body_inspector
            if self.inspect_budget > 0 and body_inspector.applies(self.prod):
                tools.append(self.inspect_body)
        return tools

    # ------------------------------------------------------------------ round
    PREV_SUMMARY_MAX = 1500

    def previous_summary(self) -> str:
        """The last Coder round's final summary (events log) — carried into the next round's task so a fresh
        session keeps the previous round's decisions / known defects without resuming its whole context."""
        for h in reversed(self.prod.history):
            if h.get("who") == "coder" and h.get("what") == "code round" and h.get("round", 0) < self.prod.round:
                s = (h.get("summary") or "").strip()
                if s and not s.startswith(("Coder round aborted", "Coder stopped early")):
                    return f"(round {h.get('round')}) " + s[-self.PREV_SUMMARY_MAX:]
                return ""
        return ""

    def _seed_from_plan(self) -> str:
        """IR mode: refresh shot_code/ir_plan.json (+ seed make_spec.py once) and describe the plan + brief."""
        p = self.prod
        brief = f"\nBRIEF (the user's prompt — the plan and the storyboard serve it):\n{p.prompt}\n"
        if not p.ir_path.exists():
            return brief + ("CONTROL PLAN: the Planner produced no plan, so the pre-raster gate will block this take. "
                            "Write the scene from the storyboard anyway.")
        from ..ir.model import ControlIR
        from ..ir.skeleton import PLAN_FILE, SEED_MARKER, seed, summary

        from .. import assist

        lens = []
        if assist.enabled("optics"):
            from ..storyboard import shot_lens

            sb = p.storyboard
            lens = shot_lens(sb.read_text(), fps=float(json.loads(p.ir_path.read_text()).get("fps") or 24.0)) \
                if sb.exists() else []
        try:
            info = seed(p.ir_path, p.code_dir, lens=lens)
            ir = ControlIR.load(p.ir_path)
            text = summary(ir)
        except Exception as e:  # noqa: BLE001 — a plan that cannot be lowered must not stop the round
            p.log("coder", "plan seed failed", error=f"{type(e).__name__}: {e}"[:1000])
            return brief + f"CONTROL PLAN could not be lowered ({type(e).__name__}: {e}); the gate will block this take."
        ws = getattr(self, "workspace", None)
        if ws is not None:
            ws.seeded_marker = SEED_MARKER
            if info["wrote_entry"] or (p.code_dir / "make_spec.py").exists():
                ws.seeded.add("shot_code/make_spec.py")     # [assist].edit_only: edit it, do not rewrite
        prior_text = ""
        if getattr(p, "hy_motion_enabled", False):
            from ..motion import reference
            from ..motion.coderblock import round_block

            if info["wrote_entry"] and reference.seed_start() and reference.load_cards(p):
                entry = p.code_dir / "make_spec.py"
                entry.write_text(reference.seed_entry(p, entry.read_text()))
                info["prior_seeded"] = True
            prior_text = round_block(p)
            if config.plan_advice():
                prior_text = advice_rules(prior_text)
            if self.amend_on:
                prior_text = amend_rules(prior_text)
        p.log("coder", "plan seeded", ir_revision=info["ir_revision"], wrote_entry=info["wrote_entry"],
              prior_seeded=bool(info.get("prior_seeded")), lens_keys_seeded=info.get("lens_keys_seeded"))
        locks = [f"{m['actor_id']} / {m['id']} [{m['interval'][0]:g},{m['interval'][1]:g}) s: "
                 + ", ".join(m.get("joint_mask") or [])
                 for m in ir.motions if m.get("pose_source")] if getattr(p, "hy_motion_enabled", False) else []
        pose_rule = ("\n\nPOSE LOCKS (override the body-performance freedom above):\n" + "\n".join(locks)
                     + "\nKeep these joints' existing per-frame pose values from ir_plan.json. Do not replace the "
                       "whole pose dictionary inside a locked interval; only update unmasked joints. Outside these "
                       "intervals keep the procedural gait unless the brief requires a change. A pose gate compares "
                       "the actual local rotations with the asset (2 degrees tolerance). Change the prior with the "
                       "knobs in shot_code/pose_knobs.json (MOTION PRIOR section), never by editing the pose keys. "
                       "If the prior conflicts with "
                       "the brief, report_plan_issue rather than overwriting it. Grip/contact IK and three-axis root "
                       "are not solved by this prior.") if locks else ""
        pose_rule += _simple_note(p, ir)
        return (brief + "\nCONTROL PLAN (written by the Planner from the brief + storyboard; control_ir.json, read-only):\n"
                + text + "\n\n"
                f"shot_code/{PLAN_FILE} is the plan lowered to DSL (per-frame root tracks, camera keys, shots); the "
                "harness rewrites it whenever the plan changes, so never edit it. "
                + (f"Its camera keys already carry the storyboard's lens / f-stop / shutter / white balance \n"
                   f"({info['lens_keys_seeded']} keys seeded). " if info.get("lens_keys_seeded") else "")
                + ("shot_code/make_spec.py was seeded to load it — build your scene there. " if info["wrote_entry"] else
                   "Your make_spec.py must keep loading it (or reproduce it exactly). ")
                + (PLAN_ADVICE_TEXT if config.plan_advice() else
                   "Before anything is rendered a gate compares your ACTUAL scene with the plan: entity ids, every "
                "person's root position (≤2 cm) and yaw (≤1°) per frame, action progress, object paths, "
                + ("lens per frame (the camera keys' position / aim are only a SEED: the cameras are yours, held to "
                   "the Shot list by the shot-contract tests — see CAMERAS in your instructions), "
                   if p.camera_by_coder else "camera position / aim / lens per frame, ")
                   + "shot boundaries, resolution. dry_run() shows that gate's verdict "
                   "(CONTROL PLAN GATE). ")
                + "Everything else is yours and must follow the BRIEF and the storyboard: each "
                "segment's intent as body performance (poses per frame), "
                + {"white": "people's build / silhouette, props, set pieces (a white model: no colours, lights or "
                            "costume detail). ",
                   "tint": "people's build / silhouette and one pale body tint per subject, props, set pieces (a white "
                           "model: no other colours, lights or costume detail). ",
                   }.get(config.white_model_look(),
                         "people's appearance (clothes / hair / colours), props, set dressing, lights. ")
                + ("" if config.plan_advice() else "If the plan itself contradicts the brief or storyboard, ")
                + ("" if config.plan_advice() else "never silently deviate from it: fix it with amend_plan when it is a person's root path / yaw, "
                   "WHEN a segment happens and how it joins its neighbours, or an object's placement / path / carry "
                   "interval (not what an action is, its motion prior, cameras or cuts) — be sure first, the gate "
                   "then holds the take to the amended plan; report_plan_issue for everything else."
                   if self.amend_on else
                   "call report_plan_issue — do not silently deviate from it.") + pose_rule
                + (_amend_summary(p) if self.amend_on else "")
                + ("\n\n" + prior_text if prior_text else ""))

    INLINE_MAX = 24_000          # one file inlined at most this long (bigger: listed, read_file it if needed)
    INLINE_TOTAL = 90_000

    def _inline_files(self, files: List[str]) -> str:
        """[production].coder_inline_files: the files a fresh conversation always reads first (storyboard, spec, the
        scene code, the small host-owned helpers) and a baseline dry run of the current code, in the task message --
        instead of 5-6 model requests (~25 s each) of read_file / list_files / dry_run before the first edit."""
        p, ws = self.prod, self.workspace
        want = ["storyboard.md"] + (["spec_test.py"] if p.spec.exists() else [])
        entry = f"shot_code/{self.renderer.entry_file}"
        code = sorted(files, key=lambda f: (f != entry, f))
        want += [f for f in code if f.endswith((".py", ".js", ".ts", ".md")) or f.endswith("_edits.json")
                 or f.endswith("pose_knobs.json")]
        shown, skipped, total = [], [], 0
        for path in want:
            txt = ws.read_raw(path)
            if txt.startswith("ERROR:"):
                continue
            if len(txt) > self.INLINE_MAX or total + len(txt) > self.INLINE_TOTAL:
                skipped.append(f"{path} ({len(txt) // 1000} KB)")
                continue
            total += len(txt)
            ws.mark_read(path)
            shown.append(f"===== {path} =====\n{txt.rstrip()}")
        rest: Dict[str, List[str]] = {}
        for f in files:
            if f not in want:
                rest.setdefault(f.rsplit("/", 1)[0], []).append(f)
        for d, fs in rest.items():
            skipped += fs if len(fs) <= 3 else [f"{d}/ ({len(fs)} files)"]
        try:
            base = self._dry_report("baseline")
        except Exception as e:  # noqa: BLE001 — the inline is a shortcut, never a blocker
            base = f"(baseline dry run unavailable: {type(e).__name__}: {e})"
        p.log("coder", "inlined files", files=[s.split(" =====")[0][6:] for s in shown], chars=total,
              skipped=skipped[:20])
        return ("FILES (current content, inlined by the harness so you do not need to read_file them; re-read one only "
                "after you edited it and need to see it again)"
                + (f"; not inlined (read_file if you need them): {', '.join(skipped)}" if skipped else "") + ":\n\n"
                + "\n\n".join(shown)
                + ("\n\nshot_code/ already has code: PATCH it — do not rewrite what already works." if files else
                   "\n\nshot_code/ is empty: write the scene from scratch.")
                + "\n\nBASELINE DRY RUN of the code above (run by the harness before this round; your dry_run budget "
                  "is untouched):\n" + base)

    def code_round(self, issues: List[dict], last_spec_report: str = "", render_error: str = "",
                   time_cap: Optional[float] = None) -> str:
        """time_cap: at most this many seconds for the round (the producer keeps time for later rounds)."""
        p, t0 = self.prod, time.time()
        self.dry_runs = self.previews = self.inspections = 0
        clear_dry_ok(p)
        self.aborted = None
        ir_block = self._seed_from_plan() if self.ir_on else ""
        g_block, g_crops = None, []
        if p.ref_grounder_enabled and p.images:      # Grounder agent: read-only reference files + guidance block
            from ..intent.binding import coder_block

            self.workspace = WorkspaceTools(p.root, writable=["shot_code/*", "shot_code/**/*"],
                                            view=p.agent_view(reference=True), read_cache=True)
            g_block, g_crops = coder_block(p)
        tools = self.tools()
        has_preview = self.preview in tools
        files = sorted("shot_code/" + f.relative_to(p.code_dir).as_posix() for f in p.code_dir.rglob("*")
                       if f.is_file() and "__pycache__" not in f.parts)
        parts = [f"ROUND {p.round}. Files: storyboard.md (storyboard v{p.storyboard_version}), "
                 f"spec_test.py (acceptance tests{', may still be being written' if not p.spec.exists() else ''}), "
                 f"shot_code/ (your code; entry file shot_code/{self.renderer.entry_file}). "
                 f"You have {self.budget} dry_run calls" + (f" and {self.preview_budget} preview calls" if has_preview
                                                            else "") + " this round."]
        if ir_block:
            parts.append(ir_block)
        risks = staging_risks(p)
        if risks:
            parts.append("STAGING RISKS (the host measured the storyboard's own cameras on the plan's blocking before "
                         "you started; FLAG = a declaration the board's numbers do not give - "
                         + ("a candidate for a logged storyboard deviation" if config.storyboard_advice()
                            else "solve it with camera position / staging") + "):\n" + risks)
        if g_block:
            parts.append(g_block)
        session = {} if self.new_session else p.session(self.role)
        resumed = bool(session.get("resume"))
        if not resumed:
            self.workspace.reset_read_cache()
        inline = self._inline_files(files) if (self.inline_files and not resumed) else ""
        if inline:
            parts.append(inline)
        elif not files:
            parts.append("shot_code/ is empty: read storyboard.md (and spec_test.py if present), then write the "
                         "scene from scratch.")
        else:
            parts.append(f"shot_code/ already exists ({', '.join(files)}): read it and PATCH it — do not rewrite "
                         "what already works.")
            if p.storyboard_version > 1:
                parts.append("The storyboard may have been revised since the last round — re-read it and align the code.")
        # also on a resumed session: the conversation above IS that round, but its conclusions are buried in it
        # (and in dry-run reports that no longer reflect the code) -- restate them where this round is read
        prev = self.previous_summary()
        if prev:
            parts.append("\nYOUR NOTES FROM THE PREVIOUS ROUND (your own final summary; "
                         + ("the conversation above is that round, these are the conclusions to keep" if resumed else
                            "this is a fresh session, so")
                         + " — keep the decisions that worked unless an issue below says otherwise):\n" + prev)
        if p.duration_sec:
            n = round(p.duration_sec * 24)
            parts.append(f"TARGET LENGTH: {p.duration_sec!r} s = {n} frames @ 24 fps (checked by the harness test "
                         "test_scene_target_duration, ±1 frame).")
        res = (p.source or {}).get("target_resolution") or []
        if len(res) == 2 and all(res):
            parts.append(f"TARGET RESOLUTION: {res[0]}×{res[1]} (DSL: \"preview_resolution\": [{res[0]}, {res[1]}]).")
        from ..worldstate import coder_brief, load as load_world_state

        ws_text = coder_brief(load_world_state(p.code_dir), p.entry or self.renderer.entry_file, code_dir=p.code_dir)
        if ws_text:
            parts.append("\n" + ws_text)
        refs = []
        if resumed and p.images and self.can_see and self.send_refs:
            parts.append("\nREFERENCE PICTURES: the ones attached to your first round in this conversation (image 1 … = "
                         "<Picture 1> …) still apply.")
        elif p.images and self.can_see and self.send_refs:
            refs = p.image_paths_small(REF_SIDE)
            parts.append(f"\nREFERENCE PICTURES attached (image 1 … image {len(refs)} = <Picture 1> … "
                         f"<Picture {len(refs)}>; the storyboard's References section says which is which). "
                         + {"white": "Match their builds / silhouettes, set layout and props (a white model: not "
                                     "their colours).",
                            "tint": "Match their builds / silhouettes, each subject's main colour (as one pale tint), "
                                    "set layout and props.",
                            }.get(config.white_model_look(),
                                  "Match their identities (colours, build), set layout and props."))
        if refs and g_crops:
            refs = refs + list(g_crops)            # after the pictures: image N+1 … = the evidence crops listed above
        if render_error:
            parts.append("\nTHE ARTIST COULD NOT RENDER YOUR CODE:\n" + render_error[-4000:])
        if issues:
            parts.append("\nISSUES ROUTED TO YOU FROM DAILIES REVIEW:\n" + "\n".join(
                f"- [{i.get('shot') or '-'}|{i.get('category', '')}] {i['description']}"
                + (f"\n  evidence: {i['evidence'][:600]}" if i.get("evidence") else "") for i in issues))
        if last_spec_report:
            parts.append("\nLAST SPEC REPORT:\n" + last_spec_report)
        timeout = p.budget_for(keep=p.reserve, floor=30)
        if time_cap is not None and timeout is not None:
            timeout = min(timeout, max(time_cap, 30.0))
        self.round_deadline = time.time() + timeout if timeout else 0.0
        if p.deadline:
            parts.append(f"\nTIME BUDGET: about {(timeout or 0) / 60:.1f} minutes for this round. "
                         + (_TIME_SMALL if assist.enabled("coder-flash") else _TIME_ONE_GO))
        has_inspect = self.inspect_body in tools
        parts.append("\nWork until dry_run() is clean and the spec passes" +
                     (", then preview() the keyframes and fix what you see" if has_preview else "") +
                     (", then inspect_body() and fix every [fix] item (the harness looks again before rendering)"
                      if has_inspect else "") +
                     " (or the budget is used up), then summarise.")
        summary, error = "Coder round aborted", None
        try:
            kw = {"images": refs} if refs else {}
            summary = self.llm.run_agent(self.system, "\n".join(parts), tools, session=session,
                                         max_steps=MAX_STEPS, timeout=timeout, **kw)
            if self.inspect_body in tools:
                more = self._body_followup(session, tools, timeout)
                if more:
                    summary = summary + "\n\n[after Body Inspector] " + more
        except LLMQuotaError as e:     # quota used up: the round is aborted (never rendered / reviewed / counted)
            error = f"{type(e).__name__}: {e}"
            summary = f"Coder round aborted (LLM quota): {e}"
            self.aborted = error
            raise
        except LLMError as e:          # e.g. timeout: the code on disk is still rendered and reviewed
            error = f"{type(e).__name__}: {e}"
            summary = f"Coder stopped early: {e}"
        except Exception as e:  # noqa: BLE001 — a backend bug must not cost the round: review what is on disk
            log.exception("coder round %s: unexpected backend error", p.round)
            error = f"{type(e).__name__}: {e}"
            summary = f"Coder stopped early ({type(e).__name__}): {e}"
        finally:                       # also on KeyboardInterrupt etc.: keep the snapshot + event in sync
            snapshot_code(p, p.round)
            p.log("coder", "code round", started=t0, summary=summary[:2000], model=self.llm.model_used,
                  dry_runs=self.dry_runs, previews=self.previews, n_refs=len(refs),
                  session_id=session.get("session_id"), llm_tag=f"coder_r{p.round}",
                  error=error[:2000] if error else None)
        return summary
