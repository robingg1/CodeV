"""Paths and settings.

Precedence for every setting: CLI flag > environment variable > pvg.toml > built-in default.
pvg.toml is read from $PVG_CONFIG, else <project>/pvg.toml (see that file for all keys).
"""

from __future__ import annotations

import os
import tomllib
from functools import lru_cache
from pathlib import Path
from typing import Any

PKG_DIR = Path(__file__).resolve().parent            # .../pvgharness
PROJECT_DIR = PKG_DIR.parent                         # .../Programmable_VideoGen
TOOLS_DIR = PROJECT_DIR / "tools"


@lru_cache(maxsize=1)
def file_config() -> dict:
    p = Path(os.environ.get("PVG_CONFIG", PROJECT_DIR / "pvg.toml"))
    return tomllib.loads(p.read_text()) if p.exists() else {}


def setting(section: str, key: str, default: Any, env: str = "") -> Any:
    """Environment variable ``env`` (if set) > pvg.toml [section].key > default.
    ``section`` may be dotted for nested tables ("render.threejs"). Env values are cast to the
    default's type (bool: "1"/"true")."""
    raw = os.environ.get(env) if env else None
    if raw is None:
        d = file_config()
        for part in section.split("."):
            d = d.get(part, {}) if isinstance(d, dict) else {}
        return d.get(key, default) if isinstance(d, dict) else default
    if isinstance(default, bool):
        return raw.lower() in ("1", "true", "yes")
    return type(default)(raw) if default is not None else raw


BLENDER = Path(os.environ.get("PVG_BLENDER", TOOLS_DIR / "blender-4.2.23-linux-x64" / "blender"))
# glvnd libEGL loader for headless Workbench/EEVEE (NVIDIA EGL vendor lib is system-provided)
EXTRA_LD = os.environ.get("PVG_LD_LIBRARY_PATH", str(TOOLS_DIR / "lib"))
# default parent folder of generations (`pvg shoot` without --output, `pvg batch`)
OUTPUT_ROOT = Path(setting("output", "root", "output", "PVG_OUTPUT"))
if not OUTPUT_ROOT.is_absolute():
    OUTPUT_ROOT = PROJECT_DIR / OUTPUT_ROOT
RENDER_TIMEOUT = setting("render", "timeout", 900, "PVG_RENDER_TIMEOUT")
SANDBOX_NO_NET = os.environ.get("PVG_SANDBOX_NO_NET", "1") == "1"
RENDERER = setting("render", "backend", "threejs", "PVG_RENDERER")   # blender backend: frozen


def ir_enabled() -> bool:
    return setting("ir", "enabled", False, "PVG_IR")


def camera_owner() -> str:
    """[ir].camera_owner: "plan" (default) = the IR gate holds the Coder to the planned camera matrix; "coder" = the
    planned camera is only a seed, the Coder places it and the shot contract (checks/shot_contract.py) checks what
    the Shot list declares. Anything else reads as "plan"."""
    v = str(setting("ir", "camera_owner", "plan", "PVG_IR_CAMERA_OWNER")).strip().lower()
    return v if v in ("plan", "coder") else "plan"


def camera_by_coder() -> bool:
    return camera_owner() == "coder"


def coder_amend() -> bool:
    """[ir].coder_amend: the Coder gets amend_plan (root path / segment timing / objects, pvgharness/ir/amend.py).
    Off (default): no tool, the prompts only offer report_plan_issue, recorded amendments are not re-applied."""
    return bool(setting("ir", "coder_amend", False, "PVG_IR_CODER_AMEND"))


def planner_mode() -> str:
    """[ir].planner: "full" (default) = the Planner LLM builds the IR tool call by tool call from the storyboard;
    "lite" = the Director writes a stage block (pvg-stage/1), ir/stage_compile.py compiles it and the Lite Planner
    only patches / grounds what the compile report leaves open. Anything else reads as "full"."""
    v = str(setting("ir", "planner", "full", "PVG_IR_PLANNER")).strip().lower()
    return v if v in ("full", "lite") else "full"


def lite_director_options() -> dict:
    """[ir].lite_director: backend options the Director runs with under [ir].planner = "lite" (it writes the stage
    JSON the plan is compiled from: more effort, more time). Query-string form, e.g. "effort=medium&timeout=1200"."""
    from urllib.parse import parse_qsl

    return dict(parse_qsl(str(setting("ir", "lite_director", "effort=medium&timeout=1200", "PVG_IR_LITE_DIRECTOR"))))


def ir_allow_unverified() -> bool:
    return setting("ir", "allow_unverified", False, "PVG_IR_ALLOW_UNVERIFIED")


def ref_grounder_enabled() -> bool:
    """Reference-intent grounder (pvgharness/intent): off by default; off = the harness never imports it."""
    return setting("ref_grounder", "enabled", False, "PVG_REF_GROUNDER")


def motion_router_enabled() -> bool:
    return setting("motion_router", "enabled", False, "PVG_MOTION_ROUTER")


def hard_coder_high() -> bool:
    """[motion_router].hard_coder_high: Coder rounds run at effort=high when any person motion routes hard."""
    return setting("motion_router", "hard_coder_high", False, "PVG_HARD_CODER_HIGH")


def hy_motion_enabled() -> bool:
    """HY-Motion pose prior for screened hard spans ([hy_motion]); only acts with [ir] + [motion_router] on."""
    return setting("hy_motion", "enabled", False, "PVG_HY_MOTION")


def motion_prior_v2() -> bool:
    """[motion_prior_v2].enabled (PVG_MOTION_PRIOR_V2 / --motion-prior-v2): the plan is a suggestion the Coder and
    the Verifier overrule, priors only for techniques (+ their attached run-up / landing), one HY clip per
    technique chain, clip-level timing, cross-fades, the clip's own root. Off (default) = the previous behaviour;
    every sub-setting below set to "auto" follows this switch, an explicit value wins either way."""
    return bool(setting("motion_prior_v2", "enabled", False, "PVG_MOTION_PRIOR_V2"))


def v2_setting(section: str, key: str, old: Any, new: Any, env: str = "") -> Any:
    """A setting whose built-in default depends on motion_prior_v2(): env > pvg.toml > (new if v2 else old).
    A missing key, "" or "auto" means "follow the switch"; values are cast to the type of ``old``."""
    raw = os.environ.get(env) if env else None
    if raw is None:
        d = file_config()
        for part in section.split("."):
            d = d.get(part, {}) if isinstance(d, dict) else {}
        raw = d.get(key) if isinstance(d, dict) else None
    if raw is None or (isinstance(raw, str) and raw.strip().lower() in ("", "auto")):
        return new if motion_prior_v2() else old
    if isinstance(old, bool):
        return raw if isinstance(raw, bool) else str(raw).strip().lower() in ("1", "true", "yes")
    if isinstance(old, (int, float)) and not isinstance(raw, (int, float)):
        return type(old)(raw)
    return raw


def plan_advice() -> bool:
    """[ir].plan_role = "advice" (v2 default) | "contract" (old): the control plan is a SUGGESTION - the Coder
    changes root paths / yaw / timing / heights in its code when the picture needs it, the plan gate only
    reports the differences (only a plan that does not resolve still blocks), the Verifier judges the picture."""
    return str(v2_setting("ir", "plan_role", "contract", "advice", "PVG_IR_PLAN_ROLE")).strip().lower() == "advice"


def storyboard_advice() -> bool:
    """[storyboard].role = "auto" (follows [ir].plan_role) | "advice" | "contract" (PVG_STORYBOARD_ROLE). Advice: the
    BRIEF is the contract; the storyboard's declarations (shot size, angle, side, focal, composition, move), blocking
    and Acceptance numbers are the Director's best design - the Coder may leave one when it does not work, logs each
    deviation (shot_code/STORYBOARD_DEVIATIONS.md), and the Verifier judges the picture against the brief."""
    v = str(setting("storyboard", "role", "auto", "PVG_STORYBOARD_ROLE")).strip().lower()
    return v == "advice" if v in ("advice", "contract") else plan_advice()


def director_self_check() -> int:
    """[director].self_check = "flags" (v2 default: one Director pass on the board facts when they FLAG a shot, lite
    planner only) | "off" (old default); [director].self_check_passes (default 1). -> passes allowed (0 = off)."""
    mode = str(v2_setting("director", "self_check", "off", "flags", "PVG_DIRECTOR_SELF_CHECK")).strip().lower()
    if mode in ("off", "0", "false", "no"):
        return 0
    return max(0, int(setting("director", "self_check_passes", 1, "PVG_DIRECTOR_SELF_CHECK_PASSES")))


def motion_prior_v2_summary() -> dict:
    """The resolved motion-prior-v2 settings (inputs/config.json)."""
    from .checks.authority import authority, plan_gate_advises
    from .motion import reference, router, router_agent

    pol, lead, tail = router.loco_settings()
    return {"enabled": motion_prior_v2(), "authority": authority(), "plan_role": "advice" if plan_advice()
            else "contract", "storyboard_role": "advice" if storyboard_advice() else "contract",
            "director_self_check": director_self_check(), "plan_gate": "advise" if plan_gate_advises() else "veto", "loco": pol,
            "loco_lead_s": lead, "loco_tail_s": tail, "clips": router_agent.clips_mode(),
            "router_mode": router_agent.mode(),
            "group": reference.group_mode(), "align": reference.align_mode(), "blend_s": reference.blend_s(),
            "seed_root": reference.seed_root()}


def simple_proxy_pure_enabled() -> bool:
    """Rigid-bbox proxy for a case that is *entirely* easy-tier ([proxy_simple]); only acts with
    [ir] + [motion_router]. Off (default): the renderer never reads a sidecar and never rewrites the
    Coder's scene.json."""
    return setting("proxy_simple", "pure_enabled", False, "PVG_SIMPLE_PROXY_PURE")


def simple_proxy_mixed_enabled() -> bool:
    """Freeze-easy-spans-only proxy for a case that mixes easy + medium tiers (no hard) where easy time
    dominates medium time by >= ``simple_proxy_mixed_ratio()`` ([proxy_simple]); only acts with
    [ir] + [motion_router]. Never drops body detail (full rig kept, only pose is frozen in easy spans)."""
    return setting("proxy_simple", "mixed_enabled", False, "PVG_SIMPLE_PROXY_MIXED")


def simple_proxy_mixed_ratio() -> float:
    """Minimum easy_s / medium_s ratio for the mixed mode to trigger (default 2.0 = easy >= 2x medium)."""
    return setting("proxy_simple", "mixed_ratio", 2.0, "PVG_SIMPLE_PROXY_MIXED_RATIO")


def simple_proxy_detail() -> str:
    """Body detail of a fully-easy person: L1 (default, torso/head OBBs + rigid limb bars) | L0 | L3."""
    level = setting("proxy_simple", "detail", "L1", "PVG_SIMPLE_PROXY_DETAIL")
    return level if level in ("Lb", "L1", "L3") else "L1"


def verifier_enabled() -> bool:
    """[verifier].enabled (PVG_VERIFIER, default on). Off (ablation): no Verifier agent - spec_test.py is an empty
    stub (only the harness built-in tests run, in dry_run and at review) and no VLM dailies review; approval is
    then decided by the measurements alone (checks.authority.visual_verdict with no picture verdict)."""
    return bool(setting("verifier", "enabled", True, "PVG_VERIFIER"))


def white_model() -> bool:
    """[coder].white_model (PVG_WHITE_MODEL): the Coder builds a plain white-grey clay proxy - shapes, staging, motion
    and cameras, no colours / materials / lights / costume detail - and the Verifier judges shapes, not the look.
    Prompt-only: the renderer is unchanged (the Coder sets the scene's own `"shading": "clay"`)."""
    return setting("coder", "white_model", False, "PVG_WHITE_MODEL")


def primitive_props() -> bool:
    """[coder].primitive_props (PVG_PRIMITIVE_PROPS, experiment, default off): every object that is not a subject
    (furniture, props, set pieces, buildings) is ONE basic primitive (a cabinet = a box, a lamp = a cylinder), a few
    only where the story uses the shape; the Verifier never asks for object detail. Prompt-only."""
    return bool(setting("coder", "primitive_props", False, "PVG_PRIMITIVE_PROPS"))


def white_model_tint_mode() -> str:
    """[coder].white_model_tint (PVG_WHITE_MODEL_TINT), only with white_model: "on" (1) = each subject (person /
    animal / any acting subject) carries ONE pale body tint, the rest stays clay grey (the Coder sets
    `"shading": "tint"` and `"tint": true` on the subjects' entities); "off" (0, default) = plain white model;
    "auto" = the look judge (agents/look_judge) picks per take: one subject -> white, several -> tint."""
    m = str(setting("coder", "white_model_tint", "off", "PVG_WHITE_MODEL_TINT")).strip().lower()
    return {"1": "on", "true": "on", "yes": "on", "on": "on", "auto": "auto", "agent": "auto"}.get(m, "off")


def white_model_look() -> str:
    """"tint" | "white" | "" (white model off). Under "auto" the producer pins the judged look of this take in
    _PVG_WHITE_MODEL_LOOK before every Coder round (white until judged)."""
    if not white_model():
        return ""
    m = white_model_tint_mode()
    if m == "auto":
        return "tint" if os.environ.get("_PVG_WHITE_MODEL_LOOK") == "tint" else "white"
    return "tint" if m == "on" else "white"


def white_model_tint() -> bool:
    return white_model_look() == "tint"


def vision_enabled() -> bool:
    """PVG_VISION=0 disables image inputs (reference images, contact-sheet review)."""
    return setting("llm", "vision", True, "PVG_VISION")
