"""Assist switches: host-side, deterministic help for the Coder (speed + precision up front).

Every switch is **off by default and off = byte-identical** to the previous behaviour (no scene rewrite, no
extra file in shot_code/, no extra spec revision, no prompt change). ``PVG_ASSIST=1`` turns them all on.

Why host-side: the Coder spends rounds on lens bookkeeping and on re-solving what the host already knows. None of that needs a model, and none of it can be trusted to a
model either — so the harness does it, records what it did, and lets the Coder spend its budget on the
performance (and on adapting the motion prior) instead.

  optics       seed the storyboard's lens numbers into ir_plan.json's camera keys (focal / f-stop / shutter /
               white balance / focus target). They are what the storyboard says, so they are not a decision.
  edit_only    the Coder may not overwrite the host-seeded scene entry; it edits it (a full rewrite costs a
               whole generation of ~16k characters and throws the seed's prior / optics away).
  precheck     run the spec against the IR seed BEFORE the first Coder round and hand plan-vs-spec conflicts
               back to the spec author once, instead of spending Coder rounds on tests the plan cannot pass.
  planning_tol the spec author writes planning-level tolerances (position 0.3 m, time 0.3 s, angle 15 deg, prop
               in hand 0.25 m) where the storyboard gives no tighter number. Was bundled with precheck; separate
               so the pre-check can run without loosening the spec.
  coder-flash  (formerly small_steps; off by default, PVG_ASSIST_CODER_FLASH=1) the Coder works in small
               verified steps (one part per write / edit, dry_run after each) instead of planning the whole
               scene in its head and writing it in one go: its time is its thinking + output tokens (~13 s
               per 1k), a dry_run is ~6 s. Raises the dry_run budget to match.
"""
from __future__ import annotations

import os

from .. import config

NAMES = ("optics", "edit_only", "precheck", "planning_tol", "coder-flash")
ALIASES = {"small_steps": "coder-flash", "coder_flash": "coder-flash",
           "coder-speed": "coder-flash", "coder_speed": "coder-flash"}
_ENV_ALIASES = {"coder-flash": ("PVG_ASSIST_CODER_FLASH", "PVG_ASSIST_CODER_SPEED", "PVG_ASSIST_SMALL_STEPS")}
_TOML_ALIASES = {"coder-flash": ("coder-flash", "coder_flash", "coder-speed", "coder_speed", "small_steps")}


def _canon(name: str) -> str:
    n = ALIASES.get(name, name)
    if n not in NAMES:
        raise KeyError(f"unknown assist switch {name!r} (known: {', '.join(NAMES)})")
    return n


def _toml(key: str):
    """[assist].key from pvg.toml, or None when the file does not set it (unlike config.setting's default)."""
    d = config.file_config().get("assist")
    if not isinstance(d, dict):
        return None
    for k in _TOML_ALIASES.get(key, (key,)):
        if k in d:
            return d[k]
    return None


def enabled(name: str) -> bool:
    """PVG_ASSIST_<NAME> > PVG_ASSIST > [assist].<name> > [assist].all > off."""
    key = _canon(name)
    for env_key in _ENV_ALIASES.get(key, (f"PVG_ASSIST_{key.upper().replace('-', '_')}",)):
        env = os.environ.get(env_key)
        if env is not None:                   # an explicit per-switch answer beats everything
            return env.lower() in ("1", "true", "yes")
    env = os.environ.get("PVG_ASSIST")         # the umbrella beats a toml per-switch (env beats file)
    if env is not None:
        return env.lower() in ("1", "true", "yes")
    v = _toml(key)
    return bool(v if v is not None else (_toml("all") or False))


def active() -> list:
    return [n for n in NAMES if enabled(n)]


def summary() -> dict:
    """What this run turned on (recorded in the events log and the manifest)."""
    return {n: enabled(n) for n in NAMES}


# planning-level tolerances the spec author is told to use with [assist].planning_tol (Verifier.PLANNING_TOL)
PLANNING_TOL = {"position_m": 0.3, "time_s": 0.3, "angle_deg": 15.0, "prop_in_hand_m": 0.25}
