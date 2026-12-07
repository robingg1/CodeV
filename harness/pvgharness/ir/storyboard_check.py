"""Advisory numeric cross-check: storyboard shot-list prose vs the camera keyframes the Planner actually
wrote into control_ir.json.

Root cause this targets (confirmed against real batch failures, see e.g. d7_penalty_team_state): the
Planner hand-transcribes numbers from the Director's storyboard ("position (-1.5,-9,1.6)") into
``set_camera(...)`` tool calls while authoring control_ir.json, and can simply mistype a digit
(-9 -> -11). The existing static plan gate (``Planner.check_plan`` / ``pvgharness.ir.compiler.plan_check``)
only checks the IR's *internal* consistency (ids, coverage, segment joins, kinematics) — it never
compares the IR's numbers back against the storyboard text, so a transcription slip sails through and is
only caught much later by the VLM visual review, after a full Coder + Artist round has already run.

This module is best-effort and NEVER raises: storyboard prose isn't a formal grammar, so parsing some
shots/fields will fail (silently skipped) on some cases. It is wired in as *advisory* only (surfaced as
notes, not blocking failures) until its precision has been validated across more batches.
"""

from __future__ import annotations

import math
import re
from typing import Optional

_NUM = r"-?\d+(?:\.\d+)?"
# "start pos (...)", "end pos (...)", "position (...)", "pos (...)", or the "cam = (...)" idiom used for
# formula-driven tracking shots (e.g. "cam = (ball.x-1.5, -4, 1.3)").
_POS_RE = re.compile(r"\b(start\s+|end\s+)?(?:pos(?:ition)?\w*|cam\s*=)\s*\(([^)]*)\)", re.IGNORECASE)
# "aimed at (...)", "looking at (...)", "looking +Y at (...)", "look -Y at (...)".
_LOOK_RE = re.compile(r"\b(?:aim(?:ed)?|look(?:ing|s)?)\b[^()]{0,20}\(([^)]*)\)", re.IGNORECASE)
_HEADING_RE = re.compile(rf"heading\s*({_NUM})\s*°?", re.IGNORECASE)


def _unicode_minus(s: str) -> str:
    return s.replace("\u2212", "-")


def _parse_triple(raw: str) -> Optional[tuple]:
    """"x,y,z" -> (fx, fy, fz); a non-numeric component (e.g. "ball.x-1.5") becomes None for that axis."""
    parts = [p.strip() for p in _unicode_minus(raw).split(",")]
    if len(parts) != 3:
        return None
    out = []
    for p in parts:
        try:
            out.append(float(p))
        except ValueError:
            out.append(None)
    return tuple(out)


def parse_storyboard_shots(storyboard_md: str) -> list:
    """Parse the '## Shot list' markdown table into row dicts keyed by lowercased header name
    (e.g. {"shot": "shot1", "camera": "cam_shot1", "t_start": "0.0", ...}). Returns [] if no such
    table is found or it isn't in the expected pipe-table shape — never raises."""
    lines = storyboard_md.splitlines()
    try:
        start = next(i for i, l in enumerate(lines) if l.strip().startswith("## Shot list"))
    except StopIteration:
        return []
    rows, header = [], None
    for line in lines[start + 1:]:
        line = line.strip()
        if not line.startswith("|"):
            if header is not None:
                break
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if header is None:
            header = [c.lower() for c in cells]
            continue
        if set(cells[0]) <= {"-", " ", ":"}:
            continue  # the "|---|---|" separator row
        if len(cells) != len(header):
            continue
        rows.append(dict(zip(header, cells)))
    return rows


def extract_numbers(row: dict) -> dict:
    """Best-effort numeric extraction from one shot-list row's free-form text."""
    text = _unicode_minus(" ".join(row.values()))
    out = {"positions": [], "look_ats": [], "heading": None}
    for m in _POS_RE.finditer(text):
        v = _parse_triple(m.group(2))
        if v:
            out["positions"].append(v)
    for m in _LOOK_RE.finditer(text):
        v = _parse_triple(m.group(1))
        if v:
            out["look_ats"].append(v)
    hm = _HEADING_RE.search(text)
    if hm:
        out["heading"] = float(hm.group(1))
    return out


def _interp_keys(keys: list, t: float):
    if not keys:
        return None
    keys = sorted(keys, key=lambda k: k["t"])
    if t <= keys[0]["t"]:
        return keys[0]["value"]
    if t >= keys[-1]["t"]:
        return keys[-1]["value"]
    for a, b in zip(keys, keys[1:]):
        if a["t"] <= t <= b["t"]:
            if b["t"] == a["t"]:
                return a["value"]
            frac = (t - a["t"]) / (b["t"] - a["t"])
            return [av + (bv - av) * frac for av, bv in zip(a["value"], b["value"])]
    return keys[-1]["value"]


def _heading_from_pos_look(pos, look_at) -> Optional[float]:
    """Same convention as ``pvgharness.checks.trace.Trace.cam_heading_tilt``: heading = atan2(fwd.y, fwd.x)
    with fwd = look_at - pos, degrees CCW from +X."""
    if pos is None or look_at is None:
        return None
    dx, dy = look_at[0] - pos[0], look_at[1] - pos[1]
    if abs(dx) < 1e-9 and abs(dy) < 1e-9:
        return None
    return math.degrees(math.atan2(dy, dx))


def _signed_deg_diff(a: float, b: float) -> float:
    return (a - b + 180.0) % 360.0 - 180.0


def diff_storyboard_vs_ir(storyboard_md: str, control_ir: dict, pos_tol: float = 0.05,
                          heading_tol: float = 2.0) -> list:
    """Compare literal numbers parsed out of the storyboard's shot-list table against the camera
    keyframes the Planner actually wrote into control_ir.json's ``cameras``. Returns a list of mismatch
    dicts (empty if nothing parseable mismatched — either everything matched, or nothing could be parsed
    for that row/field; this function is advisory and silent on parse failure, it never raises)."""
    rows = parse_storyboard_shots(storyboard_md)
    cams = {c["id"]: c for c in (control_ir.get("cameras") or [])}
    mismatches = []
    for row in rows:
        cam = cams.get((row.get("camera") or "").strip())
        if not cam:
            continue
        nums = extract_numbers(row)
        try:
            t0 = float(row.get("t_start", ""))
        except ValueError:
            t0 = (cam.get("interval") or [None])[0]
        try:
            t1 = float(row.get("t_end", ""))
        except ValueError:
            t1 = (cam.get("interval") or [None, None])[-1]
        pos_keys = (((cam.get("extrinsics") or {}).get("position") or {}).get("keys")) or []
        look_keys = (((cam.get("extrinsics") or {}).get("look_at") or {}).get("keys")) or []

        # first parsed triple = start pose (t0), a second one (if present) = end pose (t1)
        for idx, want in enumerate(nums["positions"][:2]):
            t = t0 if idx == 0 else t1
            got = _interp_keys(pos_keys, t) if t is not None else None
            if got is None:
                continue
            _diff_axes(mismatches, row, cam, "position", t, want, got, pos_tol)

        for idx, want in enumerate(nums["look_ats"][:2]):
            t = t0 if idx == 0 else t1
            got = _interp_keys(look_keys, t) if t is not None else None
            if got is None:
                continue
            _diff_axes(mismatches, row, cam, "look_at", t, want, got, pos_tol)

        if nums["heading"] is not None and t0 is not None:
            got_heading = _heading_from_pos_look(_interp_keys(pos_keys, t0), _interp_keys(look_keys, t0))
            if got_heading is not None:
                d = _signed_deg_diff(got_heading, nums["heading"])
                if abs(d) > heading_tol:
                    mismatches.append({"shot": row.get("shot"), "camera": row.get("camera"),
                                       "field": "heading", "axis": None, "t": t0,
                                       "storyboard": nums["heading"], "ir": round(got_heading, 1),
                                       "diff": round(d, 1)})
    return mismatches


def _diff_axes(mismatches: list, row: dict, cam: dict, field: str, t: float, want: tuple, got, tol: float):
    for axis, (w, g) in enumerate(zip(want, got)):
        if w is None:
            continue  # non-numeric component (e.g. "ball.x" in a tracking-shot formula) — can't compare
        if abs(w - g) > tol:
            mismatches.append({"shot": row.get("shot"), "camera": row.get("camera"), "field": field,
                               "axis": "xyz"[axis], "t": t, "storyboard": w, "ir": round(float(g), 3),
                               "diff": round(float(g) - w, 3)})


def format_mismatches(mismatches: list) -> list:
    lines = []
    for m in mismatches:
        axis = f".{m['axis']}" if m.get("axis") else ""
        lines.append(f"{m['camera']} ({m.get('shot')}) {m['field']}{axis} at t={m['t']:.2f}s: storyboard "
                     f"says {m['storyboard']}, IR has {m['ir']} (diff {m['diff']:+.3f})")
    return lines
