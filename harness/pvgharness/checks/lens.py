"""Per-shot lens vs the storyboard's Shot list (focal / f-stop / shutter / white balance) — built-in tests the
harness adds when the storyboard gives those numbers (jsonl jobs copy them from user_prompt), so the camera
parameters are held by verification, not by the prompt.

Shot matching: by name (storyboard ``shot2`` = trace ``shot2``), else by order. Values are the median over the
shot's frames of the shot camera's per-frame trace (``lens``, ``fstop``, ``shutter_angle``, ``white_balance_k``)."""

from __future__ import annotations

from typing import List, Optional

import numpy as np

from .base import CheckFailed, fail_if

FOCAL_TOL_MM = 1.0


def _shot_cam(tr, row: dict, k: int):
    s = tr.shots.get(row["shot"])
    if s is None and k < len(tr.shot_list):
        s = tr.shot_list[k]
    return s


def _median(tr, s: dict, key: str) -> Optional[float]:
    cam = tr.cameras.get(s["camera"]) or {}
    f0, f1 = s["frames"]
    if key == "lens":
        vals = cam.get("lens") or []
    else:
        vals = cam.get(key)
        if not vals:
            return None
    i0, i1 = max(f0 - tr.f0, 0), min(f1 - tr.f0, len(vals) - 1)
    xs = [float(v) for v in vals[i0:i1 + 1] if isinstance(v, (int, float))]
    return float(np.median(xs)) if xs else None


def _ends(tr, s: dict, key: str = "lens"):
    """(first, last) value of the shot camera's per-frame key over the shot's frames."""
    vals = (tr.cameras.get(s["camera"]) or {}).get(key) or []
    f0, f1 = s["frames"]
    xs = [float(v) for v in vals[max(f0 - tr.f0, 0):min(f1 - tr.f0, len(vals) - 1) + 1] if isinstance(v, (int, float))]
    return (xs[0], xs[-1]) if xs else (None, None)


def check_focal(tr, rows: List[dict], tol: float = FOCAL_TOL_MM) -> dict:
    """A constant focal: the shot's median lens. A zoom cell (24→35): the lens starts at the first value and ends at the
    last (a held focal locked a written zoom: the Coder snapped the lens at the window boundary instead, 2gju)."""
    bad, got = [], {}
    for k, r in enumerate(rows):
        zoom = r.get("focal_keys")
        if r.get("focal") is None and not zoom:
            continue
        s = _shot_cam(tr, r, k)
        if s is None:
            bad.append(f"{r['shot']}: no such shot in the trace")
            continue
        if zoom:
            a, b = _ends(tr, s)
            got[r["shot"]] = [a, b]
            if a is None or abs(a - zoom[0]) > tol or abs(b - zoom[-1]) > tol:
                bad.append(f"{r['shot']} ({s['camera']}): lens {a}->{b} mm, storyboard zoom "
                           f"{zoom[0]:g}->{zoom[-1]:g} mm (animate the key `lens` inside the shot)")
            continue
        f = _median(tr, s, "lens")
        got[r["shot"]] = f
        if f is None or abs(f - r["focal"]) > tol:
            bad.append(f"{r['shot']} ({s['camera']}): lens {f} mm, storyboard {r['focal']:g} mm")
    fail_if(bool(bad), f"focal length differs from the storyboard by > {tol:g} mm: " + "; ".join(bad) +
            " — set the camera key `lens` (DSL) / the camera `focal` (main.js) of these shots")
    return got


def check_continuous(tr, rows: List[dict]) -> dict:
    """Every shot the Shot list marks as continuing the previous one: no cut at its start (checks.camera)."""
    from .camera import boundary_jump

    bad, got = [], {}
    for k, r in enumerate(rows):
        if k == 0 or not r.get("continues"):
            continue
        sa, sb = _shot_cam(tr, rows[k - 1], k - 1), _shot_cam(tr, r, k)
        if sa is None or sb is None:
            bad.append(f"{r['shot']}: no such shot in the trace")
            continue
        b = boundary_jump(tr, sa["name"], sb["name"])
        got[r["shot"]] = b["kind"]
        if b["kind"] == "cut":
            bad.append(f"{sa['name']}->{sb['name']} at {b['t']:.2f}s: camera moves {b['jump_m']} m, turns "
                       f"{b['turn_deg']}°, focal {b['lens_mm'][0]:g}->{b['lens_mm'][1]:g} mm in one frame")
    fail_if(bool(bad), "the Shot list says these shots continue the previous camera take (no cut), the picture "
            "jumps: " + "; ".join(bad) + " — start the shot at the previous shot's last camera position, aim and "
            "focal (DSL: one camera key at the boundary time; a zoom / reframe happens AFTER it, inside the shot)")
    return got


LENS_KEYS = (("fstop", "fstop", lambda e: max(0.05 * e, 0.1)), ("shutter_angle", "shutter_angle", lambda e: 1.0),
             ("kelvin", "white_balance_k", lambda e: 50.0))


def check_lens_recorded(tr, rows: List[dict]) -> dict:
    bad, got = [], {}
    for k, r in enumerate(rows):
        s = _shot_cam(tr, r, k)
        if s is None:
            continue
        for rk, tk, tol in LENS_KEYS:
            e = r.get(rk)
            if e is None:
                continue
            v = _median(tr, s, tk)
            got[f"{r['shot']}.{tk}"] = v
            if v is None or abs(v - e) > tol(e):
                bad.append(f"{r['shot']}: {tk} {v if v is not None else 'not recorded'} (storyboard {e:g})")
        if r.get("focus"):
            vals = (tr.cameras.get(s["camera"]) or {}).get("focus_target") or []
            f0, f1 = s["frames"]
            seg = [v for v in vals[max(f0 - tr.f0, 0): f1 - tr.f0 + 1] if v]
            tgt = max(set(seg), key=seg.count) if seg else None
            got[f"{r['shot']}.focus_target"] = tgt
            if tgt is None or str(tgt).split(".")[0] != r["focus"]:
                bad.append(f"{r['shot']}: focus_target {tgt} (storyboard {r['focus']})")
    fail_if(bool(bad), "lens parameters not recorded as the storyboard says: " + "; ".join(bad) +
            " — DSL: put fstop / shutter_angle (= 360·fps·exposure, 1/50 s @ 24 fps = 172.8) / white_balance_k on the "
            "shot's camera keys (+ focus_target: entity id); main.js: C.lens_params({fstop, shutter_angle, "
            "white_balance_k, focus_target})")
    return got


def lens_tests(rows: List[dict]) -> list:
    """Built-in tests for a storyboard's lens rows (storyboard.shot_lens); [] when it gives no numbers."""
    out = []
    if any(r.get("continues") for r in rows[1:]):
        def test_camera_continuous_where_no_cut(tr):
            return check_continuous(tr, rows)

        test_camera_continuous_where_no_cut.__doc__ = ("[harness] a shot marked 'continuous from …' starts at the "
                                                       "previous shot's last camera pose and focal (no cut)")
        out.append(test_camera_continuous_where_no_cut)
    if any(r.get("focal") is not None or r.get("focal_keys") for r in rows):
        def test_camera_focal_matches_storyboard(tr):
            from .. import config

            if not config.storyboard_advice():
                return check_focal(tr, rows)
            try:        # [storyboard].role = advice: the focal is the board's starting value - reported, never failed
                return check_focal(tr, rows)
            except CheckFailed as e:
                return {"report_only": True, "differs": str(e)[:800]}

        test_camera_focal_matches_storyboard.__doc__ = (f"[harness] every shot's focal = Shot list ±{FOCAL_TOL_MM:g} mm "
                                                        "(a zoom cell: start and end value)")
        out.append(test_camera_focal_matches_storyboard)
    if any(r.get(k) is not None for r in rows for k in [k for k, _, _ in LENS_KEYS] + ["focus"]):
        def test_camera_lens_params_recorded(tr):
            return check_lens_recorded(tr, rows)

        test_camera_lens_params_recorded.__doc__ = "[harness] f-stop / shutter / WB of every shot are in the trace"
        out.append(test_camera_lens_params_recorded)
    return out
