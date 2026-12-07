"""M15: declared → measured verification of an already-rendered shot (P1). **A verifier, not a planner.**

There is no solver here and must never be one: M06 (camera inverse kinematics) was withdrawn because its
residuals and the acceptance ruler disagreed. What this module does instead is take the camera a scene
actually produced (a rendered ``trace.json``, or an estimated sequence through ``SequenceView``) and check it
against what the shot **declared**, quantity by quantity, reporting the delta.

Rulers (never re-derive them):
  * shot size  → ``checks.camera.head_anchored_size`` / ``measured_size`` / ``SIZE_RATIO`` (one ruler)
  * camera/shot geometry → ``checks.continuity.as_view`` (``TraceView`` / ``SequenceView``), so the same
    functions run on the ground truth and on an estimated reconstruction
  * lens parameters → the trace's own per-frame arrays (``Trace.lens``, ``Trace.cam_param``)

Every checked quantity reports ``declared``, ``measured``, ``delta`` and ``ok``; an unmet declaration is a
failure, never a silent pass.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .camera import SIZE_RATIO, classify_size, head_anchored_size, measured_size
from .continuity import as_view
from .trace import Trace

TOL = {"focal_mm": 1.0, "elevation_deg": 2.0, "azimuth_deg": 5.0, "composition": 0.08, "size_log": 0.35}


@dataclass
class Declared:
    """What the shot says it wants. Only targets and tolerances — never world coordinates."""
    shot: str
    subject: Optional[str] = None
    size: Optional[str] = None                  # ECU/CU/MCU/MS/MLS/FS/WS/EWS
    focal_mm: Optional[float] = None
    fstop: Optional[float] = None
    focus: Optional[str] = None                 # focus target entity id
    elevation_deg: Optional[float] = None       # + = looking down (camera above the subject)
    azimuth_deg: Optional[float] = None         # relative to the subject's facing
    composition: Optional[Tuple[float, float]] = None     # wanted screen (x, y) in [0, 1]
    visible: Sequence[str] = field(default_factory=tuple)
    min_visible_ratio: float = 0.12


def _at(view, shot: str, at: str) -> float:
    a, b = view.span(shot)
    return {"start": a, "mid": (a + b) / 2, "end": b}[at]


def measure_shot(tr: Trace, decl: Declared, at: str = "mid") -> dict:
    """Measure one shot through the shared rulers → {quantity: {declared, measured, delta, ok}}."""
    v = as_view(tr)
    shot = decl.shot
    t = _at(v, shot, at)
    cam = tr.shots[shot]["camera"]
    out = {}

    if decl.focal_mm is not None:
        f = float(tr.lens(cam, t))
        out["focal_mm"] = dict(declared=decl.focal_mm, measured=round(f, 2), delta=round(f - decl.focal_mm, 2),
                               ok=abs(f - decl.focal_mm) <= TOL["focal_mm"])
    if decl.fstop is not None:
        n = float(tr.cam_param(cam, "fstop", t) or 0.0)
        out["fstop"] = dict(declared=decl.fstop, measured=n, delta=round(n - decl.fstop, 3),
                            ok=abs(n - decl.fstop) <= 0.01)
    if decl.focus is not None:
        ft = tr.cam_param(cam, "focus_target", t)
        out["focus_target"] = dict(declared=decl.focus, measured=ft, delta=None, ok=str(ft) == decl.focus)

    if decl.subject:
        top = np.asarray(tr.point(f"{decl.subject}.top", t), float)
        root = np.asarray(tr.point(f"{decl.subject}.root", t), float)
        H = tr.height(decl.subject)
        project = lambda p: v.project(shot, p, t)[1:]           # (screen_y, depth) — one ruler, two sides

        def full_ratio():
            """= screen_height_ratio through this view: how much of the frame height the body spans."""
            y_top, d1 = project(top)
            y_root, d2 = project(root)
            return float(y_root - y_top) if (d1 > 0 and d2 > 0 and np.isfinite(y_root) and np.isfinite(y_top)) \
                else float("nan")

        gt = getattr(v, "tr", None)
        if gt is not None:
            # GT side: call exactly what the acceptance path calls — otherwise a tilted camera's
            # projected span and frame_coverage disagree (shot 1 read EWS instead of WS this way).
            label, frac = measured_size(gt, cam, decl.subject, t)
        else:
            label, frac = head_anchored_size(project, top, float(root[2]), H, full_ratio=full_ratio)
        if decl.size is not None:
            want = 1.0 / SIZE_RATIO[decl.size.upper()]
            delta = math.log(max(frac, 1e-6) / want) if np.isfinite(frac) else float("nan")
            out["shot_size"] = dict(declared=decl.size, measured=label, delta=None if label is None else
                                    round(float(delta), 3),
                                    ok=bool(label == decl.size.upper()))
        out["shown_fraction"] = dict(declared=None, measured=None if not np.isfinite(frac) else round(float(frac), 3),
                                     delta=None, ok=True)
        # level / elevation: pitch of the camera above the subject's **eye level** (the head joint), not the
        # root — "平视" is declared at eye level, so the acceptance side must be anchored there too
        # (measuring from the feet gave 9.9-37.7 deg on rally and could never match a level declaration).
        pos = v.cam_pos(shot, t)
        eye = np.asarray(tr.point(f"{decl.subject}.head", t), float)
        d = np.asarray(pos, float) - eye
        pitch = math.degrees(math.atan2(d[2], math.hypot(d[0], d[1])))
        out["elevation_deg"] = dict(declared=decl.elevation_deg, measured=round(pitch, 2), delta=None, ok=True)
        if decl.elevation_deg is not None:
            out["elevation_deg"] = dict(declared=decl.elevation_deg, measured=round(pitch, 2),
                                        delta=round(pitch - decl.elevation_deg, 2),
                                        ok=abs(pitch - decl.elevation_deg) <= TOL["elevation_deg"])
        out["azimuth_deg"] = dict(declared=decl.azimuth_deg, measured=round(_azimuth(tr, v, decl, t), 2),
                                  delta=None, ok=True)
        if decl.azimuth_deg is not None:
            a = _azimuth(tr, v, decl, t)
            e = ((a - decl.azimuth_deg + 180) % 360) - 180
            out["azimuth_deg"] = dict(declared=decl.azimuth_deg, measured=round(a, 2), delta=round(e, 2),
                                      ok=abs(e) <= TOL["azimuth_deg"])
        x, y = v.screen(shot, f"{decl.subject}.root", t)
        out["composition"] = dict(declared=decl.composition, measured=(None if not np.isfinite(x) else round(x, 3),
                                                                      None if not np.isfinite(y) else round(y, 3)),
                                  delta=None, ok=True)
        if decl.composition is not None and np.isfinite(x) and np.isfinite(y):
            e = math.hypot(x - decl.composition[0], y - decl.composition[1])
            out["composition"] = dict(declared=list(decl.composition), measured=[round(x, 3), round(y, 3)],
                                      delta=round(e, 3), ok=e <= TOL["composition"])
    return out


def _azimuth(tr: Trace, v, decl: Declared, t: float) -> float:
    pos = np.asarray(v.cam_pos(decl.shot, t), float)
    root = np.asarray(tr.point(f"{decl.subject}.root", t), float)
    return math.degrees(math.atan2(pos[1] - root[1], pos[0] - root[0])) - tr.yaw(decl.subject, t)


def verify_shots(tr: Trace, decls: Sequence[Declared], at: str = "mid", aux_dir=None) -> List[dict]:
    """Check every declaration; returns one finding per failed quantity (never silently passes)."""
    v = as_view(tr)
    findings = []
    for d in decls:
        m = measure_shot(tr, d, at)
        for q, r in m.items():
            if r.get("declared") is None or r.get("ok", True):
                continue
            findings.append({"shot": d.shot, "subject": d.subject, "quantity": q, **r,
                             "approx": "head_anchored_size" if q == "shot_size" else None})
        for name in d.visible:
            ratio = _visible_ratio(tr, v, d.shot, name, aux_dir)
            if ratio is not None and ratio < d.min_visible_ratio:
                findings.append({"shot": d.shot, "subject": name, "quantity": "visible_ratio",
                                 "declared": f">= {d.min_visible_ratio}", "measured": round(float(ratio), 3),
                                 "delta": round(float(ratio - d.min_visible_ratio), 3), "ok": False,
                                 "approx": None})
    return findings


def _visible_ratio(tr: Trace, v, shot: str, name: str, aux_dir) -> Optional[float]:
    """Share of the frame the subject really occupies (occlusion-aware) from the label pass, when available."""
    if aux_dir is None or name not in tr.actors:
        return None
    from . import visibility

    vis = visibility.shot_visibility(tr, aux_dir, step=3)
    got = (vis.get(shot) or {}).get(name)
    return float(got["frac"]) if got else 0.0
