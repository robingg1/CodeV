"""Multi-shot spatial continuity checks (capability c).

The checks read a small protocol (see :class:`View`) instead of the engine trace directly, so the
**same** checks run on two sides:

* **GT side** — ``as_view(trace)`` wraps a :class:`~pvgharness.checks.trace.Trace`.
* **Estimated side** — :class:`SequenceView` carries per-shot camera pose sequences (VGGT) plus the
  subjects' screen positions (YOLO boxes), i.e. what can be read off a generated video.

Everything a check needs from a side is: the shot spans, a camera pose per frame, and (optionally)
where the subjects are on screen / in the world.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from .base import expect, fail_if
from .camera import screen_height_ratio
from .trace import Trace


# --------------------------------------------------------------------------------------------- view
class View:
    """The protocol the continuity checks read. ``ref`` is a shot name (either side) or, on the GT
    side, a camera name — the old ``side_of_line(tr, cam, ...)`` convention still works."""

    fps: float = 24.0

    def shots(self) -> Tuple[str, ...]:
        """Shot names in story order."""
        raise NotImplementedError

    def span(self, name: str) -> Tuple[float, float]:
        """(t0, t1) of a shot on the shared story timeline."""
        raise NotImplementedError

    def subjects(self, ref=None) -> Tuple[str, ...]:
        """Subjects this side can see (actors on the GT side)."""
        raise NotImplementedError

    def cam_pos(self, ref: str, t: float) -> np.ndarray:
        raise NotImplementedError

    def project(self, ref: str, p, t: float) -> Tuple[float, float, float]:
        """World point → (x, y, depth); x, y normalised screen coords (y down), depth<=0 = behind."""
        raise NotImplementedError

    def screen(self, ref: str, target: str, t: float) -> Tuple[float, float]:
        raise NotImplementedError

    def point(self, ref: str, target, t: float) -> np.ndarray:
        """World position of a target ('A.root', 'A.head', a prop, or xyz)."""
        raise NotImplementedError

    def depth(self, ref: str, target: str, t: float) -> float:
        """Distance along the view axis, or nan when this side has no 3D information."""
        return float("nan")

    def facing(self, actor: str, t: float) -> Tuple[np.ndarray, np.ndarray]:
        """(p, p + facing) — the action line when the axis is given as a single actor."""
        raise NotImplementedError

    def frames(self, t0: float, t1: float):
        return range(int(round(t0 * self.fps)), int(round(t1 * self.fps)) + 1)


class TraceView(View):
    """GT side: adapts a :class:`Trace` to the continuity protocol."""

    def __init__(self, tr: Trace):
        self.tr = tr
        self.fps = tr.fps
        self._shots = tuple(s["name"] for s in tr.shot_list)

    def shots(self):
        return self._shots

    def span(self, name):
        return self.tr.shot_span(name)

    def subjects(self, ref=None):
        return tuple(self.tr.actors)

    def cam_name(self, ref: str) -> str:
        """Shot name → its camera; a camera name is accepted as-is (backwards compatible)."""
        cam = (self.tr.shots.get(ref) or {}).get("camera")
        if cam in self.tr.cameras:
            return cam
        if ref in self.tr.cameras:
            return ref
        if cam:
            raise KeyError(f"shot {ref!r} names camera {cam!r}, not in trace cameras {list(self.tr.cameras)}")
        raise KeyError(f"{ref!r} is neither a shot {list(self._shots)} nor a camera {list(self.tr.cameras)}")

    def cam_pos(self, ref, t):
        return self.tr.cam_pos(self.cam_name(ref), t)

    def project(self, ref, p, t):
        return self.tr.project(self.cam_name(ref), p, t)

    def screen(self, ref, target, t):
        return self.tr.screen(self.cam_name(ref), target, t)

    def point(self, ref, target, t):
        return self.tr.point(target, t)

    def depth(self, ref, target, t):
        return self.tr.project(self.cam_name(ref), self.tr.point(target, t), t)[2]

    def facing(self, actor, t):
        p = self.tr.root(actor, t)
        y = math.radians(self.tr.yaw(actor, t))
        return p, p + np.array([math.cos(y), math.sin(y), 0.0])

    def frames(self, t0, t1):
        return self.tr.frames(t0, t1)


class SequenceView(View):
    """Estimated side: per-shot camera pose sequences (VGGT) + subject screen positions (YOLO).

    ``shots``   ``{name: (t0, t1)}`` — seconds on the shared story timeline (or a list of triples)
    ``poses``   ``{name: (N,4,4)}`` camera-to-world per frame of the shot
    ``screen``  ``{name: {subject: (N,2)}}`` normalised (x, y), x right / y down, origin top-left
    ``world``   ``{name: {subject: (N,3)}}`` optional — enables the world-space checks (180°, 30°)
    ``fx``      ``{name: focal px}`` or a scalar — optional, enables ``project``

    Screen-based checks (screen direction, eyeline, layout ordinal) work with ``poses`` + ``screen``
    alone; the world-space ones need ``world``/``fx`` and say so when they are missing.
    """

    def __init__(self, shots, poses, screen=None, world=None, fx=None, fps: float = 24.0,
                 resolution: Tuple[int, int] = (1280, 720)):
        self.fps = float(fps)
        self.W, self.H = resolution
        items = list(shots.items() if isinstance(shots, dict) else ((s[0], tuple(s[1:])) for s in shots))
        self.spans = {n: (float(a), float(b)) for n, (a, b) in items}
        self.poses = {n: np.asarray(p, dtype=np.float64) for n, p in poses.items()}
        self.scr = screen or {}
        self.wld = world or {}
        self.fx = fx
        self._shots = tuple(self.spans)

    def shots(self):
        return self._shots

    def span(self, name):
        return self.spans[name]

    def subjects(self, ref=None):
        if ref is not None:
            return tuple(self.scr.get(ref) or self.wld.get(ref) or ())
        out = []
        for s in self._shots:
            for n in self.subjects(s):
                if n not in out:
                    out.append(n)
        return tuple(out)

    def _i(self, ref: str, t: float) -> int:
        t0, _ = self.spans[ref]
        return min(max(int(round((t - t0) * self.fps)), 0), len(self.poses[ref]) - 1)

    @staticmethod
    def _subj(arr: dict, target):
        """'A.head' names a subject the estimator saw as 'A'."""
        if target in arr:
            return arr[target]
        head = str(target).partition(".")[0]
        if head in arr:
            return arr[head]
        raise KeyError(f"{target!r} not among this shot's subjects {sorted(arr)}")

    def cam_pos(self, ref, t):
        return self.poses[ref][self._i(ref, t)][:3, 3]

    def project(self, ref, p, t):
        f = self._fx(ref, t)
        M = self.poses[ref][self._i(ref, t)]
        R, C = M[:3, :3], M[:3, 3]
        pc = R.T @ (np.asarray(p, dtype=np.float64) - C)
        depth = float(-pc[2])
        if depth <= 1e-6:
            return float("nan"), float("nan"), depth
        return (self.W / 2 + f * pc[0] / depth) / self.W, (self.H / 2 - f * pc[1] / depth) / self.H, depth

    def _fx(self, ref, t) -> float:
        f = self.fx if (self.fx is None or np.isscalar(self.fx)) else self.fx.get(ref, self.fx.get("*"))
        if f is None:
            raise ValueError(f"no focal length for shot {ref!r}: pass fx= to SequenceView to project")
        f = np.asarray(f, dtype=np.float64)
        return float(f if f.ndim == 0 else f[min(self._i(ref, t), len(f) - 1)])

    def screen(self, ref, target, t):
        x, y = np.asarray(self._subj(self.scr[ref], target), dtype=np.float64)[self._i(ref, t)][:2]
        return float(x), float(y)

    def point(self, ref, target, t):
        if not isinstance(target, str):
            v = np.asarray(target, dtype=np.float64)
            return np.append(v, 0.0) if v.shape == (2,) else v
        return np.asarray(self._subj(self.wld[ref], target), dtype=np.float64)[self._i(ref, t)][:3]

    def depth(self, ref, target, t):
        if ref not in self.wld:
            return float("nan")
        M = self.poses[ref][self._i(ref, t)]
        return float((self.point(ref, target, t) - M[:3, 3]) @ (-M[:3, 2]))

    def facing(self, actor, t):
        raise ValueError("the estimated side has no body facing: give the axis as (target1, target2)")

    def frames(self, t0, t1):
        return range(int(round(t0 * self.fps)), int(round(t1 * self.fps)) + 1)


def as_view(src) -> View:
    """``Trace`` → :class:`TraceView`; a :class:`View` (e.g. a :class:`SequenceView`) passes through,
    so every check below accepts either side."""
    if isinstance(src, View):
        return src
    if isinstance(src, Trace):
        return TraceView(src)
    if isinstance(src, dict):                       # a raw trace dict
        return TraceView(Trace(src))
    raise TypeError(f"cannot read continuity from {type(src).__name__}; pass a Trace or a View")


# -------------------------------------------------------------------------------------------- checks
def _shot_mid(view: View, shot: str) -> float:
    a, b = view.span(shot)
    return (a + b) / 2


def _axis(view: View, ref, axis, t: float) -> Tuple[np.ndarray, np.ndarray]:
    """Action axis at time t: (A, B) two actors/points, or a single actor -> its facing line."""
    if isinstance(axis, (tuple, list)) and len(axis) == 2 and not isinstance(axis[0], (int, float)):
        return np.asarray(view.point(ref, axis[0], t), float), np.asarray(view.point(ref, axis[1], t), float)
    if isinstance(axis, str):
        return view.facing(axis, t)
    raise ValueError("axis must be (target1, target2) or an actor name (facing/motion line)")


def side_of_line(tr, cam: str, axis, t: float) -> float:
    """Which side of the action line the camera is on (+/-). ``cam`` is a shot name or (GT) a camera
    name; ``tr`` is a Trace or any View."""
    v = as_view(tr)
    p, q = _axis(v, cam, axis, t)
    c = v.cam_pos(cam, t)
    d, w = q - p, c - p
    return float(d[0] * w[1] - d[1] * w[0])


def assert_180_rule(tr, shots: Sequence[str], axis, at: str = "start"):
    """All shots keep their cameras on the same side of the action line.
    at: 'start' | 'mid' | 'end' — when in each shot to sample (cuts matter at start)."""
    v = as_view(tr)
    sides = []
    for s in shots:
        a, b = v.span(s)
        t = {"start": a, "mid": (a + b) / 2, "end": b}[at]
        sides.append((s, side_of_line(v, s, axis, t)))
    signs = {np.sign(v_) for _, v_ in sides if abs(v_) > 1e-3}
    fail_if(len(signs) > 1, "180° rule broken — camera side of the action line per shot: "
            + ", ".join(f"{s}:{'L' if v_ > 0 else 'R'}" for s, v_ in sides))
    return sides


def axis_side_report(view, shots: Sequence[str], axis, at: str = "start") -> List[Tuple[str, float]]:
    """Per shot: the signed side of the action line the camera is on (``side_of_line``), plus the label
    used in the failure message ('L' / 'R'). Same sampling convention as :func:`assert_180_rule`."""
    v = as_view(view)
    out = []
    for s in shots:
        a, b = v.span(s)
        t = {"start": a, "mid": (a + b) / 2, "end": b}[at]
        out.append((s, side_of_line(v, s, axis, t)))
    return out


def camera_delta(tr, shot: str, declared: dict, t: Optional[float] = None) -> Optional[dict]:
    """How far the shot's camera ended up from the storyboard's declared one: distance in metres, and the
    heading / position-part "how many degrees off" — the number a Coder needs after crossing the axis."""
    v = as_view(tr)
    if not declared or not declared.get("pos"):
        return None
    a, _b = v.span(shot)
    t = a if t is None else t                    # boards declare the camera's start pose ("起点")
    want = np.asarray(declared["pos"], float)
    got = np.asarray(v.cam_pos(shot, t), float)
    out = {"declared_pos": [round(float(x), 3) for x in want], "measured_pos": [round(float(x), 3) for x in got],
           "distance_m": round(float(np.linalg.norm(got - want)), 3)}
    if declared.get("heading") is not None and np.isfinite(_heading_deg(v, shot, t)):
        out["declared_heading_deg"] = float(declared["heading"])
        out["measured_heading_deg"] = round(_heading_deg(v, shot, t), 2)
        out["heading_delta_deg"] = round(_signed_deg_diff(out["measured_heading_deg"],
                                                          out["declared_heading_deg"]), 2)
    return out


def _heading_deg(v: View, shot: str, t: float) -> float:
    tr = getattr(v, "tr", None)
    if tr is None:
        return float("nan")
    h, _tilt = tr.cam_heading_tilt(v.cam_name(shot), t)
    return float(h)


def _signed_deg_diff(a: float, b: float) -> float:
    return (a - b + 180.0) % 360.0 - 180.0


def assert_axis_side(view, shots: Sequence[str], axis, at: str = "start", declared=None) -> dict:
    """180° rule, quoted per shot: fail when the cameras do not all sit on the same side of the action
    line. ``axis`` is ``(target1, target2)`` (two points / actors / props) or an actor name (its facing);
    ``declared`` maps a shot name to the storyboard's camera (``{pos, heading}``) — with it, the failure
    also says how far the crossing shot's camera is from the board (metres and degrees)."""
    sides = axis_side_report(view, shots, axis, at=at)
    signs = {np.sign(v_) for _, v_ in sides if abs(v_) > 1e-3}
    lines = [f"{s}:{'L' if v_ > 0 else 'R' if v_ < 0 else 'ON-AXIS'} (cross={v_:+.2f})" for s, v_ in sides]
    if len(signs) > 1:
        extra = ""
        if declared:
            for s, v_ in sides:
                d = camera_delta(view, s, (declared or {}).get(s))
                if d and abs(v_) > 1e-3:
                    extra += (f"\n    {s} camera: {d['measured_pos']} vs the board's {d['declared_pos']} "
                              f"— {d['distance_m']:.2f} m off"
                              + (f", heading {d['measured_heading_deg']:.1f}° vs {d['declared_heading_deg']:.1f}° "
                                 f"({d['heading_delta_deg']:+.1f}°)" if "heading_delta_deg" in d else ""))
        fail_if(True, "180° rule broken — camera side of the action line per shot: " + ", ".join(lines) + extra
                + ". Put every camera back on one side of the axis (a crossing shot reverses the screen "
                  "direction of the action).")
    return {"sides": sides, "text": lines}


def axis_side_test(shots: Sequence[str], axis, at: str = "start", declared=None, note: str = ""):
    """Built-in 180° / axis-side test from the storyboard's declared axis (continuity)."""
    def test_continuity_axis_side(tr):
        v = as_view(tr)
        use = _resolve_shots(v, list(shots or ()))
        if len(use) < 2:                          # a single-shot clip cannot break the 180° rule
            return {"skipped": f"{len(use)} shot(s)", "note": note}
        r = assert_axis_side(tr, use, axis, at=at, declared=declared)
        return {"sides": {s: round(v_, 4) for s, v_ in r["sides"]}, "note": note}

    test_continuity_axis_side.__doc__ = (f"[harness] every shot's camera stays on one side of the declared "
                                         f"action axis ({note or axis})")
    return test_continuity_axis_side


def screen_direction(tr, shot: str, actor: str) -> float:
    """Mean screen-x velocity (frame widths / s) of the actor during the shot (+ = rightward)."""
    v = as_view(tr)
    a, b = v.span(shot)
    xs = [v.screen(shot, f"{actor}.root", f / v.fps)[0] for f in v.frames(a, b)]
    xs = [x for x in xs if np.isfinite(x)]
    if len(xs) < 2:
        return 0.0
    return float((xs[-1] - xs[0]) / max(b - a, 1e-6))


def world_screen_direction(tr, shot: str, actor: str) -> float:
    """Direction the actor's world motion maps to on screen (+ right), independent of camera
    tracking: project root and root+velocity with the same camera pose."""
    v = as_view(tr)
    a, b = v.span(shot)
    tot = 0.0
    for f in list(v.frames(a, b))[:-1]:
        t, t2 = f / v.fps, (f + 1) / v.fps
        p, q = v.point(shot, f"{actor}.root", t), v.point(shot, f"{actor}.root", t2)
        if np.linalg.norm(q - p) < 1e-4:
            continue
        x0, _, d0 = v.project(shot, p, t)
        x1, _, d1 = v.project(shot, q, t)
        if d0 > 0 and d1 > 0:
            tot += x1 - x0
    return tot


def assert_screen_direction(tr, shots: Sequence[str], actor: str, min_motion: float = 1e-3):
    """Actor's movement keeps the same screen direction (left→right or right→left) across shots."""
    v = as_view(tr)
    dirs = [(s, world_screen_direction(v, s, actor)) for s in shots]
    signs = {np.sign(v) for _, v in dirs if abs(v) > min_motion}
    fail_if(len(signs) > 1, f"screen direction of {actor} flips across shots: "
            + ", ".join(f"{s}:{'→' if v > 0 else '←' if v < 0 else '·'}" for s, v in dirs))
    return dirs


def _size_ratio(v: View, ref: str, actor: str, t: float) -> float:
    """Screen height ratio — only the GT side carries a trace to measure it from."""
    tr = getattr(v, "tr", None)
    if tr is None or actor not in tr.actors:
        return float("nan")
    return screen_height_ratio(tr, v.cam_name(ref), actor, t)


def assert_30_degree_rule(tr, shot_a: str, shot_b: str, subject: str, min_deg: float = 30.0,
                          size_change: float = 1.4):
    """At the cut A→B the camera angle on the subject changes ≥ min_deg, or the shot size changes
    by ≥ size_change× (otherwise it reads as a jump cut). A boundary where the camera simply carries on (one
    continuous take split into windows, checks.camera.boundary_jump) is not a cut: nothing to check there."""
    from .camera import boundary_jump

    if isinstance(tr, Trace) and shot_a in tr.shots and shot_b in tr.shots             and boundary_jump(tr, shot_a, shot_b)["kind"] == "continuous":
        return 0.0, 1.0
    v = as_view(tr)
    t = v.span(shot_b)[0]
    p = v.point(shot_b, subject, t)
    va, vb = v.cam_pos(shot_a, t) - p, v.cam_pos(shot_b, t) - p
    ang = math.degrees(math.acos(np.clip(va @ vb / (np.linalg.norm(va) * np.linalg.norm(vb)), -1, 1)))
    actor = subject.split(".")[0]
    ra, rb = _size_ratio(v, shot_a, actor, t), _size_ratio(v, shot_b, actor, t)
    scale = max(ra, rb) / max(min(ra, rb), 1e-6) if np.isfinite(ra) and np.isfinite(rb) else 1.0
    fail_if(ang < min_deg and scale < size_change,
            f"jump cut {shot_a}→{shot_b}: angle change {ang:.1f}° (< {min_deg}) and size change ×{scale:.2f} "
            f"(< {size_change})")
    return ang, scale


def assert_cut_continuity(tr, shot_a: str, shot_b: str, tol_frames: int = 1):
    """Shot B starts where shot A ends on the story timeline (continuous action across the cut)."""
    v = as_view(tr)
    gap = (v.span(shot_b)[0] - v.span(shot_a)[1]) * v.fps
    return expect(f"time gap at cut {shot_a}→{shot_b} [frames]", gap, 0.0, tol_frames)


def assert_eyeline_match(tr, shot_a: str, actor_a: str, shot_b: str, actor_b: str):
    """Shot/reverse-shot: actor_a framed on one side in shot_a, actor_b on the opposite side in shot_b."""
    v = as_view(tr)
    xa = v.screen(shot_a, f"{actor_a}.head", _shot_mid(v, shot_a))[0]
    xb = v.screen(shot_b, f"{actor_b}.head", _shot_mid(v, shot_b))[0]
    fail_if(not (np.sign(xa - 0.5) == -np.sign(xb - 0.5)),
            f"eyeline mismatch: {actor_a} at x={xa:.2f} in {shot_a}, {actor_b} at x={xb:.2f} in {shot_b} "
            "(should be on opposite sides of frame)")
    return xa, xb


def assert_props_static(tr: Trace, names: Optional[Sequence[str]] = None):
    """Set pieces do not move (single shared world → should hold unless animated on purpose)."""
    for n in names or list(tr.props):
        p = tr.props[n]
        if p.get("animated") and p.get("loc"):
            L = np.asarray(p["loc"])
            fail_if(np.max(np.linalg.norm(L - L[0], axis=1)) > 1e-3, f"prop {n} moves")
    return True


# --------------------------------------------------------------------------- layout ordinal (C1-2)
ORDINAL_RELS = ("center", "edge", "left_of", "right_of", "in_front_of", "behind")


def layout_ordinal(view, shot: str, subjects: Optional[Sequence[str]] = None, anchor: Optional[str] = None,
                   at: Optional[float] = None, x_tol: float = 0.02, center_tol: float = 0.15,
                   depth_tol: float = 0.15) -> Dict[str, str]:
    """The ordinal layout of the subjects **as seen in `shot`** — relations only, no coordinates
    (the ``bench.gt.layout`` vocabulary): ``{subject: 'center' | 'edge' | 'left_of_<a>' |
    'right_of_<a>' | 'in_front_of_<a>' | 'behind_<a>'}``, everything measured against one anchor.

    Sampled at the **shot's midpoint frame** (the bench convention — an ordinal relation is what a
    given camera sees, so it is only defined at a given frame) unless ``at`` is given. The anchor is
    the most centred subject unless named. **Only subjects inside the frame count**: a subject
    projected off screen (``x`` outside [0, 1]) is not part of the frame's layout and is left out
    (GT traces keep projecting actors who have left the shot).
    The depth relations need world positions (GT, or the estimated side with ``world=``) — without
    them a subject at the same screen x as the anchor falls back to left/right."""
    v = as_view(view)
    t = _shot_mid(v, shot) if at is None else at
    xs, ds = {}, {}
    for s in subjects or v.subjects(shot):
        try:
            x, _y = v.screen(shot, s, t)
        except KeyError:
            continue
        if np.isfinite(x) and 0.0 <= x <= 1.0:      # off-screen subjects are not part of the layout
            xs[s] = float(x)
            ds[s] = float(v.depth(shot, s, t))
    if not xs:
        return {}
    a = anchor if anchor in xs else min(xs, key=lambda s: (abs(xs[s] - 0.5), s))
    out = {a: "center" if abs(xs[a] - 0.5) <= center_tol else "edge"}
    for s in xs:
        if s == a:
            continue
        dx = xs[s] - xs[a]
        if abs(dx) > x_tol:
            tok = "left_of" if dx < 0 else "right_of"
        elif np.isfinite(ds[s]) and np.isfinite(ds[a]) and abs(ds[s] - ds[a]) > depth_tol:
            tok = "in_front_of" if ds[s] < ds[a] else "behind"
        else:
            tok = "left_of" if dx < 0 else "right_of"
        out[s] = f"{tok}_{a}"
    return out


def _anchor(layout: Dict[str, str]) -> Optional[str]:
    return next((s for s, o in layout.items() if o in ("center", "edge")), None)


def _pairs(v: View, shots, pairs) -> list:
    if pairs:
        return [tuple(p) for p in pairs]
    return list(zip(shots, list(shots)[1:]))


def ordinal_expected(gt, shots: Optional[Sequence[str]] = None, pairs=None, subjects=None, **kw) -> dict:
    """The subset of ordinal relations that **GT says should stay the same** across each shot pair.

    This has to be computed before anything is judged: an orbiting camera genuinely flips left and
    right, and that is correct continuity, not an inconsistency — evaluated without this subset the
    check counts correct camera work as a failure (the "ordinal trap").

    Returns ``{layouts: {shot: layout}, pairs, expected: {(a, b): [subjects]}, n_relations,
    n_expected}``. ``n_expected`` of ``n_relations`` is the subset size: quote it next to any rate
    computed from this, or the number cannot be read."""
    g = as_view(gt)
    prs = _pairs(g, shots, pairs)
    layouts, expected = {}, {}
    n_rel = n_exp = 0
    for a, b in prs:
        la = layouts.setdefault(a, layout_ordinal(g, a, subjects, **kw))
        lb = layouts.setdefault(b, layout_ordinal(g, b, subjects, **kw))
        keep = []
        for s in sorted(set(la) & set(lb)):
            n_rel += 1
            if la[s] == lb[s]:
                keep.append(s)
                n_exp += 1
        expected[(a, b)] = keep
    return {"layouts": layouts, "pairs": prs, "expected": expected,
            "n_relations": n_rel, "n_expected": n_exp}


def layout_ordinal_consistency(view, gt, shots: Optional[Sequence[str]] = None, pairs=None,
                               subjects=None, **kw) -> dict:
    """Ordinal layout consistency across shots, judged **only on the subset GT expects to hold**
    (``ordinal_expected``): a revisit should show the same "X left of Y", but a camera that really
    goes round the subjects is expected to flip it and is not a failure.

    ``view`` is the side under test (GT for a self-check, a :class:`SequenceView` for a generated
    video); ``gt`` supplies the expected-preserved subset. Returns
    ``{n_relations, n_expected, n_checked, n_violations, violations, layouts}`` — ``n_checked`` of
    ``n_expected`` were observable on the tested side. Does not raise; see
    :func:`assert_layout_ordinal_consistency`."""
    exp = ordinal_expected(gt, shots, pairs, subjects, **kw)
    v = as_view(view)
    est = {}
    for s, lay in exp["layouts"].items():       # the anchor is GT's, so both sides name the same relation
        kw_v = dict(kw, anchor=_anchor(lay))
        est[s] = layout_ordinal(v, s, subjects, **kw_v)
    viol, n_checked = [], 0
    for a, b in exp["pairs"]:
        ea, eb = est[a], est[b]
        for s in exp["expected"][(a, b)]:
            if s not in ea or s not in eb or _anchor(ea) != _anchor(eb):
                continue                      # not observable / not the same relation — not a failure
            n_checked += 1
            if ea[s] != eb[s]:
                viol.append((a, b, s, ea[s], eb[s]))
    return {"n_relations": exp["n_relations"], "n_expected": exp["n_expected"], "n_checked": n_checked,
            "n_violations": len(viol), "violations": viol, "layouts": est}


def assert_layout_ordinal_consistency(view, gt, shots: Optional[Sequence[str]] = None, pairs=None,
                                      subjects=None, **kw) -> dict:
    """``layout_ordinal_consistency``, failing when a relation GT expected to hold did not. The
    subset sizes are in the message — the rate is meaningless without them."""
    r = layout_ordinal_consistency(view, gt, shots, pairs, subjects, **kw)
    fail_if(r["n_violations"], "layout ordinal inconsistency: "
            + "; ".join(f"{s} {a}={xa} vs {b}={xb}" for a, b, s, xa, xb in r["violations"])
            + f" [judged on the {r['n_expected']}/{r['n_relations']} relations GT expects to hold; "
            + f"{r['n_checked']} observable on the tested side]")
    return r


# ---------------------------------------------- pairwise standing order (C1-2), the rally spec style
def _split_rel(rel: str) -> Tuple[str, str]:
    """'left_of_B' -> ('left_of', 'B'); 'center' -> ('center', '')."""
    for r in ("left_of", "right_of", "in_front_of", "behind"):
        if rel.startswith(r + "_"):
            return r, rel[len(r) + 1:]
    return rel, ""


def _order_measure(v: View, shot: str, names, t: float) -> dict:
    """{name: {x, depth, p}} at time t for the subjects inside the frame + the camera's right axis.

    This is the measurement the rally spec writes by hand — ``tr.screen(cam, a, t)[0]`` at the shot's
    midpoint frame — factored out so a hand-written test, the GT-driven check and the built-in all read
    the same numbers. ``right`` (the camera's world X axis) gives the miss in metres, which is what a
    Coder has to move a body by."""
    xs, ds, ps = {}, {}, {}
    for s in names:
        try:
            x, _y = v.screen(shot, s, t)
        except KeyError:
            continue
        if np.isfinite(x) and 0.0 <= x <= 1.0:               # off-screen: not part of this frame's layout
            xs[s], ds[s] = float(x), float(v.depth(shot, s, t))
            ps[s] = np.asarray(v.point(shot, f"{s}.root", t), float)
    right = None
    try:
        tr = getattr(v, "tr", None)
        if tr is not None:
            right = np.asarray(tr.cam_matrix(v.cam_name(shot), t)[:3, 0], float)
    except Exception:                                        # noqa: BLE001 — a side without a camera pose
        right = None
    return {"x": xs, "depth": ds, "p": ps, "right": right}


def _miss(m: dict, a: str, b: str) -> Tuple[float, Optional[float]]:
    """(screen-width delta, metre delta) of a vs b: + = a sits right of b."""
    d = m["x"][a] - m["x"][b]
    dm = float((m["p"][a] - m["p"][b]) @ m["right"]) if m["right"] is not None else None
    return float(d), dm


def assert_screen_x_order(view, shot: str, order: Sequence[str], at: Optional[float] = None,
                          min_gap: float = 0.0) -> List[float]:
    """Pairwise left→right standing order **as seen in `shot`** — the assertion the rally spec writes by
    hand (``xs = [tr.screen(cam, a, t)[0] …]; assert xs[i] < xs[i+1]``), reusable from any spec and on
    either side (a :class:`Trace` or a :class:`View`).

    Measured at the shot's **midpoint frame** (the bench convention; an ordinal relation is what a given
    camera sees at a given frame) unless ``at`` is given. Returns [x…]; the failure names the offending
    pair in screen widths **and metres**, which is what the Coder has to move a body by."""
    v = as_view(view)
    t = _shot_mid(v, shot) if at is None else at
    m = _order_measure(v, shot, order, t)
    missing = [s for s in order if s not in m["x"]]
    fail_if(bool(missing), f"{shot} screen x order {list(order)}: {missing} off screen or not in the trace")
    xs = [m["x"][s] for s in order]
    bad = []
    for i, (a, b) in enumerate(zip(order, list(order)[1:])):
        if not xs[i] + min_gap <= xs[i + 1]:
            d, dm = _miss(m, a, b)
            bad.append(f"{a} !< {b}: {a} is {abs(d):.3f} screen widths"
                       + (f" / {abs(dm):.2f} m" if dm is not None else "") + " to the RIGHT of "
                       + f"{b} (x {xs[i]:.4f} vs {xs[i + 1]:.4f})")
    fail_if(bool(bad), f"{shot} screen x order {' < '.join(order)} broken at t={t:.2f}s — " + "; ".join(bad)
            + f"; measured screen x {[round(x, 4) for x in xs]}")
    return xs


def layout_order(view, shot: str, layout: dict, at: Optional[float] = None, x_tol: float = 0.02,
                 center_tol: float = 0.15, depth_tol: float = 0.15) -> dict:
    """A ``bench.gt.layout[k]`` entry -> the same pairwise screen-x order assertion, relation by relation.

    The GT vocabulary says where each subject stands **relative to another named subject** (``C:
    left_of_B``), so a chain is not always derivable — but every relation is a plain pairwise order on
    the same measurement :func:`assert_screen_x_order` uses, and that is the whole point: the constraint
    the Director wrote once (rally) must not depend on being written again (plaza).

    ``{subject: {expected, measured, ok, x, delta, delta_m, other}}``; ``delta`` in screen widths,
    ``delta_m`` in metres along the camera's right axis."""
    v = as_view(view)
    t = _shot_mid(v, shot) if at is None else at
    names = sorted({s for s in layout} | {_split_rel(r)[1] for r in layout.values() if isinstance(r, str)})
    m = _order_measure(v, shot, names, t)
    out = {}
    for s, rel in layout.items():
        if s not in m["x"]:
            out[s] = {"expected": rel, "measured": None, "ok": None, "note": "off screen or not in the trace"}
            continue
        kind, other = _split_rel(str(rel))
        rec = {"expected": rel, "x": m["x"][s], "depth": m["depth"][s], "other": other}
        if kind in ("center", "edge"):
            rec["ok"] = (abs(m["x"][s] - 0.5) <= center_tol) == (kind == "center")
            rec["measured"] = "center" if abs(m["x"][s] - 0.5) <= center_tol else "edge"
            rec["delta"] = m["x"][s] - 0.5
            rec["delta_m"] = None
        elif other in m["x"] and kind in ("left_of", "right_of"):
            rec["delta"], rec["delta_m"] = _miss(m, s, other)
            rec["ok"] = rec["delta"] < -x_tol if kind == "left_of" else rec["delta"] > x_tol
            rec["measured"] = f"{'left' if rec['delta'] < 0 else 'right'}_of_{other}"
        elif other in m["x"]:                                 # in_front_of / behind: depth, metres
            rec["delta"] = m["depth"][s] - m["depth"][other]
            rec["ok"] = (rec["delta"] < -depth_tol) if kind == "in_front_of" else (rec["delta"] > depth_tol)
            rec["measured"] = f"{'in_front' if rec['delta'] < 0 else 'behind'}_of_{other}"
            rec["delta_m"] = rec["delta"]
        else:
            rec["ok"] = None
            rec["measured"] = None
            rec["note"] = f"{other or 'the anchor'} is off screen or not in the trace"
        out[s] = rec
    return out


def assert_layout_order(view, shot: str, layout: dict, **kw) -> dict:
    """``layout_order``, failing when a declared relation does not hold — the miss in metres and screen
    widths, at the shot's midpoint frame (the bench convention)."""
    out = layout_order(view, shot, layout, **kw)
    v = as_view(view)
    t = kw.get("at") or _shot_mid(v, shot)
    bad = []
    for s, rec in out.items():
        if rec["ok"] is not False:
            continue
        m_ = "" if rec.get("delta_m") is None else f"{abs(rec['delta_m']):.2f} m / "
        bad.append(f"{s}: expected {rec['expected']}, measured {rec['measured']} — {s} is {m_}"
                   f"{abs(rec['delta']):.3f} screen widths too far "
                   f"{'right' if (rec['delta'] or 0) > 0 else 'left'}")
    fail_if(bool(bad), f"{shot} standing order wrong at t={t:.2f}s: " + "; ".join(bad)
            + f" [declared: {layout}]")
    return out


def _resolve_shots(v: View, wanted: Sequence[str]) -> List[str]:
    """Declared shot names -> trace shot names: by name, else by story order (an empty list means all of
    them). Built-in tests are built before any trace exists, so they cannot hard-code its naming."""
    have = list(v.shots())
    if not wanted:
        return have
    return [s if s in have else have[k] for k, s in enumerate(wanted) if s in have or k < len(have)]


def layout_order_tests(layouts: Sequence[dict], name_map: Optional[dict] = None, **kw):
    """Built-in C1-2 test over every shot whose ``bench.gt.layout`` entry is non-empty: the pairwise
    standing order, so the constraint holds whether or not the Director remembered to write it.

    rally wrote these by hand and passed; plaza did not write them and shipped a subject standing
    0.34 m on the wrong side. The fix is not a new ordinal vocabulary — it is that the GT entry reaches
    the check automatically.

    ``name_map`` renames the GT's subject ids to this trace's (bench ids are not always the entity ids);
    subjects it does not cover are reported as ``unmatched``, never silently skipped."""
    want = [(k, lay) for k, lay in enumerate(list(layouts)) if isinstance(lay, dict) and lay]

    def _map(lay: dict) -> dict:
        if not name_map:
            return lay
        g = dict(name_map)

        def n(s):
            return str(g.get(s, s))
        out = {}
        for s, rel in lay.items():
            kind, other = _split_rel(str(rel))
            out[n(s)] = f"{kind}_{n(other)}" if other else kind
        return out

    def test_continuity_layout_order(tr):
        v = as_view(tr)
        have = list(v.shots())
        bad, n, n_checked, unmatched = [], 0, 0, []
        for k, lay in want:
            shot = have[k] if k < len(have) else None
            if shot is None:
                continue
            try:
                r = layout_order(v, shot, _map(lay), **kw)
            except KeyError:
                continue                                     # GT names subjects this trace does not carry
            unmatched += [s for s, rec in r.items() if rec["ok"] is None]
            for s, rec in r.items():
                if rec["ok"] is None:
                    continue                                 # not observable on this side: not a failure
                n_checked += 1
                if rec["ok"] is False:
                    n += 1
                    m = "" if rec.get("delta_m") is None else f"{abs(rec['delta_m']):.2f} m / "
                    bad.append(f"{shot}/{s}: expected {rec['expected']}, measured {rec['measured']} "
                               f"({m}{abs(rec['delta']):.3f} screen widths)")
        n_rel = sum(len(l) for _, l in want)
        fail_if(bool(bad), "standing order differs from the bench layout: " + "; ".join(bad)
                + f" [{n} violation(s) of {n_checked} observable, of {n_rel} declared relations]")
        return {"n_relations": n_rel, "n_checked": n_checked, "n_violations": n,
                "unmatched_subjects": sorted(set(unmatched))}

    test_continuity_layout_order.__doc__ = ("[harness] pairwise standing order per shot = bench.gt.layout "
                                            f"({len(want)} shot(s), {sum(len(l) for _, l in want)} relation(s))")
    return test_continuity_layout_order
