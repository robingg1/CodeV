"""Relationships between two entities — contacts, holds, interpenetration (U09 / M01).

``checks/motion.py`` asks "is one body's own motion right?" (displacement, facing, foot slide). This module
asks "is the relation between two entities right?" — that is why it is a separate file even though
``assert_no_interpenetration`` looks geometric:

    assert_no_interpenetration   capsule-vs-capsule signed distance between two bodies
    assert_grasp_gap             a held prop stays within ``tol`` of the gripping hand
    assert_release_jump          releasing does not teleport the prop
    assert_holder_unique         a prop is held by at most one entity at a time
    assert_event_order           declared events happen in the declared order

Body geometry comes from the trace (``actors[id].capsules``, written at bake time from ``proxy_scene.rig.SEGMENTS``)
so the host never imports cwm and both sides share one source. Penetration is **reported as a depth in
metres**, not just a boolean, and the exemption is **per body-part pair** — never per actor: the ballet
prototype declares ``hands x waist`` over 85 % of the clip, so an actor-level exemption would disable the
check almost entirely (measured: 68.3 % vs 67.5 % of frames — the penetration is everywhere, not at the
hands).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .base import fail_if
from .trace import Trace

# which capsule names belong to a contact's declared part (proxy_scene/rig.py socket + joint names)
PART_TAGS = {"hand": ("wrist",), "hands": ("wrist",), "palm": ("wrist",), "r_hand": ("wrist.R",),
             "l_hand": ("wrist.L",), "r_wrist": ("wrist.R",), "l_wrist": ("wrist.L",),
             "foot": ("ankle",), "feet": ("ankle",), "l_foot": ("ankle.L",), "r_foot": ("ankle.R",),
             "waist": ("hips", "spine", "chest"), "pelvis": ("hips",), "torso": ("chest", "spine"),
             "chest": ("chest",), "head": ("head",), "shoulder": ("shoulder",)}


def _capsule_name(a: str, b: str) -> str:
    return a if a == b else f"{a}->{b}"


def body_capsules(tr: Trace, actor: str, f: int) -> List[Tuple[np.ndarray, np.ndarray, float, str]]:
    """[(p0, p1, radius, name)] in world space at frame ``f``, from the trace's joint positions."""
    caps = (tr.actors[actor].get("capsules") or DEFAULT_CAPSULE_KEYS)
    J = tr.actors[actor]["joints"]
    out = []
    for a, b, r in caps:
        pa = np.asarray(J[a][f], float) if a in J else None
        pb = np.asarray(J[b][f], float) if b in J else None
        if pa is None or pb is None or not (np.isfinite(pa).all() and np.isfinite(pb).all()):
            continue
        out.append((pa, pb, float(r), _capsule_name(a, b)))
    return out


def seg_seg_distance(p0, p1, q0, q1, n: int = 9) -> float:
    """Min distance between two segments (sampled along each axis; <3 mm error for body-sized capsules)."""
    t = np.linspace(0.0, 1.0, int(n))
    P = p0[None, :] + (p1 - p0)[None, :] * t[:, None]
    Q = q0[None, :] + (q1 - q0)[None, :] * t[:, None]
    return float(np.linalg.norm(P[:, None, :] - Q[None, :, :], axis=-1).min())


def _gap_lower_bound(p0, p1, r0, q0, q1, r1, min_clear: float) -> float:
    """Conservative lower bound on the capsule gap: ``|mid_a - mid_b| - half_a - half_b - r0 - r1 - min_clear``.

    Every point of a segment is within ``half`` of its midpoint, so no pair of points can be closer than
    this. Used to skip the 9x9 sampling for the ~95 % of capsule pairs that are metres apart, which is
    what makes a built-in check over all actor pairs affordable (4 actors x 600 frames: 17 s -> 3 s).
    Skipping is **exact** — a pair is dropped only when the bound proves it cannot overlap."""
    ma, mb = (p0 + p1) / 2, (q0 + q1) / 2
    return (float(np.linalg.norm(ma - mb)) - float(np.linalg.norm(p1 - p0)) / 2 - float(np.linalg.norm(q1 - q0)) / 2
            - r0 - r1 - float(min_clear))


def _exempt(name_a: str, name_b: str, parts: Sequence[Tuple[str, str]]) -> bool:
    for pa, pb in parts:
        ta = PART_TAGS.get(str(pa), (str(pa),))
        tb = PART_TAGS.get(str(pb), (str(pb),))
        if (any(k in name_a for k in ta) and any(k in name_b for k in tb)) or \
           (any(k in name_b for k in ta) and any(k in name_a for k in tb)):
            return True
    return False


def _clip_box(tr: Trace, actor: str):
    """Whole-clip AABB of ``actor``'s capsules, inflated by the largest radius; cached on the Trace.

    The built-in M01 test is O(actor pairs x frames x capsule pairs). One case with a 41-person
    crowd is 903 pairs x 242 frames x 289 capsule pairs = 460 s of segment-segment distances, and
    only 1 of those 903 pairs ever comes near the other. Rejecting a pair whose clip boxes do not
    overlap is **exact** (a capsule pair cannot overlap when its bounding boxes do not) and turns
    that 460 s into a couple of seconds.
    """
    cache = getattr(tr, "_m01_boxes", None)
    if cache is None:
        cache = {}
        tr._m01_boxes = cache
    if actor in cache:
        return cache[actor]
    lo = hi = None
    rmax = 0.0
    f0, f1 = tr.event_window(0.0, tr.duration)
    for f in range(int(f0), int(f1) + 1):
        for p0, p1, r, _ in body_capsules(tr, actor, f):
            for p in (p0, p1):
                lo = np.minimum(lo, p) if lo is not None else np.asarray(p, dtype=float)
                hi = np.maximum(hi, p) if hi is not None else np.asarray(p, dtype=float)
            rmax = max(rmax, float(r))
    cache[actor] = None if lo is None else (lo - rmax, hi + rmax)
    return cache[actor]


def interpenetration(tr: Trace, a: str, b: str, t0: float, t1: Optional[float] = None,
                     min_clear: float = 0.0, exclude: Sequence[Tuple[str, str]] = (),
                     step: int = 1, windows: Sequence = ()) -> dict:
    """Worst capsule-vs-capsule penetration between two actors over [t0, t1].

    Returns {worst_m, frame, pair, frames, frac} — ``worst_m`` is the deepest penetration in metres
    (negative = overlapping). ``exclude`` is a list of (part_a, part_b) pairs taken from the declared
    contacts; only those capsule pairs are skipped. ``min_clear`` defaults to 0: contact is allowed,
    overlap is not.

    ``windows`` narrows the exemption in time: ``[(t0, t1, (part_a, part_b)), …]`` — a declared contact
    only excuses overlap **while it lasts**, so the rest of the clip is still checked (the ballet boards
    declare contacts over 85 % of the clip; exempting the whole clip would disable the check)."""
    f0, f1 = tr.event_window(t0, t1 if t1 is not None else tr.duration)
    ba, bb = _clip_box(tr, a), _clip_box(tr, b)
    if ba is None or bb is None or np.any(ba[0] > bb[1] + min_clear) or np.any(bb[0] > ba[1] + min_clear):
        return {"worst_m": 0.0, "frame": int(f0), "pair": "", "frames": 0, "frac": 0.0,
                "approx": "capsule"}
    worst, wf, wp, hits, n = 0.0, f0, "", 0, 0
    for f in range(int(f0), int(f1) + 1, max(int(step), 1)):
        ca, cb = body_capsules(tr, a, f), body_capsules(tr, b, f)
        if not ca or not cb:
            continue
        n += 1
        bad = False
        t = (f + tr.f0) / tr.fps
        ex = [pp for w0, w1, pp in windows if w0 <= t <= w1] if windows else list(exclude)
        for p0, p1, r0, n0 in ca:
            for q0, q1, r1, n1 in cb:
                if ex and _exempt(n0, n1, ex):
                    continue
                if _gap_lower_bound(p0, p1, r0, q0, q1, r1, min_clear) >= 0.0:
                    continue                                  # provably not overlapping, so not the worst either
                gap = seg_seg_distance(p0, p1, q0, q1) - r0 - r1 - float(min_clear)
                if gap < worst:
                    worst, wf, wp = gap, f, f"{n0} x {n1}"
                if gap < 0:
                    bad = True
        hits += bad
    return {"worst_m": float(worst), "frame": int(wf), "pair": wp, "frames": int(hits),
            "frac": float(hits / n) if n else 0.0, "approx": "capsule"}


def declared_pairs(tr: Trace, a: str, b: str) -> List[Tuple[str, str]]:
    """(part_a, part_b) pairs the scene declared between these two actors, for the exemption."""
    out = []
    for e in tr.contact_events:
        if {e["a"], e["b"]} == {a, b}:
            out.append((str(e.get("part_a") or ""), str(e.get("part_b") or "")))
    return out


def assert_no_interpenetration(tr: Trace, a: str, b: str, t0: float, t1: Optional[float] = None,
                               min_clear: float = 0.0, use_declared: bool = True, step: int = 1,
                               windows: Sequence = ()) -> dict:
    """Fail when two bodies overlap by more than ``min_clear``. Only the capsule pairs named by a declared
    contact are exempt — never the whole actor pair, and (with ``windows``) only while that contact lasts.
    Reports the deepest penetration."""
    ex = declared_pairs(tr, a, b) if use_declared else ()
    r = interpenetration(tr, a, b, t0, t1, min_clear=min_clear, exclude=ex, step=step, windows=windows)
    fail_if(r["worst_m"] < -1e-6,
            f"{a} and {b} interpenetrate at t={tr.frame and r['frame'] / tr.fps:.2f}s "
            f"(frame {r['frame']}): {abs(r['worst_m']) * 100:.1f} cm at {r['pair']}; "
            f"{r['frames']} frame(s) affected. Exempt pairs: {list(ex) or list(windows) or 'none'}. "
            f"Move the bodies apart or declare the contact with the right part pair.")
    return r


# ------------------------------------------------------------------------ built-in (harness) check: M01
# `what` -> the (part_a, part_b) pair that the contact excuses. Anything not in here is NOT exempted:
# an unmapped declared contact stays visible as a failure rather than silently disabling the check.
CONTACT_WHAT_PARTS = {"waist_hold": ("hand", "waist"), "hand_hold": ("hand", "hand"),
                      "handshake": ("hand", "hand"), "catch_lift": ("hand", "torso"),
                      "shoulder_hold": ("hand", "shoulder"), "two_hand_hold": ("hands", "prop"),
                      "handoff_suitcase": ("hand", "prop"), "grasp": ("hand", "prop"),
                      "kick": ("foot", "prop"), "head_hold": ("hand", "head")}


def contact_windows(contacts: Sequence[dict]) -> Dict[Tuple[str, str], List[Tuple[float, float, Tuple[str, str]]]]:
    """``bench.gt.contact_events`` -> ``{(a, b): [(t0, t1, (part_a, part_b)), …]}``, keyed by actor pair
    (either order). Contacts whose ``what`` has no part mapping are kept with an empty pair so the
    caller can report them instead of excusing the whole actor pair."""
    out: Dict[Tuple[str, str], List[Tuple[float, float, Tuple[str, str]]]] = {}
    for c in contacts or ():
        a, b = str(c.get("a") or ""), str(c.get("b") or "")
        if not a or not b:
            continue
        t = c.get("t") or [0.0, None]
        t0, t1 = float(t[0]), float(t[1] if len(t) > 1 and t[1] is not None else 1e9)
        out.setdefault((a, b), []).append((t0, t1, CONTACT_WHAT_PARTS.get(str(c.get("what") or ""), ("", ""))))
    return out


def interpenetration_test(contacts: Sequence[dict] = (), min_clear: float = 0.0, step: int = 1):
    """Built-in M01 test over **every** actor pair of the trace (the wiring ``spec_test.py`` kept missing:
    a Coder who never writes an interpenetration test still gets one)."""
    win = contact_windows(contacts)
    rel = ", ".join(sorted({f"{a}/{b}" for a, b in win})) or "none"

    def test_motion_no_interpenetration(tr):
        bad = []
        for i, a in enumerate(sorted(tr.actors)):
            for b in sorted(tr.actors)[i + 1:]:
                w = win.get((a, b)) or win.get((b, a)) or ()
                try:
                    r = interpenetration(tr, a, b, 0.0, min_clear=min_clear, step=step, windows=w)
                except KeyError:
                    continue                                   # a trace without joints for this actor
                if r["worst_m"] < -1e-6:
                    extra = ""
                    if w:                                # never let the exemption hide the raw size
                        raw = interpenetration(tr, a, b, 0.0, min_clear=min_clear, step=step)
                        extra = f" [{raw['frames']} frame(s) before excusing the declared contacts]"
                    bad.append(f"{a}×{b}: {abs(r['worst_m']) * 100:.1f} cm at frame {r['frame']} "
                               f"(t={r['frame'] / tr.fps:.2f}s, {r['pair']}); {r['frames']} frame(s) "
                               f"({r['frac'] * 100:.0f}% of the clip){extra}")
        fail_if(bool(bad), "bodies interpenetrate: " + "; ".join(bad)
                + f". Declared contacts (exempt while they last): {rel}. Move the bodies apart or declare "
                  "the contact with the right body-part pair.")
        return {"n_actor_pairs": len(tr.actors) * (len(tr.actors) - 1) // 2, "declared_contacts": rel}

    test_motion_no_interpenetration.__doc__ = (f"[harness] no actor pair interpenetrates (capsule-vs-capsule, "
                                               f"declared contacts exempt while they last: {rel})")
    return test_motion_no_interpenetration


# fallback if a trace predates `capsules` (radii at H_REF 1.75, from proxy_scene/rig.py SEGMENTS)
DEFAULT_CAPSULE_KEYS = [["hips", "spine", 0.11], ["spine", "chest", 0.13], ["chest", "neck", 0.05],
                        ["chest", "shoulder.L", 0.05], ["shoulder.L", "elbow.L", 0.05],
                        ["elbow.L", "wrist.L", 0.0425], ["chest", "shoulder.R", 0.05],
                        ["shoulder.R", "elbow.R", 0.05], ["elbow.R", "wrist.R", 0.0425],
                        ["hips", "hip.L", 0.08], ["hip.L", "knee.L", 0.08], ["knee.L", "ankle.L", 0.06],
                        ["hips", "hip.R", 0.08], ["hip.R", "knee.R", 0.08], ["knee.R", "ankle.R", 0.06],
                        ["head", "head", 0.105], ["hips", "hips", 0.11]]


def _prop_bbox(tr: Trace, name: str, f: int):
    """AABB at local frame index f (prop_bbox takes seconds: passing f there read frame f*fps)."""
    return tr.prop_bbox_at(name, f)


def assert_grasp_gap(tr: Trace, prop: str, actor: str, t0: float, t1: Optional[float] = None,
                     tol: float = 0.02, joint: str = "wrist.R") -> float:
    """A held prop's bbox stays within ``tol`` of the gripping hand (CWM's measured IK residual is 5 mm).
    ``[checks].grasp_tol_floor_m`` (PVG_GRASP_TOL_FLOOR) raises every ``tol`` to a planning-level floor: the
    proxy plans the video, "the prop is roughly in the hand" is the contract, not a closed IK grip."""
    from .. import config

    tol = max(float(tol), float(config.setting("checks", "grasp_tol_floor_m", 0.0, "PVG_GRASP_TOL_FLOOR")))
    f0, f1 = tr.event_window(t0, t1 if t1 is not None else tr.duration)
    J = tr.joints(actor, joint)
    worst, wf = 0.0, f0
    for f in range(int(f0), int(f1) + 1):
        hand = np.asarray(J[min(f, len(J) - 1)], float)
        lo, hi = _prop_bbox(tr, prop, f)
        d = float(np.linalg.norm(np.clip(hand, lo, hi) - hand))
        if d > worst:
            worst, wf = d, f
    fail_if(worst > tol, f"{prop} is {worst * 100:.1f} cm from {actor}'s {joint} at frame {wf} "
                         f"(tol {tol * 100:.1f} cm) — the grasp is not closed")
    return worst


def assert_release_jump(tr: Trace, prop: str, t: float, tol: float = 0.02) -> float:
    """Releasing must not teleport the prop: |pos(t+1 frame) - pos(t)| <= tol."""
    f = tr.frame(t)
    p0 = np.mean(_prop_bbox(tr, prop, f), axis=0)
    p1 = np.mean(_prop_bbox(tr, prop, min(f + 1, tr.n_frames - 1)), axis=0)
    d = float(np.linalg.norm(p1 - p0))
    fail_if(d > tol, f"{prop} jumps {d * 100:.1f} cm on release at frame {f} (tol {tol * 100:.1f} cm)")
    return d


def assert_holder_unique(tr: Trace, prop: str, t: float) -> int:
    """At most one entity holds the prop at a time."""
    f = tr.frame(t)
    holders = {e["a"] for e in tr.contact_events if e["b"] == prop and e["frame"] <= f <= e["frame_end"]}
    fail_if(len(holders) > 1, f"{prop} is held by {sorted(holders)} at t={t:.2f}s — one holder at a time")
    return len(holders)


def contact_residual_test(tol: float = 0.02):
    """Built-in: every solved contact in the trace closed to within its own tolerance.

    ``expand()`` (render/scene_dsl/pvgdsl/contacts.py) already measures the worst IK gap per declared contact and
    writes it into the trace as ``contact_events[].residual_max`` with ``ok = residual_max <= tol`` (tol
    defaults to 2 cm — CWM's measured IK residual is 5 mm). Nothing read that verdict, so an unreachable
    target, which ik_two_bone silently clamps, shipped as a grasp that never closes."""
    def test_interaction_contact_residual(tr):
        bad, n = [], 0
        for e in tr.contact_events:
            res, etol = e.get("residual_max"), float(e.get("tol", tol))
            if res is None:
                continue                       # attach-mode contacts carry no solve to judge
            n += 1
            if not (float(res) <= etol) or e.get("ok") is False:
                bad.append(f"{e.get('a')}.{e.get('part_a')} -> {e.get('b')}.{e.get('part_b') or 'root'} "
                           f"[{e['frame']}-{e.get('frame_end', e['frame'])}]: {float(res) * 100:.1f} cm "
                           f"> tol {etol * 100:.1f} cm")
        fail_if(bool(bad), "contacts did not close: " + "; ".join(bad)
                + ". The IK target is out of reach (ik_two_bone clamps the limb) — move the bodies closer "
                  "or pick a reachable part pair.")
        return {"n_solved_contacts": n, "tol_m": tol}

    test_interaction_contact_residual.__doc__ = (f"[harness] every solved contact closes to "
                                                 f"{tol * 100:.0f} cm (IK residual)")
    return test_interaction_contact_residual


# --------------------------------------------------------- declared contact events (U02), ±1 frame
def _aabb_dist(p, lo, hi) -> float:
    d = np.maximum(np.maximum(np.asarray(lo, float) - p, p - np.asarray(hi, float)), 0.0)
    return float(np.linalg.norm(d))


def _part_points(tr: Trace, name: str, f: int) -> np.ndarray:
    """World positions of `name`'s body joints at frame `f` (a prop: the 8 corners of its AABB).
    Used to measure "were these two things actually touching" from the trace alone."""
    if name in tr.props:
        lo, hi = _prop_bbox(tr, name, f)
        return np.asarray([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])],
                          dtype=float)
    J = tr.actors.get(name, {}).get("joints") or {}
    return np.asarray([np.asarray(v[f], dtype=float) for v in J.values()], dtype=float)


def contact_distance(tr: Trace, a: str, b: str, t0: float, t1: Optional[float] = None,
                     parts: Sequence[str] = ()) -> float:
    """Closest approach (m) between `a` and `b` over [t0, t1): min distance between the joints whose names
    carry any of `parts` (``PART_TAGS`` vocabulary, e.g. 'hand' -> the wrists), or to a prop's AABB."""
    f0, f1 = tr.event_window(t0, t1 if t1 is not None else tr.duration)
    # event_window reads the time interval, not the trace's length: a window past the clip (or a short
    # synthetic trace) must not index off the end of the joint arrays
    f0, f1 = max(int(f0), 0), min(int(f1), tr.f1)
    tags = [t for p in (parts or ()) for t in PART_TAGS.get(str(p), (str(p),))] or None
    best = float("inf")
    for f in range(int(f0), int(f1) + 1):
        pa = _part_points(tr, a, f) if a in tr.actors or a in tr.props else None
        pb = _part_points(tr, b, f) if b in tr.actors or b in tr.props else None
        if pa is None or pb is None or not len(pa) or not len(pb):
            continue
        if tags:
            if a in tr.actors:
                J = tr.actors[a]["joints"]
                keep = [i for i, j in enumerate(J) if any(t in j for t in tags)]
                pa = pa[keep] if keep else pa
            if b in tr.actors:
                J = tr.actors[b]["joints"]
                keep = [i for i, j in enumerate(J) if any(t in j for t in tags)]
                pb = pb[keep] if keep else pb
        if a in tr.props or b in tr.props:
            box, pts = (a, pb) if a in tr.props else (b, pa)
            lo, hi = _prop_bbox(tr, box, f)
            best = min(best, min(_aabb_dist(p, lo, hi) for p in pts))
            continue
        best = min(best, float(np.linalg.norm(pa[:, None, :] - pb[None, :, :], axis=-1).min()))
    return best


def contact_event_test(contacts: Sequence[dict], name_map: Optional[dict] = None, tol_frames: int = 1,
                       default_max_dist_m: float = 0.1):
    """Built-in U02: every contact the bench GT declares actually happens, at the declared time (±1 frame).

    ``bench.gt.contact_events`` was only ever read as an *exemption* for M01, never as an assertion: a scene
    that never brings the two hands together still passed everything. A declared contact counts as met when
    either (a) the scene declares a contact between the same pair overlapping the declared frame ±1, and its
    residual is within tolerance, or (b) the trace shows the pair within ``max_dist_m`` — the bench's own
    number (0.1 m for the rally / plaza events, ``contact_dist_m`` 0.1-0.12 m on the case) — inside the
    declared window ±1 frame. Neither -> failure quoting the measured gap."""
    want = [c for c in contacts or () if str(c.get("a") or "") and str(c.get("b") or "")]
    rel = ", ".join(f"{c['a']}/{c['b']}@{c.get('t', [0])[0]}s" for c in want) or "none"

    def test_interaction_declared_contact(tr):
        g = dict(name_map or {})
        bad, met = [], []
        for c in want:
            a = str(g.get(str(c["a"]), c["a"]))
            b = str(g.get(str(c["b"]), c["b"]))
            t = c.get("t") or [0.0, None]
            t0, t1 = float(t[0]), float(t[1] if len(t) > 1 and t[1] is not None else tr.duration)
            fw = round(t0 * tr.fps)
            max_d = float(c.get("max_dist_m", default_max_dist_m))
            hit = [e for e in tr.contact_events
                   if {str(e.get("a")), str(e.get("b"))} == {a, b}
                   and int(e["frame"]) - tol_frames <= fw <= int(e.get("frame_end", e["frame"])) + tol_frames]
            if hit and all(e.get("ok", True) for e in hit):
                met.append(f"{a}/{b}")
                continue
            if a in tr.actors or a in tr.props:
                if b in tr.actors or b in tr.props:
                    d = contact_distance(tr, a, b, max(0.0, (fw - tol_frames) / tr.fps),
                                         min(tr.duration, (fw + 1 + tol_frames) / tr.fps),
                                         parts=CONTACT_WHAT_PARTS.get(str(c.get("what") or ""), ()))
                else:
                    d = float("nan")
            else:
                d = float("nan")
            if np.isfinite(d) and d <= max_d:
                met.append(f"{a}/{b} (undeclared, {d * 100:.1f} cm apart)")
                continue
            gap = f"{d * 100:.1f} cm apart" if np.isfinite(d) else f"{b} not in the trace"
            bad.append(f"{a} x {b} ({c.get('what') or 'contact'}) at t={t0:.2f}-{t1:.2f}s "
                       f"(frame {fw} ±{tol_frames}): {gap}, needs <= {max_d * 100:.0f} cm")
        fail_if(bool(bad), "declared contacts do not happen: " + "; ".join(bad)
                + f". Declared: {rel}. Bring the pair together at the declared time or declare the contact "
                  "with the right part pair.")
        return {"n_declared": len(want), "met": met, "tol_frames": tol_frames}

    test_interaction_declared_contact.__doc__ = (f"[harness] the bench's declared contacts happen at the "
                                                 f"declared time (±{tol_frames} frame): {rel}")
    return test_interaction_declared_contact


def assert_event_order(tr: Trace, names: Sequence[str], t0: float, t1: Optional[float] = None):
    """The named events happen in the declared order (by their first frame)."""
    f0, f1 = tr.event_window(t0, t1 if t1 is not None else tr.duration)
    seen = {}
    for e in tr.contact_events:
        key = str(e.get("source") or "") + ":" + str(e.get("a") or "")
        if e["frame"] < f0 or e["frame"] > f1:
            continue
        seen.setdefault(key, e["frame"])
    order = [seen.get(n) for n in names]
    bad = [n for i, n in enumerate(names) if order[i] is not None and i and order[i - 1] is not None
           and order[i] < order[i - 1]]
    fail_if(bool(bad), f"events out of the declared order: {bad} (frames {order})")
    return order
