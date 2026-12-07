"""Swarm / flock checks (bats, birds …). trace["swarms"][name] has, per frame: centroid [x,y,z]|None,
radius (90th pct), visible (alive count), and sample (positions of up to 48 evenly spaced agents,
each [x,y,z] or None when not alive). There is NO full per-agent data — use these fields only."""

from __future__ import annotations

import numpy as np

from .base import CheckFailed, expect_range, fail_if
from .trace import Trace


def _sw(tr: Trace, name: str) -> dict:
    if name not in tr.swarms:
        raise KeyError(f"unknown swarm {name!r}; swarms: {list(tr.swarms)}")
    return tr.swarms[name]


def swarm_visible(tr: Trace, name: str, t: float) -> int:
    return int(_sw(tr, name)["visible"][tr.frame(t)])


def assert_swarm_count(tr: Trace, name: str, t: float, min_count: int):
    n = swarm_visible(tr, name, t)
    fail_if(n < min_count, f"swarm {name} has {n} agents alive at t={t:.2f}s (< {min_count})")
    return n


def assert_swarm_in_frame(tr: Trace, cam: str, name: str, t0: float, t1: float, margin: float = 0.0,
                          min_fraction: float = 0.9, every: int = 2):
    """Swarm centroid is on screen (in front of the camera) on ≥ min_fraction of sampled frames."""
    fs = list(tr.frames(t0, t1))[::every]
    ok = 0
    for f in fs:
        t = f / tr.fps
        c = tr.point(name, t)
        if not np.all(np.isfinite(c)):
            continue
        x, y, d = tr.project(cam, c, t)
        ok += int(d > 0 and margin <= x <= 1 - margin and margin <= y <= 1 - margin)
    frac = ok / max(len(fs), 1)
    if frac < min_fraction:
        raise CheckFailed(f"swarm {name} on screen of {cam} on {frac:.0%} of {t0:.2f}-{t1:.2f}s (< {min_fraction:.0%})",
                          frac, min_fraction)
    return frac


def assert_swarm_chasing(tr: Trace, cam: str, name: str, t0: float, t1: float, max_distance: float = 8.0,
                         min_fraction: float = 0.9, every: int = 2):
    """Swarm stays in front of the camera and within max_distance of it (it keeps up with / chases the
    camera) on ≥ min_fraction of sampled frames."""
    fs = list(tr.frames(t0, t1))[::every]
    ok, worst = 0, 0.0
    for f in fs:
        t = f / tr.fps
        c = tr.point(name, t)
        if not np.all(np.isfinite(c)):
            continue
        _, _, d = tr.project(cam, c, t)
        dist = float(np.linalg.norm(c - tr.cam_pos(cam, t)))
        worst = max(worst, dist)
        ok += int(d > 0 and dist <= max_distance)
    frac = ok / max(len(fs), 1)
    if frac < min_fraction:
        raise CheckFailed(f"swarm {name} chases {cam} (in front, ≤ {max_distance} m) on only {frac:.0%} of "
                          f"{t0:.2f}-{t1:.2f}s; max distance {worst:.1f} m", frac, min_fraction)
    return frac


def assert_swarm_spread(tr: Trace, name: str, t: float, lo: float, hi: float):
    """90th-percentile radius of the swarm (m) — density / size of the cloud."""
    return expect_range(f"swarm {name} radius at {t:.2f}s [m]", _sw(tr, name)["radius"][tr.frame(t)], lo, hi)


def swarm_sample(tr: Trace, name: str, t: float) -> np.ndarray:
    """(k, 3) positions of the alive sampled agents at t (may be empty)."""
    pts = [p for p in _sw(tr, name)["sample"][tr.frame(t)] if p is not None]
    return np.asarray(pts, dtype=np.float64).reshape(-1, 3)


def _t(t) -> str:
    """The failure message is formatted before fail_if decides — `where` is None when nothing was found."""
    return "?" if t is None else f"{t:.2f}"


def assert_swarm_in_front(tr: Trace, cam: str, name: str, t0: float, t1: float, min_depth: float = 0.5,
                          max_fraction_behind: float = 0.0, every: int = 1):
    """Sampled agents never get behind / closer than min_depth to the camera (they chase it, never pass it)."""
    worst, where = 0.0, None
    for f in list(tr.frames(t0, t1))[::every]:
        t = f / tr.fps
        pts = swarm_sample(tr, name, t)
        if not len(pts):
            continue
        M = tr.cam_matrix(cam, t)
        depth = (pts - M[:3, 3]) @ (-M[:3, 2])
        frac = float(np.mean(depth < min_depth))
        if frac > worst:
            worst, where = frac, t
    fail_if(worst > max_fraction_behind, f"swarm {name}: {worst:.0%} of sampled agents are behind/within "
                                         f"{min_depth} m of {cam}'s lens at t={_t(where)}s")
    return worst


def assert_swarm_above(tr: Trace, name: str, t0: float, t1: float, z_min: float = 0.0):
    """All sampled agents stay above z_min (e.g. above the ground)."""
    low, where = float("inf"), None
    for f in tr.frames(t0, t1):
        pts = swarm_sample(tr, name, f / tr.fps)
        if len(pts) and pts[:, 2].min() < low:
            low, where = float(pts[:, 2].min()), f / tr.fps
    fail_if(low < z_min, f"swarm {name}: sampled agent at z={low:.2f} < {z_min} at t={_t(where)}s")
    return low


def swarm_max_speed(tr: Trace, name: str, t0: float, t1: float) -> float:
    """Highest speed (m/s) of any sampled agent between consecutive frames where it is alive."""
    S = _sw(tr, name)["sample"]
    best = 0.0
    fs = list(tr.frames(t0, t1))
    for a, b in zip(fs, fs[1:]):
        for p, q in zip(S[a], S[b]):
            if p is not None and q is not None:
                best = max(best, float(np.linalg.norm(np.subtract(q, p))) * tr.fps)
    return best
