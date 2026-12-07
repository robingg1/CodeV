"""The one definition of "which frame" — W07.

Two different time semantics were being conflated (``Sampled<T>`` vs ``IntervalEvent``), and each module
derived frame numbers its own way: ``checks/trace.py`` used ``round(t * fps)`` while ``pvgdsl/contacts.py``
used ``ceil(t * fps - 1e-9)``. For t = 3.68 s @ 24 fps that is frame 88 vs 89 — a declared "grasp starts at
3.68 s" lands on frame 89 in the trace, but a spec test asking about t0 = 3.68 s looks at frame 88, so the
first frame of every contact window was silently skipped.

    Sampled<T>       a value sampled on frames (camera key, pose, focal length, root position).
                     Frame f covers [f/fps, (f+1)/fps); asking for a time returns the nearest frame: round.
    IntervalEvent    something that holds over [t0, t1) (contact, hold, attach, shot).
                     It occupies the CLOSED frame interval [ceil(t0*fps - eps), ceil(t1*fps - eps) - 1].

Rule: never write ``round(t * fps)`` or ``ceil(t * fps)`` outside this module. Nothing here imports cwm,
so it is importable from both runtimes:

    make_spec / dsl_bake:             from pvgdsl import frame_axis
    host    (checks / agents):        from ..render.scene_dsl.pvgdsl.frame_axis import frame_of, event_window
"""

from __future__ import annotations

import math

DEFAULT_FPS = 24.0
_EPS = 1e-9                          # so that an integral t*fps does not push into the next frame


def frame_of(t: float, fps: float = DEFAULT_FPS) -> int:
    """Sampled quantity: the frame nearest ``t`` (round-half-up, frame f covers [f/fps, (f+1)/fps)).

    **Never use this on the boundary of an interval** (a contact's t0/t1, a shot's start/end): that is the
    off-by-one this module exists to prevent — for t = 3.68 s @ 24 fps it gives 88 while the interval starts
    at 89. Interval boundaries go through ``event_window`` / ``frames_for``."""
    return int(round(float(t) * float(fps)))


def event_frame_start(t: float, fps: float = DEFAULT_FPS) -> int:
    """First frame at or after ``t``: ``ceil(t * fps - eps)``. An event declared at 3.68 s @ 24 fps starts at 89."""
    return int(math.ceil(float(t) * float(fps) - _EPS))


def frames_for(t0: float, t1, fps: float = DEFAULT_FPS, n_frames: int | None = None):
    """``event_window`` under the name spec-style checks should use: the closed frame interval an
    IntervalEvent occupies. Anything written as ``assert_contact(t0=…, t1=…)`` must call this, not ``frame_of``."""
    return event_window(t0, t1, fps, n_frames)


def event_window(t0: float, t1, fps: float = DEFAULT_FPS, n_frames: int | None = None):
    """Closed frame interval [f0, f1] covered by the half-open time interval [t0, t1). ``t1 = None`` means
    "to the end of the clip" (``n_frames`` is required then)."""
    f0 = event_frame_start(t0, fps)
    if t1 is None:
        f1 = int(n_frames) - 1 if n_frames else f0
    else:
        f1 = event_frame_start(t1, fps) - 1
        # The last shot ends at the clip's duration, and ceil(t1 * fps) is n_frames + 1 whenever
        # duration * fps rounds down (13.056 s @ 24 fps: 313.344 -> nframes 313, ceil 314). Without this
        # clamp the shot table asks for frame 313 of a 313-frame clip and dispatch fails with
        # "1 frames missing" — which costs the whole take (a rescue cannot fix it either).
        if n_frames:
            f1 = min(f1, int(n_frames) - 1)
    return f0, max(f0, f1)


def n_frames_of(duration: float, fps: float = DEFAULT_FPS) -> int:
    """Rendered frames of a clip of ``duration`` seconds (the convention shared by both three.js entries)."""
    return int(round(float(duration) * float(fps)))
