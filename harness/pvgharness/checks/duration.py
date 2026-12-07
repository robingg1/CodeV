"""Clip length vs a target duration (jsonl jobs: target_video.duration_sec) — a built-in test the harness adds to
every spec run of such a production, so the length is held by verification, not by the prompt."""

from __future__ import annotations

from typing import Sequence

from .base import fail_if


def assert_duration(tr, seconds: float, tol_frames: int = 1):
    """Rendered frames (Trace.n_frames, same convention for both three.js entries) == round(seconds * fps) ± tol."""
    want = round(seconds * tr.fps)
    got = tr.n_frames
    fail_if(abs(got - want) > tol_frames, f"clip is {got} frames ({got / tr.fps:.3f} s) but the target is {want} "
                                          f"frames ({seconds:.3f} s @ {tr.fps} fps, tolerance ±{tol_frames}): "
                                          "set nframes / the last shot's end to match")
    return got


def duration_test(seconds: float):
    def test_scene_target_duration(tr):
        return assert_duration(tr, seconds)

    test_scene_target_duration.__doc__ = f"[harness] clip length = {seconds:.3f} s ±1 frame (job target)"
    return test_scene_target_duration


def assert_cuts(tr, starts_sec, tol_frames: int = 1):
    """Shot k of the trace starts at round(starts_sec[k] * fps) ± tol (the job caption's cut points). Only checked
    when the trace has as many shots as the caption (a board that merged / split shots says so in Assumptions)."""
    want = [round(t * tr.fps) for t in starts_sec]
    got = [int(s["frames"][0]) for s in tr.shot_list]
    if len(got) != len(want):
        return {"skipped": f"{len(got)} shots vs {len(want)} caption shots"}
    bad = [f"{s['name']} starts at frame {g}, caption cut at {w}" for s, g, w in zip(tr.shot_list, got, want)
           if abs(g - w) > tol_frames]
    fail_if(bool(bad), "cut points differ from the job caption (±%d frame): " % tol_frames + "; ".join(bad))
    return got


def cuts_test(starts_sec):
    def test_continuity_cuts_match_caption(tr):
        return assert_cuts(tr, starts_sec)

    test_continuity_cuts_match_caption.__doc__ = "[harness] shot starts = the job caption's cut points ±1 frame"
    return test_continuity_cuts_match_caption


def assert_gt_cut_frames(tr, cut_frames: Sequence[int], tol_frames: int = 2) -> dict:
    """Shot starts == ``bench.gt.cut_frames`` ± tol (segment boundaries).

    The bench's ``cut_frames`` is the one list of segment boundaries the GT states in frames, and it was
    never asserted — the caption cuts are (±1 frame, :func:`assert_cuts`), but a jsonl job without a caption
    (or a Coder who re-cut) had nothing holding the segment boundaries. ``cut_frames`` carries the clip's
    end frame as a last entry when there is one more than there are shots.

    ±2 frames, not ±1: a cut point is a *segment* boundary, and the bench's own numbers are given to the
    frame while the trace's shot span is whatever the Coder keyed; one frame of slack on either side of the
    declared frame is the difference between "at the cut" and "a frame into the new segment"."""
    got = [int(s["frames"][0]) for s in tr.shot_list]
    want = [int(c) for c in cut_frames]
    if len(want) == len(got) + 1:
        want = want[:-1]                       # the trailing entry is the clip's end frame, not a shot start
    if len(want) != len(got):
        return {"skipped": f"{len(got)} shot(s) vs {len(want)} bench cut frame(s)"}
    bad = [f"{s['name']} starts at frame {g}, bench cut at {w}" for s, g, w in zip(tr.shot_list, got, want)
           if abs(g - w) > tol_frames]
    fail_if(bool(bad), "segment boundaries differ from bench.gt.cut_frames (±%d frame): " % tol_frames
            + "; ".join(bad) + ". Move the shot boundary (or the last frame of the previous shot).")
    return {"got": got, "want": want, "tol_frames": tol_frames}


def cut_frames_test(cut_frames: Sequence[int], tol_frames: int = 2):
    def test_continuity_gt_cut_frames(tr):
        return assert_gt_cut_frames(tr, cut_frames, tol_frames)

    test_continuity_gt_cut_frames.__doc__ = (f"[harness] shot starts = bench.gt.cut_frames "
                                             f"{list(cut_frames)} ±{tol_frames} frames")
    return test_continuity_gt_cut_frames
