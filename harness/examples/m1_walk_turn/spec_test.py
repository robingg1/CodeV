"""Acceptance tests for M1 (from storyboard acceptance table)."""
from pvgharness.checks import *

# beat times from storyboard: walk 5 m (0-4.2), turn L30 (4.2-4.7), walk 2 m (4.7-6.6), wave (6.6-8.6)

def test_motion_walk_5m(tr):
    """A walks 5 m straight along +X"""
    assert_displacement(tr, "A", 0.0, 4.2, 5.0, tol=0.02)
    return assert_travel_heading(tr, "A", 0.0, 4.2, 0.0, tol=1.0)

def test_motion_turn_left_30(tr):
    """A turns left 30 deg in place"""
    assert_stationary(tr, "A", 4.21, 4.69, tol=0.01)
    return assert_yaw_delta(tr, "A", 4.2, 4.7, 30.0, tol=1.0)

def test_motion_walk_2m_new_heading(tr):
    """A walks 2 m along the new heading (30 deg)"""
    assert_displacement(tr, "A", 4.7, 6.6, 2.0, tol=0.02)
    return assert_travel_heading(tr, "A", 4.7, 6.6, 30.0, tol=1.0)

def test_motion_end_mark(tr):
    """A ends on mark (5 + 2cos30, 2sin30)"""
    import math
    return assert_position(tr, "A", 8.5, (5 + 2 * math.cos(math.radians(30)), 1.0), tol=0.03)

def test_motion_foot_slide(tr):
    return assert_foot_slide(tr, "A", 0.5, 3.7, max_mps=0.35)

def test_motion_no_collision(tr):
    return assert_no_collision(tr, "A")

def test_camera_s1_opening_ms(tr):
    """S1 opens on a medium shot of A"""
    return assert_shot_size(tr, "C1", "A", 0.0, "MS")

def test_camera_s1_keeps_a_in_frame(tr):
    return assert_in_frame(tr, "C1", "A.head", 0.0, 8.5, margin=0.05)

def test_camera_s1_orbit_90(tr):
    """C1 orbits 90 deg CCW around A's head during the wave"""
    return assert_orbit(tr, "C1", "A.head", 6.6, 8.58, 90.0, tol=2.0)

def test_camera_s1_subject_centered(tr):
    return assert_on_screen(tr, "C1", "A.chest", 7.6, (0.5, 0.5), tol=0.2)

def test_camera_smooth(tr):
    assert_smooth(tr, "C1", 0.0, 8.5)
    return assert_smooth(tr, "C2", 0.0, 8.5)

def test_camera_c2_wide(tr):
    return assert_shot_size(tr, "C2", "A", 0.0, "WS", tol=0.3)

def test_camera_clear(tr):
    assert_camera_clear(tr, "C1", 0, 8.5)
    return assert_camera_clear(tr, "C2", 0, 8.5)

def test_continuity_coverage_same_side(tr):
    """S1 and S2_cov stay on the same side of A's initial direction of travel"""
    return assert_180_rule(tr, ["S1", "S2_cov"], axis=("A.root", (10.0, 0.0, 0.0)), at="start")
