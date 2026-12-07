"""Verification library over trace.json. spec_test.py files do ``from pvgharness.checks import *``.

Test functions are named ``test_<category>_<what>(tr)`` with category in
motion | camera | continuity | scene — the category routes failures to the right owner.
(swarm checks are usually filed under "scene" or "camera").
"""

from .base import (RELAXED, CheckFailed, Relaxation, expect, expect_range, expect_relaxed, fail_if, relax,
                   take_relaxations)
from .camera import (SIZE_RATIO, assert_actor_in_frame, assert_cam_distance, assert_cam_height, assert_cam_static,
                     assert_cam_travel, assert_camera_angle, assert_camera_clear, assert_focal, assert_in_frame,
                     assert_on_screen, assert_orbit, assert_pan, assert_shot_size, assert_size_constant,
                     assert_smooth, assert_tilt, classify_size, orbit_angle, pan_angle, screen_height_ratio,
                     assert_pull_back, assert_no_push_in, assert_roll, assert_max_pan_rate, roll_angle,
                     assert_camera_continuous, boundary_jump)
from .continuity import (assert_30_degree_rule, assert_180_rule, assert_axis_side,
                         assert_cut_continuity, assert_eyeline_match, assert_layout_ordinal_consistency,
                         assert_layout_order, assert_props_static, assert_screen_direction,
                         assert_screen_x_order,
                         as_view, axis_side_report, axis_side_test, camera_delta, layout_ordinal,
                         layout_ordinal_consistency, layout_order, layout_order_tests, ordinal_expected,
                         screen_direction, SequenceView, side_of_line, TraceView, View,
                         world_screen_direction)
from .duration import assert_cuts, assert_duration, assert_gt_cut_frames, cut_frames_test, cuts_test, duration_test
from .interaction import (CONTACT_WHAT_PARTS, DEFAULT_CAPSULE_KEYS, assert_event_order, assert_grasp_gap,
                          assert_holder_unique, assert_no_interpenetration, assert_release_jump, body_capsules,
                          contact_distance, contact_event_test, contact_residual_test, contact_windows,
                          declared_pairs, interpenetration, interpenetration_test, seg_seg_distance)
from .motion_prior import (STAGING_FACING_TOL_DEG, STAGING_GAP_TOL_M, prior_amplitude_test, prior_pose_test,
                           prior_reversal_test, prior_staging_test, prior_tempo_test, tests as prior_tests)
from .motion import (GROUND_TOL, HYPEREXT_TOL, ROOT_STEP_TOL, assert_displacement, assert_facing, assert_foot_slide,
                     assert_no_collision, assert_path_length, assert_position, assert_speed, assert_stationary,
                     assert_travel_heading, assert_yaw_delta, displacement, foot_slide, ground_clearance,
                     ground_penetration_test, hyperextension, hyperextension_test, joint_flexion, path_length,
                     root_height_step, root_height_test, travel_heading, yaw_delta)
from .swarm import (assert_swarm_above, assert_swarm_chasing, assert_swarm_count, assert_swarm_in_frame,
                    assert_swarm_in_front, assert_swarm_spread, swarm_max_speed, swarm_sample, swarm_visible)
from .trace import Trace

__all__ = [n for n in dir() if not n.startswith("_")]
