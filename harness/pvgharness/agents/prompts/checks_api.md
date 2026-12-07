# checks API (host Python, numpy) — `from pvgharness.checks import *`

Each test is `def test_<category>_<name>(tr):` with category ∈ motion | camera | continuity |
scene (routes failures). `tr` is a Trace of the engine-evaluated scene. Assertions raise with
measured-vs-expected messages and return the measured value (return it from the test).
Times are seconds on the story timeline; targets: "A", "A.root", "A.head", "A.top",
"A.<joint>", prop name, or (x,y,z). yaw deg CCW from +X (+ = left). Screen (x,y) top-left [0,1].

## motion (blocking)
assert_displacement(tr, actor, t0, t1, meters, tol=0.02)     straight-line root distance
assert_path_length(tr, actor, t0, t1, meters, tol=0.03)
assert_yaw_delta(tr, actor, t0, t1, deg, tol=1.0)            + = turned left
assert_facing(tr, actor, t, yaw, tol=2)
assert_position(tr, actor, t, (x, y), tol=0.05)              actor root, or a point name ("A.wrist.R")
assert_travel_heading(tr, actor, t0, t1, yaw, tol=2)         direction of displacement
assert_speed(tr, actor, t0, t1, mps, tol=0.1)
assert_stationary(tr, actor, t0, t1, tol=0.01)
assert_foot_slide(tr, actor, t0, t1, max_mps=0.35)
assert_no_collision(tr, actor, t0=0, t1=None, props=None, radius=0.22)   skips the floor / ground, effects (fire, smoke),
##   person-category entities (clothes) and what the actor itself holds / wears; compound props are tested part by part

## interaction (two bodies / a body and a prop) — bodies read from actors[id].capsules
assert_no_interpenetration(tr, a, b, t0=0, t1=None, min_clear=0.0, use_declared=True,
                           windows=[(t0, t1, (part_a, part_b)), …])
##   capsule-vs-capsule, reports the deepest overlap in metres (negative = overlapping). Only the
##   capsule pairs a declared contact names are exempt, and with `windows` only while it lasts.
##   (The harness runs this over EVERY actor pair as a built-in — you do not need to write it.)
assert_grasp_gap(tr, prop, actor, t0, t1, tol=0.02, joint="wrist.R")
##   The proxy plans the video: "prop roughly in the hand" is the contract. The harness raises tol to its planning
##   floor ([checks].grasp_tol_floor_m, 25 cm) — assert one leading hand, not a closed two-hand IK grip.
assert_release_jump(tr, prop, t, tol=0.02)   assert_holder_unique(tr, prop, t)
assert_event_order(tr, [names], t0, t1=None)
interpenetration(tr, a, b, t0, t1) -> {worst_m, frame, pair, frames, frac}
##   parts for the exemption: hand/hands/palm/l_hand/… foot/feet/l_foot/… waist/pelvis/torso/chest/
##   head/shoulder (see PART_TAGS)

## camera (cinematography)
assert_shot_size(tr, cam, actor, t, "MS", tol=0.25)          ECU CU MCU MS MLS FS WS EWS
assert_on_screen(tr, cam, target, t, (x, y), tol=0.05)
assert_in_frame(tr, cam, target, t0, t1, margin=0.0)         point stays in frame
assert_actor_in_frame(tr, cam, actor, t0, t1, min_visible=0.5)   in a measured ECU/CU/MCU frame: the head only
assert_orbit(tr, cam, target, t0, t1, deg, tol=2)            + = CCW from above
assert_pan(tr, cam, t0, t1, deg, tol=1.5)  assert_tilt(…)    heading/tilt change
assert_camera_angle(tr, cam, t, tilt_deg, tol=3)             negative = looking down
assert_cam_travel(tr, cam, t0, t1, meters, tol=0.05)  assert_cam_static(tr, cam, t0, t1)
assert_cam_distance(tr, cam, target, t, meters, tol=0.1)  assert_cam_height(tr, cam, t, z)
assert_focal(tr, cam, t, mm, tol=0.5)
assert_size_constant(tr, cam, actor, t0, t1, tol=0.08)       dolly-zoom
assert_smooth(tr, cam, t0, t1)                               no pops / jerks
assert_camera_clear(tr, cam, t0, t1, ignore_semantic=("terrain","road_paved"))  not inside geometry / underground
##   pass ignore_semantic to also exclude actor-attached dressing (clothing/accessories) tagged with a
##   dedicated semantic (e.g. "actor_attached") so it isn't treated as set geometry for clearance.
assert_pull_back(tr, cam, t0, t1, min_fraction=0.95, min_speed=0.2)   keeps moving backward (vs view dir)
assert_no_push_in(tr, cam, t0, t1, tol_mps=0.05)             never moves forward along the view axis
assert_roll(tr, cam, t0, t1, deg, tol=5)                     barrel roll / dutch (|accumulated roll|)
assert_max_pan_rate(tr, cam, t0, t1, max_deg_per_s=10)       "no panning"
helpers: screen_height_ratio, classify_size, orbit_angle, pan_angle, tr.screen(cam, target, t),
tr.cam_pos(cam, t), tr.root(actor, t), tr.yaw(actor, t), tr.shot_span(shot) -> (t0, t1),
tr.prop_bbox(prop, t) -> (min xyz, max xyz) — per-frame for moving props (never read props[...]["bbox_*"]
directly: those are frame 0), tr.point(prop, t) = its centre at t,
tr.prop_root(prop, t) -> rendered root xyz (None for a prop static in the render), tr.prop_yaw(prop, t) -> rendered
heading (deg), tr.prop_motion(prop, t0=0, t1=None) -> {"moves", "path_m", "turn_deg", "yaw_sweep_deg",
"bbox_shift_m", "size_m": [min, max] of the prop's largest side on its OWN axes (its length: a 2 m staff held
diagonally is 2 m; scale / growth included), "size_m_aabb": [min, max] of the world-axis box side (orientation-
dependent - NOT a length)} = how much it REALLY moves on screen (a door that should turn: turn_deg / yaw_sweep_deg),
tr.prop_size(prop, t) -> [x, y, z] own-axes size at t (a prop's length / growth: max(tr.prop_size(p, t)); never
measure a length from prop_bbox - that box grows and shrinks as the prop turns)

## swarms (trace["swarms"][name]: per frame centroid, radius, visible (alive count), sample (≤48 agents'
## positions or None). There is NO full per-agent data — use these helpers, the name is a centroid target)
assert_swarm_count(tr, swarm, t, min_count)                  agents alive at t
assert_swarm_in_frame(tr, cam, swarm, t0, t1, margin=0, min_fraction=0.9)
assert_swarm_chasing(tr, cam, swarm, t0, t1, max_distance=8, min_fraction=0.9)   in front of & close to cam
assert_swarm_spread(tr, swarm, t, lo, hi)                    90th-percentile radius (m)
assert_swarm_in_front(tr, cam, swarm, t0, t1, min_depth=0.5) sampled agents never pass / hit the lens
assert_swarm_above(tr, swarm, t0, t1, z_min=0.0)             sampled agents stay above a height
swarm_sample(tr, swarm, t) -> (k,3) array ; swarm_max_speed(tr, swarm, t0, t1) -> m/s

## continuity (multi-shot)
assert_180_rule(tr, [shots], axis=("A", "B") | "A", at="start")   cameras on one side of the line
assert_axis_side(view, [shots], axis, at="start", declared={shot: {pos, heading}})
##   same rule, but the failure names each shot's side (L/R) and, with `declared`, how far the shot's
##   camera is from the board's (m and degrees). The harness adds it when the storyboard declares an axis.
side_of_line(tr, shot, axis, t) -> float      camera_delta(tr, shot, declared) -> {distance_m, heading_delta_deg}
assert_screen_direction(tr, [shots], actor)                        same screen direction of travel
assert_30_degree_rule(tr, shot_a, shot_b, subject)                 no jump cut (a continuous boundary is no cut: passes)
boundary_jump(tr, shot_a, shot_b) -> {"kind": "cut"|"continuous", "jump_m", "turn_deg", "lens_mm"}   as rendered
assert_camera_continuous(tr, shot_a, shot_b)                         shot_b carries on shot_a's take (no cut)
assert_cut_continuity(tr, shot_a, shot_b)                          B starts where A ends
assert_eyeline_match(tr, shot_a, actor_a, shot_b, actor_b)         shot / reverse-shot
assert_props_static(tr)
layout_ordinal(view, shot) -> {subject: 'center'|'edge'|'left_of_X'|'right_of_X'|'in_front_of_X'|'behind_X'}
##   ordinal layout (relations only, at the shot's midpoint frame) — the same checks also run on a
##   View: as_view(tr) for the GT trace, SequenceView(shots, poses, screen, world, fx, fps) for an
##   estimated clip (VGGT poses + YOLO subject boxes). Every check above accepts either side.
assert_screen_x_order(view, shot, order, at=None, min_gap=0.0) -> [x…]
##   pairwise left→right standing order as seen in `shot`, measured at the shot's midpoint frame — the
##   assertion the rally spec writes by hand ("screen x order A4 < A2 < A1 < A3"). USE THIS for any
##   "who stands where" criterion: it works on a Trace or a View and it is what the harness checks.
layout_order(view, shot, layout, at=None) -> {subject: {expected, measured, ok, x, delta, delta_m}}
assert_layout_order(view, shot, layout)    e.g. layout = {"A": "center", "B": "right_of_A",
##   "C": "left_of_B"} — the same measurement, driven by a bench.gt.layout entry (a relation may point at
##   a NON-anchor, so it is read pairwise). `delta` in screen widths, `delta_m` in metres along the
##   camera's right axis (what to move the body by).

## edge rules
- Sample INSIDE intervals: a move ending at t=4.2 → measure (0, 4.2); never sample exactly at
  a cut frame for a static check (use t1 - 0.05).
- Pick tolerances from the storyboard acceptance table; default to the values above.
- Widening a threshold MUST go through relax(what, old, new, reason) — it is printed as
  `[RELAXED] <test>: <what> old → new — reason` in the spec report and in the review, so a pass on a
  loosened tolerance can never look like a clean pass. Writing the wider number straight into the test
  is a silent relaxation and will be rejected.
- Never test implementation details (function names, keyframes) — only observable state.
- Only read trace fields documented here (tr.actors / cameras / props / swarms via the helpers). A test
  that needs data the trace does not have cannot pass — express the criterion with what exists.
- Actor point names: "A", "A.root", "A.feet", "A.hips", "A.head", "A.top", or a joint "A.wrist.R",
  "A.shoulder.L" … (joints: hips spine chest neck head shoulder/elbow/wrist/hip/knee/ankle .L/.R).
  validate_spec() rejects anything else — fix every ERROR it reports.
- Don't assert exact timings of eased moves (ramps make "arrives at t=X" fuzzy): test positions /
  distances / angles inside the beat window with tolerances.
