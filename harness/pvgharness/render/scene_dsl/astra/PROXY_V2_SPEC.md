# Proxy DSL v2: articulated people, compound bodies, attachment, physics helpers

**Goal**: make the route-A proxy express **concrete actions** (fighting, grabbing, throwing), **recognizable non-human shapes** (birds, etc.) and **physical interaction** (arrows hitting and sticking, recoil, debris, carried objects).

**Fully backward compatible**: v1 scenes that use none of the new fields must render exactly as before, with byte-identical labels.

## 1. New categories (semantic IDs added; the existing 0–6 are unchanged)
| category | semantic | default color |
|---|---|---|
| animal | 7 | (230,140,40) |
| effect | 8 | (255,80,200) |
| prop   | 9 | (60,200,220) |

## 2. New entity-level fields
- `"color": [r,g,b]` (0–255): changes **only the shaded preview** color; semantic/instance stay the same. A part may also carry its own `color`.
- `"rig": "humanoid"`: articulated human (§3). A person with any `pose` key in its track switches to it automatically. A person with no pose keeps the v1 capsule + automatic gait.
- `"parts": [...]`: a compound body (§4), usable with any category.
- `"preset": "bird"`: a generated bird parts set (§5); `"preset_params"` tune it.
- `"attach": [...]`: attachment intervals (§6).

## 3. Humanoid skeleton (`rig: humanoid`)
Joint names, rooted at the pelvis:
`pelvis → spine → chest → neck → head`;
`chest → l_shoulder → l_elbow → l_wrist`, same for `r_*`;
`pelvis → l_hip → l_knee → l_ankle`, same for `r_*`.

- Segment lengths scale with `height` (default 1.75 m). Standard proportions are in `proxy_scene/rig.py`.
- Rest pose: standing upright, arms hanging naturally, facing +X.
- Each segment is drawn as a capsule (the head as a sphere, the feet and hands as small boxes).
- Track key field `"pose": {joint: [rx,ry,rz]}`: each joint's local rotation in degrees (XYZ Euler, relative to the rest pose). Joints that are omitted stay at rest.
- **`"rig": "humanoid_pro"`** (26 joints, opt-in — `Programmable_VideoGen` `[hy_motion].enable_rig_pro`): `humanoid_plus` with the extra body DRAWN instead of hidden inside it: the torso is three segments (`spine` lower belly → `spine2` waist → `chest`, each pair overlapping ~6 cm so no gap opens at a bend), `l_collar`/`r_collar` carry a shoulder pad that clears the chest ellipsoid by ~5 cm, and each hand is a two-piece gripper (`l_fingers`/`l_thumb`, parent `l_wrist`; closed = the same slab as the `humanoid` hand, open = the two halves swing about X by `±grip_open_deg(d)` for a prop of cross-section `d`). The FK is byte-identical to `humanoid_plus`: with the new joints at zero every shared joint keeps its exact world frame, so any `humanoid`/`humanoid_plus` pose, IK chain and check is valid on it — only the drawn surface differs. A pose that drives a finger switches the entity to `humanoid_pro` automatically.
- **`"rig": "humanoid_plus"`** (22 joints, one-to-one with SMPL's body joints): the same body plus `spine2` (`spine → spine2 → chest`), `l_collar`/`r_collar` (`chest → l_collar → l_shoulder`) and `l_toe`/`r_toe` (`l_ankle → l_toe`, ball of the foot). `l_collar` rx > 0 / `r_collar` rx < 0 raise the shoulder (shrug), `l_collar` rz < 0 / `r_collar` rz > 0 bring it forward; toe ry < 0 lifts the toes; spine2 bends like spine. With those joints at zero the body is identical to `humanoid` (same joint frames, same drawn surface, same IK), so any `humanoid` pose is valid on it. A pose that uses one of the new joints switches the entity to `humanoid_plus` automatically.
- The root is the track's pos (pelvis position projected to the ground; the pelvis height is added automatically), plus `yaw`/`rot`.
- As with every field, pose keys are linearly interpolated between keys (with `ease` on a key, smoothstep). Writing a key for every frame is recommended.

## 4. Compound body `parts`
```json
"parts": [{"name": "body", "shape": "ellipsoid", "size": [0.6,0.25,0.25], "pos": [0,0,1], "rot": [0,0,0], "parent": null, "color": [90,110,140]},
          {"name": "wing_l", "shape": "box", "size": [0.5,0.9,0.03], "pos": [0,0.15,0.05], "parent": "body", "pivot": [0,-0.45,0]}]
```
- `shape`: box, sphere, ellipsoid, capsule, cylinder, cone, wedge.
- `size`: full extents along xyz.
- `pos`/`rot`: in the parent's local frame.
- `pivot`: the rotation center, in this part's local coordinates.
- Per-frame part animation goes in the track key: `"parts": {"wing_l": {"rot": [..], "pos": [..], "scale": s}}`. These are local offsets layered on top of the rest pose.

## 5. `preset: "bird"`
Generated parts:
`body, neck, head, beak, eye_l, eye_r, wing_l_in, wing_l_out, wing_r_in, wing_r_out, prim_l_1..4, prim_r_1..4 (primary-feather strips), tail, tail_fan_1..5, leg_l, leg_r`.

`preset_params`: `span` (wingspan, default 1.2 m), `body_len`, `colors` (a dict keyed by part prefix).

Animation goes through track-key `parts` (e.g. `wing_l_in.rot`). Helpers live in `proxy_scene/motion.py` (§7): `wing_flap`, `bird_pose`.

## 6. Attachment `attach` (physical interaction)
```json
"attach": [{"t0": 3.2, "t1": null, "to": "bird", "joint": "body", "offset": [0.1,0.05,0.02], "rot": [0,0,0]}]
```
- During [t0, t1) (t1 = null means to the end), the entity's world transform = the world transform of `to`'s joint/part × the local offset.
- If `offset`/`rot` are omitted, they are computed automatically from the relative pose at t0, so the entity stays put at the contact instant.
- Use cases: a weapon in hand, an arrow embedded and following the target, a water jug lifted.

## 7. Helper library (pure Python, imported by authors' make_spec)
- `proxy_scene/rig.py`:
  - `skeleton(height)`;
  - `fk(height, root_pos, root_rot, pose) -> {joint: (pos, quat)}`;
  - `ik_two_bone(...)`: arm/leg two-bone IK that returns joint angles to put a hand or foot on a target point;
  - `look_at_angles`.
- `proxy_scene/motion.py`:
  - pose library: `POSES["guard" | "slash_windup" | "slash_follow" | "thrust" | "block" | "dodge_left" | "kick" | "crouch" | "jump" | "land" | "reach" | "pour" | "stand" | "walk_a" | "walk_b" | "point" | "hold_object" ...]`;
  - `blend(p1, p2, w)`;
  - `pose_track(keys, fps, n)` → a per-frame pose list, from keys like `[(t, pose, ease)]`;
  - `walk_cycle(phase, speed)`, gait as a pose;
  - `ballistic(p0, v0, t, g=9.81)`;
  - `arrow_path(p0, target_fn, speed, t0, fps)` → per-frame pos plus a `rot` along the velocity, and the hit time;
  - `spring(series, omega, zeta)`, a damped follow (recoil, shake);
  - `impulse_recoil(t_hit, dir, mag)`;
  - `debris_burst(center, n, t0, speed, seed)` → a list of entities (small boxes with ballistic trajectories, each with its own track, and `visible` toggled);
  - `wing_flap(t, freq, amp)`, `bird_pose(t, flap, glide, pain)`.
- Everything is deterministic (fixed random seeds) and baked into the JSON. The renderer only replays it.

## 8. Other track-key fields
- `"rot": [rx,ry,rz]` (degrees): full root rotation. When present it overrides the yaw derived from motion.
- `"scale"`: s or [sx,sy,sz].
- `"visible": true/false`: show/hide. When hidden, the entity is also absent from semantic/instance/depth. Use it for effects appearing and disappearing.

## 9. Bake output (`world_state.json`)
Each frame records every entity's root `pos/rot (quat)`. Articulated/compound entities also get `parts: {name: {pos, quat, scale}}` in **world coordinates**, plus `visible`.

The proxy renderer sets each part object's world transform directly from these values. A future beauty render can read the same data, which keeps the two frame-aligned.

## 10. Implementation notes and additions (as implemented, 2026-10-10)
Code: `proxy_scene/world.py` (validate + bake), `proxy_scene/rig.py`, `proxy_scene/motion.py`, `cwm/primitives.py` (`build_v2`/`animate_v2`), `cwm/render_proxy.py`.
Examples (make_spec style): `astra/examples/proxy_v2/make_{fight,bird,jug,poses}.py` -> `scenes/_v2test_*.json`, `runs/_v2test_*`.
- **v1 path untouched**: an entity is v2 only if it uses `rig/parts/preset/attach/rot/scale/visible/pose/plant` (entity) or `rot/scale/visible/pose/parts` (track keys). `color` alone keeps the v1 path; non-RGB colors (legacy strings like `"white"`) are ignored. v1 entities keep exactly the v1 state keys (no `quat`), so v1 world_state/labels are byte-identical.
- Conventions: quaternions `[w,x,y,z]`; Euler = Blender XYZ (R = Rz·Ry·Rx), degrees. Capsule/cylinder/cone axis = local Z (cone apex +Z); `wedge` = prism along Y with XZ section (-x,-z),(+x,-z),(-x,+z). `sphere` may take a scalar size. new categories without `parts` render as a box (like `box`).
- Pose signs (rest frames all aligned with the root): shoulder/hip `ry<0` = forward; `l_*` `rx>0` = outward (`r_*` `rx<0`); elbow `ry<0`, knee `ry>0` bend; spine/neck/head `ry>0` bend forward, `rz>0` turn left.
- **`plant`** (humanoid, default `true`): the body is shifted vertically so its lowest point sits at track `pos` z (crouch/kick/lunge keep the feet on the ground; raise `pos` z to jump). `"plant": false` = spec behaviour (pelvis at rest height above `pos`).
- A humanoid with no `pose` anywhere gets an automatic gait (`motion.walk_cycle(phase, speed)`).
- Attach targets: `"root"`/omitted, any humanoid joint, any compound part, plus sockets `l_hand`/`r_hand` (palm grip point, wrist axes; a held object's +X points out of the fist). `offset` and `rot` are each auto-computed at t0 when omitted. **`"after": "hold"` (default)** keeps the world transform at release; `"track"` returns to the own track. Chains are resolved in dependency order; cycles are an error.
- Scale: entity `scale` s or [sx,sy,sz] scales a compound body per axis in the ROOT frame (positions and part sizes; rotated parts get the nearest rotation+axis-scale, exact when axis-aligned; test `scenes/_v2test_scale.json`); a part's track `parts.scale` scales that part only (local axes, about its pivot) and does not propagate to its children; humanoids ignore `scale` (use `height`).
- Bake output (§9): v2 entities additionally carry `quat`, `scale`, `visible`; humanoids `parts` = world frames of the 17 joints (22 on `humanoid_plus`, 26 on `humanoid_pro`; the drawn segment geometry per joint is `rig.segments(height, kind)`, in joint-local coords); compound parts = object transforms (pos already includes the pivot/scale effect). Static v2 entities share one part dict across frames and get no fcurves.
- Shaded preview only: left humanoid limbs are drawn at 72% brightness so crossing limbs read; labels unaffected.
- Extra helpers beyond §7: `motion.mirror/add/reach/aim/dir_rot/target_from_states/arrow_parts/sword_parts`, pose `hit_recoil`; `rig.aim_hand` (point a held object), `rig.orient_hand` (keep a carried object's orientation), `rig.lowest_point`. `arrow_path` returns `{keys, hit, hit_frame, hit_t, dir}`; add `{"t0": hit_t, "to": <target>, "joint": <part>}` to the arrow's `attach` to embed it.
