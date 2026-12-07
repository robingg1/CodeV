# Scene code = CWM proxy DSL v2 (`shot_code/make_spec.py`, Python 3.12 + numpy)

`make_spec.py` builds ONE scene dict and ends with
`json.dump(spec, open(os.environ["PVG_CWM_SCENE_OUT"], "w"))`. `from proxy_scene import motion as M, rig` is
importable (pure-Python helpers, below). No other file / network access. The harness bakes the dict with
`proxy_scene.world.bake` — that baked state IS trace.json (what the spec tests read) — and replays it in three.js
(shaded + semantic / depth / instance labels). Compute everything numeric in Python (IK, paths, timing);
write one track key per frame for anything that moves.

## Authoring finger motion

For L3 humans, select hand detail per side in make_spec.py. In footwork, running
or evasive movement with free hands, use `actor["hand_style"] = {"l": "relaxed", "r": "relaxed"}`.
Five linked digits rest in a loose curl and flex subtly with arm motion.
Use `"simple"` for a distant or incidental free hand: one rounded silhouette
follows the wrist. Use `"rig"` (the default) for automatic grippers or existing
body-rig finger poses, including holds and hand contacts. A left/right hand_curl
or hand_pose track takes precedence over simplification on that side. Use "omit" to suppress all visible hand geometry on that side, including authored digit tracks, while keeping the arm and wrist trajectory.

When finger activity matters to a shot, author it in make_spec.py on the L3 humanoid.
Choose the poses and timing yourself from the action. For each hand (l/r), animate
any of thumb, index, middle, ring, little with a `hand_pose` track on the entity.
Each key is [seconds, spread, base flexion, middle flexion, tip flexion] in degrees.
Positive spread sends an extended digit toward the little-finger side, positive
flexion bends each joint toward its palm. Angles are local to the parent segment.
Keys ease between samples and hold at the ends. You can generate one key per frame
in Python. Use wrist rotations in the body pose to turn the entire hand.
Example: point with the right index, then bend just its last two joints to beckon:

    actor["hand_curl"] = {"r": [[0, 1]]}
    actor["hand_pose"] = {"r": {"index": [[0, -10, 0, 0, 0],
                                         [0.5, -10, 0, 0, 0],
                                         [1, -10, 8, 70, 45]]}}

Each listed digit takes its absolute angles from hand_pose. Other digits follow
hand_curl, or rest spread open if omitted. For contact, author the thumb and
opposing fingertip together and preview the contact frame. The normal prop
attachment still uses the wrist socket.

### Whole-hand opening and closing

On a v2 humanoid with L3 detail, set `hand_curl` on the person entity for each
hand whose opening or closing matters in the storyboard. For example,
`"hand_curl": {"r": [[0,0], [0.4,0], [0.9,1], [1.4,1], [2.0,0]]}`
spreads the right hand, closes it, holds the fist, then releases. Keys are
[seconds, closure] in increasing time order. 0 spreads the fingers, 1 curls
them into the palm. Left and right curves are independent. Use partial closure
for a relaxed hand. Frame the hand large enough to read its silhouette.
The five digits follow the animated wrist. On that side this visual curve
overrides the drawn gripper. Use the existing automatic gripper for prop holds
unless you explicitly author closure for the hold too.

## Conventions
metres, Z up, floor z = 0; time `t` in seconds, frame `i = round(t*fps)`, `nframes = round(duration*fps)`.
Entity `yaw` degrees, **yaw 0 faces +X**, + = CCW (left). Euler `rot` = Blender XYZ degrees.
Colours `[r, g, b]` 0–255 (shaded only; labels by category). **Give every person and key prop its own colour**
(from the storyboard Cast / reference pictures) so people are distinguishable in the white model.

## Scene dict
```python
spec = {"name": "...", "fps": 24, "nframes": N, "preview_resolution": [1280, 720],
        "camera": {"keys": [{"t": 0.0, "pos": [x, y, z], "look_at": [x, y, z] or "<entity id>", "lens": 35}, ...]},
        "entities": [...],
        "shots": [{"shot": 1, "start_frame": 0, "end_frame": 87}, {"shot": 2, "start_frame": 88, "end_frame": N - 1}]}
```
* **ONE camera** for the whole clip; keys interpolate linearly (`"ease": true` on a key = smoothstep to the next).
  Key fields: `t pos look_at lens ease roll up` + lens metadata (`fstop focus_target focus_distance shutter_angle ev
  white_balance_k`); anything else is rejected. `roll` = degrees about the view axis, + = CCW, unwrapped
  (0 -> 360 between two keys = barrel roll, layered on any pos/look_at move); `up` = reference up vector.
  A cut = a key on the last frame of shot k and a key on the first frame of shot k+1 (1/fps apart).
  `look_at` an entity id aims at 60 % of its height.
* **Lens per shot** (from the storyboard Shot list): `lens` (mm, focal) on every key of the shot, plus the
  trace-only metadata `fstop` (2.8), `shutter_angle` (deg = 360·fps·exposure: 1/50 s @ 24 fps = 172.8),
  `white_balance_k` (5600), optional `focus_target` (entity id) / `focus_distance` (m), `ev`. Keys carrying a field
  interpolate it like `lens`, so put them on BOTH keys of each shot (`focus_target` is a step: the value of the
  latest key). A person `focus_target` focuses on the face (head joint), seated or standing. Harness tests check
  focal ±1 mm and that these values are in the trace.
* `shots`: contiguous, `end_frame` inclusive, last `end_frame = nframes - 1`. **Trace names: shot k is
  `shot<k>` and its camera `cam_shot<k>`** (k = the integer `shot` field) — the storyboard / spec use these.
* Actors in the trace = humanoid entities (by id); every other entity is a prop (per-frame AABB).

## Entities `{id, category, pos?, yaw?, size?, height?, color?, parts?, rig?, track?, attach?, pose?}`
categories: `ground person car tree building box animal effect prop` (semantic class follows the category).
* v1 solids: `box` / `building` / `prop` (no parts): `pos` = **bottom centre**, `size` [sx, sy, sz], `yaw`;
  `ground` `size` [sx, sy]; `tree` `height`; `car` `size` [L, W, H].
* **Compound `parts`** (any category; build tools, furniture, screens, devices from these):
  `[{name, shape, size, pos, rot, parent, pivot, color}]`, shapes `box sphere ellipsoid capsule cylinder cone wedge`,
  `size` = full extents, `pos`/`rot` in the parent's frame (the entity root for top-level parts; root `pos` is
  NOT the bottom then — place parts explicitly), capsule/cylinder/cone axis = local Z. Animate a part with track
  key `"parts": {name: {"rot": [...], "pos": [...], "scale": s}}`.
* `track`: `[{t, pos, yaw | rot, scale, visible, pose, parts, ease}]`, linear between keys. `visible: false`
  removes the entity from all passes. A static entity just uses `pos` / `yaw` / `pose`.
* World state (storyboard `## World State`): the harness adds the per-frame track keys of every bound entity /
  part before the bake and draws the HUD — build the targets with exactly their ids in their rest state;
  an entity-level `pos_*` binding needs a static entity; entity-level `scale*` / `visible` also work on a
  tracked or held entity (do not key that channel yourself); a bound part's entity must not animate `parts` itself.

## People: `"category": "person", "rig": "humanoid", "height": h, "color": [...]`
17 joints: `pelvis spine chest neck head l_/r_shoulder l_/r_elbow l_/r_wrist l_/r_hip l_/r_knee l_/r_ankle`
(`"rig": "humanoid_plus"`, set by the host on actors carrying a HY motion reference: + `spine2 l_/r_collar l_/r_toe`,
identical body where those are zero)
(HY motion reference, when the round's MOTION PRIOR section lists one: `shot_code/motion_prior.py` `perform()` /
`prior()`; per-move knobs `tempo amplitude start peak_at peak_ref mirror`; `motion_prior_edits.json` = those
knobs + edits `offset` (on top of the prior) / `replace` (needs `basis` + `diag`). The host recomposes them
after `make_spec.py`; details and the order of adaptation are in that section.)
(trace names: hips spine chest neck head shoulder.L … ankle.R). Track key `"pose": {joint: [rx, ry, rz]}`
(degrees, local, relative to rest = standing, arms down, facing +X). Signs: shoulder/hip `ry < 0` = limb
forward; `l_*` `rx > 0` = outward (`r_*` `rx < 0`); elbow `ry < 0` and knee `ry > 0` bend; spine/neck/head
`ry > 0` bend forward, `rz > 0` turn left. **plant** (default true): the lowest body point sits on track
`pos` z (feet stay on the floor when crouching / sitting). A person with no `pose` anywhere walks with an
automatic gait along its `pos` track (yaw = heading unless given).
* `M.POSES[name]`: stand guard slash_windup slash_follow thrust block dodge_left dodge_right kick crouch jump
  land reach pour hold_object point walk_a walk_b hit_recoil. `M.blend(p1, p2, w)`, `M.add(*poses)`,
  `M.mirror(p)`, `M.pose_track([(t, pose_or_name, ease)], fps, n)` -> per-frame poses, `M.walk_cycle(phase, speed)`.
* **Sit**: `{**M.POSES["stand"], "l_hip": [0,-90,0], "r_hip": [0,-90,0], "l_knee": [0,90,0], "r_knee": [0,90,0]}`
  with plant → pelvis at ≈ 0.31·height (1.75 m: 0.55 m; 1.30 m: 0.41 m): put the seat top there, under `pos`.
* IK (world coords; same `height, root_pos, root_yaw_deg_or_rot, pose` as the entity at that frame):
  `rig.ik_two_bone(h, pos, yaw, pose, "r_arm"|"l_arm"|"r_leg"|"l_leg", target_xyz)` -> pose with the wrist /
  ankle on target; `rig.look_at_angles(h, pos, yaw, pose, target_xyz)` (head/neck); `rig.aim_hand(h, pos, yaw,
  pose, "r", direction_xyz)` (held object's +X along a direction); `rig.fk(h, pos, yaw, pose)` ->
  `{joint: (pos, quat)}` incl. sockets `r_hand` / `l_hand` (palm). `M.reach(pose, "r_arm", offset)` = IK
  relative to the shoulder (root axes: +X forward, +Y left, +Z up).
  **Arms going overhead / forward (strikes, two-hand weapon grips, reaching up): use
  `from pvgdsl import elbow; elbow.reach(height, root_pos, root_rot, pose, "r"|"l", target_xyz, prev_elbow=None)`** instead of a
  bare arm `ik_two_bone`: the default arm pole points back-out-down and folds a raised elbow the wrong way;
  `elbow.reach` keeps the same wrist target and turns the elbow onto the nearest anatomical bend. The host also
  applies this swivel repair to every person elbow after compose (`PVG_ELBOW_SWIVEL_REPAIR=0` = off), so never
  "fix" a reversed elbow by negating joint angles — that moves the hand off its grip.
* **Hold / use a prop**: give the prop `"attach": [{"t0": t_grab, "t1": t_release_or_None, "to": "<person>",
  "joint": "r_hand", "offset": [...], "after": "track"|"hold"}]` (`offset` = prop origin in the palm frame,
  `rot`; motion_prior.hold() builds both, plus a contacts IK for a second hand). WITHOUT "offset" the prop is
  glued rigidly wherever it is at t0 (the hand must already be on it, else it floats beside the hand). Keep
  the prop's own track keys outside [t0, t1): before = where it rests, after = where it lands
  (`"after": "track"`); `"after": "hold"` freezes it at the release point (only when that point is a
  support). A part's `scale` does not propagate to its child parts: grow / shrink a compound prop with the
  entity's track `scale`. While held the prop goes where the hand goes: animate the body, never
  key the held prop's path and IK the arms after it. Any joint or compound part can be a target (`"joint": "chest"` …). Clothing / accessories in another
  colour: an attached entity named `<person>_<thing>` (counted as part of that person by the visibility check).
* **Dress every person with the template's `dress()`** (humanoid `color` = SKIN; per-segment clothes; face on
  the head's local +X, hair top/back). A shirt-coloured head bent down reads as the BACK of the head.
* Physics helpers: `M.ballistic(p0, v0, t)`, `M.arrow_path(...)`, `M.spring(series, omega, zeta)`,
  `M.impulse_recoil(t_hit, dir, mag)`, `M.debris_burst(center, n, t0, speed, seed)` (-> entities),
  `M.wing_flap(t)`, `M.bird_pose(t, …)`, `"preset": "bird"` (+ `preset_params.span`).
* No swarm helper here: dozens of flying agents = entities in a loop (hundreds+: use the main.js entry).

## Pitfalls
* Every visible thing the story needs (tools in hands, screens, held objects) must be an entity — never
  "implied by the pose". Small props (≤ 10 cm) need a CU / MCU to read.
* Keep subjects un-occluded in their shots: a desk between camera and hands hides the action — move the
  occluder / the person, or slide the camera sideways; keep the storyboard's camera height and tilt. Use
  `preview()` to check.
* Keep coordinates within ~100 m of the origin and cameras ≥ 0.15 m from geometry.
* Per-frame keys: build lists with a `for i in range(N)` loop (see template); never hand-write 300 keys.

## Template (tested; generic — copy the patterns, not the content)
```python
{TEMPLATE}
```
