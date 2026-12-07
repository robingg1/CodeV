# CWM route-A proxy DSL — authoring reference

Fallback snapshot for when the `code_world_model` repo is not reachable
(`[render.cwm].root`). The live document (`astra/CONTRACT.md` + `astra/PROXY_V2_SPEC.md`)
is injected instead whenever it is available.

Metres, Z up, `t` in seconds (frame `i = round(t*fps)`), fps 24. Entity `yaw` in the spec
is degrees, forward = +X at yaw 0. The baked world state (what the acceptance tests read)
reports yaw in radians; the trace converts it back to degrees.

## Scene JSON

```json
{"name": "...", "fps": 24, "nframes": 124,
 "camera": {"keys": [{"t": 0, "pos": [x,y,z], "look_at": [x,y,z] | "<entity id>", "lens": 35, "ease": true}]},
 "entities": [ ... ],
 "shots":  [{"shot": 1, "start_frame": 0, "end_frame": 87, "requested_start": 0}]}
```

`camera.keys` may be per-frame. `look_at` accepts an entity id (aims at 60% of its height).
`ease: true` on a key -> smoothstep to the next key.
`roll` (deg) turns the camera about its view axis, + = CCW, unwrapped and interpolated like `lens`
(keys 0 -> 360 = one full barrel roll; a constant 15 = dutch angle). `up` [x,y,z] replaces world +Z as the
reference up (interpolated per component). Any other key field is an error.

## Entities

`{id, category, pos, height?, size?, color?, parts?, rig?, preset?, track?, attach?}`

categories: `ground person car tree building box animal effect prop`

* `track`: `[{t, pos, yaw, rot, scale, visible, pose, parts, action, ease}]`, interpolated
  linearly (`ease` -> smoothstep). `rot` (deg) overrides yaw; `visible: false` drops the
  entity from every label pass.
* `"rig": "humanoid"` + per-frame `"pose": {joint: [rx,ry,rz]}` in degrees, 17 joints:
  `pelvis spine chest neck head l_shoulder l_elbow l_wrist r_shoulder r_elbow r_wrist
  l_hip l_knee l_ankle r_hip r_knee r_ankle`. Sockets for `attach`: `l_hand`, `r_hand`.
  `"rig": "humanoid_plus"` (the host sets it on actors carrying a HY motion reference) adds `spine2`,
  `l_collar r_collar` (shoulder girdle) and `l_toe r_toe`; zero = the 17-joint body (see PROXY_V2_SPEC §3).
* `"parts": [{name, shape, size, pos, rot, parent, pivot, color}]` — compound bodies.
  shapes: `box sphere ellipsoid capsule cylinder cone wedge`. Animate with a track key
  `"parts": {name: {rot, pos, scale}}`.
* `"preset": "bird"` (+ `preset_params.span`).
* `"attach": [{t0, t1, to, joint, offset?, rot?, after}]`.
* `"color": [r,g,b]` (0-255) — shaded channel only, labels are unaffected.

## Entry file contract (this backend)

* Entry file: `make_spec.py`. It must end by writing the scene dict to
  `os.environ['PVG_CWM_SCENE_OUT']`. Never write into the CWM repo.
* `import proxy_scene.world / proxy_scene.rig / proxy_scene.motion` are available (the CWM root is on `sys.path`).
  Bake helpers: `proxy_scene.motion` (`POSES`, `pose_track`, `blend`, `walk_cycle`, `ballistic`,
  `arrow_path`, `spring`, `impulse_recoil`), `proxy_scene.rig` (`fk`, `ik_two_bone`,
  `look_at_angles`, `aim_hand`, `orient_hand`).
* `world.bake(world.load_spec(path))` is exactly what the acceptance tests assert on, so
  anything computable in Python is verifiable without rendering — use it for trajectories,
  follow cameras and IK instead of hard-coded numbers.
* Keep the world origin near the subject (Blender float32: ~1 km coordinates lose the
  1e-5 alignment tolerance) and keep subjects and cameras within 0.1–200 m (log-depth range).
