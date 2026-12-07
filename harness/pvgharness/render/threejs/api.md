# pvgkit API — three.js backend (scene code = ES module `shot_code/main.js`)

```js
import * as pk from 'pvgkit';          // the kit (same API and numbers as the Blender kit)
import * as THREE from 'three';        // raw three.js r186 is allowed too ('three/addons/…' for addons)
```
Runs in headless Chromium; no network, no DOM work, no `fetch`, no files. Split the scene into
several modules if you like (`import { block } from './blocking.js'` from main.js).

## Calling convention
Positional arguments in the documented order, optionally followed by ONE plain object with named
arguments (same names as the Python kit, snake_case): `A.walk(5, {speed: 1.2})`,
`C.frame(A, 'MS', {azimuth: 150, height: 1.6, t: 0})`. Vectors are arrays `[x, y, z]`; time spans
are arrays `[t0, t1]`. Unknown argument names throw an error.

## Conventions
- metres, Z up, ground z=0. Time in **seconds**; frame = round(t*fps); frames start at 0.
- yaw / heading: degrees CCW from +X. **Positive turn = LEFT.** Actor yaw 0 faces +X.
- Actor local frame: forward +Y, right +X. Screen coords (x, y) in [0,1], origin TOP-LEFT.
- Everything lives under `W.root`, a Z-up group (the kit converts to three.js Y-up for you): add raw
  three.js objects to `W.root` and use Z-up coordinates. Never touch `W.scene` lights / renderer.
- You only DECLARE the scene. The harness bakes animation, records trace.json, and renders every
  `pk.shot`. Never create a WebGLRenderer, never call render(), never change render settings.

## World & set
```js
const W = pk.world({fps: 24, resolution: [1280, 720]});     // call first; optional duration
pk.set.floor({size: [160, 160], tile: 1.0});                  // checker floor (1 m tiles show distance)
pk.set.box(name, {size: [sx, sy, sz], pos: [x, y, z0], yaw: 0, semantic: 'prop'})   // pos = bottom centre
pk.set.cylinder(name, {radius, height, pos, semantic: 'prop'})
pk.set.sphere(name, {radius, pos})
pk.set.wall(name, [x0, y0], [x1, y1], {height: 3, thickness: 0.15})
pk.set.room(name, {width, depth, height: 3, center: [x, y], open_sides: ['-y']})
pk.set.marker(name, [x, y])                                   // flat disc = actor's mark
pk.set.register(myObject3D, 'prop')                           // your own geometry (child of W.root)
// semantic ∈ void_unknown sky water terrain road_paved vegetation building_structure
//            infrastructure human animal vehicle prop
```
Set helpers return THREE.Mesh objects (Z-up): move with `.position.set(x, y, z)`, `.rotation.z`.
Animate raw objects with `pk.animate(obj, (t, frame) => { obj.position.z = … })` — pass the object so
it is tracked as a moving prop in trace.json (per-frame bbox).
World state (when the storyboard has `## World State`): the harness drives the bound objects and draws the
HUD itself — build each binding target with exactly its name, never draw a HUD. `pk.state(id)` returns
`(t) => value` of a declared state for your own effects.

## Actors (white mannequin, rigged)
```js
const A = pk.actor('A', {height: 1.75, pos: [x, y], yaw: deg});
```
Root moves are SEQUENTIAL on the actor's own timeline. Each returns its end time (s); `t0`
defaults to `A.t` (end of previous move); a later t0 inserts a hold. Overlap throws.
```js
A.walk(5)                                // 1.3 m/s, accel/decel ramps; exact distance
A.walk(5, {duration: 4.0})               // any two of distance / duration / speed
A.walk({duration: 300, speed: 1.2})      // "walk for 5 minutes"
A.walk(2, {direction: 180})              // back up 2 m (direction relative to facing; 90 = strafe left)
A.run(8)                                 // 3.5 m/s run gait
A.turn(30)                               // turn in place LEFT 30°;  A.turn(30, {side: 'right'}) / A.turn(-30)
A.turn(90, {duration: 1.2})
A.face('B') / A.face([x, y, 0]) / A.face(180)   // turn in place to face target / absolute yaw
A.arc(90, {radius: 2.0})                 // walk a curve turning left 90°
A.walk_to([x, y, 0], {stop_short: 0.8})  // face, then walk straight there
A.walk_path([[x1, y1], [x2, y2]], {speed: 1.2, smooth: true})   // spline, heading = tangent
A.wait(1.5)                              // stand still (alias idle)
A.teleport([x, y], yaw)                  // hard reposition (only across cuts)
```
Gestures / posture layer on top of locomotion (may overlap root moves; `t` defaults to `A.t`):
```js
A.wave('R', {t: 3.0, duration: 2.0})   A.raise_hand('L', {t, hold: 1.0})
A.point_at('B', {side: 'R', t, hold})  A.look('B', {t, dur: 0.5, hold: null}) / A.look({yaw: 40, t})
A.nod({t})  A.shake_head({t})          A.sit({t, dur: 1.0})  A.crouch({t})  A.stand({t})
A.pose(joint, t, {dur: 0.4, flex: deg, side: deg, twist: deg, hold: null})   // raw joint control
```
Joints: hips spine chest neck head shoulder.{L,R} elbow.{L,R} wrist.{L,R} hip.{L,R} knee.{L,R}
ankle.{L,R}. Channels (mirrored L/R): flex = forward flexion (shoulder/hip: limb forward;
elbow bend; knee bend; spine/neck/head bend forward), side = limb abduction / torso lean
right, twist = axial (head/spine + = turn left).
Queries: `A.state(t) -> [x, y, yaw]`, `A.t`, `A.pos`, `A.yaw`, `A.H`, `A.point('head')(t) -> V {x,y,z}`.
Body points: root feet hips center waist chest shoulders neck head eyes top. Target strings
anywhere: `'A'`, `'A.head'`, `'A.chest'`, prop name, swarm name, or `[x, y, z]`, or a function t -> [x,y,z].

## Cameras (36 mm sensor, horizontal fit)
```js
const C = pk.camera('C1', {focal: 35, pos: [x, y, z], look_at: null});
```
Moves take `t: [start, end]` or `t: start, duration: …` (start defaults to `C.t`). Between/after
moves the camera holds position; if it was aiming at a target it keeps tracking it.
Each move starts from the camera state at its start time → moves chain.
```js
C.frame(A, 'MS', {azimuth: 150, height: 1.6, t: 0})   // cut to a framing. sizes ECU CU MCU MS MLS FS WS EWS
      // azimuth: deg around subject relative to ITS facing (0 = in front facing them,
      // 90 = subject's left, 180 = behind); world_azimuth: true for world bearing.
      // elevation: deg (+ high angle) or height: z; screen: [x, y] placement (e.g. [0.33, 0.5]);
      // track: true keeps aiming as subject moves, track: false = locked-off.
C.place([x, y, z], {look_at: 'A.head', t: 0})          // explicit position; or heading, tilt, roll
C.follow(A, {t: [0, 6], relative: 'actor', lag: 0.4})  // keeps the start offset; 'world' = side-track
C.follow(A, {t: [0, 6], size: 'MS', azimuth: 180})     // re-frame then follow
C.orbit({deg: 90, t: [3, 6]})                          // around current aim point (+ = CCW from above)
C.orbit('A.head', 180, {t: [3, 6], radius: 3, height: 2.0})
C.dolly(2.0, {t: [a, b]})      // + forward along view;   C.truck(1.5)   // + camera-right
C.pedestal(0.8)                // + up;   C.crane(3, 1)   // boom up dz=3 (+ move forward 1)
C.push_in('A', {to_size: 'CU', t: [a, b]}) / C.push_in(null, {dist: 2}) / C.pull_out(null, {dist: 2})
C.pan(45, {t: [a, b]})         // + left; stops aiming     C.tilt(-10)   // + up
C.roll(10)                     // dutch                     C.zoom(85, {t: [a, b]})   // focal mm
C.dolly_zoom('A.head', 85, {t: [a, b]})                // vertigo: subject size constant
C.look_at('B.head', {t: [a, b], screen: [0.5, 0.5]})   // rack pan/tilt onto a new target
C.move_to([x, y, z], {t: [a, b], look_at: 'A'})   C.path([[x, y, z], …], {t: [a, b], look_at: 'A'})
C.hold(2.0)                    C.handheld({t: [a, b], amp: 0.6, pos_amp: 0.02})   // additive shake
C.roll(360, {t: [a, b], over: true})   // over: true = ADDED on top of the running move (barrel roll while
C.tilt(-20, {t: [a, b], over: true})   //   pulling back / tilt down during a path / zoom during a follow);
C.pan(15, {t: [a, b], over: true})     //   the offset is kept after the move ends
C.zoom(50, {t: [a, b], over: true})
```
Every move takes `curve: 'in_out'|'linear'|'in'|'out'`. Pull-back = `C.path([...])` /
`C.move_to(...)` / `C.pull_out(...)` with the camera moving opposite to where it looks.
A cut to another place inside one take (e.g. through the ground into a second location) =
`C.place(...)` at that time, or two locations built side by side in the same world.
`C.pose(t) -> [pos, heading, tilt, roll, focal]` gives the evaluated camera at any time.
Lens metadata (trace only, not rendered): `C.lens_params({fstop: 2.8, shutter: 1/50, white_balance_k: 5600, focus_target: 'A'})` — set it
on every shot camera when the storyboard's Shot list gives f-stop / shutter / WB (harness tests check them, and
focal = the camera `focal` ±1 mm).

## Swarms (bats, birds, debris…)
```js
const L = pk.chase(C1, {distance: 5.0, lag: 0.0, offset: [0, 0, 0]})   // point 5 m in front of C1
const L2 = pk.path_leader([[0.0, [0, 0, 20]], [4.0, [0, -30, 10]], [8.0, [5, -60, 3]]])   // time-keyed path
pk.swarm('bats', {count: 300, leader: L, t: [t_start, t_end],
                  depth: 8.0,               // ribbon length in metres behind the leader (dense "前仆后继" stream)
                  spread: [2.5, 1.5, 2.0],  // wander noise per axis (m)
                  source: [0, -2, 24], emerge: [0.5, 3.0], travel: 1.2,   // burst out of a source, staggered births
                  size: 0.35, flap_hz: 7, kind: 'bat' /* or 'bird' */, seed: 0})
```
`leader` may also be any target ('A.head', prop name) or a function t -> [x, y, z]. Use `depth`
(metric) for swarms chasing a fast camera; `stream: <seconds>` gives a time-delayed ribbon instead.
Agents are GPU-instanced: up to a few thousand is fine. The swarm name is a valid target (its
centroid) for cameras: `C.look_at('bats')`.

## Shots
```js
pk.shot('S1', C1, [0, 4.0], {note: 'MS follow'})   // camera C1 over story time 0–4 s
pk.shot('S2', C2, [4.0, 7.5])                      // cut: continuous story time = continuity
```
All shots share ONE world and ONE timeline. Sequential windows = edited sequence (played in
list order); overlapping windows on different cameras = coverage. Without any shot, the
first camera covers everything.

## Errors
A thrown error (or a syntax error) is reported by dry_run with its stack; lines refer to
`shot_code/<file>.js`.

## CWM proxy geometry (same shapes / semantics as the CWM DSL v2)
```js
pk.set.shape('crate', 'box', {size: [1, 1, 1], pos: [0, 0, 0.5]})        // pos = CENTRE (CWM convention)
pk.set.capsule('pole', {size: [0.1, 0.1, 2], pos: [x, y, 1], rot: [0, 90, 0], color: [200, 60, 60]})
pk.set.cone(name, {size, pos, rot}) / pk.set.wedge(...) / pk.set.ellipsoid(...)   // + 'sphere', 'cylinder'
// size = FULL extents; capsule/cylinder/cone axis = local Z, cone apex +Z; wedge = prism along Y, XZ section
// (-x,-z),(+x,-z),(-x,+z); rot = Blender XYZ euler degrees; color = [r,g,b] 0..255 (or 0..1)
const E = pk.entity('bird', {pos: [0, 0, 2], yaw: 0, parts: [
  {name: 'body', shape: 'ellipsoid', size: [0.5, 0.2, 0.2]},
  {name: 'wing', shape: 'box', size: [0.2, 0.5, 0.02], pos: [0, 0.3, 0], pivot: [0, -0.25, 0], parent: 'body'}]});
pk.animate(E, (t) => E.setPart('wing', {rot: [40 * Math.sin(6 * t), 0, 0]}));   // = CWM track-key "parts"
pk.attach(sword, 'A.hand.R', {t: [1.0, 3.0], after: 'hold'})   // CWM attach: rigid to the palm in [t0, t1);
// offset/rot default to the pose at t0; targets 'A.hand.R|L', 'A.<joint>', 'A', '<prop>', '<entity>.<part>'
```

## Proxy channels (set by the harness, nothing to do in scene code)
With `[render.threejs].channels` containing `labels`, every rendered frame also gets a label pass
(instance id per top-level object under `W.root`, camera-space depth). The host writes CWM-format
`out/aux/` (semantic / log-depth / instance mp4s, `proxy_336x192.npz`, `labels.json`) over the edited reel.
pvgkit semantics map to CWM's 10 classes: terrain / road_paved / water → ground, human → person,
vehicle → car, vegetation → tree, building_structure / infrastructure → building, animal, prop,
void_unknown → other. Register raw meshes with `pk.set.register(obj, semantic)` so they get the right class.

The DSL entry also emits an **`orient` channel** (`aux/orient.mp4` + `orient_<w>x<h>.npz`) when `channels`
contains `orient`: humanoid torso / head segments are coloured by their own object-space normal
(+X front red, +Y left blue, +Z up green, negatives complementary), limbs are neutral grey, and the
**left / right (±Y) halves carry a warm / cool bias** so a left–right symmetric body is still handed
(needed to tell a sag flip +θ from −θ). Scene code has no say in this: **never paint the body to encode
orientation yourself, and keep the shaded model a neutral white model** — the downstream video model
copies the proxy's look.

<!-- DSL -->
# three.js backend — CWM proxy DSL entry (`shot_code/make_spec.py`)

This backend also accepts the scene as **CWM proxy DSL v2** (same contract as the `cwm` backend, see the
reference below): `shot_code/make_spec.py` builds the scene dict with CWM's Python helpers
(`proxy_scene.world`, `proxy_scene.rig`, `proxy_scene.motion` are importable) and ends with
`json.dump(spec, open(os.environ['PVG_CWM_SCENE_OUT'], 'w'))` (a literal `shot_code/scene.json` works too).

What happens: the host runs make_spec.py and `proxy_scene.world.bake` in CWM's Python — that baked world state
**is** trace.json (identical to the cwm backend's trace) — and three.js replays it: every part / humanoid
segment / v1 mesh gets its baked world matrix per frame, on geometry built 1:1 from `cwm/primitives.py`
(bmesh-exact templates). Nothing is simulated in the browser, so dry_run costs make_spec + bake only.

Differences from rendering the same file with `--renderer cwm` (Cycles):
* geometry, transforms, visibility, camera, semantic / instance / log-depth labels: identical up to
  rasterisation (measured ≥ 99.94 % instance pixels, |ΔD| ≈ 1e-6 on the two reference cases);
* shaded: rasterised sun + shadow map + uniform-sky image light with a world-space sky-visibility term
  (`sky_ao`, 32 directions over the static geometry) standing in for Cycles' sky occlusion; there is no
  multi-bounce light and no soft penumbra, so canyons / undersides can still differ a little from Cycles;
* a scene may carry `"pvg_lights": {sun_strength, sun_euler, sun_color, background, ground_bounce,
  tonemap: none|agx, shadows, env_intensity, ao}` — the values used are in trace `meta.lights`.
* `style: "wire"` (v1 wireframe modifier) is drawn solid.
