# CWM scene authoring contract

The optional Cycles renderer uses the upstream Code World Model checkout.
Always pick a GPU with `CUDA_VISIBLE_DEVICES=<n>`. First render on a fresh GPU may spend ~5 min compiling OptiX kernels (cached after).

## Route A — proxy DSL (`scenes/*.json`) -> `bin/cwm-render proxy <json> <out>`
Meters, Z up, yaw in degrees, forward = +X at yaw 0, t in seconds (frame i = t*fps). Paper-aligned defaults: fps 24, nframes 124 (5.167 s).
```json
{"name": "...", "fps": 24, "nframes": 124,
 "camera": {"keys": [{"t": 0, "pos": [x,y,z], "look_at": [x,y,z] | "<entity id>", "lens": 35, "ease": true}]},
   // or "camera": {"follow": {"target": "<id>", "offset": [-6,0,3]}, "keys": [...optional offset/lens/look_at keys]}
 "entities": [
  {"id": "ground", "category": "ground", "size": [200, 200]},
  {"id": "p1", "category": "person", "height": 1.75, "track": [{"t": 0, "pos": [0,0,0]}, {"t": 5, "pos": [6,0,0], "yaw": 90}]},
  {"id": "c1", "category": "car", "size": [4.2,1.8,1.5], "style": "solid|wire", "track": [...]},
  {"id": "t1", "category": "tree", "pos": [x,y,0], "height": 5},
  {"id": "b1", "category": "building", "pos": [x,y,0], "size": [w,d,h], "yaw": 0},
  {"id": "x1", "category": "box", "pos": [x,y,z_base], "size": [sx,sy,sz]}]}
```
Track keys interpolate linearly (`"ease": true` on a key -> smoothstep to the next key). Yaw defaults to heading of motion.
Person gait swing is automatic from speed. `look_at: "<id>"` aims at 60% of the entity height.
Python helpers: `proxy_scene/world.py` (`validate`, `bake(spec)` -> per-frame states incl. camera).

### Proxy DSL v2 (articulated people, compound bodies, attachment, physics) — full spec: `astra/PROXY_V2_SPEC.md`
Backward compatible (v1 scenes render byte-identically). New categories `animal`(7) `effect`(8) `prop`(9); `"color": [r,g,b]` (shaded only).
- `"rig": "humanoid"` + per-frame track key `"pose": {joint: [rx,ry,rz] deg}` (17 joints, see `proxy_scene/rig.py`); feet planted by default.
- `"parts": [{name, shape, size, pos, rot, parent, pivot, color}]` compound bodies; animate with track key `"parts": {name: {rot,pos,scale}}`.
- `"preset": "bird"` (+ `preset_params.span`); `"attach": [{t0, t1, to, joint, offset?, rot?, after}]` (sockets `r_hand`/`l_hand`).
- Track keys `"rot"` (deg, overrides yaw), `"scale"`, `"visible"` (hidden = absent from all labels).
- Bake everything in make_spec with `proxy_scene/motion.py` (POSES, pose_track, blend, walk_cycle, ballistic, arrow_path, spring,
  impulse_recoil, debris_burst, wing_flap, bird_pose, sword_parts, arrow_parts) and `proxy_scene/rig.py` (fk, ik_two_bone, look_at_angles,
  aim_hand, orient_hand). Worked examples: `astra/examples/proxy_v2/make_{fight,bird,jug}.py`.

## Route B — detailed bpy script -> `bin/cwm-render beauty <scene.py> <out> [--passes]`
```python
CONFIG = {"fps": 24, "nframes": 124, "resolution": [1344, 768], "samples": 64}  # optional
def build(scene):   # scene is EMPTY (factory, no objects/world). Do everything here:
    ...             # geometry (bpy.ops / bmesh / geometry nodes), PBR materials, world (Sky texture / colors),
                    # lights, camera (must set scene.camera), keyframed animation over frames 0..nframes-1.
    obj["cwm_category"] = "person"   # tag entity ROOT objects (children inherit) for --passes labels.
                                     # categories: ground person car tree building other
```
Runner owns engine/device/samples/resolution/output; do not set them in build(). Do not download assets
(no network assets unless told); use procedural modeling + procedural materials (noise/voronoi/brick/wave textures).
To make a scene that is frame-aligned with a route-A proxy, load a JSON spec and drive animation from
`from proxy_scene import world; states = world.bake(world.load_spec(path))` (sys.path already contains the root).

## Fast iteration
- Keyframe check: add `--frames 0,40,80,123` (route B also `--res-scale 0.5 --samples 16`). Output:
  route A / B+passes -> `<out>/keyframes/NNNN_grid.png` (2x2: rgb | semantic / log-depth | instance) + `NNNN_labels.npz`;
  route B without passes -> `<out>/frames/NNNN.png`. LOOK at these images (Read tool) before full renders.
- Full render outputs: `shaded.mp4|beauty.mp4, semantic.mp4, depth.mp4, grid.mp4, proxy_336x192_{semantic,depth}.mp4,
  proxy_336x192.npz, labels.json, scene.blend` (B), `world_state.json` (A).
- Errors: non-zero exit; grep output for `Traceback`.

## Reference matching (`cwm/refcheck.py`) — measure, don't eyeball
Py: `PY="env -u LD_LIBRARY_PATH cwm-env/bin/python"`. Worked example: `astra/jobs/_refcheck_test/` (v1 stair_run vs refs).
1. Author `<job>/refs_spec.json` (paths relative to `--root`, default = spec dir):
```json
{"refs": [
  {"file": "refs/picture1.png", "kind": "scene", "anchor_frame": 123,
   "items": [
    {"name": "supertall", "bbox": [0.66,0.0,0.80,0.675], "match": {"instance": "building | Supertall white masonry"}},
    {"name": "sky",       "bbox": [0.2,0.0,0.5,0.1],     "match": {"semantic": 0}, "layout": false},
    {"name": "rust_band", "bbox": [0.27,0.665,0.41,0.71], "match": {"material": "facade_rust"}, "layout": false}]},
  {"file": "refs/picture2.png", "kind": "character", "anchor_frame": 0,
   "items": [{"name": "tshirt", "bbox": [0.12,0.56,0.197,0.673], "match": {"material": "tshirt_white"}}]}],
 "style_ref": "refs/picture1.png", "style_frame": 123,
 "thresholds": {"delta_e": 12, "iou": 0.45, "center_offset": 0.12, "style_ratio": [0.7, 1.4]}}
```
   - `bbox`: normalized `[x0,y0,x1,y1]` in the ref image, origin top-left. For layout items it is the object's
     full extent in the ref; the ref color is the dominant color inside it (k-means k=3 in Lab, largest cluster),
     so keep color-only boxes tight on the surface you mean (thin pipes/rails inside a big box measure the background).
   - `match` selects rendered pixels: `instance` = tagged root object name (`labels.json` "instances"),
     `material` = material name (`labels.json` "materials"; needs `pass_index > 0`), `semantic` = id or category name.
     A list value means OR (`{"material": ["a","b"]}`); several keys mean AND.
   - `layout` defaults to true for `kind: scene`, false for `kind: character`. `anchor_frame` may be overridden per item.
2. `$PY cwm/refcheck.py palette --spec <job>/refs_spec.json` -> writes `ref_srgb` (0-255) / `ref_linear` into the
   spec (other fields kept) + `<job>/refs_palette.png` (crop | swatch per item) + `refs_palette.json` legend. LOOK at it:
   if a swatch is background, tighten that bbox and rerun.
3. Render a keyframe run WITH passes containing every anchor frame:
   `bin/cwm-render beauty <job>/scene.py runs/<job>_kf --frames 0,123 --passes --res-scale 0.5 --samples 16`
   (writes `keyframes/NNNN_labels.npz` = full-res instance/semantic/material/depth_log/valid; labels.json gets
   "instances" {root: id} and "materials" {name: pass_index}).
4. `$PY cwm/refcheck.py check --spec <job>/refs_spec.json --run runs/<job>_kf` -> table + `runs/<job>_kf/refcheck.json`
   + `refcheck.png` (ref with bboxes | anchor render with mask bboxes; per-item swatch pairs ref | render with numbers;
   style table). Per item: CIEDE2000 between dominant colors (`delta_e`), and for layout items IoU and center offset
   (normalized) of the mask bbox (1-99 percentile of mask pixels) vs the ref bbox; "not visible" = empty mask = FAIL.
   Style (style_ref vs style_frame render, global): HSV saturation/value mean+std, Hasler-Susstrunk colorfulness,
   Sobel edge density; reported as render/ref ratios, pass inside `style_ratio`. `score` = fraction of passed checks
   (style metrics together weigh one check). Always exits 0; iterate until the items you care about PASS.
   `--out PREFIX` writes elsewhere (e.g. A/B variants).

Color pipeline rules for ref-matched scenes:
- `scene.view_settings.view_transform = "Standard"` (look None). AgX/Filmic remap hue/saturation and will fail dE.
  Avoid compositor color grading (Hue/Sat, curves) unless you re-check.
- Set colors from the spec, never by eye: `from cwm.refcheck import ref_color, srgb_to_linear`;
  `bsdf.inputs["Base Color"].default_value = ref_color(SPEC, "tshirt")` (scene-linear RGBA), or
  `(*srgb_to_linear(item["ref_srgb"]), 1)`. Pure python, safe inside build().
- Rendered color = albedo x lighting. Toon / emission-heavy shading (e.g. mix Emission(ref color, strength 1) with
  a little BSDF) makes rendered color ~= the ref color; physically lit surfaces come out darker/brighter with exposure.
  Distance haze shifts far objects toward the haze color — expected for distant items, so pick the haze from the ref sky.
- Set `material.pass_index` (> 0, unique) on every material named in the spec (simplest: number all materials).
  Tag entity roots with `cwm_category`; their object names are the `instance` keys.

Anchor frame: the frame whose camera view should resemble the scene ref (composition, which objects where). Layout
checks only make sense there; design the camera path so one frame reproduces the ref framing.

Character turnaround check (vs a character sheet): write `<job>/char_turnaround.py` whose `build(scene)` imports the
character builder from your scene.py (importlib from `Path(__file__).with_name("scene.py")`), places front / side /
back copies (yaw so the side copy faces the same way as the sheet) under a flat white world, orthographic camera,
Standard view transform; render `--frames 0` and stack with the sheet:
`$PY cwm/refcheck.py hstack --out runs/<job>_turn/turnaround_vs_ref.png --height 768 runs/<job>_turn/frames/0000.png <job>/refs/picture2.png`.
Example: `astra/jobs/_refcheck_test/char_turnaround.py`. For a cleaner color check of the character, put the character ref in its own spec
(anchor_frame 0) and run `check` on the turnaround rendered with `--passes`.

## White-model (clay) proxy preview
Top-level `"shading": "clay"` in the scene JSON, or `--clay` on `bin/cwm-render proxy` / `bin/cwm-render-par proxy`:
the shaded preview becomes a near-white clay render (value 0.50–0.75 keeping a faint trace of each entity's color,
neutral grey sky, AgX). Depth / semantic / instance labels are byte-identical to the non-clay render.
