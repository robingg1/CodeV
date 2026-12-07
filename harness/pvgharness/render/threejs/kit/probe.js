// State probe — after the scene is built and baked, step the engine frame by frame and record the
// *evaluated* three.js world state (matrixWorld, re-expressed in the Z-up root frame) in the shared
// trace.json schema (see pvgharness/render/base.py). Verification reads only this.
import * as THREE from 'three';
import { world, zupMatrix, aabb } from './core.js';
import { JOINT_NAMES } from './mannequin.js';
import { rnd } from './util.js';

const R = 5;
const v3 = (v) => [rnd(v.x, R), rnd(v.y, R), rnd(v.z, R)];

// Drawn body geometry as capsules [[joint_a, joint_b, radius_m], …] (a == b: a sphere at that joint),
// radii at H_REF 1.75 m — the same table as proxy_scene.rig.SEGMENTS, so both entries bake the same body and
// the host-side interpenetration check (checks/interaction.py) has capsules to read on either path.
// Without them the check falls back to DEFAULT_CAPSULE_KEYS, i.e. it silently stops using the drawn body.
const H_REF = 1.75;
const CAPSULES = [['hips', 'spine', 0.11], ['spine', 'chest', 0.13], ['chest', 'neck', 0.05],
  ['chest', 'shoulder.L', 0.05], ['shoulder.L', 'elbow.L', 0.05], ['elbow.L', 'wrist.L', 0.0425],
  ['chest', 'shoulder.R', 0.05], ['shoulder.R', 'elbow.R', 0.05], ['elbow.R', 'wrist.R', 0.0425],
  ['hips', 'hip.L', 0.08], ['hip.L', 'knee.L', 0.08], ['knee.L', 'ankle.L', 0.06],
  ['hips', 'hip.R', 0.08], ['hip.R', 'knee.R', 0.08], ['knee.R', 'ankle.R', 0.06],
  ['head', 'head', 0.105], ['hips', 'hips', 0.11]];
const capsulesFor = (h) => CAPSULES.map(([a, b, r]) => [a, b, +(r * (h / H_REF)).toFixed(5)]);

/** scale: rendered size / world resolution (preview = 0.5). */
export function exportTrace(scale = 1.0) {
  const W = world(), last = W.frameEnd;
  // even dimensions: libx264/yuv420p rejects an odd width or height, and halving e.g. 1470x630 gives 735x315
  const [rx, ry] = W.resolution.map((x) => 2 * Math.floor(x * Math.round(scale * 100) / 100 / 2));
  const actors = {}, cams = {}, props = {};
  for (const [n, a] of Object.entries(W.actors)) {
    actors[n] = { height: a.H, root: [], yaw: [], joints: Object.fromEntries(JOINT_NAMES.map((j) => [j, []])),
      capsules: capsulesFor(a.H) };
  }
  for (const n of Object.keys(W.cameras)) cams[n] = { matrix_world: [], lens: [], sensor_width: 36.0, sensor_fit: 'HORIZONTAL' };
  W.setFrame(0, { swarms: false });
  const animated = Object.values(W.props).filter((o) => o.userData.pvg_animated || (o.parent && o.parent !== W.root));
  for (const [name, o] of Object.entries(W.props)) {
    const [lo, hi] = aabb(o);
    props[name] = { semantic: o.userData.pvg_semantic || 'prop', bbox_min: v3(lo), bbox_max: v3(hi), animated: animated.includes(o) };
    if (animated.includes(o)) Object.assign(props[name], { loc: [], bbox_min_t: [], bbox_max_t: [] });
  }
  const m = new THREE.Matrix4(), p = new THREE.Vector3(), prevYaw = {};
  for (let f = 0; f <= last; f++) {
    W.setFrame(f, { swarms: false });
    for (const [n, a] of Object.entries(W.actors)) {
      zupMatrix(a.root, m);
      const e = m.elements;                       // column-major; local +Y = column 1
      let yaw = Math.atan2(e[5], e[4]) * 180 / Math.PI;
      if (n in prevYaw) yaw = prevYaw[n] + ((((yaw - prevYaw[n] + 180) % 360) + 360) % 360 - 180);
      else yaw = (((yaw + 180) % 360) + 360) % 360 - 180;        // first frame in [-180, 180)
      prevYaw[n] = yaw;
      actors[n].root.push(v3(p.setFromMatrixPosition(m)));
      actors[n].yaw.push(rnd(yaw, 4));
      for (const j of JOINT_NAMES) actors[n].joints[j].push(v3(p.setFromMatrixPosition(zupMatrix(a.joints[j], m))));
    }
    for (const [n, c] of Object.entries(W.cameras)) {
      const e = zupMatrix(c.obj, m).elements;
      cams[n].matrix_world.push([0, 1, 2, 3].map((r) => [0, 1, 2, 3].map((col) => rnd(e[col * 4 + r], R))));
      cams[n].lens.push(rnd(c.lens, 4));
      for (const [k, v] of Object.entries(c.lensp || {})) (cams[n][k] = cams[n][k] || []).push(typeof v === 'string' ? v : rnd(+v, 4));
    }
    for (const o of animated) {
      props[o.name].loc.push(v3(p.setFromMatrixPosition(zupMatrix(o, m))));
      const [lo, hi] = aabb(o);
      props[o.name].bbox_min_t.push(v3(lo)); props[o.name].bbox_max_t.push(v3(hi));
    }
  }
  const shots = W.shots.map((s) => {
    const [a, b] = s.t, f0 = W.t2f(a), f1 = Math.max(W.t2f(b) - 1, W.t2f(a));
    return { name: s.name, camera: s.camera, t: [a, b], frames: [f0, f1], note: s.note || '' };
  });
  return {
    meta: { fps: W.fps, units: 'm', up: 'Z', yaw: 'deg CCW from +X, actor forward=+Y local',
      screen: 'x right, y down, [0,1], origin top-left', resolution: [rx, ry], frame_range: [0, last],
      frames: shots.length ? Math.max(...shots.map((s) => s.frames[1])) + 1 : last,
      camera_convention: 'OpenGL/Blender: looks along local -Z, up local +Y', engine: 'three.js r' + THREE.REVISION },
    actors, cameras: cams, props, shots,
    swarms: Object.fromEntries(Object.entries(W.swarms).map(([n, s]) => [n, s.stats])),
  };
}
