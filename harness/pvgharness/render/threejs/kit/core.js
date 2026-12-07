// World singleton, targets, frame evaluation. Port of pvgkit/core.py.
//
// The kit works in the shared Z-up convention (metres, Z up, yaw CCW from +X). All kit objects
// live under ``W.root`` — a THREE.Group rotated -90° about X — so three.js (Y-up) renders them
// correctly while every local transform stays Z-up. Cameras are children of W.root too, so their
// local matrix is exactly the Blender/OpenGL camera convention (look -Z, up +Y).
import * as THREE from 'three';
import { V, vec, isVecLike, parse, pyRound } from './util.js';

export class World {
  constructor() {
    this.fps = 24;
    this.resolution = [1280, 720];
    this.duration = null;
    this.actors = {};
    this.cameras = {};
    this.swarms = {};
    this.shots = [];
    this.props = {};
    this.animators = [];           // [obj|null, fn(t, frame)] — user animation callbacks
    this.finalizeHooks = [];       // fn() run once after baking (e.g. pk.attach evaluates its contact pose)
    this.background = [0.62, 0.64, 0.68];
    this.scene = new THREE.Scene();
    this.root = new THREE.Group();
    this.root.name = 'pvg_zup_root';
    this.root.rotation.x = -Math.PI / 2;   // Z-up world → three.js Y-up
    this.scene.add(this.root);
    this._finalized = false;
    this.frame = -1;
  }

  t2f(t) { return pyRound(t * this.fps); }
  f2t(f) { return f / this.fps; }

  get endTime() {
    if (this.duration !== null) return this.duration;
    const ends = [0];
    for (const a of Object.values(this.actors)) ends.push(a.t, a.poseEnd);
    for (const c of Object.values(this.cameras)) ends.push(c.t);
    for (const s of Object.values(this.swarms)) ends.push(s.t[1]);
    for (const s of this.shots) ends.push(s.t[1]);
    return Math.max(...ends);
  }
  get lastFrame() { return this.t2f(this.endTime); }

  /** Register an Object3D (already under W.root) as a set piece with a semantic class. */
  registerProp(obj, semantic = 'prop') {
    obj.userData.pvg_semantic = semantic;
    if (!obj.name) throw new Error('registerProp: object needs a name');
    if (this.props[obj.name]) throw new Error(`prop '${obj.name}' already exists`);
    this.props[obj.name] = obj;
    return obj;
  }

  get(name) {
    if (name in this.actors) return this.actors[name];
    if (name in this.cameras) return this.cameras[name];
    if (name in this.props) return this.props[name];
    throw new Error(`no actor/camera/prop named '${name}'`);
  }

  /** Bake everything to per-frame tables (called by the harness after the scene code ran).
   *  renderObjects=false (dry run) skips data that only matters for pixels (swarm agents). */
  finalize(renderObjects = true) {
    if (this._finalized) return;
    const last = Math.max(this.lastFrame, 1);
    this.frameEnd = last;
    for (const a of Object.values(this.actors)) a.bake(last);
    for (const c of Object.values(this.cameras)) c.bake(last);
    for (const s of Object.values(this.swarms)) s.bake(last, renderObjects);
    if (!this.shots.length && Object.keys(this.cameras).length) {
      const first = Object.values(this.cameras)[0];
      this.shots.push({ name: 'S1', camera: first.name, t: [0, this.endTime], note: '' });
    }
    for (const h of this.finalizeHooks) h();
    this._finalized = true;
  }

  /** Pose everything at global frame f (engine state the probe and renderer read).
   *  swarms=false skips per-agent instance matrices (the probe uses Swarm.stats). */
  setFrame(f, { swarms = true } = {}) {
    this.frame = f;
    const t = f / this.fps;
    for (const a of Object.values(this.actors)) a.apply(f);
    for (const c of Object.values(this.cameras)) c.apply(f);
    if (swarms) for (const s of Object.values(this.swarms)) s.apply(f);
    for (const [, fn] of this.animators) fn(t, f);
    this.scene.updateMatrixWorld(true);
  }
}

let INST = null;

/** Get (and optionally configure) the global World: pk.world({fps, resolution, duration, background}). */
export function world(...args) {
  const o = parse('world', args, ['fps', 'resolution', 'duration', 'background']);
  if (INST === null) INST = new World();
  const w = INST;
  if (o.fps !== null) w.fps = Math.trunc(o.fps);
  if (o.resolution !== null) w.resolution = [Math.trunc(o.resolution[0]), Math.trunc(o.resolution[1])];
  if (o.duration !== null) w.duration = +o.duration;
  if (o.background !== null) w.background = [...o.background];
  return w;
}

export function resetWorld() { INST = null; return world(); }

/** Run fn(t, frame) every frame before probing / rendering (animate raw three.js objects).
 *  Pass the object so it is tracked as an animated prop in trace.json. */
export function animate(obj, fn) {
  if (typeof obj === 'function') { fn = obj; obj = null; }
  if (obj) obj.userData.pvg_animated = true;
  world().animators.push([obj, fn]);
  return obj;
}

// ----------------------------------------------------------------------------- targets
/** Target spec → f(t) -> V (world, Z-up). Accepted: [x,y,z] / V; an Actor (body centre);
 *  "A" / "A.head" / "A.root" …; a swarm name (its leader point); a prop name (bbox centre);
 *  a function t -> xyz. */
export function resolveTarget(target) {
  if (target && target.isPvgActor) return target.point('center');
  if (typeof target === 'function') return (t) => vec(target(t));
  if (typeof target === 'string') {
    const w = world();
    const dot = target.indexOf('.');
    const name = dot < 0 ? target : target.slice(0, dot);
    const part = dot < 0 ? '' : target.slice(dot + 1);
    if (name in w.actors) return w.actors[name].point(part || 'center');
    if (target in w.swarms) { const sw = w.swarms[target]; return (t) => vec(sw.leader(t)); }
    if (target in w.props) { const c = bboxCenter(w.props[target]); return () => c.clone(); }
    throw new Error(`unknown target '${target}' (actors: ${Object.keys(w.actors)}, props: ${Object.keys(w.props).slice(0, 20)})`);
  }
  if (isVecLike(target)) { const v = vec(target); return () => v.clone(); }
  throw new Error(`cannot use ${JSON.stringify(target)} as a target`);
}

const _inv = new THREE.Matrix4();
/** Matrix of obj in Z-up world space (W.root frame). */
export function zupMatrix(obj, out = new THREE.Matrix4()) {
  const w = world();
  w.root.updateMatrixWorld(true);
  _inv.copy(w.root.matrixWorld).invert();
  return out.multiplyMatrices(_inv, obj.matrixWorld);
}

/** Axis-aligned bounds of obj (incl. children) in Z-up world space: [min V, max V]. */
export function aabb(obj) {
  const m = new THREE.Matrix4(), box = new THREE.Box3(), tmp = new THREE.Box3();
  obj.updateMatrixWorld(true);
  let any = false;
  obj.traverse((o) => {
    if (!o.geometry) return;
    if (!o.geometry.boundingBox) o.geometry.computeBoundingBox();
    tmp.copy(o.geometry.boundingBox).applyMatrix4(zupMatrix(o, m));   // 8-corner AABB, like bound_box
    box.union(tmp); any = true;
  });
  if (!any) { const p = new THREE.Vector3().setFromMatrixPosition(zupMatrix(obj, m)); box.set(p, p.clone()); }
  return [new V(box.min.x, box.min.y, box.min.z), new V(box.max.x, box.max.y, box.max.z)];
}

export function bboxCenter(obj) {
  const [lo, hi] = aabb(obj);
  return lo.add(hi).mul(0.5);
}
