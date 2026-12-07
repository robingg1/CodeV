// CWM proxy-DSL geometry vocabulary for pvgkit scenes (main.js): the same primitives, compound bodies
// and attachment semantics as code_world_model's DSL v2 (cwm/primitives.py, proxy_scene/world.py), so a main.js
// scene can build what a make_spec.py scene builds. Geometry is bmesh-exact (/geom.js + /prims.json).
//
//   pk.set.shape(name, 'capsule', {size: [0.1, 0.1, 0.6], pos: [x, y, z], rot: [rx, ry, rz], color, semantic})
//   pk.set.capsule / cone / wedge / ellipsoid (name, {size, pos, rot, ...})        (pos = CENTRE, like CWM parts)
//   const E = pk.entity(name, {parts: [{name, shape, size, pos, rot, parent, pivot, color}], pos, rot, yaw, scale})
//   E.setPart('wing_l', {rot: [30, 0, 0], pos: [0, 0, 0.1], scale: 1})              (CWM track-key "parts")
//   pk.attach(obj, 'A.hand.R', {t: [t0, t1], offset, rot, after: 'hold'})          (CWM "attach")
import * as THREE from 'three';
import { loadPrims, shapeRecipe, buildGeometry, eulerDeg } from '../geom.js';
import { world, animate, zupMatrix } from './core.js';
import { parse } from './util.js';
import { clay, SEMANTICS } from './set.js';

const PRIMS = await loadPrims();
export const SHAPES = ['box', 'sphere', 'ellipsoid', 'capsule', 'cylinder', 'cone', 'wedge'];
const GEO = new Map();

/** [r,g,b] in 0..255 (CWM) or 0..1 (pvgkit) -> clay material. */
function mat(color) {
  const c = color || [204, 204, 204];
  const k = c.slice(0, 3).some((v) => v > 1) ? 1 / 255 : 1;
  return clay([c[0] * k, c[1] * k, c[2] * k, 1]);
}

export function geometry(shape, size, center = [0, 0, 0]) {
  const key = JSON.stringify([shape, size, center]);
  if (!GEO.has(key)) GEO.set(key, buildGeometry(shapeRecipe(shape, size, center), PRIMS));
  return GEO.get(key);
}

function meshOf(name, shape, size, color) {
  const m = new THREE.Mesh(geometry(shape, size), mat(color));
  m.name = name;
  m.castShadow = m.receiveShadow = true;
  return m;
}

function checkSem(semantic) {
  if (!SEMANTICS.includes(semantic)) throw new Error(`semantic must be one of ${SEMANTICS.join(' ')}`);
}

/** One CWM primitive as a set piece. pos = centre (CWM convention), rot = Blender XYZ degrees. */
export function shape(...args) {
  const o = parse('set.shape', args, ['name', 'shape', 'size', 'pos', 'rot', 'yaw', 'color', 'semantic'],
    { pos: [0, 0, 0], rot: null, yaw: 0, semantic: 'prop' });
  checkSem(o.semantic);
  const m = meshOf(o.name, o.shape, o.size, o.color);
  m.position.set(...o.pos);
  m.quaternion.copy(eulerDeg(o.rot || [0, 0, o.yaw]));
  world().root.add(m);
  m.updateMatrixWorld(true);
  return world().registerProp(m, o.semantic);
}
const alias = (s) => (...args) => {
  const o = parse(`set.${s}`, args, ['name', 'size', 'pos', 'rot', 'yaw', 'color', 'semantic']);
  const kw = Object.fromEntries(Object.entries(o).filter(([k, v]) => k !== 'name' && v !== null));
  return shape(o.name, s, kw);
};
export const capsule = alias('capsule'), cone = alias('cone'), wedge = alias('wedge'), ellipsoid = alias('ellipsoid');

/** Compound body = CWM "parts" (parent / pivot / per-part colour), registered as one prop. */
export class Entity extends THREE.Group {
  constructor(name, parts, color) {
    super();
    this.name = name;
    this.parts = {};      // name -> part frame (origin at the part centre; children hang here)
    this.pivots = {};     // name -> pivot group (rotation about the pivot)
    this._rest = {};
    const byName = Object.fromEntries(parts.map((p) => [p.name, p]));
    const build = (p) => {
      if (this.parts[p.name]) return;
      if (!SHAPES.includes(p.shape)) throw new Error(`entity ${name}: part ${p.name}: unknown shape '${p.shape}'`);
      if (p.parent && !byName[p.parent]) throw new Error(`entity ${name}: part ${p.name}: unknown parent '${p.parent}'`);
      if (p.parent) build(byName[p.parent]);
      const V = new THREE.Vector3(...(p.pivot || [0, 0, 0]));
      const P = new THREE.Vector3(...(p.pos || [0, 0, 0]));
      const pg = new THREE.Group();
      pg.name = `${name}:${p.name}:pivot`;
      const fr = new THREE.Group();
      fr.name = `${name}:${p.name}`;
      fr.position.copy(V).negate();
      fr.add(meshOf(`${name}:${p.name}:mesh`, p.shape, p.size, p.color || color));
      pg.add(fr);
      (p.parent ? this.parts[p.parent] : this).add(pg);
      this.parts[p.name] = fr; this.pivots[p.name] = pg;
      this._rest[p.name] = { P, V, Q: eulerDeg(p.rot) };
      this.setPart(p.name, {});
    };
    parts.forEach(build);
  }

  /** CWM track-key part animation, layered on the rest pose: rot (deg, about the pivot), pos (offset), scale. */
  setPart(name, { rot = null, pos = null, scale = null } = {}) {
    const r = this._rest[name];
    if (!r) throw new Error(`entity ${this.name}: no part '${name}' (${Object.keys(this._rest).join(', ')})`);
    const pg = this.pivots[name], q = r.Q.clone();
    if (rot) q.multiply(eulerDeg(rot));
    pg.quaternion.copy(q);
    pg.position.copy(r.P).add(r.V);
    if (pos) pg.position.add(new THREE.Vector3(...pos));
    const s = scale === null ? [1, 1, 1] : (typeof scale === 'number' ? [scale, scale, scale] : scale);
    this.parts[name].children[0].scale.set(...s);        // part scale does not propagate to children (CWM)
    return this;
  }
}

export function entity(...args) {
  const o = parse('entity', args, ['name', 'parts', 'pos', 'rot', 'yaw', 'scale', 'color', 'semantic'],
    { pos: [0, 0, 0], yaw: 0, semantic: 'prop' });
  checkSem(o.semantic);
  if (!o.parts || !o.parts.length) throw new Error(`entity ${o.name}: needs parts`);
  const E = new Entity(o.name, o.parts, o.color);
  E.position.set(...o.pos);
  E.quaternion.copy(eulerDeg(o.rot || [0, 0, o.yaw]));
  if (o.scale !== null) E.scale.set(...(typeof o.scale === 'number' ? [o.scale, o.scale, o.scale] : o.scale));
  world().root.add(E);
  E.updateMatrixWorld(true);
  return world().registerProp(E, o.semantic);
}

// ----------------------------------------------------------------------------- attach
const SOCKET = { 'hand.R': ['wrist.R', -0.046], 'hand.L': ['wrist.L', -0.046], r_hand: ['wrist.R', -0.046], l_hand: ['wrist.L', -0.046] };

/** 'A.wrist.R' | 'A.hand.R' (palm grip point) | 'A' | prop name | 'E.part' -> fn() -> Z-up world matrix. */
function frameOf(target) {
  const W = world();
  if (target && target.isObject3D) return () => zupMatrix(target, new THREE.Matrix4());
  const dot = target.indexOf('.');
  const head = dot < 0 ? target : target.slice(0, dot), rest = dot < 0 ? '' : target.slice(dot + 1);
  if (head in W.actors) {
    const a = W.actors[head];
    if (!rest || rest === 'root') return () => zupMatrix(a.root, new THREE.Matrix4());
    const [j, off] = SOCKET[rest] || [rest, 0];
    if (!a.joints[j]) throw new Error(`attach: actor ${head} has no joint '${rest}' (joints, hand.R, hand.L)`);
    const T = new THREE.Matrix4().makeTranslation(0, 0, off * a.H);
    return () => zupMatrix(a.joints[j], new THREE.Matrix4()).multiply(T);
  }
  if (head in W.props) {
    const p = W.props[head];
    if (!rest) return () => zupMatrix(p, new THREE.Matrix4());
    if (!(p.parts && p.parts[rest])) throw new Error(`attach: prop ${head} has no part '${rest}'`);
    return () => zupMatrix(p.parts[rest], new THREE.Matrix4());
  }
  throw new Error(`attach: unknown target '${target}'`);
}

/** CWM attach: during [t0, t1) obj's world transform = target frame x (offset, rot); offset/rot default to
 *  the relative pose at t0 (the object does not jump at the contact). after: 'hold' keeps the world pose at
 *  release, 'track' hands it back to its own animation. obj must be a direct child of W.root. Call it after
 *  any pk.animate of the target (animators run in registration order). */
export function attach(...args) {
  const o = parse('attach', args, ['obj', 'target', 't', 'offset', 'rot', 'after'], { t: [0, null], after: 'hold' });
  const W = world(), obj = o.obj;
  if (obj.parent !== W.root) throw new Error('attach: obj must be a direct child of W.root');
  if (!['hold', 'track'].includes(o.after)) throw new Error("attach: after must be 'hold' or 'track'");
  const tf = frameOf(o.target);
  const [t0, t1] = o.t;
  const f0 = W.t2f(t0), f1 = t1 === null || t1 === undefined ? Infinity : W.t2f(t1);
  let rel = null, held = null;
  const rest = { p: obj.position.clone(), q: obj.quaternion.clone(), s: obj.scale.clone() };
  const restore = () => { obj.matrixAutoUpdate = true; obj.position.copy(rest.p); obj.quaternion.copy(rest.q); obj.scale.copy(rest.s); };
  const put = (M) => { obj.matrixAutoUpdate = false; obj.matrix.copy(M); obj.matrixWorldNeedsUpdate = true; };
  const relAt = () => {
    if (o.offset || o.rot) {
      const q = eulerDeg(o.rot || [0, 0, 0]);
      return new THREE.Matrix4().compose(new THREE.Vector3(...(o.offset || [0, 0, 0])), q, rest.s);
    }
    restore(); W.root.updateMatrixWorld(true);
    return tf().invert().multiply(zupMatrix(obj, new THREE.Matrix4()));
  };
  animate(obj, (t, f) => {
    W.root.updateMatrixWorld(true);
    if (f < f0) { restore(); return; }
    if (rel === null) {
      if (f !== f0) { restore(); return; }   // only while finalize hooks of other attachments run
      rel = relAt();
    }
    if (f < f1) { put(tf().multiply(rel)); return; }
    if (o.after === 'hold' && held !== null) put(held);
    else restore();
  });
  W.finalizeHooks.push(() => {                 // contact (and release) poses first, independent of render chunking
    W.setFrame(Math.min(f0, W.frameEnd));
    if (Number.isFinite(f1) && o.after === 'hold') {
      W.setFrame(Math.max(f1 - 1, f0));
      held = tf().multiply(rel);
    }
  });
  return obj;
}
