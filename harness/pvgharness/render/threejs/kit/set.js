// Set dressing primitives (white-model geometry). Port of pvgkit/set.py. All sizes in metres.
// ``pos`` is the BOTTOM-CENTRE of the object (it sits on z = pos.z), ``yaw`` in degrees CCW.
// Returned objects are THREE.Mesh children of W.root (Z-up): move them with .position / .rotation.z.
import * as THREE from 'three';
import { world } from './core.js';
import { parse, rad, vec } from './util.js';

export const SEMANTICS = ['void_unknown', 'sky', 'water', 'terrain', 'road_paved', 'vegetation',
  'building_structure', 'infrastructure', 'human', 'animal', 'vehicle', 'prop'];
export const GREY = [0.80, 0.80, 0.80, 1.0];

const _mats = new Map();
/** Clay material for an RGB(A) colour in [0,1] (shared per colour). Values are used as display
 *  values (like Blender Workbench's object colour), not as linear albedo. */
export function clay(color = GREY, opts = {}) {
  const key = JSON.stringify([color, opts]);
  if (!_mats.has(key)) {
    const c = new THREE.Color().setRGB(color[0], color[1], color[2], THREE.SRGBColorSpace);
    _mats.set(key, new THREE.MeshStandardMaterial({ color: c, roughness: 0.92, metalness: 0.0, ...opts }));
  }
  return _mats.get(key);
}

const EDGE_MAT = new THREE.LineBasicMaterial({ color: 0x262626, transparent: true, opacity: 0.55 });

function meshObj(name, geom, color, semantic, outline = true) {
  if (!SEMANTICS.includes(semantic)) throw new Error(`semantic must be one of ${SEMANTICS.join(' ')}`);
  const w = world();
  const m = new THREE.Mesh(geom, clay(color));
  m.name = name;
  m.castShadow = m.receiveShadow = true;
  if (outline) {
    const e = new THREE.LineSegments(new THREE.EdgesGeometry(geom, 30), EDGE_MAT);
    e.name = `${name}.outline`;
    e.raycast = () => {};
    m.add(e);
  }
  w.root.add(m);
  return w.registerProp(m, semantic);
}

function place(obj, pos, yaw) {
  const p = vec(pos);
  obj.position.set(p.x, p.y, p.z);
  obj.rotation.set(0, 0, rad(yaw));
  obj.updateMatrixWorld(true);
  return obj;
}

export function box(...args) {
  const o = parse('set.box', args, ['name', 'size', 'pos', 'yaw', 'color', 'semantic'],
    { pos: [0, 0, 0], yaw: 0, color: GREY, semantic: 'prop' });
  const [sx, sy, sz] = o.size;
  const g = new THREE.BoxGeometry(sx, sy, sz).translate(0, 0, sz / 2);
  return place(meshObj(o.name, g, o.color, o.semantic), o.pos, o.yaw);
}

export function cylinder(...args) {
  const o = parse('set.cylinder', args, ['name', 'radius', 'height', 'pos', 'yaw', 'color', 'semantic', 'segments'],
    { pos: [0, 0, 0], yaw: 0, color: GREY, semantic: 'prop', segments: 24 });
  // three's cylinder axis is +Y: rotate to +Z, base on z=0
  const g = new THREE.CylinderGeometry(o.radius, o.radius, o.height, o.segments).rotateX(Math.PI / 2)
    .translate(0, 0, o.height / 2);
  return place(meshObj(o.name, g, o.color, o.semantic), o.pos, o.yaw);
}

export function sphere(...args) {
  const o = parse('set.sphere', args, ['name', 'radius', 'pos', 'color', 'semantic'],
    { pos: [0, 0, 0], color: GREY, semantic: 'prop' });
  const g = new THREE.SphereGeometry(o.radius, 24, 12).rotateX(Math.PI / 2).translate(0, 0, o.radius);
  return place(meshObj(o.name, g, o.color, o.semantic, false), o.pos, 0);
}

/** Wall from floor point p0 to p1 (centre line). */
export function wall(...args) {
  const o = parse('set.wall', args, ['name', 'p0', 'p1', 'height', 'thickness', 'color', 'semantic'],
    { height: 3.0, thickness: 0.15, color: [0.85, 0.85, 0.85, 1], semantic: 'building_structure' });
  const a = vec([o.p0[0], o.p0[1], 0]), b = vec([o.p1[0], o.p1[1], 0]);
  const d = b.sub(a);
  const yaw = Math.atan2(d.y, d.x) * 180 / Math.PI;
  const mid = a.add(b).mul(0.5);
  return box(o.name, [d.length, o.thickness, o.height], [mid.x, mid.y, 0], yaw, o.color, o.semantic);
}

/** Four walls around a width(x) × depth(y) floor. openSides ⊂ {+x,-x,+y,-y}. */
export function room(...args) {
  const o = parse('set.room', args, ['name', 'width', 'depth', 'height', 'center', 'open_sides', 'thickness'],
    { height: 3.0, center: [0, 0], open_sides: ['-y'], thickness: 0.15 });
  const [cx, cy] = o.center, hx = o.width / 2, hy = o.depth / 2;
  const spec = {
    '+x': [[cx + hx, cy - hy], [cx + hx, cy + hy]], '-x': [[cx - hx, cy - hy], [cx - hx, cy + hy]],
    '+y': [[cx - hx, cy + hy], [cx + hx, cy + hy]], '-y': [[cx - hx, cy - hy], [cx + hx, cy - hy]],
  };
  return Object.entries(spec).filter(([k]) => !o.open_sides.includes(k))
    .map(([k, [p0, p1]]) => wall(`${o.name}_wall${k}`, p0, p1, { height: o.height, thickness: o.thickness }));
}

/** Checker floor (tile metres) — makes travelled distance readable on screen. */
export function floor(...args) {
  const o = parse('set.floor', args, ['size', 'tile', 'center', 'colors', 'semantic'],
    { size: [160, 160], tile: 1.0, center: [0, 0], colors: [[0.74, 0.74, 0.74, 1], [0.60, 0.60, 0.60, 1]], semantic: 'terrain' });
  const t = o.tile, nx = Math.round(o.size[0] / t), ny = Math.round(o.size[1] / t);
  const x0 = o.center[0] - nx * t / 2, y0 = o.center[1] - ny * t / 2;
  const objs = [];
  for (const parity of [0, 1]) {
    const pos = [];
    for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) {
      if ((i + j) % 2 !== parity) continue;
      const xa = x0 + i * t, ya = y0 + j * t, xb = xa + t, yb = ya + t;
      pos.push(xa, ya, 0, xb, ya, 0, xb, yb, 0, xa, ya, 0, xb, yb, 0, xa, yb, 0);
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    g.computeVertexNormals();
    objs.push(meshObj(`floor_${parity}`, g, o.colors[parity], o.semantic, false));
  }
  return objs;
}

/** Flat disc on the floor marking a blocking mark (actor's 'mark'). */
export function marker(...args) {
  const o = parse('set.marker', args, ['name', 'pos', 'radius', 'color'], { radius: 0.12, color: [0.9, 0.35, 0.3, 1] });
  const g = new THREE.CircleGeometry(o.radius, 24).translate(0, 0, 0.003);
  return place(meshObj(o.name, g, o.color, 'prop', false), o.pos, 0);
}

/** Register your own THREE.Object3D (added to W.root, Z-up) as a set piece. */
export function register(obj, semantic = 'prop') {
  const w = world();
  if (!obj.parent) w.root.add(obj);
  return w.registerProp(obj, semantic);
}
