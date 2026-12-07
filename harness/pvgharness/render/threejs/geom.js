// CWM proxy geometry, shared by dsl.js (DSL replay) and kit/shapes.js (pvgkit's CWM vocabulary).
// Unit templates are bmesh primitives dumped from CWM's Blender (prims.json); recipes reproduce
// cwm/primitives.py shape_bm / build exactly (see dsl_bake.py shape_recipe / v1_meshes). Z-up.
import * as THREE from 'three';

let PRIMS = null;
export async function loadPrims() {
  if (!PRIMS) { const r = await fetch('/prims.json'); if (!r.ok) throw new Error(`/prims.json: ${r.status}`); PRIMS = await r.json(); }
  return PRIMS;
}

const rec = (t, o = {}) => ({ t, k: [1, 1, 1], zs: 0, tp: 0, ax: '', s: [1, 1, 1], c: [0, 0, 0], sm: false, ...o });

/** primitives.shape_bm: shape in box|sphere|ellipsoid|capsule|cylinder|cone|wedge, size = FULL extents
 *  [dx,dy,dz] (or a number), capsule/cylinder/cone axis = local Z, cone apex +Z, wedge = prism along Y with
 *  XZ section (-x,-z),(+x,-z),(-x,+z). */
export function shapeRecipe(shape, size, center = [0, 0, 0]) {
  const [dx, dy, dz] = (typeof size === 'number' ? [size, size, size] : size).map(Number);
  switch (shape) {
    case 'box': return rec('cube', { s: [dx, dy, dz], c: center });
    case 'sphere': case 'ellipsoid': return rec('uvsphere', { k: [0.5, 0.5, 0.5], s: [dx, dy, dz], c: center, sm: true });
    case 'capsule': {
      const r = dx / 2;
      return rec('uvsphere', { k: [r, r, r], zs: Math.max(dz / 2 - r, 0), s: [1, dx ? dy / dx : 1, 1], c: center, sm: true });
    }
    case 'cylinder': return rec('cyl12', { k: [0.5, 0.5, 1], s: [dx, dy, dz], c: center, sm: true });
    case 'cone': return rec('cone12', { k: [0.5, 0.5, 1], s: [dx, dy, dz], c: center, sm: true });
    case 'wedge': return rec('wedge', { s: [dx, dy, dz], c: center });
    default: throw new Error(`unknown shape '${shape}' (box sphere ellipsoid capsule cylinder cone wedge)`);
  }
}

/** Mesh recipe -> BufferGeometry, Z-up, Blender vertex order; smooth recipes share vertices. */
export function buildGeometry(r, prims = PRIMS) {
  const T = prims[r.t];
  const [k0, k1, k2] = r.k, [s0, s1, s2] = r.s, [c0, c1, c2] = r.c;
  const P = T.v.map(([vx, vy, vz]) => {
    let x = vx * k0, y = vy * k1, z = vz * k2;
    if (r.zs) z += z >= 0 ? r.zs : -r.zs;                  // capsule: split the sphere at its equator
    z -= r.tp;                                             // v1 limbs hang from their origin
    if (r.ax === 'Y') { const t = y; y = z; z = -t; }      // v1 wheel axis
    return [x * s0 + c0, y * s1 + c1, z * s2 + c2];
  });
  const idx = [];
  for (const f of T.f) for (let i = 1; i + 1 < f.length; i++) idx.push(f[0], f[i], f[i + 1]);
  let g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(P.flat(), 3));
  g.setIndex(idx);
  if (!r.sm) g = g.toNonIndexed();                         // flat shading: per-face normals
  g.computeVertexNormals();
  g.computeBoundingSphere();
  return g;
}

/** Blender XYZ euler in DEGREES (R = Rz·Ry·Rx) -> THREE.Quaternion (three order 'ZYX' is the same matrix). */
export function eulerDeg(rot) {
  const [x, y, z] = (rot || [0, 0, 0]).map((v) => v * Math.PI / 180);
  return new THREE.Quaternion().setFromEuler(new THREE.Euler(x, y, z, 'ZYX'));
}
