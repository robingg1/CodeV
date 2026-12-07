// Swarms / flocks — port of pvgkit/swarm.py (same agent model, same RNG sequence, same stats).
// Agent i follows the leader trajectory with its own delay (stream, s) or metric back-offset
// (depth, m), plus smooth wander noise of size ``spread``; births are staggered over ``emerge``
// at ``source``; agents fly from the source into their slot within ``travel`` s.
// Rendering uses two THREE.InstancedMesh (body + wings) — thousands of agents stay cheap.
import * as THREE from 'three';
import { resolveTarget, world } from './core.js';
import { V, vec, parse, bisectRight, clamp, catmullRom, PyRandom, rnd, pyRound } from './util.js';
import { basis } from './camera.js';
import { clay } from './set.js';

export const SAMPLE = 48;

/** Point ``distance`` m in front of the camera, evaluated ``lag`` s late; offset in camera space
 *  (x right, y up, z back). */
export function chase(...args) {
  const o = parse('chase', args, ['camera', 'distance', 'lag', 'offset'], { distance: 3.0, lag: 0.0, offset: [0, 0, 0] });
  const cam = typeof o.camera === 'string' ? world().cameras[o.camera] : o.camera;
  const [ox, oy, oz] = o.offset;
  return (t) => {
    const [pos, h, e, r] = cam.pose(Math.max(t - o.lag, 0));
    const [fwd, right, up] = basis(h, e, r);
    return pos.add(fwd.mul(o.distance - oz)).add(right.mul(ox)).add(up.mul(oy));
  };
}

/** Time-keyed spline: [[t0, [x,y,z]], [t1, [x,y,z]], …] (Catmull-Rom through the points). */
export function path_leader(keys) {
  keys = [...keys].sort((a, b) => a[0] - b[0]);
  const ts = keys.map((k) => +k[0]), pts = keys.map((k) => vec(k[1]));
  if (pts.length === 1) return () => pts[0].clone();
  const n = 16, dense = catmullRom(pts, n);
  const denseT = [ts[0]];
  for (let i = 0; i < ts.length - 1; i++) for (let k = 1; k <= n; k++) denseT.push(ts[i] + (ts[i + 1] - ts[i]) * k / n);
  return (t) => {
    if (t <= denseT[0]) return dense[0].clone();
    if (t >= denseT[denseT.length - 1]) return dense[dense.length - 1].clone();
    const i = bisectRight(denseT, t) - 1;
    const u = (t - denseT[i]) / Math.max(denseT[i + 1] - denseT[i], 1e-9);
    return dense[i].lerp(dense[i + 1], u);
  };
}

const _geoms = {};
function agentGeoms(kind) {
  if (_geoms[kind]) return _geoms[kind];
  const body = new THREE.SphereGeometry(0.5, 8, 6).scale(0.16, 0.42, 0.16);
  const wingPts = kind === 'bat'
    ? [[0.04, 0.14, 0], [0.52, 0.05, 0.22], [0.5, -0.10, 0.20], [0.30, -0.06, 0.10], [0.04, -0.14, 0]]
    : [[0.04, 0.12, 0], [0.55, 0.02, 0.12], [0.55, -0.08, 0.12], [0.04, -0.10, 0]];
  const pos = [];
  for (const sx of [1, -1]) {
    const v = wingPts.map(([x, y, z]) => [x * sx, y, z]);
    for (let i = 1; i + 1 < v.length; i++) pos.push(...v[0], ...v[i], ...v[i + 1]);     // fan
  }
  const wings = new THREE.BufferGeometry();
  wings.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  wings.computeVertexNormals();
  return (_geoms[kind] = { body, wings });
}

export class Swarm {
  constructor(name, count, leader, t, stream, depth, spread, source, emerge, travel, size, flapHz, kind, seed, color, semantic) {
    const w = world();
    if (name in w.swarms) throw new Error(`swarm '${name}' already exists`);
    this.name = name; this.count = Math.trunc(count);
    this.leader = typeof leader === 'function' ? leader : resolveTarget(leader);
    this.t = [+t[0], +t[1]];
    this.stream = +stream;
    this.depth = depth !== null ? +depth : null;
    const sp = Array.isArray(spread) ? spread : [spread, spread, spread];
    this.spread = vec(sp);
    this.source = source !== null ? vec(source) : null;
    this.emerge = emerge !== null ? [...emerge] : [this.t[0], this.t[0]];
    this.travel = +travel; this.size = +size; this.flap_hz = +flapHz;
    const rng = new PyRandom(seed);
    this.agents = [];
    for (let i = 0; i < this.count; i++) {
      const u = (i + rng.random() * 0.5) / Math.max(this.count, 1);
      const a = {};
      a.delay = rng.random() * this.stream;
      a.back = rng.random() * (this.depth || 0);
      a.birth = this.emerge[0] + (this.emerge[1] - this.emerge[0]) * u;
      a.noise = [];
      for (let ax = 0; ax < 3; ax++) {
        const c = [];
        for (let j = 0; j < 3; j++) c.push([rng.uniform(0.15, 0.6), rng.uniform(0, 6.283), rng.uniform(0.4, 1.0)]);
        a.noise.push(c);
      }
      a.src = new V(rng.gauss(0, 0.3), rng.gauss(0, 0.3), rng.gauss(0, 0.3));
      a.phase = rng.random(); a.scale = size * rng.uniform(0.75, 1.25); a.flap = flapHz * rng.uniform(0.8, 1.25);
      this.agents.push(a);
    }
    const g = agentGeoms(kind), mat = clay(color.length === 4 ? color : [...color, 1], { side: THREE.DoubleSide });
    this.meshes = [new THREE.InstancedMesh(g.body, mat, Math.max(this.count, 1)), new THREE.InstancedMesh(g.wings, mat, Math.max(this.count, 1))];
    for (const m of this.meshes) {
      m.name = `swarm_${name}`; m.frustumCulled = false;
      Object.assign(m.userData, { pvg_semantic: semantic, pvg_swarm: name });
      w.root.add(m);
    }
    this.semantic = semantic; this.stats = {};
    w.swarms[name] = this;
  }

  /** Per-frame list of (V or null) for every agent. */
  positions(lastFrame) {
    const fps = world().fps, dt = 1 / (2 * fps), lt0 = this.t[0] - this.stream - 0.1;
    const t1 = Math.max(this.t[1], lastFrame / fps) + 0.1;
    const n = Math.max(Math.ceil((t1 - lt0) / dt), 1);
    const ls = [];
    for (let k = 0; k <= n; k++) ls.push(vec(this.leader(lt0 + k * dt)));
    const L = (t) => {
      const k = (t - lt0) / dt, i = clamp(Math.trunc(k), 0, ls.length - 2), u = clamp(k - i, 0, 1);
      return ls[i].lerp(ls[i + 1], u);
    };
    const cum = [0];
    for (let i = 1; i < ls.length; i++) cum.push(cum[i - 1] + ls[i].sub(ls[i - 1]).length);
    const S = (t) => {
      const k = (t - lt0) / dt, i = clamp(Math.trunc(k), 0, cum.length - 2);
      return cum[i] + (cum[i + 1] - cum[i]) * clamp(k - i, 0, 1);
    };
    const trail = (t, back) => {
      const target = S(t) - back;
      if (target <= 0) {
        const d0 = ls[1].sub(ls[0]);
        return ls[0].add(d0.length > 1e-9 ? d0.normalized().mul(target) : new V());
      }
      const j = clamp(bisectRight(cum, target) - 1, 0, cum.length - 2), seg = cum[j + 1] - cum[j];
      return ls[j].lerp(ls[j + 1], seg > 1e-9 ? (target - cum[j]) / seg : 0);
    };
    const out = [];
    for (let f = 0; f <= lastFrame; f++) {
      const t = f / fps, row = [];
      for (const a of this.agents) {
        if (t < a.birth || t > this.t[1]) { row.push(null); continue; }
        const nz = a.noise.map((c) => c.reduce((s, [fr, ph, w]) => s + w * Math.sin(6.283 * fr * t + ph), 0) / 1.6);
        const base = this.depth !== null ? trail(t, a.back) : L(t - a.delay);
        let p = base.add(new V(nz[0] * this.spread.x, nz[1] * this.spread.y, nz[2] * this.spread.z));
        if (this.source !== null && this.travel > 0) {
          const u = (t - a.birth) / this.travel;
          if (u < 1) { const s = u * u * (3 - 2 * u); p = this.source.add(a.src).lerp(p, s); }
        }
        row.push(p);
      }
      out.push(row);
    }
    return out;
  }

  bake(lastFrame, objects = true) {
    const fps = world().fps, P = this.positions(lastFrame), nf = lastFrame + 1;
    const cent = [], rad = [], vis = [];
    for (let f = 0; f < nf; f++) {
      const pts = P[f].filter((p) => p !== null);
      vis.push(pts.length);
      if (pts.length) {
        const c = pts.reduce((s, p) => s.add(p), new V()).mul(1 / pts.length);
        const ds = pts.map((p) => p.sub(c).length).sort((x, y) => x - y);
        cent.push(c.toArray().map((v) => rnd(v, 4)));
        rad.push(rnd(ds[Math.trunc(0.9 * (ds.length - 1))], 4));
      } else { cent.push(null); rad.push(0); }
    }
    const idx = [...new Set(Array.from({ length: Math.min(SAMPLE, this.count) },
      (_, k) => pyRound(k * (this.count - 1) / Math.max(SAMPLE - 1, 1))))].sort((a, b) => a - b);
    const sample = [];
    for (let f = 0; f < nf; f++) sample.push(idx.map((i) => (P[f][i] !== null ? P[f][i].toArray().map((v) => rnd(v, 3)) : null)));
    this.stats = { count: this.count, centroid: cent, radius: rad, visible: vis, semantic: this.semantic, sample_ids: idx, sample };
    this.track = null;
    if (!objects) return;
    // per frame / agent: x y z pitch yaw sx sz (sz = scale.z incl. flap sign; 0 = hidden)
    const tr = new Float32Array(nf * this.count * 7);
    this.agents.forEach((a, i) => {
      let lastP = null, lastRot = [0, 0];
      for (let f = 0; f < nf; f++) {
        const k = 7 * (f * this.count + i), p = P[f][i];
        if (p === null) {
          const q = lastP || new V(0, 0, -50);
          tr.set([q.x, q.y, q.z, lastRot[0], lastRot[1], 0, 0], k);
          continue;
        }
        const q = f + 1 < nf && P[f + 1][i] !== null ? P[f + 1][i] : null;
        const v = q !== null ? q.sub(p) : lastP !== null ? p.sub(lastP) : new V(0, 1, 0);
        if (v.length > 1e-6) lastRot = [Math.atan2(v.z, Math.hypot(v.x, v.y)), Math.atan2(v.y, v.x) - Math.PI / 2];
        const flap = Math.sin(6.283 * (a.flap * f / fps + a.phase));
        tr.set([p.x, p.y, p.z, lastRot[0], lastRot[1], a.scale, a.scale * flap], k);
        lastP = p;
      }
    });
    this.track = tr;
  }

  apply(f) {
    if (!this.track) { for (const m of this.meshes) m.visible = false; return; }
    const n = this.count, nf = this.track.length / (7 * n), fi = Math.min(f, nf - 1);
    const m4 = new THREE.Matrix4(), q = new THREE.Quaternion(), e = new THREE.Euler(0, 0, 0, 'ZYX');
    const p = new THREE.Vector3(), s = new THREE.Vector3();
    for (let i = 0; i < n; i++) {
      const k = 7 * (fi * n + i), tr = this.track;
      e.set(tr[k + 3], 0, tr[k + 4], 'ZYX');
      q.setFromEuler(e);
      p.set(tr[k], tr[k + 1], tr[k + 2]); s.set(tr[k + 5], tr[k + 5], tr[k + 6]);
      if (s.x === 0) s.set(0, 0, 0);
      m4.compose(p, q, s);
      for (const m of this.meshes) m.setMatrixAt(i, m4);
    }
    for (const m of this.meshes) { m.visible = true; m.instanceMatrix.needsUpdate = true; }
  }
}

/** pk.swarm(name, {count, leader, t, stream, depth, spread, source, emerge, travel, size, flap_hz,
 *  kind, seed, color, semantic}) — count ≲ 3000 keeps baking/rendering fast. */
export function swarm(...args) {
  const o = parse('swarm', args, ['name', 'count', 'leader', 't', 'stream', 'depth', 'spread', 'source', 'emerge', 'travel', 'size', 'flap_hz', 'kind', 'seed', 'color', 'semantic'],
    { count: 200, t: [0, 10], stream: 2.0, spread: 1.5, travel: 1.0, size: 0.3, flap_hz: 7.0, kind: 'bat', seed: 0, color: [0.30, 0.30, 0.33, 1.0], semantic: 'animal' });
  if (o.leader === null) throw new Error('swarm needs a leader (function, pk.chase(cam), pk.path_leader(keys) or target)');
  return new Swarm(o.name, o.count, o.leader, o.t, o.stream, o.depth, o.spread, o.source, o.emerge, o.travel, o.size, o.flap_hz, o.kind, o.seed, o.color, o.semantic);
}
