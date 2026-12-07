// Cinematography helpers — port of pvgkit/camera.py (same semantics, same numbers).
// Orientation is (heading, tilt, roll) in degrees: heading CCW from +X, tilt + = up, roll + = CCW
// about the view axis. A camera may *aim* at a target: orientation is then solved every frame so
// the target lands at ``screen`` (x, y in [0,1], origin top-left). Sensor 36 mm, horizontal fit.
// Moves take t: [start, end] (or t: start, duration: …); start defaults to the camera's cam.t.
import * as THREE from 'three';
import { resolveTarget, world } from './core.js';
import { V, vec, parse, rad, deg, wrap180, ease, bisectRight, clamp, catmullRom, PyRandom } from './util.js';

export const SENSOR_W = 36.0;
export const SIZES = {
  ECU: [0.895, 0.985], CU: [0.80, 1.03], MCU: [0.70, 1.04], MS: [0.52, 1.06],
  MLS: [0.33, 1.07], FS: [-0.06, 1.08], LS: [-0.06, 1.08],
  WS: [0.5 - 1.25, 0.5 + 1.25], EWS: [0.5 - 3.5, 0.5 + 3.5],
};
const SIZE_ALIASES = { CLOSEUP: 'CU', CLOSE: 'CU', MEDIUM: 'MS', FULL: 'FS', WIDE: 'WS', LONG: 'LS', COWBOY: 'MLS', EXTREME_CLOSEUP: 'ECU', EXTREME_WIDE: 'EWS' };

class CamState {
  constructor(pos, h = 90, e = 0, r = 0, f = 35, aim = null, screen = [0.5, 0.5], aimW = 1) {
    this.pos = vec(pos); this.h = h; this.e = e; this.r = r; this.f = f;
    this.aim = aim; this.screen = [...screen]; this.aim_w = aimW;
  }
  copy(kw = {}) {
    const s = new CamState(this.pos.clone(), this.h, this.e, this.r, this.f, this.aim, this.screen, this.aim_w);
    return Object.assign(s, kw);
  }
}

// ----------------------------------------------------------------------------- geometry
export function tanHalf(f) {
  const [w, h] = world().resolution;
  const th = SENSOR_W / 2 / f;
  return [th, th * h / w];
}

export function basis(h, e, r = 0) {
  const hr = rad(h), er = rad(e), rr = rad(r);
  const fwd = new V(Math.cos(er) * Math.cos(hr), Math.cos(er) * Math.sin(hr), Math.sin(er));
  let right = new V(Math.sin(hr), -Math.cos(hr), 0);
  let up = new V(-Math.cos(hr) * Math.sin(er), -Math.sin(hr) * Math.sin(er), Math.cos(er));
  if (rr) {
    const r2 = right.mul(Math.cos(rr)).add(up.mul(Math.sin(rr)));
    up = right.mul(-Math.sin(rr)).add(up.mul(Math.cos(rr)));
    right = r2;
  }
  return [fwd, right, up];
}

const directionAngles = (d) => [deg(Math.atan2(d.y, d.x)), deg(Math.atan2(d.z, Math.hypot(d.x, d.y)))];

/** [heading, tilt] so that world point P projects to ``screen`` from camera position C. */
export function solveAim(C, P, screen = [0.5, 0.5], f = 35, r = 0) {
  const [th, tv] = tanHalf(f);
  const cx = (2 * screen[0] - 1) * th, cy = (1 - 2 * screen[1]) * tv, rr = rad(r);
  const ux = cx * Math.cos(rr) - cy * Math.sin(rr), uy = cx * Math.sin(rr) + cy * Math.cos(rr);
  const azD = Math.atan2(ux, 1), elD = Math.atan2(uy, Math.hypot(ux, 1));
  const w = P.sub(C);
  if (w.length < 1e-6) return [90, 0];
  let [h, e] = directionAngles(w);
  for (let i = 0; i < 12; i++) {
    const [fwd, right, up] = basis(h, e);
    const x = w.dot(right), y = w.dot(up), z = w.dot(fwd);
    const az = Math.atan2(x, z), el = Math.atan2(y, Math.hypot(x, z));
    const dh = deg(az - azD), de = deg(el - elD);
    h -= dh; e += de;
    if (Math.abs(dh) < 1e-5 && Math.abs(de) < 1e-5) break;
  }
  return [h, e];
}

const lerpAngle = (a, b, u) => a + wrap180(b - a) * u;
const actorPoint = (A, zfrac) => (t) => { const [x, y] = A.state(t); return new V(x, y, zfrac * A.H - A._eval('hips', 'drop', t)); };

function blendAim(old, nw, a, dur = 0.6) {
  if (old === null || old === nw) return nw;
  return (t) => { const u = dur > 0 ? ease((t - a) / dur) : 1; return u >= 1 ? nw(t) : old(t).lerp(nw(t), u); };
}

function sizeBand(size) {
  let key = String(size).toUpperCase();
  key = SIZE_ALIASES[key] || key;
  if (!(key in SIZES)) throw new Error(`unknown shot size '${size}'; use ${Object.keys(SIZES)}`);
  return SIZES[key];
}

const asActor = (s) => (typeof s === 'string' && s in world().actors ? world().actors[s] : s);
const isActor = (s) => !!(s && s.isPvgActor);

// ----------------------------------------------------------------------------- camera
export class Camera {
  constructor(name, focal = 35, pos = [0, -8, 1.6], lookAt = null, heading = null, tilt = 0) {
    const w = world();
    if (name in w.cameras) throw new Error(`camera '${name}' already exists`);
    this.name = name;
    this.obj = new THREE.PerspectiveCamera(50, w.resolution[0] / w.resolution[1], 0.05, 1000);
    this.obj.name = name;
    this.obj.matrixAutoUpdate = false;
    this.obj.userData.pvg_camera = name;
    w.root.add(this.obj);
    const p = vec(pos);
    this.init = lookAt !== null ? new CamState(p, 90, 0, 0, focal, resolveTarget(lookAt))
      : new CamState(p, heading === null ? 90 : heading, tilt, 0, focal);
    this.segs = [];
    this.layers = [];             // [t0, t1, fn(t) -> [dpos, dh, de, dr, df], holdAfter]
    this.t = 0;
    w.cameras[name] = this;
  }

  // ------------------------------------------------------------------ evaluation
  state_at(t) {
    let cur = null;
    for (const s of this.segs) { if (t < s.t0) break; cur = s; }
    if (cur === null) return this.segs.length ? this.segs[0].fn(this.segs[0].t0) : this.init;
    return cur.fn(Math.min(t, cur.t1));
  }

  orient(st, t) {
    let h = st.h, e = st.e;
    if (st.aim !== null) {
      const [ha, ea] = solveAim(st.pos, st.aim(t), st.screen, st.f, st.r);
      h = lerpAngle(h, ha, st.aim_w); e = e + (ea - e) * st.aim_w;
    }
    return [h, e, st.r];
  }

  /** Final [pos, heading, tilt, roll, focal] at time t, including additive layers. */
  pose(t) {
    const st = this.state_at(t);
    let f = st.f;
    for (const [a, b, fn, hold] of this.layers) if (t >= a && (t <= b || hold)) f += fn(Math.min(t, b))[4];
    let [h, e, r] = this.orient(st.copy({ f }), t);
    let pos = st.pos.clone();
    for (const [a, b, fn, hold] of this.layers) {
      if (t >= a && (t <= b || hold)) {
        const [dp, dh, de, dr] = fn(Math.min(t, b));
        pos = pos.add(dp); h += dh; e += de; r += dr;
      }
    }
    return [pos, h, e, r, f];
  }

  _layer(a, b, { dh = 0, de = 0, dr = 0, df = 0, curve = 'in_out' } = {}) {
    const zero = new V();
    this.layers.push([a, b, (tt) => { const u = b > a ? ease((tt - a) / (b - a), curve) : 1; return [zero, dh * u, de * u, dr * u, df * u]; }, true]);
    return b;
  }

  _span(t, duration, dflt) {
    let a, b;
    if (Array.isArray(t)) { a = +t[0]; b = +t[1]; }
    else { a = t === null ? this.t : +t; b = a + (duration === null ? dflt : +duration); }
    if (b < a) throw new Error(`${this.name}: move end ${b} before start ${a}`);
    return [a, b];
  }

  _push(a, b, fn, kind) {
    this.segs.push({ t0: a, t1: b, fn, kind });
    this.segs.sort((x, y) => x.t0 - y.t0);
    this.t = Math.max(this.t, b);
    return b;
  }

  _startState(a) { const s0 = this.state_at(a); return [s0, ...this.orient(s0, a)]; }
  _u(a, b, curve) { return (tt) => (b > a ? ease((tt - a) / (b - a), curve) : 1); }

  // ------------------------------------------------------------------ static setups
  /** place(pos, {look_at, heading, tilt, roll, focal, screen, t}) — cut to an explicit position. */
  place(...args) {
    const o = parse('place', args, ['pos', 'look_at', 'heading', 'tilt', 'roll', 'focal', 'screen', 't'],
      { tilt: 0, roll: 0, screen: [0.5, 0.5] });
    const a = o.t === null ? this.t : +o.t;
    const f = o.focal !== null ? o.focal : this.state_at(a).f;
    const st = o.look_at !== null ? new CamState(o.pos, 90, 0, o.roll, f, resolveTarget(o.look_at), o.screen)
      : new CamState(o.pos, o.heading === null ? 90 : o.heading, o.tilt, o.roll, f);
    return this._push(a, a, () => st, 'place');
  }

  /** frame(subject, size, {azimuth, elevation, height, focal, screen, distance, track, world_azimuth, t}) */
  frame(...args) {
    const o = parse('frame', args, ['subject', 'size', 'azimuth', 'elevation', 'height', 'focal', 'screen', 'distance', 'track', 'world_azimuth', 't'],
      { size: 'MS', azimuth: 0, track: true, world_azimuth: false });
    const a = o.t === null ? this.t : +o.t;
    const f = o.focal !== null ? o.focal : this.state_at(a).f;
    const subject = asActor(o.subject);
    let aimFn, cover, baseYaw;
    if (isActor(subject)) {
      const [lo, hi] = sizeBand(o.size);
      aimFn = actorPoint(subject, Math.max((lo + hi) / 2, 0.05));
      cover = (hi - lo) * subject.H;
      baseYaw = o.world_azimuth ? 0 : subject.state(a)[2];
    } else { aimFn = resolveTarget(subject); cover = null; baseYaw = 0; }
    const scr = o.screen ? [...o.screen] : [0.5, 0.5];
    const [, tv] = tanHalf(f);
    const d = o.distance !== null ? o.distance : cover ? cover / (2 * tv) : 5.0;
    const P = aimFn(a), az = rad(baseYaw + o.azimuth);
    let C;
    if (o.height !== null) {
      const dz = o.height - P.z, dh = Math.sqrt(Math.max(d * d - dz * dz, 0.04));
      C = new V(P.x + dh * Math.cos(az), P.y + dh * Math.sin(az), o.height);
    } else {
      const el = rad(o.elevation || 0);
      C = P.add(new V(Math.cos(el) * Math.cos(az), Math.cos(el) * Math.sin(az), Math.sin(el)).mul(d));
    }
    let st;
    if (o.track) st = new CamState(C, 90, 0, 0, f, aimFn, scr);
    else { const [h, e] = solveAim(C, P, scr, f); st = new CamState(C, h, e, 0, f); }
    return this._push(a, a, () => st, 'frame');
  }

  // ------------------------------------------------------------------ moves
  /** follow(subject, {t, duration, size, azimuth, elevation, height, relative, lag, screen}) */
  follow(...args) {
    const o = parse('follow', args, ['subject', 't', 'duration', 'size', 'azimuth', 'elevation', 'height', 'relative', 'lag', 'screen'],
      { relative: 'actor', lag: 0.4 });
    const [a, b] = this._span(o.t, o.duration, 4.0);
    const subject = asActor(o.subject);
    if (o.size !== null) this.frame(subject, o.size, { azimuth: o.azimuth || 0, elevation: o.elevation, height: o.height, screen: o.screen, t: a });
    const [s0] = this._startState(a);
    let aimFn, yawFn;
    if (isActor(subject)) { aimFn = s0.aim !== null ? s0.aim : subject.point('center'); yawFn = (tt) => subject.state(tt)[2]; }
    else { aimFn = s0.aim !== null ? s0.aim : resolveTarget(subject); yawFn = () => 0; }
    const off0 = s0.pos.sub(aimFn(a));
    const scr = o.screen ? [...o.screen] : s0.screen;
    const lag = o.lag;
    const smoothYaw = (tt) => {
      const n = 9, ys = [];
      for (let k = 0; k < n; k++) ys.push(yawFn(Math.max(a, tt - lag * k / (n - 1))));
      const ref = ys[0];
      return ys.reduce((acc, y) => acc + ref + wrap180(y - ref), 0) / n;
    };
    const yA = smoothYaw(a);
    return this._push(a, b, (tt) => {
      const dyaw = o.relative === 'actor' ? rad(smoothYaw(tt) - yA) : 0;
      const c = Math.cos(dyaw), s = Math.sin(dyaw);
      const off = new V(off0.x * c - off0.y * s, off0.x * s + off0.y * c, off0.z);
      return s0.copy({ pos: aimFn(tt).add(off), aim: aimFn, screen: scr, aim_w: 1 });
    }, 'follow');
  }

  /** orbit(target, deg, {t, duration, curve, radius, height, screen}); target=null orbits the
   *  current aim point. + deg = counter-clockwise seen from above. */
  orbit(...args) {
    let o;
    if (args.length && typeof args[0] === 'number') args = [null, ...args];      // orbit(90, {...})
    o = parse('orbit', args, ['target', 'deg', 't', 'duration', 'curve', 'radius', 'height', 'screen'], { deg: 90, curve: 'in_out' });
    const [a, b] = this._span(o.t, o.duration, 3.0);
    const [s0] = this._startState(a);
    if (o.target === null && s0.aim === null) throw new Error('orbit needs a target (or a camera that is already aiming)');
    const P = o.target === null ? s0.aim : resolveTarget(o.target);
    const aim = blendAim(s0.aim, P, a, Math.min(0.6, (b - a) / 2));
    const v0 = s0.pos.sub(P(a));
    let hv = new V(v0.x, v0.y, 0);
    if (o.radius !== null && hv.length > 1e-6) hv = hv.normalized().mul(o.radius);
    const z0 = s0.pos.z, scr = o.screen ? [...o.screen] : s0.screen, U = this._u(a, b, o.curve);
    return this._push(a, b, (tt) => {
      const u = U(tt), ang = rad(o.deg * u), c = Math.cos(ang), s = Math.sin(ang), p = P(tt);
      const z = o.height === null ? z0 : z0 + (o.height - z0) * u;
      return s0.copy({ pos: new V(p.x + hv.x * c - hv.y * s, p.y + hv.x * s + hv.y * c, z), aim, screen: scr, aim_w: 1 });
    }, 'orbit');
  }

  _translate(vecFn, a, b, curve, kind) {
    const [s0, h0, e0, r0] = this._startState(a);
    const fixed = s0.aim === null ? s0.copy({ h: h0, e: e0 }) : s0;
    const delta = vecFn(h0, e0, r0), U = this._u(a, b, curve);
    return this._push(a, b, (tt) => fixed.copy({ pos: s0.pos.add(delta.mul(U(tt))) }), kind);
  }

  /** dolly(dist, {t, duration, curve}) — along the horizontal view direction; + = forward. */
  dolly(...args) {
    const o = parse('dolly', args, ['dist', 't', 'duration', 'curve'], { curve: 'in_out' });
    const [a, b] = this._span(o.t, o.duration, 2.0);
    return this._translate((h) => new V(Math.cos(rad(h)), Math.sin(rad(h)), 0).mul(o.dist), a, b, o.curve, 'dolly');
  }

  /** truck(dist, …) — sideways; + = camera right. */
  truck(...args) {
    const o = parse('truck', args, ['dist', 't', 'duration', 'curve'], { curve: 'in_out' });
    const [a, b] = this._span(o.t, o.duration, 2.0);
    return this._translate((h) => basis(h, 0)[1].mul(o.dist), a, b, o.curve, 'truck');
  }

  /** pedestal(dz, …) — vertical; + = up. */
  pedestal(...args) {
    const o = parse('pedestal', args, ['dz', 't', 'duration', 'curve'], { curve: 'in_out' });
    const [a, b] = this._span(o.t, o.duration, 2.0);
    return this._translate(() => new V(0, 0, o.dz), a, b, o.curve, 'pedestal');
  }

  /** crane(dz, dist, …) — boom up/down (dz) while optionally moving forward (dist). */
  crane(...args) {
    const o = parse('crane', args, ['dz', 'dist', 't', 'duration', 'curve'], { dist: 0, curve: 'in_out' });
    const [a, b] = this._span(o.t, o.duration, 3.0);
    return this._translate((h) => new V(Math.cos(rad(h)) * o.dist, Math.sin(rad(h)) * o.dist, o.dz), a, b, o.curve, 'crane');
  }

  /** move_to(pos, {t, duration, curve, look_at, screen}) */
  move_to(...args) {
    const o = parse('move_to', args, ['pos', 't', 'duration', 'curve', 'look_at', 'screen'], { curve: 'in_out' });
    const [a, b] = this._span(o.t, o.duration, 2.0);
    const [s0, h0, e0] = this._startState(a);
    let base = s0.aim === null ? s0.copy({ h: h0, e: e0 }) : s0;
    if (o.look_at !== null) base = base.copy({ aim: resolveTarget(o.look_at), aim_w: 1, screen: o.screen || base.screen });
    const p0 = s0.pos.clone(), p1 = vec(o.pos), U = this._u(a, b, o.curve);
    return this._push(a, b, (tt) => base.copy({ pos: p0.lerp(p1, U(tt)) }), 'move_to');
  }

  /** path(points, {t, duration, curve, look_at, screen}) — centripetal Catmull-Rom, constant speed. */
  path(...args) {
    const o = parse('path', args, ['points', 't', 'duration', 'curve', 'look_at', 'screen'], { curve: 'in_out' });
    const [a, b] = this._span(o.t, o.duration, 4.0);
    const [s0, h0, e0] = this._startState(a);
    let base = s0.aim === null ? s0.copy({ h: h0, e: e0 }) : s0;
    if (o.look_at !== null) base = base.copy({ aim: resolveTarget(o.look_at), aim_w: 1, screen: o.screen || base.screen });
    const dense = catmullRom([s0.pos.clone(), ...o.points.map(vec)], 32);
    const cum = [0];
    for (let i = 1; i < dense.length; i++) cum.push(cum[i - 1] + dense[i].sub(dense[i - 1]).length);
    const L = cum[cum.length - 1] || 1, U = this._u(a, b, o.curve);
    return this._push(a, b, (tt) => {
      const k = U(tt) * L, i = clamp(bisectRight(cum, k) - 1, 0, dense.length - 2);
      const seg = cum[i + 1] - cum[i], w = seg > 1e-9 ? (k - cum[i]) / seg : 0;
      return base.copy({ pos: dense[i].lerp(dense[i + 1], w) });
    }, 'path');
  }

  /** push_in(target, {dist, to_size, t, duration, curve}); negative dist = pull out. */
  push_in(...args) {
    const o = parse('push_in', args, ['target', 'dist', 'to_size', 't', 'duration', 'curve'], { curve: 'in_out' });
    const [a, b] = this._span(o.t, o.duration, 2.5);
    const [s0] = this._startState(a);
    if (o.target === null && s0.aim === null) throw new Error('push_in needs a target (or a camera that is already aiming)');
    const target = asActor(o.target);
    let aim = target === null ? s0.aim : isActor(target) && o.to_size
      ? actorPoint(target, Math.max((sizeBand(o.to_size)[0] + sizeBand(o.to_size)[1]) / 2, 0.05)) : resolveTarget(target);
    aim = blendAim(s0.aim, aim, a, Math.min(0.6, (b - a) / 2));
    const P0 = aim(a), d0 = s0.pos.sub(P0).length;
    let d1;
    if (o.to_size !== null) {
      if (!isActor(target)) throw new Error('to_size needs an Actor target');
      const [lo, hi] = sizeBand(o.to_size);
      d1 = (hi - lo) * target.H / (2 * tanHalf(s0.f)[1]);
    } else d1 = d0 - +(o.dist || 0);
    const dirv = s0.pos.sub(P0).normalized(), U = this._u(a, b, o.curve);
    return this._push(a, b, (tt) => s0.copy({ pos: aim(a).add(dirv.mul(d0 + (d1 - d0) * U(tt))), aim, aim_w: 1 }), 'push_in');
  }

  pull_out(...args) {
    const o = parse('pull_out', args, ['target', 'dist', 't', 'duration', 'curve'], { dist: 2.0, curve: 'in_out' });
    return this.push_in(o.target, { dist: -Math.abs(o.dist), t: o.t, duration: o.duration, curve: o.curve });
  }

  _rotate(a, b, dh, de, dr, curve, kind) {
    const [s0, h0, e0, r0] = this._startState(a), U = this._u(a, b, curve);
    return this._push(a, b, (tt) => { const u = U(tt); return s0.copy({ h: h0 + dh * u, e: e0 + de * u, r: r0 + dr * u, aim: null }); }, kind);
  }

  /** pan(deg, {t, duration, curve, over}) — + = left. Stops aiming unless over=true (added on top). */
  pan(...args) {
    const o = parse('pan', args, ['deg', 't', 'duration', 'curve', 'over'], { curve: 'in_out', over: false });
    const [a, b] = this._span(o.t, o.duration, 2.0);
    return o.over ? this._layer(a, b, { dh: o.deg, curve: o.curve }) : this._rotate(a, b, o.deg, 0, 0, o.curve, 'pan');
  }

  /** tilt(deg, …) — + = up. */
  tilt(...args) {
    const o = parse('tilt', args, ['deg', 't', 'duration', 'curve', 'over'], { curve: 'in_out', over: false });
    const [a, b] = this._span(o.t, o.duration, 2.0);
    return o.over ? this._layer(a, b, { de: o.deg, curve: o.curve }) : this._rotate(a, b, 0, o.deg, 0, o.curve, 'tilt');
  }

  /** roll(deg, …) — dutch / barrel roll (+ = CCW); keeps aiming. over=true: added on top. */
  roll(...args) {
    const o = parse('roll', args, ['deg', 't', 'duration', 'curve', 'over'], { curve: 'in_out', over: false });
    const [a, b] = this._span(o.t, o.duration, 1.5);
    if (o.over) return this._layer(a, b, { dr: o.deg, curve: o.curve });
    const [s0] = this._startState(a), r0 = s0.r, U = this._u(a, b, o.curve);
    return this._push(a, b, (tt) => s0.copy({ r: r0 + o.deg * U(tt) }), 'roll');
  }

  /** zoom(focal, …) — optical zoom (mm). over=true: change focal while another move runs. */
  zoom(...args) {
    const o = parse('zoom', args, ['focal', 't', 'duration', 'curve', 'over'], { curve: 'in_out', over: false });
    const [a, b] = this._span(o.t, o.duration, 2.0);
    if (o.over) return this._layer(a, b, { df: o.focal - this.state_at(a).f, curve: o.curve });
    const [s0, h0, e0] = this._startState(a);
    const base = s0.aim !== null ? s0 : s0.copy({ h: h0, e: e0 }), f0 = s0.f, U = this._u(a, b, o.curve);
    return this._push(a, b, (tt) => base.copy({ f: f0 + (o.focal - f0) * U(tt) }), 'zoom');
  }

  /** dolly_zoom(target, focal, …) — vertigo: zoom while moving so the target keeps its size. */
  dolly_zoom(...args) {
    const o = parse('dolly_zoom', args, ['target', 'focal', 't', 'duration', 'curve'], { curve: 'in_out' });
    const [a, b] = this._span(o.t, o.duration, 3.0);
    const [s0] = this._startState(a);
    const aim = blendAim(s0.aim, resolveTarget(asActor(o.target)), a, Math.min(0.6, (b - a) / 2));
    const P0 = aim(a), d0 = s0.pos.sub(P0).length, f0 = s0.f, dirv = s0.pos.sub(P0).normalized(), U = this._u(a, b, o.curve);
    return this._push(a, b, (tt) => {
      const f = f0 + (o.focal - f0) * U(tt);
      return s0.copy({ pos: aim(tt).add(dirv.mul(d0 * f / f0)), f, aim, aim_w: 1 });
    }, 'dolly_zoom');
  }

  /** look_at(target, {t, duration, screen, curve}) — rack pan/tilt onto a target. */
  look_at(...args) {
    const o = parse('look_at', args, ['target', 't', 'duration', 'screen', 'curve'], { screen: [0.5, 0.5], curve: 'in_out' });
    const [a, b] = this._span(o.t, o.duration, 1.0);
    const [s0, h0, e0] = this._startState(a), aim = resolveTarget(o.target), U = this._u(a, b, o.curve);
    return this._push(a, b, (tt) => s0.copy({ h: h0, e: e0, aim, aim_w: U(tt), screen: [...o.screen] }), 'look_at');
  }

  /** lens_params({fstop, shutter_angle, shutter, white_balance_k, ev, focus_distance, focus_target}) — per-camera lens metadata written
   *  to the trace every frame (not rendered: no DOF / motion blur). shutter = exposure in s (1/50 → angle
   *  360·fps·s); omitted keys keep the trace defaults (fstop 0 = pinhole, 180°, 0 K = unset). */
  lens_params(...args) {
    const o = parse('lens_params', args, ['fstop', 'shutter_angle', 'shutter', 'white_balance_k', 'ev', 'focus_distance', 'focus_target']);
    if (o.shutter !== null && o.shutter_angle === null) o.shutter_angle = 360 * world().fps * o.shutter;
    this.lensp = Object.fromEntries(Object.entries(o).filter(([k, v]) => v !== null && k !== 'shutter'));
    return this;
  }

  hold(...args) {
    const o = parse('hold', args, ['duration', 't']);
    const a = o.t === null ? this.t : +o.t, b = a + o.duration, s0 = this.state_at(a);
    return this._push(a, b, () => s0, 'hold');
  }

  /** handheld({t, duration, amp, freq, pos_amp, seed}) — additive wobble (deg / m); default whole take. */
  handheld(...args) {
    const o = parse('handheld', args, ['t', 'duration', 'amp', 'freq', 'pos_amp', 'seed'], { amp: 0.6, freq: 0.8, pos_amp: 0.01, seed: 0 });
    let a, b;
    if (Array.isArray(o.t)) { a = +o.t[0]; b = +o.t[1]; }
    else { a = o.t === null ? 0 : +o.t; b = o.duration !== null ? a + o.duration : Infinity; }
    const rng = new PyRandom(o.seed);
    const comps = [];
    for (let i = 0; i < 7; i++) {
      const c = [];
      for (let j = 0; j < 3; j++) c.push([rng.uniform(0.6, 1.6) * o.freq, rng.uniform(0, 6.283), rng.uniform(0.5, 1.0)]);
      comps.push(c);
    }
    const noise = (i, tt) => comps[i].reduce((s, [fr, ph, w]) => s + w * Math.sin(6.283 * fr * tt + ph), 0) / 2;
    this.layers.push([a, b, (tt) => {
      const env = Math.min(1, (tt - a) / 0.3, (b - tt) / 0.3);
      const dp = new V(noise(0, tt), noise(1, tt), noise(2, tt)).mul(o.pos_amp * env);
      return [dp, noise(3, tt) * o.amp * env, noise(4, tt) * o.amp * env, noise(5, tt) * o.amp * 0.5 * env, 0];
    }, false]);
    return b;
  }

  // ------------------------------------------------------------------ bake / apply
  bake(lastFrame) {
    const fps = world().fps, n = lastFrame + 1;
    this.track = { m: new Float64Array(16 * n), lens: new Float64Array(n) };
    for (let f = 0; f < n; f++) {
      const [pos, h, e, r, foc] = this.pose(f / fps);
      const [fwd, right, up] = basis(h, e, r);
      // row-major 4x4: columns = right, up, -fwd, pos (Blender/OpenGL camera convention)
      this.track.m.set([right.x, up.x, -fwd.x, pos.x, right.y, up.y, -fwd.y, pos.y, right.z, up.z, -fwd.z, pos.z, 0, 0, 0, 1], 16 * f);
      this.track.lens[f] = foc;
    }
  }

  apply(f) {
    const i = Math.min(f, this.track.lens.length - 1), m = this.track.m, k = 16 * i;
    this.obj.matrix.set(...m.subarray(k, k + 16));
    this.obj.matrixWorldNeedsUpdate = true;
    const [W, H] = world().resolution;
    this.lens = this.track.lens[i];
    this.obj.aspect = W / H;
    this.obj.fov = deg(2 * Math.atan(SENSOR_W / 2 / this.lens * H / W));     // vertical fov, horizontal sensor fit
    this.obj.updateProjectionMatrix();
  }
}

/** pk.camera(name, {focal, pos, look_at, heading, tilt}) */
export function camera(...args) {
  const o = parse('camera', args, ['name', 'focal', 'pos', 'look_at', 'heading', 'tilt'], { focal: 35, pos: [0, -8, 1.6], tilt: 0 });
  return new Camera(o.name, o.focal, o.pos, o.look_at, o.heading, o.tilt);
}
