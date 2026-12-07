// Procedural white mannequin + exact root-motion blocking + layered poses / gestures.
// Port of pvgkit/mannequin.py — same rig, same channels, same gait solver, same numbers.
//
// Rig = hierarchy of joint Object3Ds (rest axes aligned with the actor root, which faces +Y),
// clay ellipsoids parented to the joints. Joint rotations use Euler order 'ZYX' in three.js,
// which is the same matrix as Blender's 'XYZ' (Rz·Ry·Rx).
import * as THREE from 'three';
import { resolveTarget, world } from './core.js';
import { V, vec, parse, rad, deg, wrap180, ease, pmod, bisectRight, catmullRom, clamp } from './util.js';
import { clay } from './set.js';

// joint: [parent, rest offset in parent frame as fraction of height]
export const JOINTS = {
  'hips': [null, [0.0, 0.0, 0.530]],
  'spine': ['hips', [0.0, 0.0, 0.070]],
  'chest': ['spine', [0.0, 0.0, 0.120]],
  'neck': ['chest', [0.0, 0.0, 0.120]],
  'head': ['neck', [0.0, 0.0, 0.050]],
  'shoulder.R': ['chest', [0.130, 0.0, 0.098]],
  'elbow.R': ['shoulder.R', [0.0, 0.0, -0.188]],
  'wrist.R': ['elbow.R', [0.0, 0.0, -0.145]],
  'shoulder.L': ['chest', [-0.130, 0.0, 0.098]],
  'elbow.L': ['shoulder.L', [0.0, 0.0, -0.188]],
  'wrist.L': ['elbow.L', [0.0, 0.0, -0.145]],
  'hip.R': ['hips', [0.052, 0.0, 0.0]],
  'knee.R': ['hip.R', [0.0, 0.0, -0.245]],
  'ankle.R': ['knee.R', [0.0, 0.0, -0.246]],
  'hip.L': ['hips', [-0.052, 0.0, 0.0]],
  'knee.L': ['hip.L', [0.0, 0.0, -0.245]],
  'ankle.L': ['knee.L', [0.0, 0.0, -0.246]],
};
export const JOINT_NAMES = Object.keys(JOINTS);

const PARTS = {
  'hips': [['pelvis', [0, 0, 0.0], [0.095, 0.060, 0.055]]],
  'spine': [['abdomen', [0, 0, 0.055], [0.085, 0.055, 0.070]]],
  'chest': [['torso', [0, 0, 0.050], [0.110, 0.066, 0.088]]],
  'neck': [['neckp', [0, 0, 0.025], [0.030, 0.030, 0.036]]],
  'head': [['skull', [0, 0.004, 0.050], [0.054, 0.064, 0.068]], ['nose', [0, 0.062, 0.040], [0.012, 0.016, 0.014]]],
  'shoulder': [['deltoid', [0, 0, 0.0], [0.036, 0.036, 0.036]], ['upperarm', [0, 0, -0.094], [0.031, 0.031, 0.100]]],
  'elbow': [['forearm', [0, 0, -0.072], [0.026, 0.026, 0.080]]],
  'wrist': [['hand', [0, 0, -0.048], [0.022, 0.012, 0.050]]],
  'hip': [['thigh', [0, 0, -0.122], [0.050, 0.050, 0.132]]],
  'knee': [['shin', [0, 0, -0.122], [0.037, 0.037, 0.132]]],
  'ankle': [['foot', [0, 0.038, -0.020], [0.030, 0.070, 0.022]]],
};
const VISOR_COLOR = [0.25, 0.27, 0.32, 1.0];

const _UP = { flex: [0, -1], side: [1, 1], twist: [2, 1] };
const _LIMB = { flex: [0, 1], side: [1, -1], twist: [2, 1] };
const AXES = {
  hips: _UP, spine: _UP, chest: _UP, neck: _UP, head: _UP,
  shoulder: _LIMB, elbow: _LIMB, wrist: _LIMB, hip: _LIMB,
  knee: { flex: [0, -1], side: [1, -1], twist: [2, 1] },
  ankle: { flex: [0, 1], side: [1, -1], twist: [2, 1] },
};
const CHANNELS = ['flex', 'side', 'twist'];
const TORSO = new Set(['hips', 'spine', 'chest', 'neck', 'head']);
const L_THIGH = 0.245, L_SHIN = 0.246, ANKLE_H = 0.039, HIP_H = 0.530;

export const POINTS = {
  root: [0, 0, 0.0], feet: [0, 0, 0.0], hips: [0, 0, 0.53], center: [0, 0, 0.55], waist: [0, 0, 0.60],
  chest: [0, 0, 0.72], shoulders: [0, 0, 0.82], neck: [0, 0, 0.86], head: [0, 0, 0.935],
  eyes: [0, 0.05, 0.94], top: [0, 0, 1.0],
};

let UNIT_SPHERE = null;
const unitSphere = () => (UNIT_SPHERE ??= new THREE.SphereGeometry(1, 20, 12));
const kindOf = (j) => j.split('.')[0];
const sideSign = (j) => (j.endsWith('.L') ? -1 : 1);
const chKey = (j, ch) => `${j}|${ch}`;

/** Arc-length s(tau) with accel/decel ramps; s(T) == distance exactly. */
function trapezoid(distance, T, ramp) {
  const r = Math.min(ramp, T / 2);
  if (T <= 0) return () => distance;
  if (r <= 1e-9) return (tau) => distance * clamp(tau / T, 0, 1);
  const vc = distance / (T - r);
  return (tau) => {
    tau = clamp(tau, 0, T);
    if (tau < r) return vc * tau * tau / (2 * r);
    if (tau <= T - r) return vc * (tau - r / 2);
    return distance - vc * (T - tau) ** 2 / (2 * r);
  };
}

export class Actor {
  static WALK_SPEED = 1.3;
  static RUN_SPEED = 3.5;

  constructor(name, height = 1.75, pos = [0, 0], yaw = 0, color = [0.93, 0.92, 0.90, 1.0], refImage = null) {
    const w = world();
    if (name in w.actors) throw new Error(`actor '${name}' already exists`);
    this.isPvgActor = true;
    this.name = name; this.H = +height; this.ref_image = refImage;
    this.color = color.length === 4 ? [...color] : [...color, 1.0];
    this._pos0 = new V(pos[0], pos[1], 0); this._yaw0 = +yaw;
    this._pos = this._pos0.clone(); this._yaw = this._yaw0; this.t = 0;
    this.segs = []; this.keys = new Map(); this.poseEnd = 0;
    this._build();
    w.actors[name] = this;
  }

  // ------------------------------------------------------------------ build
  _build() {
    const H = this.H, w = world();
    this.root = new THREE.Group();
    this.root.name = this.name;
    Object.assign(this.root.userData, { pvg_semantic: 'human', pvg_actor: this.name, pvg_height: H });
    w.root.add(this.root);
    this.joints = {};
    const mat = clay(this.color);
    for (const [jn, [parent, off]] of Object.entries(JOINTS)) {
      const e = new THREE.Group();
      e.name = `${this.name}.${jn}`;
      e.rotation.order = 'ZYX';
      e.position.set(off[0] * H, off[1] * H, off[2] * H);
      (parent ? this.joints[parent] : this.root).add(e);
      this.joints[jn] = e;
      const suffix = jn.includes('.') ? '.' + jn.split('.')[1] : '';
      for (const [pname, c, r] of PARTS[kindOf(jn)] || []) {
        const p = new THREE.Mesh(unitSphere(), mat);
        p.name = `${this.name}.${pname}${suffix}`;
        p.position.set(c[0] * H, c[1] * H, c[2] * H);
        p.scale.set(r[0] * H, r[1] * H, r[2] * H);
        p.castShadow = true;
        Object.assign(p.userData, { pvg_semantic: 'human', pvg_actor: this.name });
        e.add(p);
      }
    }
    const v = new THREE.Mesh(unitSphere(), clay(VISOR_COLOR));
    v.name = `${this.name}.visor`;
    v.position.set(0, 0.052 * H, 0.058 * H);
    v.scale.set(0.042 * H, 0.016 * H, 0.013 * H);
    Object.assign(v.userData, { pvg_semantic: 'human', pvg_actor: this.name });
    this.joints.head.add(v);
    this._applyRoot(this._pos0.x, this._pos0.y, this._yaw0);
  }

  _applyRoot(x, y, yaw) {
    this.root.position.set(x, y, 0);
    this.root.rotation.set(0, 0, rad(yaw - 90));
  }

  // ------------------------------------------------------------------ state queries
  get pos() { return this._pos.clone(); }
  get yaw() { return this._yaw; }

  /** [x, y, yaw_deg] of the root at time t. */
  state(t) {
    let cur = [this._pos0.x, this._pos0.y, this._yaw0];
    for (const s of this.segs) {
      if (t < s.t0) break;
      cur = s.fn(Math.min(t, s.t1));
    }
    return cur;
  }

  forward(t) { const y = rad(this.state(t)[2]); return new V(Math.cos(y), Math.sin(y), 0); }

  /** Analytic world-space body point f(t). Names: root feet hips center waist chest shoulders
   *  neck head eyes top, or a joint name (rest pose, e.g. 'wrist.R'). */
  point(name = 'center') {
    let local;
    if (name in POINTS) local = vec(POINTS[name]).mul(this.H);
    else if (name in JOINTS) {
      local = new V();
      for (let j = name; j; j = JOINTS[j][0]) local = local.add(vec(JOINTS[j][1]));
      local = local.mul(this.H);
    } else throw new Error(`unknown body point '${name}'; use ${Object.keys(POINTS)} or a joint name`);
    const scaleDrop = name === 'root' || name === 'feet' ? 0 : 1;
    return (t) => {
      const [x, y, yaw] = this.state(t);
      const a = rad(yaw - 90), ca = Math.cos(a), sa = Math.sin(a);
      const drop = this._eval('hips', 'drop', t) * scaleDrop;
      return new V(x + ca * local.x - sa * local.y, y + sa * local.x + ca * local.y, local.z - drop);
    };
  }

  // ------------------------------------------------------------------ timeline core
  _start(t0) {
    t0 = t0 === null || t0 === undefined ? this.t : +t0;
    if (t0 < this.t - 1e-6)
      throw new Error(`${this.name}: root motion at t=${t0.toFixed(3)}s overlaps previous motion (ends ${this.t.toFixed(3)}s). Root moves are sequential; gestures/poses may overlap.`);
    return t0;
  }

  _push(t0, t1, fn, gait, kind) {
    this.segs.push({ t0, t1, fn, gait, kind });
    const [x, y, yaw] = fn(t1);
    this._pos = new V(x, y, 0); this._yaw = yaw; this.t = t1;
    return t1;
  }

  // ------------------------------------------------------------------ locomotion
  /** walk(distance, {duration, speed, direction, t0, ramp, gait}) — any two of distance /
   *  duration / speed (speed default 1.3 m/s). direction: 0 forward, 180 back, 90 strafe left. */
  walk(...args) {
    const o = parse('walk', args, ['distance', 'duration', 'speed', 'direction', 't0', 'ramp', 'gait'],
      { direction: 0, ramp: 0.35, gait: 'walk' });
    const t0 = this._start(o.t0);
    const defV = o.gait === 'run' ? Actor.RUN_SPEED : Actor.WALK_SPEED;
    let T, d, direction = +o.direction;
    if (o.distance !== null && o.duration !== null) { T = +o.duration; d = +o.distance; }
    else if (o.distance !== null) {
      const v = +(o.speed || defV);
      T = o.distance / v + Math.min(o.ramp, o.distance / v); d = +o.distance;
    } else if (o.duration !== null) {
      const v = +(o.speed || defV);
      T = +o.duration; d = v * (T - Math.min(o.ramp, T / 2));
    } else throw new Error('walk: give distance and/or duration');
    if (d < 0) { d = -d; direction += 180; }
    const s = trapezoid(d, T, o.ramp);
    const p0 = this._pos.clone(), yaw = this._yaw;
    const a = rad(yaw + direction), dx = Math.cos(a), dy = Math.sin(a);
    return this._push(t0, t0 + T, (t) => { const k = s(t - t0); return [p0.x + dx * k, p0.y + dy * k, yaw]; }, o.gait, 'walk');
  }

  run(...args) {
    const o = parse('run', args, ['distance', 'duration', 'speed', 'direction', 't0', 'ramp'], { ramp: 0.5, direction: 0 });
    return this.walk({ ...o, gait: 'run' });
  }

  /** Turn in place. +deg = left (CCW). turn(30, {side: "right"}) turns right. */
  turn(...args) {
    const o = parse('turn', args, ['deg', 'duration', 't0', 'side', 'curve'], { curve: 'in_out' });
    let d = +o.deg;
    if (o.side !== null) {
      if (o.side !== 'left' && o.side !== 'right') throw new Error("side must be 'left' or 'right'");
      d = Math.abs(d) * (o.side === 'left' ? 1 : -1);
    }
    const t0 = this._start(o.t0);
    const T = o.duration !== null ? +o.duration : 0.35 + Math.abs(d) / 180 * 0.9;
    const p0 = this._pos.clone(), y0 = this._yaw;
    return this._push(t0, t0 + T, (t) => [p0.x, p0.y, y0 + d * ease(T > 0 ? (t - t0) / T : 1, o.curve)], 'turn', 'turn');
  }

  /** Turn in place to face a target (point/actor/prop name) or an absolute yaw (number). */
  face(...args) {
    const o = parse('face', args, ['target', 'duration', 't0']);
    let want;
    if (typeof o.target === 'number') want = o.target;
    else {
      const p = resolveTarget(o.target)(o.t0 === null ? this.t : o.t0);
      want = deg(Math.atan2(p.y - this._pos.y, p.x - this._pos.x));
    }
    const d = wrap180(want - this._yaw);
    if (Math.abs(d) < 1e-6) return this._start(o.t0);
    return this.turn(d, o.duration, o.t0);
  }

  /** Walk along a circular arc while turning by deg (+ left) with the given radius. */
  arc(...args) {
    const o = parse('arc', args, ['deg', 'radius', 'speed', 'duration', 't0', 'ramp', 'gait'], { ramp: 0.35, gait: 'walk' });
    const t0 = this._start(o.t0), radius = +o.radius;
    const L = Math.abs(rad(o.deg)) * radius;
    const v = +(o.speed || (o.gait === 'run' ? Actor.RUN_SPEED : Actor.WALK_SPEED));
    const T = o.duration !== null ? +o.duration : L / v + Math.min(o.ramp, L / v);
    const s = trapezoid(L, T, o.ramp);
    const p0 = this._pos.clone(), y0 = this._yaw, sgn = o.deg >= 0 ? 1 : -1;
    const n = rad(y0 + 90 * sgn);
    const c = new V(p0.x + radius * Math.cos(n), p0.y + radius * Math.sin(n), 0);
    const a0 = Math.atan2(p0.y - c.y, p0.x - c.x);
    return this._push(t0, t0 + T, (t) => {
      const phi = s(t - t0) / radius * sgn;
      return [c.x + radius * Math.cos(a0 + phi), c.y + radius * Math.sin(a0 + phi), y0 + deg(phi)];
    }, o.gait, 'arc');
  }

  /** Turn to face the point (if needed) then walk straight to it (minus stop_short metres). */
  walk_to(...args) {
    const o = parse('walk_to', args, ['point', 'speed', 't0', 'face_first', 'gait', 'stop_short'],
      { face_first: true, gait: 'walk', stop_short: 0 });
    const p = resolveTarget(o.point)(o.t0 === null ? this.t : o.t0);
    const d = new V(p.x, p.y, 0).sub(this._pos);
    if (d.length < 1e-6) return this._start(o.t0);
    let t = o.t0 === null ? this.t : o.t0;
    if (o.face_first) t = this.face(deg(Math.atan2(d.y, d.x)), { t0: t });
    return this.walk(Math.max(d.length - o.stop_short, 0), { speed: o.speed, t0: t, gait: o.gait });
  }

  /** Walk through way-points. smooth=true: Catmull-Rom spline, heading = tangent; smooth=false:
   *  turn-in-place + straight walk per leg. */
  walk_path(...args) {
    const o = parse('walk_path', args, ['points', 'speed', 't0', 'smooth', 'gait', 'ramp'], { smooth: true, gait: 'walk', ramp: 0.35 });
    const pts = o.points.map((p) => new V(p[0], p[1], 0));
    if (!o.smooth) {
      let t = o.t0 === null ? this.t : o.t0;
      for (const p of pts) t = this.walk_to([p.x, p.y, 0], { speed: o.speed, t0: t, gait: o.gait });
      return t;
    }
    const curve = catmullRom([this._pos.clone(), ...pts]);
    const cum = [0];
    for (let i = 1; i < curve.length; i++) cum.push(cum[i - 1] + curve[i].sub(curve[i - 1]).length);
    const L = cum[cum.length - 1];
    const first = curve[1].sub(curve[0]);
    const ts = this.face(deg(Math.atan2(first.y, first.x)), { t0: o.t0 });
    const v = +(o.speed || (o.gait === 'run' ? Actor.RUN_SPEED : Actor.WALK_SPEED));
    const T = L / v + Math.min(o.ramp, L / v);
    const s = trapezoid(L, T, o.ramp);
    const unwrapped = [deg(Math.atan2(first.y, first.x))];
    for (let i = 1; i + 1 < curve.length; i++) {
      const d = curve[i + 1].sub(curve[i]);
      const h = deg(Math.atan2(d.y, d.x)), last = unwrapped[unwrapped.length - 1];
      unwrapped.push(last + wrap180(h - last));
    }
    unwrapped.push(unwrapped[unwrapped.length - 1]);
    const yawOffset = this._yaw - unwrapped[0];
    return this._push(ts, ts + T, (tt) => {
      const k = s(tt - ts);
      const i = clamp(bisectRight(cum, k) - 1, 0, curve.length - 2);
      const seg = cum[i + 1] - cum[i], u = seg > 1e-9 ? (k - cum[i]) / seg : 0;
      const p = curve[i].lerp(curve[i + 1], u);
      const yaw = unwrapped[i] + (unwrapped[Math.min(i + 1, unwrapped.length - 1)] - unwrapped[i]) * u;
      return [p.x, p.y, yaw + yawOffset];
    }, o.gait, 'path');
  }

  /** Stand still (advance the timeline). */
  wait(...args) {
    const o = parse('wait', args, ['duration', 't0']);
    const t0 = this._start(o.t0), p0 = this._pos.clone(), y0 = this._yaw;
    return this._push(t0, t0 + o.duration, () => [p0.x, p0.y, y0], null, 'wait');
  }
  idle(...args) { return this.wait(...args); }

  /** Hard cut of position (use only between shots). */
  teleport(...args) {
    const o = parse('teleport', args, ['pos', 'yaw', 't0']);
    const t0 = this._start(o.t0), p = new V(o.pos[0], o.pos[1], 0), y = o.yaw === null ? this._yaw : +o.yaw;
    return this._push(t0, t0, () => [p.x, p.y, y], null, 'teleport');
  }

  // ------------------------------------------------------------------ pose layer
  _eval(joint, ch, t) {
    const ks = this.keys.get(chKey(joint, ch));
    if (!ks || !ks.length) return 0;
    if (t <= ks[0][0]) return ks[0][1];
    for (let i = 0; i + 1 < ks.length; i++) {
      const [ta, va] = ks[i], [tb, vb] = ks[i + 1];
      if (ta <= t && t <= tb) return tb - ta < 1e-9 ? va : va + (vb - va) * ease((t - ta) / (tb - ta));
    }
    return ks[ks.length - 1][1];
  }

  _key(joint, ch, t, v) {
    const k = chKey(joint, ch);
    if (!this.keys.has(k)) this.keys.set(k, []);
    const ks = this.keys.get(k);
    ks.push([+t, +v]);
    ks.sort((a, b) => a[0] - b[0]);                 // stable, like Python's sort
    this.poseEnd = Math.max(this.poseEnd, t);
  }

  /** pose(joint, t, {dur, flex, side, twist, hold}) — blend a joint to new channel values (deg)
   *  over dur starting at t, added on top of the gait; with hold it returns after hold s. */
  pose(...args) {
    const o = parse('pose', args, ['joint', 't', 'dur', 'flex', 'side', 'twist', 'hold'], { dur: 0.4 });
    if (!(o.joint in JOINTS)) throw new Error(`unknown joint '${o.joint}'; joints: ${JOINT_NAMES}`);
    const t = o.t === null ? this.t : +o.t, dur = +o.dur;
    let end = t + dur;
    for (const ch of CHANNELS) {
      const v = o[ch];
      if (v === null) continue;
      const prev = this._eval(o.joint, ch, t);
      this._key(o.joint, ch, t, prev);
      this._key(o.joint, ch, t + dur, v);
      if (o.hold !== null) {
        this._key(o.joint, ch, t + dur + o.hold, v);
        this._key(o.joint, ch, t + dur + o.hold + dur, prev);
        end = t + 2 * dur + o.hold;
      }
    }
    this.poseEnd = Math.max(this.poseEnd, end);
    return end;
  }

  _setDrop(t, dur, drop) {
    const prev = this._eval('hips', 'drop', t);
    this._key('hips', 'drop', t, prev);
    this._key('hips', 'drop', t + dur, drop);
  }

  _legDrop(hipFlex, kneeFlex) {
    const a = rad(hipFlex), b = rad(kneeFlex);
    const h = L_THIGH * Math.cos(a) + L_SHIN * Math.cos(b - a) + ANKLE_H;
    return (HIP_H - h) * this.H;
  }

  // ------------------------------------------------------------------ gestures / postures
  /** Sit down in place (pelvis ends ~0.29*H above ground — put a seat under it). */
  sit(...args) {
    const o = parse('sit', args, ['t', 'dur'], { dur: 1.0 });
    const t = o.t === null ? this.t : o.t, dur = o.dur;
    for (const s of 'LR') { this.pose(`hip.${s}`, t, dur, { flex: 90 }); this.pose(`knee.${s}`, t, dur, { flex: 90 }); }
    this.pose('spine', t, dur, { flex: -5 });
    this._setDrop(t, dur, this._legDrop(90, 90));
    return t + dur;
  }

  crouch(...args) {
    const o = parse('crouch', args, ['t', 'dur'], { dur: 0.6 });
    const t = o.t === null ? this.t : o.t, dur = o.dur;
    for (const s of 'LR') {
      this.pose(`hip.${s}`, t, dur, { flex: 100 });
      this.pose(`knee.${s}`, t, dur, { flex: 130 });
      this.pose(`ankle.${s}`, t, dur, { flex: 25 });
    }
    this.pose('spine', t, dur, { flex: 25 });
    this._setDrop(t, dur, this._legDrop(100, 130));
    return t + dur;
  }

  /** Return every posture channel to neutral. */
  stand(...args) {
    const o = parse('stand', args, ['t', 'dur'], { dur: 1.0 });
    const t = o.t === null ? this.t : o.t, dur = o.dur;
    for (const k of [...this.keys.keys()]) {
      const [j, ch] = k.split('|');
      if (j === 'hips' && ch === 'drop') continue;
      this.pose(j, t, dur, { [ch]: 0 });
    }
    this._setDrop(t, dur, 0);
    return t + dur;
  }

  wave(...args) {
    const o = parse('wave', args, ['side', 't', 'duration', 'cycles'], { side: 'R', duration: 2.0, cycles: 3 });
    const t = o.t === null ? this.t : o.t;
    const sh = `shoulder.${o.side}`, el = `elbow.${o.side}`;
    this.pose(sh, t, 0.4, { side: 95, flex: 10 });
    this.pose(el, t, 0.4, { side: 80 });
    const n = o.cycles * 2, dt = Math.max(o.duration - 0.8, 0.2) / n;
    for (let i = 0; i < n; i++) this.pose(el, t + 0.4 + i * dt, dt, { side: i % 2 === 0 ? 55 : 105 });
    const end = t + 0.4 + n * dt;
    this.pose(sh, end, 0.4, { side: 0, flex: 0 });
    this.pose(el, end, 0.4, { side: 0 });
    return end + 0.4;
  }

  raise_hand(...args) {
    const o = parse('raise_hand', args, ['side', 't', 'hold'], { side: 'R', hold: 1.0 });
    const t = o.t === null ? this.t : o.t;
    this.pose(`elbow.${o.side}`, t, 0.4, { flex: 20, hold: o.hold });
    return this.pose(`shoulder.${o.side}`, t, 0.4, { side: 165, hold: o.hold });
  }

  /** Raise an arm toward a target (approx: shoulder flex/abduct from target bearing). */
  point_at(...args) {
    const o = parse('point_at', args, ['target', 'side', 't', 'hold'], { side: 'R', hold: 1.5 });
    const t = o.t === null ? this.t : o.t;
    const p = resolveTarget(o.target)(t);
    const [x, y, yaw] = this.state(t);
    const bearing = wrap180(deg(Math.atan2(p.y - y, p.x - x)) - yaw);
    const sgn = o.side === 'R' ? 1 : -1;
    const abduct = Math.max(-30, Math.min(110, -bearing * sgn));
    const flex = Math.max(0, 90 - Math.abs(abduct));
    this.pose(`shoulder.${o.side}`, t, 0.5, { flex, side: abduct, hold: o.hold });
    return this.look(o.target, { t, dur: 0.4, hold: o.hold });
  }

  /** Turn head (+30% chest) toward a target or by a relative yaw (deg, + left). */
  look(...args) {
    const o = parse('look', args, ['target', 'yaw', 't', 'dur', 'hold'], { dur: 0.5 });
    const t = o.t === null ? this.t : o.t;
    let yaw = o.yaw;
    if (o.target !== null) {
      const p = resolveTarget(o.target)(t);
      const [x, y, ay] = this.state(t);
      yaw = wrap180(deg(Math.atan2(p.y - y, p.x - x)) - ay);
    }
    yaw = Math.max(-100, Math.min(100, +(yaw || 0)));
    this.pose('chest', t, o.dur, { twist: yaw * 0.3, hold: o.hold });
    return this.pose('head', t, o.dur, { twist: yaw * 0.7, hold: o.hold });
  }

  nod(...args) {
    const o = parse('nod', args, ['t', 'times'], { times: 2 });
    const t = o.t === null ? this.t : o.t;
    for (let i = 0; i < o.times; i++) {
      this.pose('head', t + i * 0.5, 0.25, { flex: 18 });
      this.pose('head', t + i * 0.5 + 0.25, 0.25, { flex: 0 });
    }
    return t + o.times * 0.5;
  }

  shake_head(...args) {
    const o = parse('shake_head', args, ['t', 'times'], { times: 2 });
    const t = o.t === null ? this.t : o.t;
    for (let i = 0; i < o.times; i++) {
      this.pose('head', t + i * 0.5, 0.25, { twist: 25 });
      this.pose('head', t + i * 0.5 + 0.25, 0.25, { twist: -25 });
    }
    return this.pose('head', t + o.times * 0.5, 0.2, { twist: 0 });
  }

  // ------------------------------------------------------------------ bake
  /** Per-frame gait channels derived from root motion (identical to the Python solver). */
  _gait(nFrames) {
    const fps = world().fps, H = this.H, WS = Actor.WALK_SPEED;
    const states = [];
    for (let f = 0; f <= nFrames; f++) states.push(this.state(f / fps));
    const v = new Array(nFrames + 1).fill(0), w = new Array(nFrames + 1).fill(0);
    for (let f = 1; f <= nFrames; f++) {
      const [x0, y0, a0] = states[f - 1], [x1, y1, a1] = states[f];
      v[f] = Math.hypot(x1 - x0, y1 - y0) * fps;
      w[f] = Math.abs(a1 - a0) * fps;
    }
    v[0] = v[Math.min(1, nFrames)]; w[0] = w[Math.min(1, nFrames)];
    const stepLen = (sp) => (sp <= WS ? H * (0.25 + 0.15 * sp / WS) : H * 0.40 * (1 + 0.6 * Math.min(1, (sp - WS) / 2.2)));
    const amp = [];
    for (let f = 0; f <= nFrames; f++) {
      let a = v[f] > 0.03 ? Math.min(v[f] / 0.9, 1) : 0;
      if (w[f] > 15) a = Math.max(a, 0.45);
      amp.push(a);
    }
    const k = Math.exp(-1 / (0.12 * fps));
    for (let f = 1; f < amp.length; f++) amp[f] = k * amp[f - 1] + (1 - k) * amp[f];
    for (let f = amp.length - 2; f >= 0; f--) amp[f] = k * amp[f + 1] + (1 - k) * amp[f];
    const phase = []; let ph = 0;
    for (let f = 0; f <= nFrames; f++) {
      const sp = v[f], turning = w[f] > 15 && sp < 0.3;
      if (turning) ph += (w[f] / fps) / 120;
      else if (sp > 0.03) ph += (sp / fps) / (2 * stepLen(sp));
      phase.push(ph);
    }
    const L1 = L_THIGH * H, L2 = L_SHIN * H, Lmax = L1 + L2, ank = ANKLE_H * H, zRest = HIP_H * H;
    const out = [];
    for (let f = 0; f <= nFrames; f++) {
      const a = amp[f], sp = v[f];
      const run = clamp((sp - 2.0) / 1.2, 0, 1);
      const turning = w[f] > 15 && sp < 0.3;
      const duty = 0.62 - 0.24 * run;
      const step = turning ? 0 : stepLen(Math.max(sp, 0.3));
      const E = 2 * duty * step * (sp > 0.03 ? 1 : a);
      const lift = H * (turning ? 0.035 : 0.045 + 0.09 * run) * a;
      const feet = {};
      for (const [side, off] of [['R', 0], ['L', 0.5]]) {
        const u = pmod(phase[f] + off, 1);
        if (u < duty) feet[side] = [E / 2 - E * u / duty, 0, true];
        else { const s = (u - duty) / (1 - duty); feet[side] = [-E / 2 + E * ease(s), lift * Math.sin(Math.PI * s), false]; }
      }
      const rf = (1 - 0.015 * a) * Lmax;
      const reach = Object.values(feet).filter((ft) => ft[2]).map(([x]) => Math.sqrt(Math.max(rf ** 2 - x * x, 0)));
      let hz = ank + (reach.length ? Math.min(...reach) : rf * Math.cos(rad(14)));
      hz -= a * run * 0.02 * H;
      const ch = {};
      for (const side of ['R', 'L']) {
        const [x, z] = feet[side];
        const dx = x, dz = -(hz - (ank + z));
        const D = Math.min(Math.max(Math.hypot(dx, dz), Math.abs(L1 - L2) + 1e-4), Lmax * 0.9999);
        const kk = Math.acos(clamp((D * D - L1 * L1 - L2 * L2) / (2 * L1 * L2), -1, 1));
        const th = Math.atan2(dx, -dz) + Math.atan2(L2 * Math.sin(kk), L1 + L2 * Math.cos(kk));
        ch[chKey(`hip.${side}`, 'flex')] = deg(th);
        ch[chKey(`knee.${side}`, 'flex')] = deg(kk);
        ch[chKey(`ankle.${side}`, 'flex')] = -deg(th - kk);
      }
      const xr = E > 1e-6 ? feet.R[0] / (E / 2) : 0, xl = E > 1e-6 ? feet.L[0] / (E / 2) : 0;
      for (const [side, opp] of [['R', xl], ['L', xr]]) {
        ch[chKey(`shoulder.${side}`, 'flex')] = a * (16 + 24 * run) * opp;
        ch[chKey(`shoulder.${side}`, 'side')] = a * 4;
        ch[chKey(`elbow.${side}`, 'flex')] = a * (14 + 70 * run) + a * 8 * Math.max(0, opp);
      }
      ch[chKey('chest', 'twist')] = a * (5 + 4 * run) * xl;
      ch[chKey('hips', 'twist')] = -a * 4 * xl;
      ch[chKey('spine', 'flex')] = a * 8 * run;
      out.push([ch, hz - zRest]);
    }
    return [states, out];
  }

  bake(lastFrame) {
    const fps = world().fps, n = lastFrame + 1;
    const [states, gait] = this._gait(lastFrame);
    this.track = { x: new Float64Array(n), y: new Float64Array(n), yaw: new Float64Array(n), hipsZ: new Float64Array(n), joints: {} };
    let prev = null;
    for (let f = 0; f < n; f++) {
      let yw = states[f][2];
      if (prev !== null) yw = prev + wrap180(yw - prev);
      prev = yw;
      this.track.x[f] = states[f][0]; this.track.y[f] = states[f][1]; this.track.yaw[f] = yw;
    }
    for (const jn of JOINT_NAMES) {
      const kind = kindOf(jn), sgn = sideSign(jn), rows = new Float64Array(3 * n);
      for (let f = 0; f < n; f++) {
        const t = f / fps, chG = gait[f][0];
        for (const ch of CHANNELS) {
          const val = (chG[chKey(jn, ch)] || 0) + this._eval(jn, ch, t);
          let [idx, s] = AXES[kind][ch];
          if (ch === 'side' && !TORSO.has(kind)) s *= sgn;
          rows[3 * f + idx] += rad(val) * s;
        }
      }
      this.track.joints[jn] = rows;
    }
    const z0 = JOINTS.hips[1][2] * this.H;
    for (let f = 0; f < n; f++) this.track.hipsZ[f] = z0 + gait[f][1] - this._eval('hips', 'drop', f / fps);
  }

  apply(f) {
    const tr = this.track, i = Math.min(f, tr.x.length - 1);
    this._applyRoot(tr.x[i], tr.y[i], tr.yaw[i]);
    for (const jn of JOINT_NAMES) {
      const r = tr.joints[jn];
      this.joints[jn].rotation.set(r[3 * i], r[3 * i + 1], r[3 * i + 2], 'ZYX');
    }
    this.joints.hips.position.z = tr.hipsZ[i];
  }
}

/** pk.actor(name, {height, pos, yaw, color, ref_image}) — yaw: deg CCW from +X (0 = facing +X). */
export function actor(...args) {
  const o = parse('actor', args, ['name', 'height', 'pos', 'yaw', 'color', 'ref_image'],
    { height: 1.75, pos: [0, 0], yaw: 0, color: [0.93, 0.92, 0.90, 1.0] });
  return new Actor(o.name, o.height, o.pos, o.yaw, o.color, o.ref_image);
}
