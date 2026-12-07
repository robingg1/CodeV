// Small math / Python-compat helpers shared by the kit.
// Everything numeric mirrors the Blender pvgkit (Python) so both backends produce the same trace.

export class V {
  constructor(x = 0, y = 0, z = 0) { this.x = +x; this.y = +y; this.z = +z; }
  clone() { return new V(this.x, this.y, this.z); }
  add(b) { return new V(this.x + b.x, this.y + b.y, this.z + b.z); }
  sub(b) { return new V(this.x - b.x, this.y - b.y, this.z - b.z); }
  mul(s) { return new V(this.x * s, this.y * s, this.z * s); }
  neg() { return new V(-this.x, -this.y, -this.z); }
  dot(b) { return this.x * b.x + this.y * b.y + this.z * b.z; }
  cross(b) { return new V(this.y * b.z - this.z * b.y, this.z * b.x - this.x * b.z, this.x * b.y - this.y * b.x); }
  get length() { return Math.sqrt(this.dot(this)); }
  normalized() { const l = this.length; return l > 0 ? this.mul(1 / l) : new V(); }
  lerp(b, u) { return new V(this.x + (b.x - this.x) * u, this.y + (b.y - this.y) * u, this.z + (b.z - this.z) * u); }
  toArray() { return [this.x, this.y, this.z]; }
  get [0]() { return this.x; }
  get [1]() { return this.y; }
  get [2]() { return this.z; }
}

/** Anything vector-like → V: [x,y] / [x,y,z] / V / THREE.Vector3 / {x,y,z}. */
export function vec(a) {
  if (a instanceof V) return a.clone();
  if (Array.isArray(a) || ArrayBuffer.isView(a)) return new V(a[0], a[1], a.length > 2 ? a[2] : 0);
  if (a && typeof a === 'object' && 'x' in a) return new V(a.x, a.y, a.z ?? 0);
  throw new TypeError(`expected a vector [x,y(,z)], got ${JSON.stringify(a)}`);
}

export const isVecLike = (a) => a instanceof V || Array.isArray(a) || ArrayBuffer.isView(a) ||
  (a && typeof a === 'object' && 'x' in a && 'y' in a && !a.isObject3D);

export const rad = (d) => d * Math.PI / 180;
export const deg = (r) => r * 180 / Math.PI;
export const clamp = (x, a, b) => Math.min(Math.max(x, a), b);
/** Python modulo (result has the sign of the divisor). */
export const pmod = (a, n) => ((a % n) + n) % n;
export const wrap180 = (d) => pmod(d + 180, 360) - 180;
export const hypot = Math.hypot;

/** Python round(x) → int, round-half-to-even. */
export function pyRound(x) {
  if (Math.abs(x % 1) === 0.5) return 2 * Math.round(x / 2);
  return Math.round(x);
}
/** Python round(x, nd) for exporting (ties are irrelevant at these precisions). */
export function rnd(x, nd) { const p = 10 ** nd; return Math.round(x * p) / p; }

export function ease(u, kind = 'in_out') {
  u = u < 0 ? 0 : u > 1 ? 1 : u;
  switch (kind) {
    case 'linear': return u;
    case 'in': return u * u * u;
    case 'out': return 1 - (1 - u) ** 3;
    case 'in_out': return u * u * (3 - 2 * u);
    case 'in_out_cubic': return u < 0.5 ? 4 * u ** 3 : 1 - (-2 * u + 2) ** 3 / 2;
    default: throw new Error(`unknown ease '${kind}'; use linear|in|out|in_out|in_out_cubic`);
  }
}

export function bisectRight(arr, x) {
  let lo = 0, hi = arr.length;
  while (lo < hi) { const m = (lo + hi) >> 1; if (x < arr[m]) hi = m; else lo = m + 1; }
  return lo;
}

// ----------------------------------------------------------------------------- keyword arguments
export function isKw(x) {
  return x !== null && typeof x === 'object' && !Array.isArray(x) && Object.getPrototypeOf(x) === Object.prototype;
}

/** Python-style call: positional values, optionally followed by ONE plain object of named
 *  arguments. ``names`` lists parameters in order; ``defaults`` applies to undefined ones. */
export function parse(fname, args, names, defaults = {}) {
  args = Array.from(args);
  let kw = {};
  if (args.length && isKw(args[args.length - 1])) kw = args.pop();
  if (args.length > names.length) throw new TypeError(`${fname}() takes ${names.length} arguments, got ${args.length}`);
  const o = {};
  names.forEach((n, i) => { o[n] = args[i]; });
  for (const [k, v] of Object.entries(kw)) {
    if (!names.includes(k)) throw new TypeError(`${fname}(): unknown argument '${k}'; valid: ${names.join(', ')}`);
    if (o[k] !== undefined) throw new TypeError(`${fname}(): '${k}' given twice`);
    o[k] = v;
  }
  for (const n of names) if (o[n] === undefined) o[n] = defaults[n] === undefined ? null : defaults[n];
  return o;
}

// ----------------------------------------------------------------------------- Python's random
// MT19937 + random()/uniform()/gauss() exactly as CPython's random.Random(int seed), so seeded
// noise (handheld, swarms) is identical to the Blender backend.
export class PyRandom {
  constructor(seed = 0) {
    this.mt = new Uint32Array(624); this.i = 625; this.gaussNext = null;
    let n = BigInt(Math.abs(Math.trunc(seed)));
    const key = [];
    do { key.push(Number(n & 0xffffffffn)); n >>= 32n; } while (n > 0n);
    this._initByArray(key);
  }
  _initGenrand(s) {
    const mt = this.mt; mt[0] = s >>> 0;
    for (let i = 1; i < 624; i++) { const x = mt[i - 1] ^ (mt[i - 1] >>> 30); mt[i] = (Math.imul(1812433253, x) + i) >>> 0; }
    this.i = 624;
  }
  _initByArray(key) {
    this._initGenrand(19650218);
    const mt = this.mt, N = 624; let i = 1, j = 0;
    for (let k = Math.max(N, key.length); k; k--) {
      const x = mt[i - 1] ^ (mt[i - 1] >>> 30);
      mt[i] = (((mt[i] ^ Math.imul(x, 1664525)) >>> 0) + key[j] + j) >>> 0;
      i++; j++;
      if (i >= N) { mt[0] = mt[N - 1]; i = 1; }
      if (j >= key.length) j = 0;
    }
    for (let k = N - 1; k; k--) {
      const x = mt[i - 1] ^ (mt[i - 1] >>> 30);
      mt[i] = (((mt[i] ^ Math.imul(x, 1566083941)) >>> 0) - i) >>> 0;
      i++;
      if (i >= N) { mt[0] = mt[N - 1]; i = 1; }
    }
    mt[0] = 0x80000000;
  }
  _int32() {
    const mt = this.mt;
    if (this.i >= 624) {
      for (let k = 0; k < 624; k++) {
        const y = (mt[k] & 0x80000000) | (mt[(k + 1) % 624] & 0x7fffffff);
        mt[k] = mt[(k + 397) % 624] ^ (y >>> 1) ^ (y & 1 ? 0x9908b0df : 0);
      }
      this.i = 0;
    }
    let y = mt[this.i++];
    y ^= y >>> 11; y ^= (y << 7) & 0x9d2c5680; y ^= (y << 15) & 0xefc60000; y ^= y >>> 18;
    return y >>> 0;
  }
  random() { const a = this._int32() >>> 5, b = this._int32() >>> 6; return (a * 67108864 + b) / 9007199254740992; }
  uniform(a, b) { return a + (b - a) * this.random(); }
  gauss(mu = 0, sigma = 1) {
    let z = this.gaussNext; this.gaussNext = null;
    if (z === null) {
      const x2pi = this.random() * 2 * Math.PI, g2rad = Math.sqrt(-2 * Math.log(1 - this.random()));
      z = Math.cos(x2pi) * g2rad; this.gaussNext = Math.sin(x2pi) * g2rad;
    }
    return mu + z * sigma;
  }
}

/** Centripetal Catmull-Rom through pts (V), densely sampled — same as the Python kit. */
export function catmullRom(pts, samples = 24) {
  if (pts.length < 2) return pts.map((p) => p.clone());
  const P = [pts[0].add(pts[0].sub(pts[1])), ...pts, pts[pts.length - 1].add(pts[pts.length - 1].sub(pts[pts.length - 2]))];
  const out = [pts[0].clone()];
  const tj = (ti, a, b) => ti + Math.max(b.sub(a).length, 1e-6) ** 0.5;
  for (let i = 1; i < P.length - 2; i++) {
    const p0 = P[i - 1], p1 = P[i], p2 = P[i + 1], p3 = P[i + 2];
    const t0 = 0, t1 = tj(t0, p0, p1), t2 = tj(t1, p1, p2), t3 = tj(t2, p2, p3);
    for (let k = 1; k <= samples; k++) {
      const t = t1 + (t2 - t1) * k / samples;
      const a1 = p0.mul((t1 - t) / (t1 - t0)).add(p1.mul((t - t0) / (t1 - t0)));
      const a2 = p1.mul((t2 - t) / (t2 - t1)).add(p2.mul((t - t1) / (t2 - t1)));
      const a3 = p2.mul((t3 - t) / (t3 - t2)).add(p3.mul((t - t2) / (t3 - t2)));
      const b1 = a1.mul((t2 - t) / (t2 - t0)).add(a2.mul((t - t0) / (t2 - t0)));
      const b2 = a2.mul((t3 - t) / (t3 - t1)).add(a3.mul((t - t1) / (t3 - t1)));
      out.push(b1.mul((t2 - t) / (t2 - t1)).add(b2.mul((t - t1) / (t2 - t1))));
    }
  }
  return out;
}
