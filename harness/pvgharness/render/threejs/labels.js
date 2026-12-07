// Label pass (instance id + depth) for the proxy channels, shared by harness.js (pvgkit main.js scenes)
// and dsl.js (CWM DSL replay). Mirrors the Cycles passes CWM post-processes (cwm/post.py):
//   IndexOB  -> instance id per pixel (0 = nothing / sky)
//   Z        -> camera-space depth along the view axis (planar z, like Cycles' Z pass for perspective
//               cameras), or the Euclidean distance when depthMode = 'euclid'
// One sample per pixel (no MSAA), no tone mapping, no colour management: a float RGBA target
// written by a tiny ShaderMaterial (R = id, G = depth), read back with readRenderTargetPixels.
// Encoded per frame as two uint16 planes (instance, log-depth D*65535 with sky = 65535) and deflated
// in the page, so the host only has to inflate and finish the cwm/post.py encoding.
import * as THREE from 'three';

export const DEPTH_NEAR = 0.1, DEPTH_FAR = 200.0;           // proxy_scene/world.py
const LN_NEAR = Math.log(DEPTH_NEAR), LN_SPAN = Math.log(DEPTH_FAR) - Math.log(DEPTH_NEAR);

const VERT = /* glsl */`
#include <common>
#include <logdepthbuf_pars_vertex>
varying vec3 vView;
void main() {
  #include <begin_vertex>
  #include <project_vertex>
  #include <logdepthbuf_vertex>
  vView = mvPosition.xyz;
}`;
const FRAG = /* glsl */`
#include <logdepthbuf_pars_fragment>
uniform float uId;
uniform float uEuclid;
varying vec3 vView;
void main() {
  #include <logdepthbuf_fragment>
  float d = uEuclid > 0.5 ? length(vView) : -vView.z;
  gl_FragColor = vec4(uId, d, 0.0, 1.0);
}`;

export class LabelPass {
  /** renderer: the shared WebGLRenderer; w, h: label resolution (= render resolution). */
  constructor(renderer, w, h, { depthMode = 'planar' } = {}) {
    this.renderer = renderer;
    this.w = w; this.h = h;
    this.euclid = depthMode === 'euclid' ? 1 : 0;
    this.rt = new THREE.WebGLRenderTarget(w, h, {
      type: THREE.FloatType, format: THREE.RGBAFormat, samples: 0, depthBuffer: true,
      minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter, colorSpace: THREE.NoColorSpace,
    });
    this.buf = new Float32Array(w * h * 4);
    this.mats = new Map();
    this.targets = [];          // [Object3D, instance id]
  }

  material(id) {
    if (!this.mats.has(id)) {
      this.mats.set(id, new THREE.ShaderMaterial({
        vertexShader: VERT, fragmentShader: FRAG, side: THREE.DoubleSide,
        uniforms: { uId: { value: id }, uEuclid: { value: this.euclid } },
      }));
    }
    return this.mats.get(id);
  }

  /** Register a mesh (Mesh / InstancedMesh) to be drawn with instance id `id` (>= 1). */
  add(mesh, id) {
    mesh.userData.pvgLabelMat = this.material(id);
    this.targets.push(mesh);
  }

  /** Render the label pass of `scene` from `camera`; returns deflated base64 of
   *  Uint16[2][h][w] (row 0 = TOP): instance plane, then log-depth plane. */
  async render(scene, camera) {
    const r = this.renderer;
    const keep = [], hidden = [];
    scene.traverse((o) => {
      if (o.userData.pvgLabelMat) { keep.push([o, o.material]); o.material = o.userData.pvgLabelMat; }
      else if ((o.isMesh || o.isLine || o.isPoints || o.isSprite) && o.visible) { hidden.push(o); o.visible = false; }
    });
    const bg = scene.background, env = scene.environment, prevRT = r.getRenderTarget();
    const prevClear = r.getClearColor(new THREE.Color()), prevAlpha = r.getClearAlpha();
    const shadow = r.shadowMap.enabled;
    scene.background = null; scene.environment = null;
    r.shadowMap.enabled = false;
    r.setRenderTarget(this.rt);
    r.setClearColor(0x000000, 0);
    r.clear(true, true, true);
    r.render(scene, camera);
    r.readRenderTargetPixels(this.rt, 0, 0, this.w, this.h, this.buf);
    r.setRenderTarget(prevRT);
    r.setClearColor(prevClear, prevAlpha);
    r.shadowMap.enabled = shadow;
    scene.background = bg; scene.environment = env;
    for (const [o, m] of keep) o.material = m;
    for (const o of hidden) o.visible = true;
    return deflateB64(this.encode());
  }

  encode() {
    const { w, h, buf } = this, n = w * h, out = new Uint16Array(2 * n);
    for (let y = 0; y < h; y++) {
      const src = (h - 1 - y) * w, dst = y * w;          // GL rows are bottom-up
      for (let x = 0; x < w; x++) {
        const k = (src + x) * 4, id = buf[k], d = buf[k + 1];
        out[dst + x] = Math.max(0, Math.min(65535, Math.round(id)));
        if (d > 0 && id > 0.5) {
          const dc = Math.min(Math.max(d, DEPTH_NEAR), DEPTH_FAR);
          out[n + dst + x] = Math.trunc(((Math.log(dc) - LN_NEAR) / LN_SPAN) * 65535);
        } else out[n + dst + x] = 65535;
      }
    }
    return out;
  }
}

export async function deflateB64(u16) {
  const stream = new Blob([u16.buffer]).stream().pipeThrough(new CompressionStream('deflate'));
  const bytes = new Uint8Array(await new Response(stream).arrayBuffer());
  let s = '';
  for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
  return btoa(s);
}

// ----------------------------------------------------------------------------- orient pass (U05)
// Body-orientation channel: torso / head meshes coloured by their OBJECT-SPACE normal (the joint frame of that
// segment: +X front red, +Y left blue, +Z up green, negative axes the complementary colours), limbs neutral
// grey, nose cone flat red, everything else black (still occluding). Single sample, no tone mapping, uint8.
// Several people are told apart by brightness (person k: x (1, 0.825, 0.65)[k % 3]); instance ids say who is who.
//
// CHIRALITY (±Y handedness, the point of the whole channel): a left/right symmetric body seen from the side is
// pixel-identical under a sag flip (+θ vs −θ: same projected point set, the two shoulders merely swap), so the
// axis colours alone are not enough — the LEFT and RIGHT halves of the torso / head carry an extra colour bias:
// left (+Y) is pushed warm (+R, −B), right (−Y) is pushed cool (−R, +B), by ORIENT_CHIRALITY on both channels
// (≥ 60/255 of R−B separation between the two halves of one face). The side comes from the segment name when
// there is one (l_* → +1, r_* → −1) and otherwise from the sign of the OBJECT-SPACE position y, which splits a
// centre-line box / ellipsoid / capsule into a warm half and a cool half whatever face the camera sees.
// Limbs stay neutral grey (L1 spec: "四肢 … 中性灰") — their chirality is carried by the torso they hang from.
const ORIENT_CHIRALITY = 0.12;
const OVERT = /* glsl */`
#include <common>
#include <logdepthbuf_pars_vertex>
varying vec3 vN;
varying vec3 vP;
void main() {
  #include <begin_vertex>
  #include <project_vertex>
  #include <logdepthbuf_vertex>
  vN = normal;
  vP = position;
}`;
const OFRAG = /* glsl */`
#include <logdepthbuf_pars_fragment>
uniform int uMode;
uniform float uTint;
uniform float uSide;      // +1 body left (+Y) / -1 body right (-Y) / 0 centre-line: take it from vP.y
uniform float uChir;      // chirality strength (0 = off, e.g. for the neutral-grey limb bars)
uniform float uChirMode;  // 1: bias orthogonal to the axis colour (Gram-Schmidt) / 0: raw ±(R,-B)
varying vec3 vN;
varying vec3 vP;
void main() {
  #include <logdepthbuf_fragment>
  vec3 c = vec3(0.0);
  float chir = 0.0;
  if (uMode == 1) {
    vec3 n = normalize(vN) * (gl_FrontFacing ? 1.0 : -1.0);
    vec3 p = max(n, 0.0), m = max(-n, 0.0);
    c = p.x * vec3(1, 0, 0) + m.x * vec3(0, 1, 1) + p.y * vec3(0, 0, 1) + m.y * vec3(1, 1, 0)
      + p.z * vec3(0, 1, 0) + m.z * vec3(1, 0, 1);
    c /= max(p.x + p.y + p.z + m.x + m.y + m.z, 1e-6);
    chir = uChir;
  } else if (uMode == 2) c = vec3(0.5);
  else if (uMode == 3) { c = vec3(1.0, 0.0, 0.0); chir = uChir; }
  if (chir > 0.0) {
    float s = abs(uSide) > 0.5 ? uSide : (vP.y >= 0.0 ? 1.0 : -1.0);
    vec3 d = chir * vec3(1.0, 0.0, -1.0);            // warm (+R, -B) / cool (-R, +B)
    if (uChirMode > 0.5) {
      // Push along the axis colour's orthogonal complement instead of straight through it: the raw direction is
      // parallel to the +X/-X axis colour (red / cyan), so on those faces one half would be clipped away
      // entirely. Projecting it out keeps the bias off the axis hue (<= 0.12 hue shift) on every axis.
      vec3 cn = normalize(c + vec3(1e-5));
      d -= dot(d, cn) * cn;
      float L = length(d);
      d = L > 1e-5 ? d * (chir / L) : vec3(0.0);     // restore the magnitude the projection removed
    }
    c = clamp(c + s * d, 0.0, 1.0);
  }
  gl_FragColor = vec4(c * uTint, 1.0);
}`;
export const ORIENT_TINT = [1.0, 0.825, 0.65];
export const ORIENT_CHIR = ORIENT_CHIRALITY;

export class OrientPass {
  /** chirality: bias strength; mode: 1 = bias orthogonal to the axis colour (default), 0 = raw ±(R,-B). */
  constructor(renderer, w, h, chirality = ORIENT_CHIRALITY, mode = 1) {
    this.renderer = renderer; this.w = w; this.h = h; this.chir = chirality; this.mode = mode;
    this.rt = new THREE.WebGLRenderTarget(w, h, { type: THREE.UnsignedByteType, format: THREE.RGBAFormat, samples: 0,
      depthBuffer: true, minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter, colorSpace: THREE.NoColorSpace });
    this.buf = new Uint8Array(w * h * 4);
    this.mats = new Map();
  }

  /** side: +1 body left (+Y) / -1 right (-Y) / 0 centre-line (split by the object-space y of the fragment). */
  material(mode, person, side = 0) {
    const tint = mode === 0 ? 1 : ORIENT_TINT[((person % 3) + 3) % 3];
    const key = `${mode}|${tint}|${side}`;
    if (!this.mats.has(key)) {
      this.mats.set(key, new THREE.ShaderMaterial({ vertexShader: OVERT, fragmentShader: OFRAG, side: THREE.DoubleSide,
        uniforms: { uMode: { value: mode }, uTint: { value: tint }, uSide: { value: side },
          uChir: { value: mode === 2 ? 0 : this.chir }, uChirMode: { value: this.mode } } }));
    }
    return this.mats.get(key);
  }

  add(mesh, mode = 0, person = 0, side = 0) { mesh.userData.pvgOrientMat = this.material(mode, person, side); }

  /** -> deflated base64 of Uint8 [h][w][3] (row 0 = top). */
  async render(scene, camera) {
    const r = this.renderer, keep = [], hidden = [];
    scene.traverse((o) => {
      if (o.userData.pvgOrientMat) { keep.push([o, o.material]); o.material = o.userData.pvgOrientMat; }
      else if ((o.isMesh || o.isLine || o.isPoints || o.isSprite) && o.visible) { hidden.push(o); o.visible = false; }
    });
    const bg = scene.background, env = scene.environment, prevRT = r.getRenderTarget();
    const prevClear = r.getClearColor(new THREE.Color()), prevAlpha = r.getClearAlpha(), shadow = r.shadowMap.enabled;
    const tm = r.toneMapping;
    scene.background = null; scene.environment = null; r.shadowMap.enabled = false; r.toneMapping = THREE.NoToneMapping;
    r.setRenderTarget(this.rt);
    r.setClearColor(0x000000, 1);
    r.clear(true, true, true);
    r.render(scene, camera);
    r.readRenderTargetPixels(this.rt, 0, 0, this.w, this.h, this.buf);
    r.setRenderTarget(prevRT);
    r.setClearColor(prevClear, prevAlpha);
    r.shadowMap.enabled = shadow; r.toneMapping = tm;
    scene.background = bg; scene.environment = env;
    for (const [o, m] of keep) o.material = m;
    for (const o of hidden) o.visible = true;
    const { w, h, buf } = this, out = new Uint8Array(w * h * 3);
    for (let y = 0; y < h; y++) {
      const src = (h - 1 - y) * w * 4, dst = y * w * 3;
      for (let x = 0; x < w; x++) {
        out[dst + 3 * x] = buf[src + 4 * x]; out[dst + 3 * x + 1] = buf[src + 4 * x + 1]; out[dst + 3 * x + 2] = buf[src + 4 * x + 2];
      }
    }
    return deflateB64(out);
  }
}
