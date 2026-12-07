// CWM proxy DSL replay (loaded by dsl.html from runner.mjs --dsl). The host baked the scene with
// proxy_scene.world.bake (dsl_bake.py): every drawn mesh is an object with a per-frame world matrix, so the
// page only builds the meshes from bmesh-exact unit templates (/prims.json), sets matrices per frame and
// renders shaded + label passes. Coordinates: data is Z-up (CWM/Blender); everything hangs under a
// root group rotated -90° about X so three.js renders Y-up — the same trick as the pvgkit World.
import * as THREE from 'three';
import { LabelPass, OrientPass } from '/labels.js';
import { buildGeometry } from '/geom.js';
import { GTAOPass } from 'three/addons/postprocessing/GTAOPass.js';
import { CHANNEL_KIND, materialBinder, worldBinder } from '/worldstate.js';

const S = { meta: null, xf: null, cam: null, objs: [], renderer: null, labels: null, ao: null, wsFns: [] };

// ---- ambient occlusion of the sky/env light (Cycles gets it from path tracing; without it every crevice and
// street canyon receives the full sky). GTAO on our own G-buffer (the renderer uses a logarithmic depth buffer,
// which GTAOPass cannot read), applied to the INDIRECT light only — exactly where three's aoMap would act.
const AO_U = { tSSAO: { value: null }, uSSAORes: { value: new THREE.Vector2(1, 1) }, uSSAOInt: { value: 0 } };
const GBUF = new THREE.ShaderMaterial({
  side: THREE.DoubleSide,
  uniforms: { cameraNear: { value: 0.05 }, cameraFar: { value: 1000 } },
  vertexShader: `varying vec3 vN; varying float vZ;
    void main() { vN = normalize(normalMatrix * normal); vec4 mv = modelViewMatrix * vec4(position, 1.0);
      vZ = mv.z; gl_Position = projectionMatrix * mv; }`,
  fragmentShader: `#include <packing>
    uniform float cameraNear; uniform float cameraFar; varying vec3 vN; varying float vZ;
    void main() { vec3 n = normalize(vN) * (gl_FrontFacing ? 1.0 : -1.0);
      gl_FragColor = vec4(n * 0.5 + 0.5, viewZToPerspectiveDepth(vZ, cameraNear, cameraFar)); }`,
});

// ---- sky visibility (world space): the uniform world colour is an area light over the whole upper hemisphere, so
// in Cycles every surface in a street canyon / under a deck loses most of it. N orthographic depth maps of the
// STATIC geometry from N sky directions (built once, atlas texture); per fragment the cosine-weighted fraction of
// those directions that reach the sky scales the indirect (image-based) light. Dynamic objects receive it but do
// not cast it (they are small); the sun keeps its own shadow map.
const SKY_U = { tSky: { value: null }, uSkyM: { value: [] }, uSkyD: { value: [] }, uSkyInt: { value: 0 },
  uSkyGrid: { value: new THREE.Vector3(1, 1, 1) }, uSkyBias: { value: new THREE.Vector2(0.05, 0.002) } };
let SKY_N = 0;
const SKY_DEPTH = new THREE.ShaderMaterial({
  side: THREE.DoubleSide,
  vertexShader: 'void main() { gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
  fragmentShader: 'void main() { gl_FragColor = vec4(gl_FragCoord.z, 0.0, 0.0, 1.0); }',
});

function skyDirections(n, minElev) {
  // area-uniform points on the spherical cap above minElev (golden-angle spiral), Z-up -> three Y-up
  const out = [], zmin = Math.sin(minElev);
  for (let i = 0; i < n; i++) {
    const z = 1 - (i + 0.5) / n * (1 - zmin), r = Math.sqrt(1 - z * z), a = i * 2.399963229728653;
    out.push(new THREE.Vector3(r * Math.cos(a), z, -r * Math.sin(a)));
  }
  return out;
}

function setupSky(r, scene, statics, L) {
  const n = SKY_N = L.sky_dirs ?? 24, res = L.sky_res ?? 1024, cols = Math.ceil(Math.sqrt(n)), rows = Math.ceil(n / cols);
  const box = new THREE.Box3();
  for (const m of statics) if (m.visible) box.expandByObject(m);
  if (box.isEmpty()) { SKY_N = 0; return; }
  const sph = box.getBoundingSphere(new THREE.Sphere()), R = Math.min(sph.radius, L.sky_radius ?? 400);
  const rt = new THREE.WebGLRenderTarget(cols * res, rows * res, { type: THREE.FloatType, format: THREE.RedFormat,
    minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter, depthBuffer: true });
  const keep = [];
  scene.traverse((o) => { if (o.isMesh && o.visible && !statics.has(o)) { keep.push(o); o.visible = false; } });
  const bg = scene.background, env = scene.environment, sm = r.shadowMap.enabled;
  scene.background = null; scene.environment = null; scene.overrideMaterial = SKY_DEPTH; r.shadowMap.enabled = false;
  const bias = new THREE.Matrix4().set(0.5, 0, 0, 0.5, 0, 0.5, 0, 0.5, 0, 0, 0.5, 0.5, 0, 0, 0, 1);
  const dirs = skyDirections(n, (L.sky_min_elev ?? 4) * Math.PI / 180);
  SKY_U.uSkyM.value = []; SKY_U.uSkyD.value = dirs;
  r.setClearColor(0xffffff, 1);
  dirs.forEach((d, i) => {
    const cam = new THREE.OrthographicCamera(-R, R, R, -R, 0.0, 2 * R);
    cam.up.set(...(Math.abs(d.y) > 0.99 ? [0, 0, 1] : [0, 1, 0]));
    cam.position.copy(sph.center).addScaledVector(d, R);
    cam.lookAt(sph.center);
    cam.updateMatrixWorld(true);
    const col = i % cols, row = Math.floor(i / cols);
    rt.viewport.set(col * res, row * res, res, res); rt.scissor.set(col * res, row * res, res, res); rt.scissorTest = true;
    r.setRenderTarget(rt);
    r.clear(true, true, false);
    r.render(scene, cam);
    SKY_U.uSkyM.value.push(new THREE.Matrix4().multiplyMatrices(bias, cam.projectionMatrix).multiply(cam.matrixWorldInverse));
  });
  rt.scissorTest = false; rt.viewport.set(0, 0, cols * res, rows * res);
  r.setRenderTarget(null);
  r.setClearColor(0x000000, 0);
  scene.overrideMaterial = null; scene.background = bg; scene.environment = env; r.shadowMap.enabled = sm;
  for (const o of keep) o.visible = true;
  SKY_U.tSky.value = rt.texture;
  SKY_U.uSkyGrid.value.set(cols, rows, res);
  const texel = 2 * R / res;
  SKY_U.uSkyBias.value.set(1.5 * texel, 1.5 * texel / (2 * R));     // normal offset (m), depth eps (0..1)
  SKY_U.uSkyInt.value = L.sky_ao;
  S.sky = { rt, R, n, res };
}

function patchAO(mat) {
  mat.onBeforeCompile = (sh) => {
    Object.assign(sh.uniforms, AO_U, SKY_U);
    const N = Math.max(SKY_N, 1);
    sh.vertexShader = sh.vertexShader
      .replace('void main() {', 'varying vec3 vPvgW;\nvoid main() {')
      .replace('#include <project_vertex>', '#include <project_vertex>\n  vPvgW = (modelMatrix * vec4(transformed, 1.0)).xyz;');
    sh.fragmentShader = sh.fragmentShader
      .replace('void main() {', `uniform sampler2D tSSAO; uniform vec2 uSSAORes; uniform float uSSAOInt;
        uniform sampler2D tSky; uniform mat4 uSkyM[${N}]; uniform vec3 uSkyD[${N}]; uniform float uSkyInt;
        uniform vec3 uSkyGrid; uniform vec2 uSkyBias; varying vec3 vPvgW;
        float pvgSky(vec3 nW) {
          float num = 0.0, den = 0.0;
          for (int i = 0; i < ${SKY_N}; i++) {
            float w = max(dot(nW, uSkyD[i]), 0.0);
            if (w <= 0.0) continue;
            vec4 p = uSkyM[i] * vec4(vPvgW + nW * uSkyBias.x, 1.0);
            float v = 1.0;
            if (p.x > 0.0 && p.x < 1.0 && p.y > 0.0 && p.y < 1.0) {
              vec2 tile = vec2(mod(float(i), uSkyGrid.x), floor(float(i) / uSkyGrid.x));
              vec2 uv = (tile + clamp(p.xy, 0.5 / uSkyGrid.z, 1.0 - 0.5 / uSkyGrid.z)) / uSkyGrid.xy;
              v = p.z <= texture2D(tSky, uv).r + uSkyBias.y ? 1.0 : 0.0;
            }
            num += w * v; den += w;
          }
          return den > 0.0 ? num / den : 1.0;
        }
        void main() {`)
      .replace('#include <aomap_fragment>', `{
        float ambientOcclusion = mix(1.0, texture2D(tSSAO, gl_FragCoord.xy / uSSAORes).r, uSSAOInt);
        #if ${SKY_N} > 0
          ambientOcclusion *= mix(1.0, pvgSky(normalize(inverseTransformDirection(geometryNormal, viewMatrix))), uSkyInt);
        #endif
        reflectedLight.indirectDiffuse *= ambientOcclusion;
        #if defined( USE_ENVMAP ) && defined( STANDARD )
          float dotNV = saturate( dot( geometryNormal, geometryViewDir ) );
          reflectedLight.indirectSpecular *= computeSpecularOcclusion( dotNV, ambientOcclusion, material.roughness );
        #endif
      }`);
  };
  mat.customProgramCacheKey = () => `pvg_ind_${SKY_N}`;
}

function setupAO(r, scene, camera, w, h, L) {
  const gb = new THREE.WebGLRenderTarget(w, h, { type: THREE.FloatType, minFilter: THREE.NearestFilter,
    magFilter: THREE.NearestFilter, depthBuffer: true });
  const ao = new GTAOPass(scene, camera, w, h);
  ao.setGBuffer(gb.texture, gb.texture);              // depth in .w, view normal in .rgb
  ao.output = GTAOPass.OUTPUT.Off;
  ao.updateGtaoMaterial({ radius: L.ao_radius ?? 2.0, distanceExponent: 1, thickness: L.ao_thickness ?? 1.5,
    distanceFallOff: 1, scale: 1, samples: 16, screenSpaceRadius: false });
  ao.updatePdMaterial({ lumaPhi: 10, depthPhi: 2, normalPhi: 3, radius: 8, rings: 2, samples: 16 });
  AO_U.tSSAO.value = ao.gtaoMap;
  AO_U.uSSAORes.value.set(w, h);
  AO_U.uSSAOInt.value = L.ao;
  S.ao = { pass: ao, gb };
}

function renderAO(r, scene, camera) {
  const { pass, gb } = S.ao;
  GBUF.uniforms.cameraNear.value = camera.near; GBUF.uniforms.cameraFar.value = camera.far;
  const bg = scene.background, prevRT = r.getRenderTarget(), sm = r.shadowMap.autoUpdate;
  scene.background = null; scene.overrideMaterial = GBUF; r.shadowMap.autoUpdate = false;
  r.setRenderTarget(gb);
  r.setClearColor(0x7f7fff, 1.0);                     // depth (w) = 1 = nothing
  r.clear(true, true, true);
  r.render(scene, camera);
  scene.overrideMaterial = null; scene.background = bg; r.shadowMap.autoUpdate = sm;
  r.setClearColor(0x000000, 0);
  pass.render(r, null, null);
  r.setRenderTarget(prevRT);                          // GTAOPass leaves its own target bound
}

async function getJSON(u) { const r = await fetch(u); if (!r.ok) throw new Error(`${u}: ${r.status}`); return r.json(); }
async function getF32(u) { const r = await fetch(u); if (!r.ok) throw new Error(`${u}: ${r.status}`); return new Float32Array(await r.arrayBuffer()); }

function setRowMajor34(m, a, o = 0) {
  m.set(a[o], a[o + 1], a[o + 2], a[o + 3], a[o + 4], a[o + 5], a[o + 6], a[o + 7],
    a[o + 8], a[o + 9], a[o + 10], a[o + 11], 0, 0, 0, 1);
}

/** Z-up vector -> three.js world (Y-up): (x, y, z) -> (x, z, -y). */
const zup = (v) => new THREE.Vector3(v[0], v[2], -v[1]);

function envScene(sky, ground) {
  // uniform world colour above the horizon, ground bounce below (Cycles gets this from GI off the ground)
  const s = new THREE.Scene();
  const m = new THREE.ShaderMaterial({
    side: THREE.BackSide, depthWrite: false,
    uniforms: { uSky: { value: new THREE.Color().setRGB(...sky) }, uGround: { value: new THREE.Color().setRGB(...ground) } },
    vertexShader: 'varying vec3 vD; void main(){ vD = normalize(position); gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
    fragmentShader: 'uniform vec3 uSky; uniform vec3 uGround; varying vec3 vD; void main(){ float u = smoothstep(-0.02, 0.02, vD.y); gl_FragColor = vec4(mix(uGround, uSky, u), 1.0); }',
  });
  s.add(new THREE.Mesh(new THREE.SphereGeometry(10, 64, 32), m));
  return s;
}

window.pvgBuild = async ({ mode = 'preview', channels = ['shaded'], opts = {}, world_state = null }) => {
  const timing = {}, t0 = performance.now();
  let stage = 'load';
  const mark = (s) => { timing[stage] = (performance.now() - t0) / 1000; stage = s; };
  try {
    const [meta, prims, xf, cam] = await Promise.all([getJSON('/data/meta.json'), getJSON('/prims.json'),
      getF32('/data/xf.bin'), getF32('/data/cam.bin')]);
    Object.assign(S, { meta, xf, cam });
    mark('scene');
    const L = meta.look, lights = meta.lights;
    const scene = new THREE.Scene();
    const root = new THREE.Group();
    root.rotation.x = -Math.PI / 2;
    root.updateMatrixWorld(true);
    scene.add(root);
    scene.background = new THREE.Color().setRGB(...L.background);          // linear (Blender world colour)
    const geos = meta.recipes.map((r) => buildGeometry(r, prims));
    const mats = new Map();
    const matFor = (lin) => {
      const k = lin.join(',');
      if (!mats.has(k)) {
        mats.set(k, new THREE.MeshStandardMaterial({
          color: new THREE.Color().setRGB(lin[0], lin[1], lin[2]), roughness: L.roughness ?? 0.8, metalness: 0.0,
          side: THREE.DoubleSide,
        }));
        patchAO(mats.get(k));
      }
      return mats.get(k);
    };
    S.objs = meta.objects.map((o) => {
      const m = new THREE.Mesh(geos[o.geo], matFor(o.color.linear));
      m.matrixAutoUpdate = false;
      m.castShadow = m.receiveShadow = lights.shadows !== false;
      m.userData.inst = o.inst;
      if (o.dyn < 0) { setRowMajor34(m.matrix, o.m); m.visible = o.vis; }
      root.add(m);
      return m;
    });
    const [rx, ry] = meta.resolution;
    const camera = new THREE.PerspectiveCamera(40, rx / ry, meta.clip[0], meta.clip[1]);
    camera.matrixAutoUpdate = false;
    root.add(camera);
    S.scene = scene; S.root = root; S.camera = camera;
    if (channels.length) {
      mark('renderer');
      // no supersampling: the 2x frame used to be downsampled with ctx.drawImage(renderer.domElement), which
      // reads a stale (and nondeterministic) part of the drawing buffer in headless Chromium — the delivered
      // final frames came out as a 2x crop of a quarter of the image. MSAA (`antialias`) is the AA we keep.
      const r = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true, powerPreference: 'high-performance',
        logarithmicDepthBuffer: true });
      r.setSize(rx, ry, false);
      r.outputColorSpace = THREE.SRGBColorSpace;
      r.toneMapping = L.tonemap === 'agx' ? THREE.AgXToneMapping : THREE.NoToneMapping;
      r.shadowMap.enabled = lights.shadows !== false;
      r.shadowMap.type = THREE.PCFShadowMap;            // (PCFSoft was removed in r18x)
      document.body.appendChild(r.domElement);
      S.renderer = r;
      const pm = new THREE.PMREMGenerator(r);
      scene.environment = pm.fromScene(envScene(L.background, L.ground_bounce || L.background), 0, 0.1, 100).texture;
      pm.dispose();
      scene.environmentIntensity = L.env_intensity ?? 1.0;
      const sun = new THREE.DirectionalLight(new THREE.Color().setRGB(...(lights.sun.color || [1, 1, 1])), lights.sun.strength);
      sun.castShadow = lights.shadows !== false;
      const sm = opts.shadow_map || 4096;
      sun.shadow.mapSize.set(sm, sm);
      sun.shadow.bias = opts.shadow_bias ?? -0.0004;
      sun.shadow.normalBias = opts.shadow_normal_bias ?? 0.03;
      scene.add(sun); scene.add(sun.target);
      S.sun = sun;
      S.sunDir = zup(lights.sun.direction_to_sun).normalize();
      S.shadowDist = opts.shadow_distance || 60;
      if ((L.ao ?? 0) > 0) setupAO(r, scene, camera, rx, ry, L);
      if ((L.sky_ao ?? 0) > 0) {
        root.updateMatrixWorld(true);
        setupSky(r, scene, new Set(S.objs.filter((m, i) => meta.objects[i].dyn < 0)), L);
      }
      if (channels.includes('orient')) {
        S.orient = new OrientPass(r, rx, ry, opts.orient_chirality ?? 0.12,
          opts.orient_chirality_mode === 'opponent' ? 0 : 1);
        S.objs.forEach((m, i) => S.orient.add(m, meta.objects[i].orient || 0, meta.objects[i].person || 0,
          meta.objects[i].side || 0));
      }
      if (channels.includes('labels')) {
        S.labels = new LabelPass(r, rx, ry, { depthMode: opts.depth_mode || 'planar' });
        for (const m of S.objs) S.labels.add(m, m.userData.inst);
      }
      // world-state bindings applied in the page (transform channels were baked on the host: worldstate.inject_dsl)
      S.wsFns = [];
      for (const b of (world_state && world_state.bindings) || []) {
        const kind = CHANNEL_KIND[b.channel];
        if (kind === 'world') {
          S.wsFns.push(worldBinder(world_state, b, { sun: S.sun, scene, env: (v) => { scene.environmentIntensity = v; } }));
        } else if (kind === 'page') {
          const [ent, part] = b.target.split('.');
          const meshes = S.objs.filter((m, i) => meta.objects[i].ent === ent && (!part || meta.objects[i].name === part));
          if (!meshes.length) throw new Error(`world-state binding ${b.id}: no mesh for target '${b.target}'`);
          S.wsFns.push(materialBinder(world_state, b, meshes, patchAO));
        }
      }
    }
    mark('done');
    const gl = S.renderer ? S.renderer.getContext() : null;
    // what the runner must expect from every shaded frame: the size we asked the canvas for. Chromium can
    // back it smaller (GPU memory pressure) and toDataURL then returns that smaller image, so this is what
    // the runner compares the PNGs against — NOT the resolution in the trace.
    return { ok: true, timing, nframes: meta.nframes, objects: S.objs.length,
      frame_size: S.renderer ? [S.renderer.domElement.width, S.renderer.domElement.height] : null,
      gl: gl ? gl.getParameter(gl.RENDERER) : null };
  } catch (e) {
    return { ok: false, stage, timing, error: `${e.name}: ${e.message}`, traceback: String(e.stack || e) };
  }
};

const _m = new THREE.Matrix4();
function setFrame(f) {
  const { meta, xf, cam } = S, nd = meta.ndyn;
  for (let i = 0; i < S.objs.length; i++) {
    const o = meta.objects[i];
    if (o.dyn < 0) continue;
    const k = (f * nd + o.dyn) * 13, m = S.objs[i];
    setRowMajor34(m.matrix, xf, k);
    m.visible = xf[k + 12] > 0.5;
  }
  const c = S.camera, [rx, ry] = meta.resolution;
  c.matrix.fromArray(cam, f * 17);
  const lens = cam[f * 17 + 16];
  // Blender sensor_fit AUTO: the 36 mm sensor spans the LONGER image side (portrait: vertical)
  const half = meta.sensor_width / 2 / lens;
  c.fov = 2 * Math.atan(rx >= ry ? half * ry / rx : half) * 180 / Math.PI;
  c.updateProjectionMatrix();
  S.root.updateMatrixWorld(true);
  for (const fn of S.wsFns) fn(f / meta.fps);
  if (S.sun) fitShadow();
}

/** Fit the sun's orthographic shadow camera to the view frustum (up to shadowDist), texel-snapped. */
const _corners = Array.from({ length: 8 }, () => new THREE.Vector3());
function fitShadow() {
  const c = S.camera, sun = S.sun, d = S.sunDir;
  const far = Math.min(S.shadowDist, c.far), near = c.near;
  const ty = Math.tan(THREE.MathUtils.degToRad(c.fov) / 2), tx = ty * c.aspect;
  let k = 0;
  for (const z of [near, far]) for (const sx of [-1, 1]) for (const sy of [-1, 1]) {
    _corners[k++].set(sx * tx * z, sy * ty * z, -z).applyMatrix4(c.matrixWorld);
  }
  const up = Math.abs(d.y) > 0.99 ? new THREE.Vector3(0, 0, 1) : new THREE.Vector3(0, 1, 0);
  const lv = new THREE.Matrix4().lookAt(new THREE.Vector3(0, 0, 0), d.clone().negate(), up);   // light basis
  const inv = lv.clone().invert();
  const lo = new THREE.Vector3(Infinity, Infinity, Infinity), hi = new THREE.Vector3(-Infinity, -Infinity, -Infinity);
  for (const p of _corners) { const q = p.clone().applyMatrix4(inv); lo.min(q); hi.max(q); }
  const size = Math.max(hi.x - lo.x, hi.y - lo.y) * 1.02;
  const texel = size / sun.shadow.mapSize.x;
  const cx = Math.floor((lo.x + hi.x) / 2 / texel) * texel, cy = Math.floor((lo.y + hi.y) / 2 / texel) * texel;
  const back = 250;                                          // casters up to 250 m toward the sun
  const center = new THREE.Vector3(cx, cy, hi.z).applyMatrix4(lv);
  sun.position.copy(center).addScaledVector(d, back);
  sun.target.position.copy(center);
  const sc = sun.shadow.camera;
  sc.up.copy(up);                                            // same basis as lv (DirectionalLightShadow lookAt)
  sc.left = -size / 2; sc.right = size / 2; sc.bottom = -size / 2; sc.top = size / 2;
  sc.near = 0.1; sc.far = back + (hi.z - lo.z) + 1;
  sc.updateProjectionMatrix();
  sun.updateMatrixWorld(); sun.target.updateMatrixWorld();
}

/** jobs: [[key, frame], …] -> [{png, lab}] (png: data URL or null; lab: deflated base64 or null). */
window.pvgRender = async (jobs, { shaded = true, labels = false, orient = false } = {}) => {
  const r = S.renderer, out = [];
  for (const [, f] of jobs) {
    setFrame(f);
    const item = { png: null, lab: null };
    if (shaded) {
      if (S.ao) renderAO(r, S.scene, S.camera);
      r.render(S.scene, S.camera);
      item.png = r.domElement.toDataURL('image/png');
    }
    if (labels && S.labels) item.lab = await S.labels.render(S.scene, S.camera);
    if (orient && S.orient) item.ori = await S.orient.render(S.scene, S.camera);
    out.push(item);
  }
  return out;
};

/** Probe the evaluated three.js state (for tests / reports): per frame, camera matrix (Z-up, row-major)
 *  and the world matrix of the listed object indices (Z-up, row-major 3x4) + visibility. */
window.pvgProbe = (frames, objIdx) => {
  objIdx ??= S.objs.map((_, i) => i);
  const inv = new THREE.Matrix4().copy(S.root.matrixWorld).invert(), m = new THREE.Matrix4();
  return frames.map((f) => {
    setFrame(f);
    const rows = (mm) => { const e = mm.elements; return [0, 1, 2, 3].map((i) => [0, 1, 2, 3].map((j) => e[j * 4 + i])); };
    return {
      frame: f, lens: S.cam[f * 17 + 16],
      camera: rows(m.multiplyMatrices(inv, S.camera.matrixWorld)),
      objects: objIdx.map((i) => ({ i, vis: S.objs[i].visible, m: rows(m.multiplyMatrices(inv, S.objs[i].matrixWorld)).slice(0, 3) })),
    };
  });
};
