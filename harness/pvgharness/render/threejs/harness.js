// Runs inside headless Chromium (loaded by runner.mjs). Builds the scene from /code/main.js,
// bakes it, exports the trace, and renders frames on request.
import * as THREE from 'three';
import * as pk from 'pvgkit';
import { resetWorld } from '/kit/core.js';
import { exportTrace } from '/kit/probe.js';
import { LabelPass } from '/labels.js';
import { CHANNEL_KIND, bindingValue, materialBinder, states, worldBinder } from '/worldstate.js';

let renderer = null, scale = 1.0, labels = null, labelInstances = null, worldFns = [];

/** Label ids for the proxy channels: one instance per top-level object under W.root (registered props,
 *  actors, swarms, raw objects), in scene order; semantic = its pvg_semantic (host maps to CWM classes). */
function setupLabels(W, rx, ry) {
  labels = new LabelPass(renderer, rx, ry);
  labelInstances = {};
  let id = 0;
  for (const top of W.root.children) {
    if (top.isCamera || top.isLight) continue;
    let sem = top.userData.pvg_semantic || null, meshes = [];
    top.traverse((o) => {
      if (o.isMesh) { meshes.push(o); sem ??= o.userData.pvg_semantic || null; }
    });
    if (!meshes.length) continue;
    id += 1;
    for (const m of meshes) labels.add(m, id);
    labelInstances[id] = { name: top.name || `object${id}`, semantic: sem || 'void_unknown' };
  }
}

/** World-state bindings of a main.js scene: transform + material channels become pk.animate callbacks on the
 *  target (so the probe / trace sees the transforms), world channels act on the harness lights (setupLook). */
function bindWorldState(W, ws) {
  const byId = states(ws);
  const find = (target) => {
    const [name, child] = target.split('.');
    let o = W.props[name] || (W.actors[name] && W.actors[name].root) || W.root.getObjectByName(name);
    if (o && child) o = o.getObjectByName(child);
    if (!o) throw new Error(`world-state binding: no object named '${target}' under W.root (build and name it exactly so)`);
    return o;
  };
  const groups = new Map();
  for (const b of ws.bindings || []) {
    if (CHANNEL_KIND[b.channel] !== 'transform' && CHANNEL_KIND[b.channel] !== 'page') continue;
    const o = find(b.target);
    if (!groups.has(o)) groups.set(o, []);
    groups.get(o).push(b);
  }
  for (const [o, bs] of groups) {
    const tr = bs.filter((b) => CHANNEL_KIND[b.channel] === 'transform');
    if (tr.length) {
      // rest state = as built; if another animator re-sets the transform each frame, that becomes the rest
      const rest = { p: o.position.clone(), s: o.scale.clone(), v: o.visible };
      let wrote = null;
      pk.animate(o, (t) => {
        if (wrote && (!o.position.equals(wrote.p) || !o.scale.equals(wrote.s))) {
          rest.p.copy(o.position); rest.s.copy(o.scale);
        }
        const p = rest.p.clone(), sc = rest.s.clone();
        let vis = rest.v;
        for (const b of tr) {
          const v = bindingValue(ws, b, t, byId), ch = b.channel;
          if (ch.startsWith('pos_')) p.setComponent('xyz'.indexOf(ch.at(-1)), p.getComponent('xyz'.indexOf(ch.at(-1))) + v);
          else if (ch === 'scale') sc.multiplyScalar(v);
          else if (ch.startsWith('scale_')) sc.setComponent('xyz'.indexOf(ch.at(-1)), sc.getComponent('xyz'.indexOf(ch.at(-1))) * v);
          else if (ch === 'visible') vis = v >= 0.5;
        }
        o.position.copy(p); o.scale.copy(sc); o.visible = vis;
        wrote = { p: p.clone(), s: sc.clone() };
      });
    }
    for (const b of bs.filter((x) => CHANNEL_KIND[x.channel] === 'page')) {
      const meshes = [];
      o.traverse((m) => { if (m.isMesh && m.material) meshes.push(m); });
      if (!meshes.length) throw new Error(`world-state binding ${b.id}: '${b.target}' has no mesh to recolour`);
      if (meshes.some((m) => !m.material.emissive && b.channel === 'emissive')) throw new Error(`world-state binding ${b.id}: material has no emissive`);
      const fn = materialBinder(ws, b, meshes);
      pk.animate((t) => fn(t));
    }
  }
}

function setupLook(W) {
  const bg = new THREE.Color().setRGB(...W.background, THREE.SRGBColorSpace);
  W.scene.background = bg;
  const hemi = new THREE.HemisphereLight(0xffffff, 0x3a3a40, 1.05);
  hemi.position.set(0, 0, 1);                 // in the Z-up root: sky = +Z
  W.root.add(hemi);
  W.look = { hemi };
  const sun = new THREE.DirectionalLight(0xffffff, 1.35);
  W.look.sun = sun;
  sun.position.set(0.35, -0.45, 0.82);        // same light direction as the Blender workbench look
  W.root.add(sun);
  W.root.add(sun.target);
  const fill = new THREE.DirectionalLight(0xffffff, 0.25);
  fill.position.set(-0.6, 0.5, 0.3);
  W.root.add(fill);
  W.root.add(fill.target);
}

/** Build + bake. dry=true: trace only (no renderer, no per-agent swarm data). */
window.pvgBuild = async ({ mode = 'preview', dry = false, channels = ['shaded'], world_state = null }) => {
  const timing = {}, t0 = performance.now();
  let stage = 'setup';
  const mark = (s) => { timing[stage] = (performance.now() - t0) / 1000; stage = s; };
  try {
    resetWorld();
    pk.world().worldState = world_state;      // pk.state(id) reads it
    mark('scene_code');
    await import('/code/main.js');
    mark('bake');
    const W = pk.world();
    if (world_state) bindWorldState(W, world_state);
    if (!Object.keys(W.cameras).length) throw new Error('scene defines no camera (use pk.camera(...))');
    W.finalize(!dry);
    scale = mode === 'preview' ? 0.5 : 1.0;
    mark('probe');
    const trace = exportTrace(scale);
    if (!dry) {
      mark('renderer');
      setupLook(W);
      const [rx, ry] = trace.meta.resolution;
      renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true, powerPreference: 'high-performance' });
      // no supersampling: see dsl.js — ctx.drawImage(renderer.domElement) reads a stale part of the buffer.
      renderer.setSize(rx, ry, false);
      renderer.outputColorSpace = THREE.SRGBColorSpace;
      document.body.appendChild(renderer.domElement);
      if (channels.includes('labels')) setupLabels(W, rx, ry);
      worldFns = (world_state?.bindings || []).filter((b) => CHANNEL_KIND[b.channel] === 'world').map((b) => worldBinder(
        world_state, b, { sun: W.look.sun, scene: W.scene, env: (v) => { W.look.hemi.intensity = v; } }));
    }
    mark('done');
    const gl = renderer ? renderer.getContext() : null;
    const ext = gl && gl.getExtension('WEBGL_debug_renderer_info');
    // frame_size: the size every shaded frame must come back at (see dsl.js) — the canvas we asked for,
    // which is the trace resolution scaled by `scale` (preview = half), not meta.resolution.
    return { ok: true, timing, trace: JSON.stringify(trace), label_instances: labelInstances,
      frame_size: renderer ? [renderer.domElement.width, renderer.domElement.height] : null,
      gl: gl ? (ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER)) : null };
  } catch (e) {
    return { ok: false, stage, timing, error: `${e.name}: ${e.message}`, traceback: String(e.stack || e) };
  }
};

/** Render frames [[camera, f], …] → [{png: data URL | null, lab: deflated base64 | null}]. */
window.pvgRender = async (jobs, { shaded = true, labels: wantLabels = false } = {}) => {
  const W = pk.world(), out = [];
  for (const [cam, f] of jobs) {
    W.setFrame(f);
    for (const fn of worldFns) fn(f / W.fps);
    const item = { png: null, lab: null };
    if (shaded) {
      renderer.render(W.scene, W.cameras[cam].obj);
      item.png = renderer.domElement.toDataURL('image/png');
    }
    if (wantLabels && labels) item.lab = await labels.render(W.scene, W.cameras[cam].obj);
    out.push(item);
  }
  return out;
};
