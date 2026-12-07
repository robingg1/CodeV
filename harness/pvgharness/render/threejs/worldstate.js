// World state in the page (pvgharness/worldstate.py is the declaration and the host-side twin of these
// formulas). runner.mjs passes shot_code/world_state.json as buildOpts.world_state; both pages (harness.js,
// dsl.js) sample it here and apply the bindings each frame. The HUD is NOT drawn here (host: render/hud.py).
import * as THREE from 'three';

/** Clamped evaluation of keys [[t, v], ...]; hold switches exactly at a key's own time (= ir.model.sample). */
export function sample(st, t) {
  const k = st.keys;
  if (t <= k[0][0]) return +k[0][1];
  if (t >= k[k.length - 1][0]) return +k[k.length - 1][1];
  let i = 1;
  while (!(t < k[i][0])) i++;
  const [ta, va] = k[i - 1], [tb, vb] = k[i];
  const mode = st.interp || 'linear';
  if (mode === 'hold') return +va;
  let w = (t - ta) / (tb - ta);
  if (mode === 'smoothstep') w = w * w * (3 - 2 * w);
  return va * (1 - w) + vb * w;
}

/** Piecewise-linear map [[v, out], ...] (out number or [r,g,b]), clamped. */
export function mapValue(m, v) {
  const lerp = (a, b, w) => (Array.isArray(a) ? a.map((x, j) => x * (1 - w) + b[j] * w) : a * (1 - w) + b * w);
  if (v <= m[0][0]) return lerp(m[0][1], m[0][1], 0);
  if (v >= m[m.length - 1][0]) return lerp(m[m.length - 1][1], m[m.length - 1][1], 0);
  let i = 1;
  while (!(v < m[i][0])) i++;
  const [va, a] = m[i - 1], [vb, b] = m[i];
  return lerp(a, b, vb > va ? (v - va) / (vb - va) : 1);
}

export const CHANNEL_KIND = {
  pos_x: 'transform', pos_y: 'transform', pos_z: 'transform', scale: 'transform', scale_x: 'transform',
  scale_y: 'transform', scale_z: 'transform', visible: 'transform', color: 'page', emissive: 'page',
  sun_strength: 'world', env_intensity: 'world', background: 'world',
};

export function states(ws) { return Object.fromEntries((ws?.states || []).map((s) => [s.id, s])); }

export function bindingValue(ws, b, t, byId = states(ws)) { return mapValue(b.map, sample(byId[b.state], t)); }

/** (id) -> (t) -> value; throws on an unknown id. */
export function stateFn(ws, id) {
  const st = states(ws)[id];
  if (!st) throw new Error(`unknown world state '${id}' (declared: ${Object.keys(states(ws)).join(', ') || 'none'})`);
  return (t) => sample(st, t);
}

const srgb = (c) => new THREE.Color().setRGB(c[0] / 255, c[1] / 255, c[2] / 255, THREE.SRGBColorSpace);

/** Per-mesh material binding (color / emissive): clones the meshes' materials once (patch = optional hook for
 *  the clone, e.g. dsl.js's AO patch) and returns fn(t) that sets them. */
export function materialBinder(ws, b, meshes, patch = null) {
  const byId = states(ws);
  for (const m of meshes) {
    m.material = m.material.clone();
    if (patch) patch(m.material);
  }
  const emiss = b.color || [255, 150, 60];
  return (t) => {
    const v = bindingValue(ws, b, t, byId);
    for (const m of meshes) {
      if (b.channel === 'color') m.material.color.copy(srgb(v));
      else { m.material.emissive.copy(srgb(emiss)); m.material.emissiveIntensity = Math.max(0, v); }
    }
  };
}

/** World-level channels: target = {sun, env: (v) => ..., scene}. */
export function worldBinder(ws, b, look) {
  const byId = states(ws);
  return (t) => {
    const v = bindingValue(ws, b, t, byId);
    if (b.channel === 'sun_strength' && look.sun) look.sun.intensity = Math.max(0, v);
    else if (b.channel === 'env_intensity' && look.env) look.env(Math.max(0, v));
    else if (b.channel === 'background' && look.scene) look.scene.background = srgb(v);
  };
}
