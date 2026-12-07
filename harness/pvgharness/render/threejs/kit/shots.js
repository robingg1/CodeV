// Shot list — port of pvgkit/shots.py. A shot = one camera over a time window of the single shared
// world timeline: consecutive windows = edited sequence, overlapping windows = coverage.
import { world } from './core.js';
import { parse } from './util.js';

/** pk.shot(name, camera, [t0, t1], {note}) */
export function shot(...args) {
  const o = parse('shot', args, ['name', 'camera', 't', 'note'], { note: '' });
  const w = world();
  const cam = typeof o.camera === 'string' ? o.camera : o.camera.name;
  if (!(cam in w.cameras)) throw new Error(`shot '${o.name}': unknown camera '${cam}'`);
  const a = +o.t[0], b = +o.t[1];
  if (b <= a) throw new Error(`shot '${o.name}': end ${b} must be after start ${a}`);
  if (w.shots.some((s) => s.name === o.name)) throw new Error(`duplicate shot name '${o.name}'`);
  const s = { name: o.name, camera: cam, t: [a, b], note: o.note };
  w.shots.push(s);
  return s;
}
