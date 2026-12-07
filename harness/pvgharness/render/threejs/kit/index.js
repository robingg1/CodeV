// pvgkit for three.js — same API and semantics as the Blender pvgkit (see api.md).
// Scene code:  import * as pk from 'pvgkit';  import * as THREE from 'three';
import * as _set from './set.js';
import { shape, capsule, cone, wedge, ellipsoid } from './shapes.js';
// pk.set = pvgkit set dressing + CWM proxy primitives (shapes.js)
export const set = Object.freeze({ ..._set, shape, capsule, cone, wedge, ellipsoid });
export { entity, attach, Entity, SHAPES } from './shapes.js';
export { Camera, camera } from './camera.js';
export { World, world, animate, resolveTarget } from './core.js';
export { Actor, actor } from './mannequin.js';
export { shot } from './shots.js';
export { Swarm, swarm, chase, path_leader } from './swarm.js';
export { ease, V, vec } from './util.js';
export { state } from './state.js';
