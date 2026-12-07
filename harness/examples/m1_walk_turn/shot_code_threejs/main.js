// M1 in three.js: same scene as examples/m1_walk_turn/shot_code/main.py
import * as pk from 'pvgkit';

const W = pk.world({ fps: 24, resolution: [1280, 720] });
pk.set.floor();
pk.set.box('crate', { size: [0.8, 0.8, 0.8], pos: [9.0, 3.0, 0] });
pk.set.marker('mark_start', [0, 0]);

const A = pk.actor('A', { height: 1.75, pos: [0, 0], yaw: 0 });
const t1 = A.walk(5.0);
const t2 = A.turn(30);
const t3 = A.walk(2.0);
const t4 = A.wave('R', { t: t3 });
A.wait(0.5, { t0: t3 });

const C1 = pk.camera('C1', { focal: 35 });
C1.frame(A, 'MS', { azimuth: 160, height: 1.6, t: 0 });
C1.follow(A, { t: [0, t3] });
C1.orbit({ deg: 90, t: [t3, t4] });

const C2 = pk.camera('C2', { focal: 28 });
C2.frame(A, 'WS', { azimuth: 90, world_azimuth: true, height: 1.4, t: 0, track: true });

pk.shot('S1', C1, [0, t4]);
pk.shot('S2_cov', C2, [0, t4]);
