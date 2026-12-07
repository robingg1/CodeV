# pvgkit API (runs inside Blender 4.2, `import pvgkit as pk`; raw `bpy`/`mathutils` also allowed)

## Conventions
- metres, Z up, ground z=0. Time in **seconds**; frame = round(t*fps); frames start at 0.
- yaw / heading: degrees CCW from +X. **Positive turn = LEFT.** Actor yaw 0 faces +X.
- Actor local frame: forward +Y, right +X. Screen coords (x, y) in [0,1], origin TOP-LEFT.
- You only DECLARE the scene. The harness bakes animation, records trace.json, and renders
  every `pk.shot`. Never call `bpy.ops.render.*`, never save files, never change render settings.

## World & set
```python
W = pk.world(fps=24, resolution=(1280, 720))      # call first; optional duration=…
pk.set.floor(size=(160,160), tile=1.0)             # checker floor (1 m tiles show distance)
pk.set.box(name, size=(sx,sy,sz), pos=(x,y,z0), yaw=0, semantic="prop")   # pos = bottom centre
pk.set.cylinder(name, radius, height, pos, semantic="prop")
pk.set.sphere(name, radius, pos)
pk.set.wall(name, p0=(x,y), p1=(x,y), height=3, thickness=0.15)
pk.set.room(name, width, depth, height=3, center=(x,y), open_sides=("-y",))
pk.set.marker(name, (x,y))                          # flat disc = actor's mark
# semantic ∈ void_unknown sky water terrain road_paved vegetation building_structure
#            infrastructure human animal vehicle prop
```

## Actors (white mannequin, rigged)
```python
A = pk.actor("A", height=1.75, pos=(x,y), yaw=deg)
```
Root moves are SEQUENTIAL on the actor's own timeline. Each returns its end time (s); `t0=`
defaults to `A.t` (end of previous move); a later t0 inserts a hold. Overlap raises.
```python
A.walk(distance=5)                       # 1.3 m/s, accel/decel ramps; exact distance
A.walk(distance=5, duration=4.0)         # any two of distance / duration / speed
A.walk(duration=300, speed=1.2)          # "walk for 5 minutes"
A.walk(2, direction=180)                 # back up 2 m (direction relative to facing; 90 = strafe left)
A.run(distance=8)                        # 3.5 m/s run gait
A.turn(30)                               # turn in place LEFT 30°;  A.turn(30, side="right") / A.turn(-30)
A.turn(90, duration=1.2)
A.face("B") / A.face((x,y,0)) / A.face(180)   # turn in place to face target / absolute yaw
A.arc(90, radius=2.0)                    # walk a curve turning left 90°
A.walk_to((x,y,0), stop_short=0.8)       # face, then walk straight there
A.walk_path([(x1,y1),(x2,y2)], speed=1.2, smooth=True)  # spline, heading = tangent
A.wait(1.5)                              # stand still (alias idle)
A.teleport((x,y), yaw)                   # hard reposition (only across cuts)
```
Gestures / posture layer on top of locomotion (may overlap root moves; `t=` defaults to `A.t`):
```python
A.wave("R", t=3.0, duration=2.0)     A.raise_hand("L", t, hold=1.0)
A.point_at("B", side="R", t, hold)   A.look("B", t=…, dur=0.5, hold=None) / A.look(yaw=40, t=…)
A.nod(t)  A.shake_head(t)            A.sit(t, dur=1.0)  A.crouch(t)  A.stand(t)
A.pose(joint, t, dur=0.4, flex=deg, side=deg, twist=deg, hold=None)   # raw joint control
```
Joints: hips spine chest neck head shoulder.{L,R} elbow.{L,R} wrist.{L,R} hip.{L,R} knee.{L,R}
ankle.{L,R}. Channels (mirrored L/R): flex = forward flexion (shoulder/hip: limb forward;
elbow bend; knee bend; spine/neck/head bend forward), side = limb abduction / torso lean
right, twist = axial (head/spine + = turn left).
Queries: `A.state(t) -> (x, y, yaw)`, `A.t`, `A.pos`, `A.yaw`, `A.H`,
`A.point("head")(t) -> Vector`. Body points: root feet hips center waist chest shoulders neck
head eyes top. Target strings anywhere: `"A"`, `"A.head"`, `"A.chest"`, prop name, or (x,y,z).

## Cameras (36 mm sensor, horizontal fit)
```python
C = pk.camera("C1", focal=35, pos=(x,y,z), look_at=None)
```
Moves take `t=(start, end)` or `t=start, duration=…` (start defaults to `C.t`). Between/after
moves the camera holds position; if it was aiming at a target it keeps tracking it.
Each move starts from the camera state at its start time → moves chain.
```python
C.frame(A, "MS", azimuth=150, height=1.6, t=0)   # cut to a framing. sizes ECU CU MCU MS MLS FS WS EWS
      # azimuth: deg around subject relative to ITS facing (0 = in front facing them,
      # 90 = subject's left, 180 = behind); world_azimuth=True for world bearing.
      # elevation=deg (+ high angle) or height=z; screen=(x,y) placement (e.g. (0.33,0.5));
      # track=True keeps aiming as subject moves, track=False = locked-off.
C.place((x,y,z), look_at="A.head", t=0)           # explicit position; or heading=, tilt=, roll=
C.follow(A, t=(0,6), relative="actor", lag=0.4)   # keeps the start offset; "world" = side-track
C.follow(A, t=(0,6), size="MS", azimuth=180)      # re-frame then follow
C.orbit(deg=90, t=(3,6))                          # around current aim point (+ = CCW from above)
C.orbit("A.head", 180, t=(3,6), radius=3, height=2.0)
C.dolly(2.0, t=(a,b))        # + forward along view;   C.truck(1.5)  # + camera-right
C.pedestal(0.8)              # + up;   C.crane(dz=3, dist=1)          # boom up (+ move)
C.push_in("A", to_size="CU", t=(a,b)) / C.push_in(dist=2) / C.pull_out(dist=2)
C.pan(45, t=(a,b))           # + left; stops aiming     C.tilt(-10)   # + up
C.roll(10)                   # dutch                     C.zoom(85, t=(a,b))   # focal mm
C.dolly_zoom("A.head", focal=85, t=(a,b))               # vertigo: subject size constant
C.look_at("B.head", t=(a,b), screen=(0.5,0.5))          # rack pan/tilt onto a new target
C.move_to((x,y,z), t=(a,b), look_at="A")   C.path([(x,y,z),…], t=(a,b), look_at="A")
C.hold(2.0)                  C.handheld(t=(a,b), amp=0.6, pos_amp=0.02)   # additive shake
C.roll(360, t=(a,b), over=True)     # over=True: ADDED on top of the running move (barrel roll while
C.tilt(-20, t=(a,b), over=True)     #   pulling back / tilt down during a path / zoom during a follow);
C.pan(15, t=(a,b), over=True)       #   the offset is kept after the move ends
C.zoom(50, t=(a,b), over=True)
```
Every move takes `curve="in_out"|"linear"|"in"|"out"`. Pull-back = `C.path([...])` /
`C.move_to(...)` / `C.pull_out(dist=…)` with the camera moving opposite to where it looks.
A cut to another place inside one take (e.g. through the ground into a second location) =
`C.place(...)` at that time, or two locations built side by side in the same world.

## Swarms (bats, birds, debris…)
```python
L = pk.chase(C1, distance=5.0, lag=0.0, offset=(0,0,0))   # leader = point 5 m in front of C1 (follows it)
L = pk.path_leader([(0.0, (0,0,20)), (4.0, (0,-30,10)), (8.0, (5,-60,3))])   # time-keyed path
bats = pk.swarm("bats", count=300, leader=L, t=(t_start, t_end),
                depth=8.0,                 # ribbon length in metres behind the leader (dense "前仆后继" stream)
                spread=(2.5, 1.5, 2.0),    # wander noise per axis (m)
                source=(0,-2,24), emerge=(0.5, 3.0), travel=1.2,   # burst out of a source, births staggered
                size=0.35, flap_hz=7, kind="bat"|"bird", seed=0)
```
`leader` may also be any target ("A.head", prop name) or a callable t -> (x,y,z). Use `depth`
(metric) for swarms chasing a fast camera; `stream=<seconds>` gives a time-delayed ribbon instead.
count ≤ ~600. The swarm name is a valid target (its centroid) for cameras: `C.look_at("bats")`.

## Shots
```python
pk.shot("S1", C1, t=(0, 4.0), note="MS follow")     # camera C1 over story time 0–4 s
pk.shot("S2", C2, t=(4.0, 7.5))                     # cut: continuous story time = continuity
```
All shots share ONE world and ONE timeline. Sequential windows = edited sequence (played in
list order); overlapping windows on different cameras = coverage. Without any shot, the
first camera covers everything.
