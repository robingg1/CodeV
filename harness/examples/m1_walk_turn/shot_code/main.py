"""M1: A walks 5 m, turns left 30 deg, walks 2 m, waves. C1 follows from behind-left then
orbits 90 deg around A's head; C2 is a locked-off wide from the side (coverage)."""
import pvgkit as pk

W = pk.world(fps=24, resolution=(1280, 720))
pk.set.floor()
pk.set.box("crate", size=(0.8, 0.8, 0.8), pos=(9.0, 3.0, 0))
pk.set.marker("mark_start", (0, 0))

A = pk.actor("A", height=1.75, pos=(0, 0), yaw=0)       # facing +X
t1 = A.walk(5.0)                                        # 5 m @ 1.3 m/s
t2 = A.turn(30)                                         # left 30 deg
t3 = A.walk(2.0)
t4 = A.wave("R", t=t3)
A.wait(0.5, t0=t3)

C1 = pk.camera("C1", focal=35)
C1.frame(A, "MS", azimuth=160, height=1.6, t=0)        # behind-left over the shoulder
C1.follow(A, t=(0, t3))
C1.orbit(deg=90, t=(t3, t4))              # orbit the current aim point

C2 = pk.camera("C2", focal=28)
C2.frame(A, "WS", azimuth=90, world_azimuth=True, height=1.4, t=0, track=True)

pk.shot("S1", C1, t=(0, t4))
pk.shot("S2_cov", C2, t=(0, t4))
