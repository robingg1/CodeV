"""pvgkit — tested geometry helpers for writing white-model previs scenes in Blender (bpy).

Runs INSIDE Blender's Python. Scene code (written by the Coder agent) may use any raw bpy
alongside these helpers; the helpers exist so the numerically sensitive parts (root
trajectories, turning, shot-size framing, orbits, dolly-zoom…) are exact.

Conventions (shared with the host-side ``checks`` library and ``trace.json``):
  * units: metres, Z up, ground plane z = 0
  * time: seconds; frame f  <->  t = f / fps; frames start at 0
  * yaw / heading: degrees, counter-clockwise from +X  (positive turn = turn LEFT)
  * actor local frame: forward +Y, right +X, up +Z (".R" joints are on +X)
  * screen coords: (x, y) in [0, 1], origin top-left, x right, y down

Typical scene (shot_code/main.py)::

    import pvgkit as pk
    W = pk.world(fps=24)
    pk.set.floor()
    pk.set.box("table", size=(1.2, 0.8, 0.75), pos=(4, 1, 0))
    A = pk.actor("A", height=1.75, pos=(0, 0), yaw=0)
    t = A.walk(5.0)
    t = A.turn(30)                       # left 30 deg
    c1 = pk.camera("C1", focal=35)
    c1.frame(A, "MS", azimuth=150, t=0)
    c1.follow(A, t=(0, t))
    pk.shot("S1", c1, t=(0, t + 1))
"""

from . import set  # noqa: A004  (module name mirrors the film term "set")
from .camera import Camera, camera
from .core import World, ease, world
from .mannequin import Actor, actor
from .shots import shot
from .swarm import Swarm, chase, path_leader, swarm

__all__ = ["World", "world", "Actor", "actor", "Camera", "camera", "shot", "set", "ease", "Swarm", "swarm",
           "chase", "path_leader"]
