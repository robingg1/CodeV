"""Shot list. A shot = one camera over a time window of the single shared world timeline.

All shots read the same world, so space and continuity are shared by construction:
  * edited sequence: consecutive windows (S1 0–4 s on C1, S2 4–7 s on C2 …) — the cut
    is played in list order;
  * coverage: overlapping windows on different cameras (same action, several angles).
"""

from __future__ import annotations

from typing import Optional, Tuple

from .core import world


def shot(name: str, camera, t: Tuple[float, float], note: str = "") -> dict:
    w = world()
    cam = camera if isinstance(camera, str) else camera.name
    if cam not in w.cameras:
        raise KeyError(f"shot {name!r}: unknown camera {cam!r}")
    a, b = float(t[0]), float(t[1])
    if b <= a:
        raise ValueError(f"shot {name!r}: end {b} must be after start {a}")
    if any(s["name"] == name for s in w.shots):
        raise ValueError(f"duplicate shot name {name!r}")
    s = {"name": name, "camera": cam, "t": (a, b), "note": note}
    w.shots.append(s)
    return s
