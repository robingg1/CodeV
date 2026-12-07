"""Declarative contacts (U12): scene-level ``contacts`` expanded into plain CWM DSL v2 before world.bake.

    "contacts": [
      {"a": "man", "part_a": "r_hand", "b": "woman", "part_b": "pelvis", "t0": 1.5, "t1": 4.1, "mode": "ik",
       "offset": [0.0, -0.15, 0.10], "offset_frame": "b" | "a" | "world", "pole": [-0.6, -0.5, -0.6]},
      {"a": "woman", "part_a": "pelvis", "b": "man", "part_b": "r_hand", "t0": 7.8, "t1": null, "mode": "attach",
       "after": "hold"}]

mode "ik"     a must be a humanoid; part_a in l_hand | r_hand (palm socket) | l_wrist | r_wrist | l_foot | r_foot
              (ankle). Every frame in [t0, t1) the limb is solved with proxy_scene.rig.ik_two_bone so that point lands on
              b's part_b (humanoid joint / socket / compound part / "root") + offset (in b's part frame, a's root
              frame or world). a's track is resampled to one key per frame (exactly the same motion outside the
              windows). Two bake/solve passes, so a target that itself depends on a (attach chains) converges.
mode "attach" a's root rides on b's part_b during [t0, t1) — a CWM ``attach`` entry (offset/rot default to the
              relative pose at t0, ``after`` hold|track). A humanoid a needs ``plant: false``.

Every contact also becomes a trace ``contact_events`` entry — a structured **IntervalEvent**
(``kind: "interval"``, ``frame``..``frame_end`` closed, ``tol``, ``residual_max``, ``ok``), so downstream checks
read the verdict instead of re-deriving it. ``residual_max`` is the worst |a point - target| over the window,
in metres; ``ok = residual_max <= tol`` with ``tol`` defaulting to **2 cm** (CWM measures 5 mm). Unreachable IK
targets are clamped by ik_two_bone and surface as ``ok = False`` plus a warning (``expand`` returns them).
"""
from __future__ import annotations

import copy
from typing import List, Tuple

import numpy as np

from .frame_axis import event_window        # W07: the one definition of "which frame" (IntervalEvent side)
from . import elbow

from proxy_scene import rig, world

LIMB_OF = {"l_hand": ("l_arm", "l_hand"), "r_hand": ("r_arm", "r_hand"), "l_wrist": ("l_arm", "l_wrist"),
           "r_wrist": ("r_arm", "r_wrist"), "l_foot": ("l_leg", "l_ankle"), "r_foot": ("r_leg", "r_ankle"),
           "l_ankle": ("l_leg", "l_ankle"), "r_ankle": ("r_leg", "r_ankle")}
# CWM's measured IK residual is ~5 mm and the release jump 0 (docs/gap_pvg_vs_cwm_coding.md §1), so 2 cm is
# the acceptance tolerance: anything worse means the limb was clamped and the grasp is visibly not closed.
TOL = 0.02


def _frame(spec_by_id, st: dict, eid: str, part):
    """World (pos, quat) of entity eid's part in a baked state (humanoid joint / socket, compound part, root)."""
    s = st["entities"][eid]
    if part in (None, "root"):
        q = s.get("quat") or list(rig.q_yaw(s["yaw"]))
        return np.asarray(s["pos"], float), np.asarray(q, float)
    e = spec_by_id[eid]
    if world.is_humanoid(e) and part in rig.SOCKETS:
        j, off = rig.SOCKETS[part]
        p = s["parts"][j]
        q = np.asarray(p["quat"], float)
        return np.asarray(p["pos"], float) + rig.q_rot(q, np.asarray(off) * e.get("height", 1.75) / rig.H_REF), q
    if part not in (s.get("parts") or {}):
        raise ValueError(f"contact: {eid} has no part {part!r}")
    p = s["parts"][part]
    return np.asarray(p["pos"], float), np.asarray(p["quat"], float)


def _resample(e: dict, fps: float, n: int) -> List[dict]:
    """One key per frame reproducing e's own track exactly at every frame (poses incl. automatic gait)."""
    tr = e.get("track")
    if tr is None:                                           # static entity: one key with its pose / orientation
        k0 = {"t": 0.0, "pos": list(e.get("pos", [0, 0, 0]))}
        k0.update({"rot": list(e["rot"])} if "rot" in e else {"yaw": e.get("yaw", 0.0)})
        if "pose" in e:
            k0["pose"] = e["pose"]
        tr = [k0]
    fields = {k for key in tr for k in key} - {"t", "ease", "pose", "parts", "visible", "action"}
    ctx = world._bake_v2_own(dict(e, track=tr), [{"entities": {}, "camera": {}} for _ in range(n)], fps, n)
    keys = []
    for f in range(n):
        t = f / fps
        k = {"t": round(t, 6)}
        for fld in sorted(fields):
            v = world._interp(tr, t, fld)
            if v is not None:
                k[fld] = v
        if any("visible" in x for x in tr):
            k["visible"] = bool(world._step(tr, t, "visible", True))
        if any("parts" in x for x in tr):
            k["parts"] = world._interp_parts(tr, t)
        if any("action" in x for x in tr):
            k["action"] = world._interp(tr, t, "action") or ""
        k["pose"] = {j: [float(x) for x in v] for j, v in (ctx["pose"][f] or {}).items()}
        keys.append(k)
    return keys


def _target(c: dict, by_id, st: dict) -> np.ndarray:
    P, Q = _frame(by_id, st, c["b"], c.get("part_b"))
    off = np.asarray(c.get("offset", [0.0, 0.0, 0.0]), float)
    fr = c.get("offset_frame", "b")
    if fr == "b":
        return P + rig.q_rot(Q, off)
    if fr == "a":
        sa = st["entities"][c["a"]]
        qa = sa.get("quat") or list(rig.q_yaw(sa["yaw"]))
        return P + rig.q_rot(np.asarray(qa, float), off)
    return P + off


def _active(c: dict, t: float) -> bool:
    return t >= c["t0"] - 1e-9 and (c.get("t1") is None or t < c["t1"] - 1e-9)


def expand(spec: dict) -> Tuple[dict, List[str]]:
    """-> (plain DSL v2 spec, warnings). Idempotent (marks the spec ``_pvg_contacts_expanded``)."""
    cs = spec.get("contacts") or []
    if not cs or spec.get("_pvg_contacts_expanded"):
        return spec, []
    spec = copy.deepcopy(spec)
    by_id = {e["id"]: e for e in spec["entities"]}
    fps, n = spec["fps"], spec["nframes"]
    warnings: List[str] = []
    for i, c in enumerate(cs):
        for k in ("a", "b", "t0"):
            if k not in c:
                raise ValueError(f"contacts[{i}]: missing {k!r}")
        if c["a"] not in by_id or c["b"] not in by_id:
            raise ValueError(f"contacts[{i}]: unknown entity {c['a']!r} / {c['b']!r}")
        mode = c.setdefault("mode", "ik")
        if mode == "attach":
            a = by_id[c["a"]]
            if world.is_humanoid(a) and a.get("plant", True):
                raise ValueError(f"contacts[{i}]: attaching humanoid {c['a']!r} needs \"plant\": false "
                                 "(the plant shift would move it off the socket)")
            att = {"t0": c["t0"], "t1": c.get("t1"), "to": c["b"], "joint": c.get("part_b") or "root",
                   "after": c.get("after", "hold")}
            for k in ("offset", "rot"):
                if c.get(k) is not None:
                    att[k] = list(c[k])
            a.setdefault("attach", []).append(att)
        elif mode == "ik":
            if not world.is_humanoid(by_id[c["a"]]):
                raise ValueError(f"contacts[{i}]: mode ik needs a humanoid a ({c['a']!r})")
            if c.get("part_a") not in LIMB_OF:
                raise ValueError(f"contacts[{i}]: part_a must be one of {sorted(LIMB_OF)} for mode ik")
        else:
            raise ValueError(f"contacts[{i}]: mode must be ik | attach")
    ik = [c for c in cs if c["mode"] == "ik"]
    actors = sorted({c["a"] for c in ik})
    base = {}
    for aid in actors:                                       # per-frame keys; base poses = the authored motion
        keys = _resample(by_id[aid], fps, n)
        by_id[aid]["track"] = keys
        by_id[aid].pop("pos", None)
        base[aid] = [dict(k["pose"]) for k in keys]
    swivel = {}
    for _ in range(2 if ik else 0):
        world.validate(spec)
        states = world.bake(spec)
        for aid in actors:
            e, keys = by_id[aid], by_id[aid]["track"]
            h, plant = e.get("height", 1.75), e.get("plant", True)
            for f in range(n):
                t = f / fps
                pose = dict(base[aid][f])
                st = states[f]["entities"][aid]
                pos, q = st["pos"], st.get("quat") or list(rig.q_yaw(st["yaw"]))
                for c in ik:
                    if c["a"] != aid or not _active(c, t):
                        continue
                    limb, end = LIMB_OF[c["part_a"]]
                    tgt = _target(c, by_id, states[f])
                    pole = rig.q_rot(np.asarray(q, float), c["pole"]) if c.get("pole") is not None else None
                    goal = tgt.copy()
                    for _ in range(2):                       # wrist/ankle goal so the palm socket lands on tgt
                        pose = rig.ik_two_bone(h, pos, q, pose, limb, goal, pole=pole, plant=plant)
                        J = rig.fk(h, pos, q, pose, plant)
                        goal = goal + (tgt - J[end][0])
                    if limb.endswith("arm") and c.get("pole") is None and elbow.enabled():
                        # the default pole folds a raised / forward-swung elbow the wrong way: same hand,
                        # elbow turned on its swivel circle to the nearest anatomical bend
                        pose, ang = elbow.fix_arm(h, pos, q, pose, limb[0], plant)
                        if ang is not None:
                            swivel.setdefault(f"{aid}.{limb[0]}_elbow", set()).add(f)
                keys[f]["pose"] = {j: [round(float(x), 4) for x in v] for j, v in pose.items()}
    events = list(spec.get("contact_events") or [])
    states = world.bake(spec) if ik else None
    for c in cs:
        f0, f1 = event_window(c["t0"], c.get("t1"), fps, n)
        ev = {"frame": f0, "frame_end": max(f0, f1), "a": c["a"], "b": c["b"], "part_a": c.get("part_a"),
              "part_b": c.get("part_b"), "mode": c["mode"], "source": "contacts",
              "kind": "interval",                       # IntervalEvent, not Sampled (frame_axis)
              "tol": float(c.get("tol", TOL)), "residual_max": None, "ok": True}
        if c["mode"] == "ik":
            limb, end = LIMB_OF[c["part_a"]]
            res = 0.0
            for f in range(f0, f1 + 1):
                pa, _ = _frame(by_id, states[f], c["a"], end)
                res = max(res, float(np.linalg.norm(pa - _target(c, by_id, states[f]))))
            ev["residual_max"] = round(res, 4)
            ev["ok"] = bool(res <= ev["tol"])
            if not ev["ok"]:
                warnings.append(f"contact {c['a']}.{c['part_a']} -> {c['b']}.{c.get('part_b') or 'root'} "
                                f"[{c['t0']}, {c.get('t1')}): target out of reach, residual up to {res:.3f} m "
                                f"> tol {ev['tol']:.2f} m (ik_two_bone clamped the limb)")
        ev["point"] = None
        events.append(ev)
    spec["contact_events"] = events
    spec["_pvg_contacts_expanded"] = True
    if swivel:
        spec["_pvg_elbow_swivel"] = {k: sorted(v) for k, v in swivel.items()}
        warnings += [f"elbow swivel: {k} re-solved on {len(v)} contact frame(s) (same hand, elbow no longer "
                     "folds the wrong way)" for k, v in sorted(swivel.items())]
    if warnings:
        spec.setdefault("_pvg_warnings", []).extend(warnings)
    return spec, warnings
