"""Host-side reader for trace.json (numpy). Same conventions as pvgkit:
metres, Z up, yaw deg CCW from +X, screen (x right, y down) in [0, 1]."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple, Union

import numpy as np

from ..render.scene_dsl.pvgdsl.frame_axis import event_window as _event_window, frame_of, frames_for

# body-point offsets used when a target string names an actor point
_HEAD_ABOVE_JOINT = 0.045   # head centre above the head (atlas) joint, fraction of height
_TOP_ABOVE_JOINT = 0.11


class Trace:
    def __init__(self, src: Union[str, Path, dict]):
        d = src if isinstance(src, dict) else json.loads(Path(src).read_text())
        self.d = d
        self.meta = d["meta"]
        self.fps = self.meta["fps"]
        self.f0, self.f1 = self.meta["frame_range"]
        self.W, self.H = self.meta["resolution"]
        self.actors = d["actors"]
        self.cameras = d["cameras"]
        self.props = d["props"]
        for p in self.props.values():       # DSL traces store moving props only per frame: frame-0 fallback
            if "bbox_min" not in p and p.get("bbox_min_t"):
                p["bbox_min"], p["bbox_max"] = p["bbox_min_t"][0], p["bbox_max_t"][0]
            p.setdefault("semantic", "prop")
        self.swarms = d.get("swarms", {})
        self.shots = {s["name"]: s for s in d["shots"]}
        self.shot_list = d["shots"]
        self._np: Dict[Tuple, np.ndarray] = {}

    # ------------------------------------------------------------------ time
    @property
    def n_frames(self) -> int:
        """Rendered frames of the clip. Convention for both three.js entries: frames 0..n-1 are rendered;
        main.js traces carry one extra probe sample at frame n (frame_range [0, n]), DSL traces stop at n-1
        (frame_range [0, n-1]) — meta.frames (or the last shot frame + 1) is the shared truth."""
        if self.meta.get("frames"):
            return int(self.meta["frames"])
        ends = [int(s["frames"][1]) for s in self.shot_list if s.get("frames")]
        return max(ends) + 1 if ends else int(self.f1)

    @property
    def duration(self) -> float:
        """Clip length in seconds = n_frames / fps (same for main.js and DSL traces of the same clip)."""
        return self.n_frames / self.fps

    def frame(self, t: float) -> int:
        return int(min(max(frame_of(t, self.fps), self.f0), self.f1)) - self.f0

    def frames(self, t0: float, t1: float):
        return range(self.frame(t0), self.frame(t1) + 1)

    def event_window(self, t0: float, t1: float = None):
        """Closed frame interval (local indices) covered by the half-open time interval [t0, t1) — the
        IntervalEvent convention (W07). Sampled queries use ``frame()`` instead; see render/scene_dsl/pvgdsl/frame_axis."""
        f0, f1 = _event_window(t0, t1, self.fps, self.f1 + 1)
        return max(f0 - self.f0, 0), max(f1 - self.f0, 0)

    frames_for = event_window      # the name spec-style contact checks should call (never frame() on a boundary)

    def shot_span(self, name: str) -> Tuple[float, float]:
        s = self.shots[name]
        return s["t"][0], s["t"][1]

    # ------------------------------------------------------------------ arrays
    def _arr(self, key: Tuple, data) -> np.ndarray:
        if key not in self._np:
            self._np[key] = np.asarray(data, dtype=np.float64)
        return self._np[key]

    def roots(self, actor: str) -> np.ndarray:
        return self._arr(("root", actor), self.actors[actor]["root"])

    def yaws(self, actor: str) -> np.ndarray:
        return self._arr(("yaw", actor), self.actors[actor]["yaw"])

    def joints(self, actor: str, joint: str) -> np.ndarray:
        return self._arr(("joint", actor, joint), self.actors[actor]["joints"][joint])

    def joint_quats(self, actor: str, joint: str) -> np.ndarray:
        return self._arr(("joint_quat", actor, joint), self.actors[actor]["joint_quat"][joint])

    def joint_local_rotations(self, actor: str, joint: str, parent: str, frames) -> np.ndarray:
        # A locked elbow is relative to its shoulder, not the pelvis: unlocked upstream edits must cancel.
        from ..motion.pose import quat_matrix

        child, par = self.joint_quats(actor, joint), self.joint_quats(actor, parent)
        return np.asarray([quat_matrix(par[f]).T @ quat_matrix(child[f]) for f in frames])

    def cam_mats(self, cam: str) -> np.ndarray:
        return self._arr(("cam", cam), self.cameras[cam]["matrix_world"])

    # ------------------------------------------------------------------ queries
    def height(self, actor: str) -> float:
        return float(self.actors[actor]["height"])

    def root(self, actor: str, t: float) -> np.ndarray:
        return self.roots(actor)[self.frame(t)]

    def yaw(self, actor: str, t: float) -> float:
        return float(self.yaws(actor)[self.frame(t)])

    def joint(self, actor: str, joint: str, t: float) -> np.ndarray:
        return self.joints(actor, joint)[self.frame(t)]

    def point(self, spec, t: float) -> np.ndarray:
        """'A' (hips), 'A.root', 'A.head', 'A.top', 'A.<joint>', prop name, or xyz."""
        if not isinstance(spec, str):
            v = np.asarray(spec, dtype=np.float64)
            return np.append(v, 0.0) if v.shape == (2,) else v
        name, _, part = spec.partition(".")
        if name in self.actors:
            H = self.height(name)
            if part in ("", "center", "hips"):
                return self.joint(name, "hips", t)
            if part in ("root", "feet"):
                return self.root(name, t)
            if part == "head":
                return self.joint(name, "head", t) + np.array([0, 0, _HEAD_ABOVE_JOINT * H])
            if part == "top":
                return self.joint(name, "head", t) + np.array([0, 0, _TOP_ABOVE_JOINT * H])
            if part in self.actors[name]["joints"]:
                return self.joint(name, part, t)
            raise KeyError(f"unknown actor point {spec!r}; valid: {name}, {name}.root|feet|hips|head|top, or "
                           f"{name}.<joint> with joint in {sorted(self.actors[name]['joints'])}")
        if spec in self.swarms:
            c = self.swarms[spec]["centroid"][self.frame(t)]
            return np.asarray(c, dtype=np.float64) if c is not None else np.full(3, np.nan)
        if spec in self.props:
            p = self.props[spec]
            lo, hi = self.prop_bbox(spec, t)
            return (lo + hi) / 2
        raise KeyError(f"unknown target {spec!r}; actors {list(self.actors)}, swarms {list(self.swarms)}, "
                       f"props {list(self.props)[:20]}")

    def prop_root(self, name: str, t: float):
        """The prop's evaluated root (object origin) at t: ``pos_t`` (DSL/cwm traces) or ``loc`` (pvgkit main.js
        probe), per frame; None when the trace only has bounding boxes (older traces, static props)."""
        p = self.props[name]
        for key in ("pos_t", "loc"):
            if p.get(key):
                return self._arr(("proot", key, name), p[key])[self.frame(t)]
        return None

    def prop_yaw(self, name: str, t: float) -> float:
        """The prop's evaluated heading (deg, about +Z) at t, from the rendered root orientation; a prop that
        never moves in the render keeps its frame-0 heading (0 when the trace has no orientation)."""
        p = self.props[name]
        q = p.get("quat_t")
        if not q:
            return 0.0
        w, x, y, z = self._arr(("pquat", name), q)[self.frame(t)]
        return math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))

    def prop_motion(self, name: str, t0: float = 0.0, t1: float = None) -> dict:
        """How much the prop ACTUALLY moves in the render over [t0, t1]: {"moves": bool, "path_m": travelled
        distance of its root, "turn_deg": summed rotation of its root (any axis), "yaw_sweep_deg": signed net
        heading change (unwrapped), "bbox_shift_m": largest bbox corner displacement from t0, "size_m": [min, max]
        over the window of the prop's largest side on its OWN axes (scale included, orientation-free),
        "size_m_aabb": the same for the world-axis box}. All zeros for a prop that is static in the render,
        whatever the plan or the code meant."""
        p = self.props[name]
        t1 = self.duration if t1 is None else t1
        f0, f1 = self.frame(t0), self.frame(min(t1, self.duration))
        out = {"moves": False, "path_m": 0.0, "turn_deg": 0.0, "yaw_sweep_deg": 0.0, "bbox_shift_m": 0.0}
        if not p.get("bbox_min_t") or f1 <= f0:
            return out
        if p.get("pos_t"):
            P = self._arr(("ppos", name), p["pos_t"])[f0:f1 + 1]
            out["path_m"] = round(float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum()), 3)
        if p.get("quat_t"):
            Q = self._arr(("pquat", name), p["quat_t"])[f0:f1 + 1]
            d = np.clip(np.abs((Q[1:] * Q[:-1]).sum(axis=1)), 0.0, 1.0)
            out["turn_deg"] = round(float(np.degrees(2 * np.arccos(d)).sum()), 1)
            yaw = np.degrees(np.arctan2(2 * (Q[:, 0] * Q[:, 3] + Q[:, 1] * Q[:, 2]),
                                        1 - 2 * (Q[:, 2] ** 2 + Q[:, 3] ** 2)))
            out["yaw_sweep_deg"] = round(float(np.unwrap(np.radians(yaw))[-1] - np.radians(yaw[0])) * 180 / math.pi, 1)
        lo = self._arr(("pmin", name), p["bbox_min_t"])[f0:f1 + 1]
        hi = self._arr(("pmax", name), p["bbox_max_t"])[f0:f1 + 1]
        out["bbox_shift_m"] = round(float(max(np.abs(lo - lo[0]).max(), np.abs(hi - hi[0]).max())), 3)
        aabb = (hi - lo).max(axis=1)
        own = self._extents(name, f0, f1)
        ext = aabb if own is None else np.where(np.isnan(own), aabb, own)
        # largest side on the prop's own axes (orientation-free); the world AABB side only for older traces
        out["size_m"] = [round(float(ext.min()), 2), round(float(ext.max()), 2)]
        out["size_m_aabb"] = [round(float(aabb.min()), 2), round(float(aabb.max()), 2)]
        out["moves"] = out["path_m"] > 0.01 or out["turn_deg"] > 1.0 or out["bbox_shift_m"] > 0.01
        return out

    def prop_part_boxes(self, name: str, t: float) -> list:
        """World AABBs [(min, max), ...] of a compound prop's parts at t (a revolving door: one per wing); a
        prop without per-part boxes in the trace gives its single overall box."""
        pb = self.props[name].get("part_bbox")
        if not pb:
            return [self.prop_bbox(name, t)]
        out = []
        for nm, v in pb.items():
            a = self._arr(("ppart", name, nm), v)
            box = a if a.ndim == 2 else a[min(self.frame(t), len(a) - 1)]
            out.append((box[0], box[1]))
        return out

    def held_by_at(self, name: str, t: float) -> Optional[str]:
        """Who carries / wears the prop at t (its attach interval in the scene), or None."""
        for h in self.props[name].get("held_by") or []:
            if h.get("t0", 0.0) - 1e-9 <= t and (h.get("t1") is None or t < h["t1"] - 1e-9):
                return h.get("to")
        return None

    def prop_bbox(self, name: str, t: float) -> Tuple[np.ndarray, np.ndarray]:
        """World AABB (min, max) of a prop at time t — per frame for moving / scaled / parented props."""
        p = self.props[name]
        if p.get("bbox_min_t"):
            f = self.frame(t)
            return (self._arr(("pmin", name), p["bbox_min_t"])[f], self._arr(("pmax", name), p["bbox_max_t"])[f])
        return np.asarray(p["bbox_min"], dtype=np.float64), np.asarray(p["bbox_max"], dtype=np.float64)

    def _extents(self, name: str, f0: int, f1: int) -> Optional[np.ndarray]:
        """Largest own-axes side per frame f0..f1 (NaN where unknown); None for traces without extents."""
        p = self.props[name]
        if p.get("extent_t"):
            rows = p["extent_t"]
            return np.asarray([max(rows[min(f, len(rows) - 1)]) if rows[min(f, len(rows) - 1)] else np.nan
                               for f in range(f0, f1 + 1)], dtype=np.float64)
        if p.get("extent"):
            return np.full(f1 - f0 + 1, float(max(p["extent"])))
        return None

    def prop_size(self, name: str, t: float) -> Optional[np.ndarray]:
        """The prop's size [x, y, z] on its own root axes at t (metres, scale included): orientation-free, so a
        2 m staff held diagonally is 2 m. None for traces baked before extents were recorded."""
        p = self.props[name]
        if p.get("extent_t"):
            row = p["extent_t"][min(self.frame(t), len(p["extent_t"]) - 1)]
            return None if row is None else np.asarray(row, dtype=np.float64)
        return np.asarray(p["extent"], dtype=np.float64) if p.get("extent") else None

    def prop_bbox_at(self, name: str, f: int) -> Tuple[np.ndarray, np.ndarray]:
        """World AABB (min, max) of a prop at LOCAL frame index f — what event_window / frames_for return.
        Frame loops must use this, not prop_bbox(name, f): that one takes seconds."""
        p = self.props[name]
        if p.get("bbox_min_t"):
            lo = self._arr(("pmin", name), p["bbox_min_t"])
            f = int(min(max(int(f), 0), len(lo) - 1))
            return lo[f], self._arr(("pmax", name), p["bbox_max_t"])[f]
        return np.asarray(p["bbox_min"], dtype=np.float64), np.asarray(p["bbox_max"], dtype=np.float64)

    def body_points(self, actor: str, t: float) -> np.ndarray:
        pts = [self.joint(actor, j, t) for j in self.actors[actor]["joints"]]
        pts.append(self.point(f"{actor}.top", t))
        return np.asarray(pts)

    # ------------------------------------------------------------------ camera
    def cam_matrix(self, cam: str, t: float) -> np.ndarray:
        return self.cam_mats(cam)[self.frame(t)]

    def cam_pos(self, cam: str, t: float) -> np.ndarray:
        return self.cam_matrix(cam, t)[:3, 3]

    def cam_forward(self, cam: str, t: float) -> np.ndarray:
        return -self.cam_matrix(cam, t)[:3, 2]

    def cam_heading_tilt(self, cam: str, t: float) -> Tuple[float, float]:
        f = self.cam_forward(cam, t)
        return math.degrees(math.atan2(f[1], f[0])), math.degrees(math.atan2(f[2], math.hypot(f[0], f[1])))

    def lens(self, cam: str, t: float) -> float:
        return float(self.cameras[cam]["lens"][self.frame(t)])

    def fx(self, cam: str, t: float) -> float:
        """Focal length in pixels. sensor_fit AUTO (Blender/CWM): the sensor spans the longer image side;
        HORIZONTAL (pvgkit): the width. Identical for landscape frames."""
        c = self.cameras[cam]
        if c.get("K_px") is not None:
            return float(c["K_px"][self.frame(t)][0])
        side = max(self.W, self.H) if c.get("sensor_fit", "AUTO") == "AUTO" else self.W
        return self.lens(cam, t) / c["sensor_width"] * side

    def project(self, cam: str, p, t: float) -> Tuple[float, float, float]:
        """World point → (x, y, depth); x, y normalised screen coords (y down). depth<=0: behind."""
        M = self.cam_matrix(cam, t)
        R, C = M[:3, :3], M[:3, 3]
        pc = R.T @ (np.asarray(p, dtype=np.float64) - C)
        depth = -pc[2]
        if depth <= 1e-6:
            return float("nan"), float("nan"), float(depth)
        fx = self.fx(cam, t)
        u = self.W / 2 + fx * pc[0] / depth
        v = self.H / 2 - fx * pc[1] / depth
        return u / self.W, v / self.H, float(depth)

    def screen(self, cam: str, spec, t: float) -> Tuple[float, float]:
        x, y, _ = self.project(cam, self.point(spec, t), t)
        return x, y

    def actor_screen_bbox(self, cam: str, actor: str, t: float):
        """(xmin, ymin, xmax, ymax) of the actor's joints + head top on screen (may exceed [0,1])."""
        xs, ys = [], []
        for p in self.body_points(actor, t):
            x, y, d = self.project(cam, p, t)
            if d > 0:
                xs.append(x)
                ys.append(y)
        if not xs:
            return None
        return min(xs), min(ys), max(xs), max(ys)

    # ------------------------------------------------------------------ orientation / visibility (U01)
    def quats(self, actor: str) -> np.ndarray:
        """Per-frame body (pelvis) orientation [w,x,y,z]. Traces without it (pvgkit main.js): yaw about Z."""
        a = self.actors[actor]
        if a.get("quat"):
            return self._arr(("quat", actor), a["quat"])
        h = np.radians(self.yaws(actor)) / 2
        return self._arr(("quat", actor), np.stack([np.cos(h), 0 * h, 0 * h, np.sin(h)], 1))

    def quat(self, actor: str, t: float) -> np.ndarray:
        return self.quats(actor)[self.frame(t)]

    def body_axis(self, actor: str, t: float, axis: str = "up") -> np.ndarray:
        """World direction of a body axis: forward (+X), left (+Y), up (+Z, head direction)."""
        w, x, y, z = self.quat(actor, t)
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                      [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                      [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
        return R[:, {"forward": 0, "left": 1, "up": 2}[axis]]

    def rot_cums(self, actor: str, axis: str = "long") -> np.ndarray:
        """Unwrapped accumulated body rotation (deg) about 'long' (spin, body Z), 'lat' (flip, body Y) or 'sag'
        (cartwheel / roll, body X). pvgkit traces: long = unwrapped yaw - yaw[0], lat = sag = 0."""
        a = self.actors[actor]
        if a.get("rot_cum"):
            return self._arr(("rotcum", actor, axis), a["rot_cum"][axis])
        if axis != "long":
            return self._arr(("rotcum", actor, axis), np.zeros(len(a["yaw"])))
        y = np.degrees(np.unwrap(np.radians(self.yaws(actor))))
        return self._arr(("rotcum", actor, axis), y - y[0])

    def rot_delta(self, actor: str, t0: float, t1: float, axis: str = "long") -> float:
        r = self.rot_cums(actor, axis)
        return float(r[self.frame(t1)] - r[self.frame(t0)])

    def visible(self, actor_or_prop: str, t: float) -> bool:
        d = self.actors.get(actor_or_prop) or self.props.get(actor_or_prop) or {}
        v = d.get("visible")
        return bool(v[self.frame(t)]) if v else True

    # ------------------------------------------------------------------ screen extent (U01 / U08)
    def actor_extent(self, cam: str, actor: str, t: float) -> dict:
        """Projected extent of the drawn body: {h_px, long_px, bbox [x0,y0,x1,y1] (0..1), in_frame}. From the
        trace when the engine exported it (DSL path), else from the joints + head top."""
        ae = self.cameras[cam].get("actor_extent") or {}
        e = (ae.get("actors") or {}).get(actor)
        if e:                                    # exported for the shot's frames; clamped outside (like the pose)
            g0, g1 = ae["frames"]
            i = min(max(self.frame(t) + self.f0, g0), g1) - g0
            return {k: e[k][i] for k in ("h_px", "long_px", "bbox", "in_frame")}
        pts = [self.project(cam, p, t) for p in self.body_points(actor, t)]
        front = [(x, y) for x, y, d in pts if d > 0]
        if not front:
            return {"h_px": 0.0, "long_px": 0.0, "bbox": None, "in_frame": 0.0}
        xs, ys = zip(*front)
        inside = sum(0 <= x <= 1 and 0 <= y <= 1 for x, y in front)
        h, w = float(max(ys) - min(ys)) * self.H, float(max(xs) - min(xs)) * self.W
        return {"h_px": h, "long_px": max(h, w), "bbox": [float(v) for v in (min(xs), min(ys), max(xs), max(ys))],
                "in_frame": inside / len(pts)}

    # ------------------------------------------------------------------ lens parameters (U03), contacts (U02)
    CAM_DEFAULTS = {"fstop": 0.0, "shutter_angle": 180.0, "ev": 0.0, "white_balance_k": 0.0, "focus_target": None}

    def cam_param(self, cam: str, key: str, t: float):
        """Per-frame lens parameter: fstop (0 = pinhole), focus_distance (m along the view axis), focus_target,
        shutter_angle (deg), ev, white_balance_k (white balance, 0 = unset). Missing -> default (focus_distance: nan)."""
        v = self.cameras[cam].get(key)
        if v:
            return v[self.frame(t)]
        return self.CAM_DEFAULTS.get(key, float("nan"))

    @property
    def contact_events(self) -> list:
        """[{frame, frame_end, t, t_end, a, b, part_a, part_b, point, source}]"""
        return self.d.get("contact_events") or []
