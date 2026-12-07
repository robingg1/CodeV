"""Non-pixel conditions derived from trace.json (U07): camera rays, focal token, body rotation phase,
2D skeleton. Engine-independent (numpy only), so the cwm and three.js backends export identical files.

    export_conditions(out_dir) -> out_dir/aux/conditions_<w>x<h>.npz + conditions.json

Frames follow the proxy timeline: one entry per output frame, in the same order as proxy_<w>x<h>.npz
(DSL / cwm: global frames 0..n-1, each seen by the shot camera covering it; pvgkit main.js: the edited reel,
labels.json "reel"). Arrays ([n] = frames, [A] = actors in trace order, h x w = proxy resolution):

  frame [n] int32, K [n,3,3]          intrinsics in proxy pixels, OpenCV pixel convention (u right, v down,
                                      principal point at the image centre; Blender sensor_fit AUTO/HORIZONTAL)
  c2w [n,4,4]                         camera-to-world, Blender/OpenGL axes (x right, y up, looks along -z), Z-up world
  c2w_cv [n,4,4]                      same camera with OpenCV axes (x right, y down, looks along +z)
  logf [n] float32                    log(lens_mm / 36)
  plucker [n,6,ph,pw] float16         per-pixel Plücker ray (d, o x d), d unit, world frame, on a grid downsampled by
                                      `plucker_stride` (default 8 = the d1 latent grid); full resolution on demand with
                                      plucker_map(K, c2w, w, h) — the full-res tensor would be ~280 MB per 15 s clip
  phase [n,A,3,6] float32             per body axis (sag, lat, long): sin/cos(k*theta), k = 1, 2, 4, theta = rot_cum
  turns [n,A,3] float32               rot_cum / 360 (signed, unwrapped)
  visible [n,S] bool                  subject visible and at least one of its body points in front of the camera
                                      inside the frame. S = actors, or — a scene with no actors (bats, a car
                                      chase …) — the swarms: an all-zero-width visibility channel would make
                                      "is the subject on screen?" unanswerable for exactly those scenes, so
                                      the swarms take the column (a swarm is visible when its centroid is in
                                      front of the camera and projects inside the frame; its members' own
                                      per-frame visible count is in the trace's swarms[name].visible)
  skel2d [n,A,17,3] float32           joints projected to proxy pixels (u, v, depth m; depth <= 0: behind the camera);
                                      A = actors only (a swarm has no skeleton)
  skeleton [n,h,w] uint8              rasterised bones (value = actor index + 1; nearer actors drawn last)
  focal_mm [n] float32                lens (mm); fstop [n] (0 = pinhole / unset); focus_distance [n] (m along the
                                      view axis, resolved from focus_target); focus_target_id [n] (instance id of
                                      the focus target, 0 = none); shutter_angle [n] (deg); white_balance_k [n]
                                      (0 = unset). The renderer is a pinhole: none of these change any pixel —
                                      see render/scoc.py for the channel that does carry the aperture.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

from ..checks.trace import Trace

JOINTS = ["hips", "spine", "chest", "neck", "head", "shoulder.L", "elbow.L", "wrist.L", "shoulder.R", "elbow.R",
          "wrist.R", "hip.L", "knee.L", "ankle.L", "hip.R", "knee.R", "ankle.R"]
BONES = [("hips", "spine"), ("spine", "chest"), ("chest", "neck"), ("neck", "head"),
         ("chest", "shoulder.L"), ("shoulder.L", "elbow.L"), ("elbow.L", "wrist.L"),
         ("chest", "shoulder.R"), ("shoulder.R", "elbow.R"), ("elbow.R", "wrist.R"),
         ("hips", "hip.L"), ("hip.L", "knee.L"), ("knee.L", "ankle.L"),
         ("hips", "hip.R"), ("hip.R", "knee.R"), ("knee.R", "ankle.R")]
LENS_PARAMS = ("focal_mm", "fstop", "focus_distance", "focus_target_id", "shutter_angle", "white_balance_k")
AXES = ("sag", "lat", "long")
PHASE_K = (1, 2, 4)
GL_TO_CV = np.diag([1.0, -1.0, -1.0, 1.0])


def timeline(tr: Trace, labels: Optional[dict] = None) -> List[Tuple[str, int]]:
    """[(camera, global frame)] in proxy output order."""
    if labels and labels.get("reel"):
        return [(c, int(f)) for c, f in labels["reel"]]
    shots = tr.shot_list
    out = []
    for f in range(tr.f1 - tr.f0 + 1):
        g = f + tr.f0
        cover = [s for s in shots if s["frames"][0] <= g <= s["frames"][1]]
        s = cover[0] if cover else min(shots, key=lambda s: min(abs(g - s["frames"][0]), abs(g - s["frames"][1])))
        out.append((s["camera"], g))
    return out


def intrinsics(tr: Trace, cam: str, f: int, w: int, h: int) -> np.ndarray:
    c = tr.cameras[cam]
    lens = float(c["lens"][f])
    side = max(w, h) if c.get("sensor_fit", "AUTO") == "AUTO" else w
    fx = lens / float(c["sensor_width"]) * side
    return np.array([[fx, 0.0, w / 2], [0.0, fx, h / 2], [0.0, 0.0, 1.0]])


def plucker_map(K: np.ndarray, c2w: np.ndarray, w: int, h: int, stride: int = 1) -> np.ndarray:
    """[6, h/stride, w/stride] Plücker rays (d, o x d) through pixel-block centres; c2w in OpenGL axes."""
    us = (np.arange(0, w, stride) + stride / 2.0)
    vs = (np.arange(0, h, stride) + stride / 2.0)
    u, v = np.meshgrid(us, vs)
    x = (u - K[0, 2]) / K[0, 0]
    y = -(v - K[1, 2]) / K[1, 1]
    dirs = np.stack([x, y, -np.ones_like(x)], -1) @ c2w[:3, :3].T
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    o = c2w[:3, 3]
    m = np.cross(np.broadcast_to(o, dirs.shape), dirs)
    return np.concatenate([dirs, m], -1).transpose(2, 0, 1)


def _project(K: np.ndarray, c2w: np.ndarray, pts: np.ndarray) -> np.ndarray:
    pc = (pts - c2w[:3, 3]) @ c2w[:3, :3]
    depth = -pc[:, 2]
    d = np.where(np.abs(depth) > 1e-9, depth, 1e-9)
    u = K[0, 2] + K[0, 0] * pc[:, 0] / d
    v = K[1, 2] - K[1, 1] * pc[:, 1] / d
    return np.stack([u, v, depth], 1)


def export_conditions(out_dir: Path, proxy_res: Optional[Sequence[int]] = None, plucker_stride: int = 8) -> dict:
    """Write aux/conditions_<w>x<h>.npz (+ conditions.json) next to the proxy channels. Returns the json meta."""
    from PIL import Image, ImageDraw

    out_dir = Path(out_dir)
    aux = out_dir / "aux"
    aux.mkdir(parents=True, exist_ok=True)
    tr = Trace(out_dir / "trace.json")
    labels = json.loads((aux / "labels.json").read_text()) if (aux / "labels.json").exists() else None
    if proxy_res is None:
        proxy_res = (labels or {}).get("proxy_res") or [336, 192]
    pw, ph = int(proxy_res[0]), int(proxy_res[1])
    tl = timeline(tr, labels)
    actors = list(tr.actors)
    # the visibility channel follows the *subjects*: swarms when the scene has no actors (see the module docstring)
    subjects = actors or list(tr.swarms)
    n, A, S = len(tl), len(actors), len(subjects)
    s = max(1, int(plucker_stride))
    gh, gw = len(range(0, ph, s)), len(range(0, pw, s))
    arr = {"frame": np.zeros(n, np.int32), "K": np.zeros((n, 3, 3)), "c2w": np.zeros((n, 4, 4)),
           "c2w_cv": np.zeros((n, 4, 4)), "logf": np.zeros(n, np.float32),
           "plucker": np.zeros((n, 6, gh, gw), np.float16), "phase": np.zeros((n, A, 3, 2 * len(PHASE_K)), np.float32),
           "turns": np.zeros((n, A, 3), np.float32), "visible": np.zeros((n, S), bool),
           "skel2d": np.zeros((n, A, len(JOINTS), 3), np.float32), "skeleton": np.zeros((n, ph, pw), np.uint8),
           **{k: np.zeros(n, np.float32) for k in LENS_PARAMS}}
    rc = {a: np.stack([tr.rot_cums(a, ax) for ax in AXES], 1) for a in actors}
    from .scoc import lens_params

    lp = lens_params(tr, labels, n)
    for k in LENS_PARAMS:
        arr[k] = lp[k]
    for i, (cam, g) in enumerate(tl):
        f = g - tr.f0
        K = intrinsics(tr, cam, f, pw, ph)
        M = np.asarray(tr.cameras[cam]["matrix_world"][f], float)
        arr["frame"][i], arr["K"][i], arr["c2w"][i], arr["c2w_cv"][i] = g, K, M, M @ GL_TO_CV
        arr["logf"][i] = np.log(float(tr.cameras[cam]["lens"][f]) / 36.0)
        arr["plucker"][i] = plucker_map(K, M, pw, ph, s).astype(np.float16)
        img = Image.new("L", (pw, ph), 0)
        draw = ImageDraw.Draw(img)
        order = []
        for k, a in enumerate(actors):
            th = np.radians(rc[a][f])                                    # [3] per axis
            arr["phase"][i, k] = np.concatenate([[np.sin(m * th), np.cos(m * th)] for m in PHASE_K], 0).T
            arr["turns"][i, k] = rc[a][f] / 360.0
            jd = tr.actors[a]["joints"]
            pts = np.array([jd[j][f] if j in jd else [np.nan] * 3 for j in JOINTS], float)
            uvd = _project(K, M, pts)
            arr["skel2d"][i, k] = uvd
            front = uvd[:, 2] > 1e-3
            inside = front & (uvd[:, 0] >= 0) & (uvd[:, 0] <= pw) & (uvd[:, 1] >= 0) & (uvd[:, 1] <= ph)
            vis = bool(tr.actors[a].get("visible", [True] * (f + 1))[f])
            arr["visible"][i, k] = vis and bool(inside.any())
            if vis and front.any():
                order.append((float(np.nanmean(uvd[front, 2])), k, uvd))
        for _, k, uvd in sorted(order, reverse=True):                     # far first, near on top
            idx = {j: n_ for n_, j in enumerate(JOINTS)}
            for a_, b_ in BONES:
                p, q = uvd[idx[a_]], uvd[idx[b_]]
                if p[2] > 1e-3 and q[2] > 1e-3 and np.isfinite(p).all() and np.isfinite(q).all():
                    draw.line([(float(p[0]), float(p[1])), (float(q[0]), float(q[1]))], fill=k + 1, width=1)
        for k, name in enumerate(subjects):                               # swarms: centroid + bounding radius
            if name in tr.actors:
                continue
            c = (tr.swarms.get(name) or {}).get("centroid")
            if c is None or f >= len(c) or c[f] is None:
                continue
            u, v, d = _project(K, M, np.asarray([c[f]], float))[0]
            r = float((tr.swarms[name].get("radius") or [0.0])[min(f, len(tr.swarms[name]["radius"]) - 1)] or 0.0)
            rp = r * K[0, 0] / max(d, 1e-3) if d > 1e-3 else 0.0          # the swarm's screen radius, proxy px
            arr["visible"][i, k] = bool(d > 1e-3 and -rp <= u <= pw + rp and -rp <= v <= ph + rp)
        arr["skeleton"][i] = np.asarray(img)
    name = f"conditions_{pw}x{ph}"
    np.savez_compressed(aux / f"{name}.npz", **arr)
    meta = {"file": f"{name}.npz", "frames": n, "proxy_res": [pw, ph], "actors": actors, "joints": JOINTS,
            "bones": BONES, "phase_axes": list(AXES), "phase_k": list(PHASE_K),
            "visible_subjects": subjects,
            "visible_layout": "visible[frame, k] follows 'visible_subjects' (actors, else the swarms): true when "
                              "the subject is in front of the camera and inside the frame",
            "phase_layout": "phase[..., axis, :] = [sin(th), cos(th), sin(2 th), cos(2 th), sin(4 th), cos(4 th)]",
            "plucker_stride": s, "plucker_grid": [gw, gh],
            "cameras": [c for c, _ in tl],
            "lens_params": list(LENS_PARAMS),
            "conventions": "K: OpenCV pixels (u right, v down). c2w: Blender/OpenGL camera (x right, y up, -z view), "
                           "Z-up world, metres. c2w_cv = c2w @ diag(1,-1,-1,1). logf = log(lens_mm/36). "
                           "rot_cum: unwrapped body rotation (deg) about body X (sag), Y (lat), Z (long). "
                           "focal_mm/fstop/focus_distance/shutter_angle/white_balance_k: per-frame camera metadata; "
                           "the proxy renderer is a pinhole, so they are conditions, not something you can see in "
                           "shaded (see render/scoc.py for the defocus channel)."}
    (aux / "conditions.json").write_text(json.dumps(meta, indent=1))
    return meta
