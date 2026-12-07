"""Subject visibility from the label pass (instance ids) — the occlusion check that trace-only specs lack.

``assert_in_frame`` / ``assert_actor_in_frame`` test projections, so an actor hidden behind a desk still
"is in frame". With the instance channel (three.js label pass, both entries; cwm aux) we count the pixels
that really belong to each actor:

  frac   = actor pixels / frame pixels
  ratio  = actor pixels / expected pixels, expected = projected body height x max(width, 0.35 x height)
           (clipped to the frame) — ~0.3-0.6 for an unoccluded person, → 0 when hidden.

Used by the Coder's preview tool (per frame) and by the dailies review (per shot, from aux/), which turns
"storyboard says S1 is in shot2 but S1 is hidden" into a coder issue.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np

from .trace import Trace

MIN_RATIO = 0.12        # median visible / expected body area over a shot below this -> issue
MIN_FRAC = 0.0005       # … or median share of the frame below this (0.05 %) while projected in frame


def actor_ids_for(actor: str, instances: Dict[str, int]) -> List[int]:
    """Instance ids drawn as part of ``actor``: the object itself plus DSL attachments named <actor>_*."""
    return [i for n, i in instances.items() if n == actor or n.startswith(actor + "_")]


def expected_px(tr: Trace, cam: str, actor: str, t: float, w: int, h: int) -> float:
    e = tr.actor_extent(cam, actor, t)
    bb = e.get("bbox")
    if not bb:
        return 0.0
    x0, y0, x1, y1 = bb
    bh = (y1 - y0) * h
    cx, bw = (x0 + x1) / 2 * w, max((x1 - x0) * w, 0.35 * bh)
    xa, xb = max(cx - bw / 2, 0), min(cx + bw / 2, w)
    ya, yb = max(y0 * h, 0), min(y1 * h, h)
    return max(xb - xa, 0) * max(yb - ya, 0)


def frame_visibility(tr: Trace, cam: str, t: float, inst: np.ndarray, instances: Dict[str, int],
                     actors: Optional[Iterable[str]] = None) -> Dict[str, dict]:
    h, w = inst.shape
    out = {}
    for a in actors if actors is not None else tr.actors:
        ids = actor_ids_for(a, instances)
        px = float(np.isin(inst, ids).sum()) if ids else 0.0
        exp = expected_px(tr, cam, a, t, w, h)
        out[a] = {"frac": px / (w * h), "ratio": (px / exp) if exp > 0 else (1.0 if px else 0.0), "expected": exp}
    return out


def _aux_frames(aux: Path, tr: Trace) -> Optional[tuple]:
    npz, lj = next(iter(sorted(aux.glob("proxy_*.npz"))), None), aux / "labels.json"
    if npz is None or not lj.exists():
        return None
    labels = json.loads(lj.read_text())
    inst = np.load(npz)["instance"]
    reel = labels.get("reel")                 # main.js: npz frames follow the edited reel [[camera, frame]…]
    index = {(c, int(f)): i for i, (c, f) in enumerate(reel)} if reel else None
    return inst, {k: int(v) for k, v in (labels.get("instances") or {}).items()}, index


def shot_visibility(tr: Trace, aux_dir, step: int = 3) -> Dict[str, Dict[str, dict]]:
    """{shot: {actor: {frac, ratio, in_frame}}} medians over the shot's frames (every ``step``-th frame) from
    out/aux (proxy npz + labels.json). Empty when the run has no label channel."""
    got = _aux_frames(Path(aux_dir), tr)
    if not got:
        return {}
    inst, instances, index = got
    res: Dict[str, Dict[str, dict]] = {}
    for s in tr.shot_list:
        cam, (f0, f1) = s["camera"], s["frames"]
        rows: Dict[str, List[dict]] = {a: [] for a in tr.actors}
        for f in range(f0, f1 + 1, step):
            i = index.get((cam, f)) if index is not None else f
            if i is None or i >= len(inst):
                continue
            t = f / tr.fps
            for a, v in frame_visibility(tr, cam, t, inst[i], instances).items():
                v["in_frame"] = tr.actor_extent(cam, a, t).get("in_frame", 0.0)
                rows[a].append(v)
        res[s["name"]] = {a: {k: float(np.median([r[k] for r in rs])) for k in ("frac", "ratio", "in_frame")}
                          for a, rs in rows.items() if rs}
    return res


def swarm_visibility(tr: Trace, step: int = 3) -> Dict[str, Dict[str, dict]]:
    """{shot: {swarm: {in_frame, frac, ratio}}} for scenes whose subject is a swarm, not an actor.

    An actor-less scene (a bat swarm, a flock, traffic) has no label-pass pixels per body, so
    ``shot_visibility`` is empty and "is the subject on screen?" goes unmeasured. What the trace does
    carry per frame is the swarm's centroid, radius and its own visible-member count, so:
    ``in_frame`` = share of the shot's frames whose centroid is in front of the camera and inside the
    frame; ``frac`` = the median share of the swarm's members the engine reports visible."""
    out: Dict[str, Dict[str, dict]] = {}
    if not tr.swarms:
        return out
    for s in tr.shot_list:
        cam, (f0, f1) = s["camera"], s["frames"]
        row: Dict[str, dict] = {}
        for name, sw in tr.swarms.items():
            cen = sw.get("centroid") or []
            front = inside = 0
            nv: List[float] = []
            for f in range(f0, f1 + 1, max(int(step), 1)):
                i = f - tr.f0
                vis = (sw.get("visible") or [])
                if i < len(vis):
                    nv.append(float(vis[i]))
                if i >= len(cen) or cen[i] is None:
                    continue
                x, y, d = tr.project(cam, cen[i], f / tr.fps)
                if np.isfinite(x) and d > 1e-3:
                    front += 1
                    if 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0:
                        inside += 1
            if not front:
                continue
            n = max(float(sw.get("count") or 1), 1.0)
            row[name] = {"in_frame": inside / front, "frac": float(np.median(nv) / n) if nv else 0.0,
                         "ratio": float(np.median(nv) / n) if nv else 0.0,
                         "frames": front, "count": int(sw.get("count") or 0)}
        if row:
            out[s["name"]] = row
    return out


def subject_visibility(tr: Trace, aux_dir, step: int = 3) -> Dict[str, Dict[str, dict]]:
    """Label-pass visibility per actor **plus** swarm visibility: never an empty set for a scene whose
    subjects are not actors (see :func:`swarm_visibility`)."""
    vis = shot_visibility(tr, aux_dir, step=step)
    for shot, row in swarm_visibility(tr, step=step).items():
        vis.setdefault(shot, {}).update(row)
    return vis


def required_subjects(storyboard: str, shots: Iterable[str], actors: Iterable[str],
                      extras: Iterable[str] = ()) -> Dict[str, List[str]]:
    """Actors (and, with ``extras``, swarms / props) each shot must show, from the storyboard's Shot list:
    the "must show" column when the table has one, else any id named in the row."""
    m = re.search(r"##\s*Shot list(.*?)(\n##\s|\Z)", storyboard, re.S | re.I)
    body = m.group(1) if m else ""
    shots, actors = list(shots), list(actors) + list(extras)
    out: Dict[str, List[str]] = {}
    col = None
    for line in body.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 2:
            continue
        if col is None and cells[0].lower().strip("`* ") == "shot":
            col = next((k for k, c in enumerate(cells) if "must show" in c.lower()), None)
            continue
        name = cells[0].strip("`* ")
        if name not in shots:
            continue
        text = cells[col] if col is not None and col < len(cells) else " ".join(cells[1:])
        out[name] = [a for a in actors if re.search(rf"(?<![\w]){re.escape(a)}(?![\w])", text)]
    return out


def visibility_issues(vis: Dict[str, Dict[str, dict]], required: Dict[str, List[str]],
                      min_ratio: float = MIN_RATIO, min_frac: float = MIN_FRAC, camera_free: bool = False) -> List[dict]:
    """camera_free ([ir].camera_owner = coder): the fix may move / re-aim the camera too (focal and the Shot list's
    size / angle stay)."""
    fix = ("fix the staging (move / re-pose the subject or the occluder) or re-place the camera (keep the focal "
           "and the Shot list's size / angle)") if camera_free else \
        ("fix the staging first (move / re-pose the subject or the occluder) or slide the camera sideways — keep the "
         "storyboard's camera height, tilt, focal and shot size")
    issues = []
    for shot, actors in required.items():
        for a in actors:
            v = (vis.get(shot) or {}).get(a)
            if v is None or v["in_frame"] < 0.3:      # off-screen by design / projection: the spec's business
                continue
            if v["ratio"] < min_ratio or v["frac"] < min_frac:
                issues.append({
                    "owner": "coder", "category": "camera", "shot": shot,
                    "description": f"{a} is required in {shot} (storyboard shot list) but is mostly hidden: only "
                                   f"{v['frac'] * 100:.2f}% of the frame / {v['ratio'] * 100:.0f}% of its body area "
                                   "is visible (occluded by set pieces or cropped)",
                    "evidence": f"label pass, median over the shot: frac={v['frac']:.4f} ratio={v['ratio']:.2f} "
                                f"(threshold ratio<{min_ratio} or frac<{min_frac}); {fix}"})
    return issues


def fx_occlusion(tr: Trace, aux_dir, step: int = 2) -> Dict[str, Dict[str, dict]]:
    """{shot: {actor: {peak, t, by}}} from the label pass: effect pixels (props with semantic "effect") nearer the
    camera than the actor's chest inside the actor's expected body box, as a share of that body area - how much of
    the person an effect hides in the render. Empty without a label channel."""
    aux = Path(aux_dir)
    npz = next(iter(sorted(aux.glob("proxy_*.npz"))), None)
    lj = aux / "labels.json"
    if npz is None or not lj.exists():
        return {}
    labels = json.loads(lj.read_text())
    z = np.load(npz)
    if "depth_log" not in z.files:
        return {}
    inst, dlog = z["instance"], z["depth_log"]
    instances = {k: int(v) for k, v in (labels.get("instances") or {}).items()}
    fx = {i: n for n, i in instances.items() if (tr.props.get(n) or {}).get("semantic") == "effect"}
    if not fx:
        return {}
    dn = labels.get("depth") or {}
    near, far = float(dn.get("near", 0.1)), float(dn.get("far", 200.0))
    reel = labels.get("reel")
    index = {(c, int(f)): i for i, (c, f) in enumerate(reel)} if reel else None
    ids = np.array(sorted(fx))
    res: Dict[str, Dict[str, dict]] = {}
    for s in tr.shot_list:
        cam, (f0, f1) = s["camera"], s["frames"]
        row: Dict[str, dict] = {}
        for f in range(f0, f1 + 1, step):
            i = index.get((cam, f)) if index is not None else f
            if i is None or i >= len(inst):
                continue
            t = f / tr.fps
            im = inst[i]
            h, w = im.shape
            for a in tr.actors:
                if not tr.visible(a, t):
                    continue
                e = tr.actor_extent(cam, a, t)
                bb, exp = e.get("bbox"), expected_px(tr, cam, a, t, w, h)
                if not bb or exp <= 0 or e.get("in_frame", 0) < 0.3:
                    continue
                x0, y0, x1, y1 = bb
                bh = (y1 - y0) * h
                cx, bw = (x0 + x1) / 2 * w, max((x1 - x0) * w, 0.35 * bh)
                xa, xb = int(max(cx - bw / 2, 0)), int(min(cx + bw / 2, w))
                ya, yb = int(max(y0 * h, 0)), int(min(y1 * h, h))
                if xb <= xa or yb <= ya:
                    continue
                d_act = tr.project(cam, tr.point(f"{a}.chest", t), t)[2]
                box = im[ya:yb, xa:xb]
                dep = near * np.exp(dlog[i, ya:yb, xa:xb] / 65535.0 * np.log(far / near))
                m = np.isin(box, ids) & (dep < d_act)
                share = float(m.sum()) / exp
                if share > row.get(a, {}).get("peak", 0.0):
                    vals, cnt = np.unique(box[m], return_counts=True)
                    by = [fx[int(v)] for v in vals[np.argsort(-cnt)][:3]]
                    row[a] = {"peak": min(share, 1.0), "t": t, "by": by}
        if row:
            res[s["name"]] = row
    return res


def format_fx_occlusion(occ: Dict[str, Dict[str, dict]], min_peak: float = 0.15) -> str:
    rows = [f"{shot} {a}: {v['peak'] * 100:.0f}% of the body area at {v['t']:.2f}s by {', '.join(v['by'])}"
            for shot, r in occ.items() for a, v in r.items() if v["peak"] >= min_peak]
    return ("effects in front of people (label pass, peak per shot: effect pixels nearer the camera than the person "
            "inside the person's body box / expected body area): " + "; ".join(rows)) if rows else ""


def format_visibility(vis: Dict[str, Dict[str, dict]]) -> str:
    if not vis:
        return ""
    lines = ["subject visibility (label pass, median per shot: % of frame | visible/expected body area):"]
    for shot, actors in vis.items():
        lines.append(f"  {shot}: " + ", ".join(f"{a} {v['frac'] * 100:.1f}%|{v['ratio']:.2f}"
                                               + ("" if v["in_frame"] >= 0.3 else " (off)")
                                               for a, v in actors.items()))
    return "\n".join(lines)
