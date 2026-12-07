"""Board facts: what the storyboard's own staging gives through its own cameras, measured before the motion prior.

The Lite Planner compiles the Director's Stage block in about a second. The host then bakes the plan seed (the
board's cameras and the plan's root paths, standing bodies, no HY prior) and measures each shot with the rulers that
the shot-contract tests and the dailies review use later (checks.shot_contract, checks.camera.measured_size):

  * the declared shot size against the measured size, plus the distance (or the focal) the declared size needs;
  * the share of the shot each must-show person is on screen, the focus subject's head, and a foreground body;
  * the screen layout (head positions) at the start / middle / end, and where a must-show person leaves the frame;
  * how close the camera gets to every body and whether someone passes behind the lens;
  * each person's root speed.

Pure measurement, no LLM. A FLAG only marks a declaration that the board's own numbers do not give, so the Director
reads those first; what to change is the Director's call (Director.self_check). Composition is free text: the host
does not parse it, it only puts the measured layout next to it. A camera inside the set is not reported: the seed's set
pieces are the plan's boxes (an interior reads as a solid room), the Coder's L0 test checks the real set.
"""
from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import List, Optional

import numpy as np

CLEAR_M = 0.3          # camera to the nearest body point below this: FLAG (the lens is inside / brushing a person)
SAMPLES = 9            # per shot
MAX_CHARS = 3500


def _inside(x: float, y: float, depth: float) -> bool:
    return depth > 0 and bool(np.isfinite(x) and np.isfinite(y)) and 0 <= x <= 1 and 0 <= y <= 1


def _edge(x: float, y: float, depth: float) -> str:
    if not depth > 0:
        return "behind the camera"
    if x < 0:
        return "left edge"
    if x > 1:
        return "right edge"
    return "top edge" if y < 0 else "bottom edge"


def _times(t0: float, t1: float, n: int = SAMPLES) -> List[float]:
    return [t0 + (t1 - t0) * (k + 0.5) / n for k in range(n)]


def _speeds(tr, actor: str, t0: float, t1: float) -> Optional[dict]:
    """Root speed over the shot (m/s): mean and the peak of 0.25 s windows (a one-frame step is not a run)."""
    fs = list(tr.frames(t0, t1 - 0.5 / tr.fps))
    if len(fs) < 3:
        return None
    xy = np.asarray([tr.root(actor, f / tr.fps)[:2] for f in fs], float)
    step = np.linalg.norm(np.diff(xy, axis=0), axis=1) * tr.fps
    w = max(1, int(round(0.25 * tr.fps)))
    peak = float(np.convolve(step, np.ones(w) / w, mode="valid").max()) if len(step) >= w else float(step.max())
    return {"mean": round(float(step.mean()), 2), "peak": round(peak, 2),
            "travel_m": round(float(np.linalg.norm(xy[-1] - xy[0])), 2)}


def _needed(tr, cam: str, actor: str, want: str, t: float) -> Optional[dict]:
    """Distance at the shot's focal, and focal at the current distance, that make ``actor`` read as ``want``."""
    from ..render.scene_dsl.pvgdsl.camhelp import distance_for_size

    try:
        focal = tr.lens(cam, t)
        h = tr.height(actor)
        need_d = distance_for_size(want, h, focal, res=(tr.W, tr.H))
        mid = np.asarray(tr.root(actor, t), float) + np.array([0.0, 0.0, 0.6 * h])
        d = float(np.linalg.norm(np.asarray(tr.cam_pos(cam, t), float) - mid))
    except (KeyError, ValueError, TypeError, ZeroDivisionError):
        return None
    return {"focal": round(focal, 1), "distance_m": round(d, 2), "distance_needed_m": round(need_d, 2),
            "focal_needed": round(focal * d / need_d) if need_d > 0 else None}


def shot_facts(tr, sb: str) -> List[dict]:
    """One dict per shot of the trace: measured facts + the flags (see the module doc)."""
    from ..checks.camera import measured_size
    from ..checks.shot_contract import HEAD_SHARE, declarations, measure

    try:
        decls = {d.shot: d for d in declarations(sb, tr)}
    except Exception:  # noqa: BLE001 — an unparsable Shot list still gets the geometric facts
        decls = {}
    try:
        from ..storyboard import shot_lens

        cont = {r["shot"]: bool(r.get("continues")) for r in shot_lens(sb, fps=tr.fps)}
    except Exception:  # noqa: BLE001
        cont = {}
    out = []
    for s in tr.shot_list:
        name, cam = s["name"], s["camera"]
        t0, t1 = float(s["t"][0]), float(s["t"][1])
        if cam not in tr.cameras or t1 <= t0:
            continue
        d = decls.get(name)
        tm = (t0 + t1) / 2
        row: dict = {"shot": name, "camera": cam, "t": [round(t0, 2), round(t1, 2)],
                     "focal": round(tr.lens(cam, tm), 1), "flags": [], "info": []}
        ms = measure(tr, d) if d else {}
        must = [a for a in (d.must if d else {}) if a in tr.actors]
        actors = [a for a in tr.actors if a in must or tr.visible(a, tm)]
        # -- size
        sz = ms.get("size")
        if sz:
            row["size"] = sz
            if not sz["ok"]:
                need = _needed(tr, cam, d.subject, sz["want"], tm)
                row["flags"].append(
                    f"size: declared {sz['want']} of {d.subject}, the board's camera gives "
                    f"{'/'.join(map(str, sz['measured']))}"
                    + (f" ({d.subject} at {need['distance_m']} m, {need['focal']:g} mm; {sz['want']} needs "
                       f"~{need['distance_needed_m']} m at {need['focal']:g} mm, or ~{need['focal_needed']} mm at "
                       f"{need['distance_m']} m)" if need else ""))
        if d and cont.get(name) and d.subject in tr.actors:
            lb = measured_size(tr, cam, d.subject, t0 + 0.5 / tr.fps)[0]
            row["info"].append(f"continues from the previous shot (no cut): opens at {lb or '?'} on {d.subject}"
                               + (f", declared {'→'.join(d.sizes)}" if d.sizes else ""))
        # -- must-show / head / foreground
        for a, v in (ms.get("visible") or {}).items():
            if v["share"] < v["min_share"]:
                row["flags"].append(f"frame: must-show {a} on screen {v['share'] * 100:.0f}% of the shot "
                                    f"(needs >= {v['min_share'] * 100:.0f}%)")
        if ms.get("head") is not None and ms["head"] < HEAD_SHARE:
            row["flags"].append(f"frame: {d.subject}'s head in frame {ms['head'] * 100:.0f}% of the shot")
        for a in sorted(d.fg if d else []):
            if a in tr.actors:
                pts = tr.body_points(a, tm)
                share = sum(_inside(*tr.project(cam, p, tm)) for p in pts) / max(len(pts), 1)
                row["info"].append(f"foreground {a}: {share * 100:.0f}% of the body on screen at mid-shot")
        for k in ("elevation", "azimuth"):
            m = ms.get(k)
            if m and not m["ok"]:
                row["info"].append(f"{k}: declared {m['want']}, measured {m['measured']}")
        # -- layout, exits, clearance
        ts = _times(t0, t1)
        lay = []
        for label, t in (("start", ts[0]), ("mid", ts[len(ts) // 2]), ("end", ts[-1])):
            heads = []
            for a in must or actors:
                if tr.visible(a, t):
                    x, y, dep = tr.project(cam, tr.point(f"{a}.head", t), t)
                    heads.append(f"{a} ({x:.2f},{y:.2f})" if _inside(x, y, dep) else f"{a} off ({_edge(x, y, dep)})")
            if heads:
                lay.append(f"{label} " + ", ".join(heads))
        if lay:
            row["layout"] = "heads x,y (0..1, y down): " + " | ".join(lay)
        exits = []
        for a in must:
            was_in = False
            for t in ts:
                if not tr.visible(a, t):
                    continue
                x, y, dep = tr.project(cam, tr.point(f"{a}.head", t), t)
                if _inside(x, y, dep):
                    was_in = True
                elif was_in:
                    exits.append(f"{a} leaves by the {_edge(x, y, dep)} at {t:.1f}s")
                    break
        if exits:
            row["info"].append("; ".join(exits))
        for a in actors:
            best, when, behind = math.inf, None, None
            for t in ts:
                if not tr.visible(a, t):
                    continue
                c = np.asarray(tr.cam_pos(cam, t), float)
                dist = float(np.linalg.norm(np.asarray(tr.body_points(a, t), float) - c, axis=1).min())
                if dist < best:
                    best, when = dist, t
                if behind is None and a in must and dist < 3.0 \
                        and tr.project(cam, tr.point(f"{a}.head", t), t)[2] <= 0:
                    behind = t
            if when is not None and best < CLEAR_M:
                row["flags"].append(f"camera: {best:.2f} m from {a}'s body at {when:.1f}s (the lens is in the person)")
            elif behind is not None:
                row["info"].append(f"{a} passes behind the camera at {behind:.1f}s ({best:.2f} m closest)")
        sp = []
        for a in actors:
            v = _speeds(tr, a, t0, t1)
            if v and v["peak"] >= 0.5:
                sp.append(f"{a} {v['mean']:g} m/s mean, {v['peak']:g} peak, {v['travel_m']:g} m")
        if sp:
            row["speeds"] = "; ".join(sp)
        out.append(row)
    return out


def flagged(rows: List[dict]) -> List[dict]:
    return [r for r in rows if r["flags"]]


def format_facts(rows: List[dict], limit: int = MAX_CHARS, only_flags: bool = False) -> str:
    """Flagged shots in full, the others one line each (only_flags: just the flagged shots)."""
    lines = []
    for r in rows:
        head = f"{r['shot']} {r['camera']} {r['focal']:g}mm {r['t'][0]}-{r['t'][1]}s"
        sz = r.get("size")
        szt = f" size {sz['want']} measured {'/'.join(map(str, sz['measured']))}" if sz else ""
        if r["flags"]:
            lines.append(f"- {head}:{szt}")
            lines += [f"    FLAG {f}" for f in r["flags"]]
            lines += [f"    {i}" for i in r["info"]]
            if r.get("layout"):
                lines.append("    " + r["layout"])
            if r.get("speeds"):
                lines.append("    speeds: " + r["speeds"])
        elif not only_flags:
            extra = [*r["info"][:2], *([r["speeds"]] if r.get("speeds") else [])]
            lines.append(f"- {head} ok:{szt}" + ("; " + "; ".join(extra) if extra else ""))
            if r.get("layout"):
                lines.append("    " + r["layout"])
    text = "\n".join(lines)
    return text if len(text) <= limit else text[:limit - 20] + "\n... (truncated)"


def bake(p, renderer, tag: str) -> Path:
    """The plan seed (board cameras + plan blocking, no prior) baked without rendering; -> trace.json."""
    from .. import assist
    from ..storyboard import shot_lens
    from .skeleton import seed

    work = Path(p.root) / "logs" / "board_facts" / tag
    if work.exists():
        shutil.rmtree(work)
    code = work / "shot_code"
    code.mkdir(parents=True)
    lens = []
    if assist.enabled("optics") and p.storyboard.exists():
        lens = shot_lens(p.storyboard.read_text(), fps=float(json.loads(p.ir_path.read_text()).get("fps") or 24.0))
    seed(p.ir_path, code, lens=lens)
    r = renderer.run(code, work / "bake", mode="preview", render=False)
    if not r.ok:
        raise RuntimeError("seed does not bake: " + (r.error_report or "")[-600:])
    return work / "bake" / "trace.json"


def run(p, renderer, tag: str) -> dict:
    """-> {ok, shots, flagged, text} (never raises; ok False with the error when the seed cannot be measured).
    Kept as 01_storyboard/board_facts_<tag>.json for the run record."""
    from ..checks.trace import Trace

    try:
        tr = Trace(bake(p, renderer, tag))
        rows = shot_facts(tr, p.read(p.storyboard))
    except Exception as e:  # noqa: BLE001 — a measurement problem must never stop the production
        return {"ok": False, "tag": tag, "error": f"{type(e).__name__}: {e}"[:800]}
    res = {"ok": True, "tag": tag, "shots": rows, "flagged": [r["shot"] for r in flagged(rows)],
           "text": format_facts(rows)}
    try:
        (p.storyboard_dir / f"board_facts_{tag}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    except OSError:
        pass
    return res
