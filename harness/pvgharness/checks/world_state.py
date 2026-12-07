"""Built-in world-state tests (pvgharness/worldstate.py): the declaration (keys + tolerance) vs what the engine
did — trace.json["world_state"] (per-frame values the page / bake used), the props' per-frame boxes (transform
bindings, measured by the engine probe) and the HUD fill measured from the composited pixels (render/hud.py).

Same pattern as checks/lens.py: declared (storyboard / IR) x evaluated (trace), added by
Production.builtin_tests whenever shot_code/world_state.json exists. Category ``scene`` -> issues go to the
Coder (a missing / misnamed bound object is the scene code's problem)."""

from __future__ import annotations

import json
import math
from typing import List, Optional

import numpy as np

from .. import worldstate as wsm
from ..render import minimap as mmr
from .base import fail_if

POS_TOL_M = 0.005          # bbox centre vs the bound offset
SCALE_TOL = 0.02           # relative extent vs the bound scale
HUD_TOL_PX = 2             # measured bar fill vs the declared value
MINIMAP_TOL_PX = 3         # measured player pixel vs re-projected root/yaw


def _ws(tr) -> dict:
    d = tr.d.get("world_state")
    fail_if(not d, "the trace has no world_state: shot_code/world_state.json was not applied by the renderer "
                   "(re-render; the file is written by the harness)")
    return d


def _slope(st: dict) -> float:
    ks = st["keys"]
    return max([abs(b[1] - a[1]) / (b[0] - a[0]) for a, b in zip(ks, ks[1:]) if b[0] > a[0]] or [0.0])


def check_keys(tr, ws: dict) -> dict:
    d = _ws(tr)
    got, bad = {}, []
    n = min(tr.n_frames, int(d.get("frames") or tr.n_frames))
    for st in ws.get("states") or []:
        vals = (d.get("states") or {}).get(st["id"], {}).get("values")
        if not vals:
            bad.append(f"{st['id']}: not in the trace")
            continue
        slack = _slope(st) * 0.5 / tr.fps          # a key between two frames
        rows = []
        for t, v in st["keys"]:
            f = min(max(int(round(t * tr.fps)), 0), n - 1)
            x = float(vals[f])
            rows.append([t, v, round(x, 4)])
            if abs(x - v) > st["tol"] + slack + 1e-9:
                bad.append(f"{st['id']} at t={t:g}s (f{f}): {x:.4g} {st.get('unit', '')} vs declared {v:g} ±{st['tol']:g}")
        got[st["id"]] = rows
    fail_if(bool(bad), "world state off its keys: " + "; ".join(bad))
    return got


def check_continuous(tr, ws: dict) -> dict:
    """Monotonic as declared and no jump between consecutive frames (切镜不重置): |Δ| per frame ≤ max_step (default
    1.5 × the steepest key segment / fps)."""
    d = _ws(tr)
    cuts = {s["frames"][0] for s in tr.shot_list[1:]}
    got, bad = {}, []
    for st in ws.get("states") or []:
        vals = np.asarray((d.get("states") or {}).get(st["id"], {}).get("values") or [], float)[:tr.n_frames]
        if len(vals) < 2:
            continue
        dv = np.diff(vals)
        lim = st.get("max_step") or (1.5 * _slope(st) / tr.fps + 1e-6)
        k = int(np.argmax(np.abs(dv)))
        got[st["id"]] = {"max_step": round(float(abs(dv[k])), 6), "at_frame": k + 1, "limit": round(float(lim), 6)}
        if abs(dv[k]) > lim:
            bad.append(f"{st['id']}: jumps {dv[k]:+.4g} at f{k + 1}" + (" (a cut)" if k + 1 in cuts else "")
                       + f" > {lim:.4g}/frame")
        mono = st.get("monotonic", "none")
        if mono == "inc" and (dv < -1e-9).any():
            f = int(np.argmax(dv < -1e-9)) + 1
            bad.append(f"{st['id']}: declared increasing, goes down at f{f}")
        if mono == "dec" and (dv > 1e-9).any():
            f = int(np.argmax(dv > 1e-9)) + 1
            bad.append(f"{st['id']}: declared decreasing, goes up at f{f}")
    fail_if(bool(bad), "world state not continuous: " + "; ".join(bad))
    return got


def _boxes(tr, ent: str):
    p = tr.props.get(ent)
    if p is None:
        return None
    lo, hi = p.get("bbox_min_t"), p.get("bbox_max_t")
    if not lo:
        lo, hi = [p["bbox_min"]] * tr.n_frames, [p["bbox_max"]] * tr.n_frames
    return np.asarray(lo, float)[:tr.n_frames], np.asarray(hi, float)[:tr.n_frames]


def _turns(tr, ent: str, tol_deg: float = 1.0) -> bool:
    """The prop's root rotates over the clip (trace quat_t), e.g. a staff in a moving hand."""
    q = (tr.props.get(ent) or {}).get("quat_t")
    if not q:
        return False
    q = np.asarray(q, float)
    dots = np.clip(np.abs(q @ q[0]) / np.maximum(np.linalg.norm(q, axis=1) * np.linalg.norm(q[0]), 1e-12), 0.0, 1.0)
    return bool((2 * np.degrees(np.arccos(dots)) > tol_deg).any())


def check_bindings(tr, ws: dict) -> dict:
    """Entity-level pos_* / scale* bindings: the engine-measured box of the target follows the bound value
    (offset of the box centre / ratio of the extent, relative to frame 0). Part / material / world bindings:
    present in the trace (applied every frame by the harness, not measurable from boxes)."""
    d = _ws(tr)
    got, bad = {}, []
    applied = d.get("bindings") or {}
    n = tr.n_frames
    for b in ws.get("bindings") or []:
        if b["id"] not in applied:
            bad.append(f"{b['id']}: not applied (missing from trace world_state)")
            continue
        ent, part = wsm.split_target(b["target"])
        ch = b["channel"]
        if wsm.channel_kind(ch) != "transform" or part is not None or ch == "visible":
            got[b["id"]] = "applied by the harness"
            continue
        bx = _boxes(tr, ent)
        if bx is None:
            bad.append(f"{b['id']}: target {ent!r} is not a prop in the trace (build / register it with exactly this id)")
            continue
        if _turns(tr, ent):
            # a held / turning prop: its world box changes with the hand's rotation, so neither the box centre nor
            # its extent along a world axis measures the bound value (the injection itself is host code)
            got[b["id"]] = "applied by the harness (target turns: world box not comparable)"
            continue
        lo, hi = bx
        out = np.asarray([wsm.map_value(b["map"], v) for v in (d["states"][b["state"]]["values"][:n])], float)
        m = min(len(out), len(lo))
        if ch.startswith("pos_"):
            ax = "xyz".index(ch[-1])
            c = (lo[:m, ax] + hi[:m, ax]) / 2
            err = np.abs((c - c[0]) - (out[:m] - out[0]))
            k = int(np.argmax(err))
            got[b["id"]] = {"max_err_m": round(float(err[k]), 5), "at_frame": k}
            if err[k] > POS_TOL_M:
                bad.append(f"{b['id']}: {ent} box centre {('xyz')[ax]} moved {c[k] - c[0]:+.3f} m by f{k}, the bound "
                           f"state says {out[k] - out[0]:+.3f} m")
        else:
            ext = hi[:m] - lo[:m]
            ax = int(np.argmax(ext[0])) if ch == "scale" else "xyz".index(ch[-1])
            ratio = ext[:, ax] / max(ext[0, ax], 1e-9)
            want = out[:m] / out[0]
            err = np.abs(ratio - want) / np.maximum(want, 1e-9)
            k = int(np.argmax(err))
            got[b["id"]] = {"max_rel_err": round(float(err[k]), 4), "at_frame": k}
            if err[k] > SCALE_TOL:
                bad.append(f"{b['id']}: {ent} extent ×{ratio[k]:.3f} at f{k}, the bound state says ×{want[k]:.3f}")
    fail_if(bool(bad), "world-state bindings do not show the state: " + "; ".join(bad))
    return got


def check_hud(tr, ws: dict) -> dict:
    """Every rendered frame carries the HUD; each bar's fill measured from the pixels = (v − lo)/(hi − lo) of the
    declared state at that frame (±2 px)."""
    d = _ws(tr)
    hud = d.get("hud")
    if not hud:
        return {"note": "not measured yet (dry run: the HUD is drawn after the frames are rendered)"}
    sts = wsm.states_by_id(ws)
    got, bad = {}, []
    for el in ws.get("hud") or []:
        m = hud.get(el["id"])
        if not m or not m.get("frames"):
            bad.append(f"{el['id']}: not drawn")
            continue
        if el["kind"] != "bar":
            got[el["id"]] = {"frames": len(m["frames"])}
            continue
        x0, _, x1, _ = m["rect_px"]
        inner = x1 - x0 - 2
        st = sts[el["state"]]
        lo, hi = st["range"]
        errs = []
        for f, px in zip(m["frames"], m["fill_px"]):
            frac = min(max((wsm.sample(st, f / tr.fps) - lo) / (hi - lo), 0.0), 1.0)
            errs.append((abs(px - inner * frac), f, px, inner * frac))
        e, f, px, want = max(errs)
        got[el["id"]] = {"frames": len(errs), "max_err_px": round(e, 2), "at_frame": f}
        if e > HUD_TOL_PX:
            bad.append(f"{el['id']}: fill {px}px at f{f}, the declared {st['id']} needs {want:.1f}px")
    fail_if(bool(bad), "HUD does not match the world state: " + "; ".join(bad))
    return got


def check_minimap(tr, ws: dict) -> dict:
    """The measured player pixel (render/minimap.py's composite) = re-projecting the actor's own root/yaw
    (the trace already has it — no new geometry) through the declared layer's affine; the active layer = the
    declared layer_schedule, never the measured one off by a frame or inferred from height."""
    d = _ws(tr)
    meas = d.get("minimap")
    if not meas:
        return {"note": "not measured yet (dry run: the minimap is drawn after the frames are rendered)"}
    mm = ws["minimap"]
    actor = mm["player"]["actor"]
    sched = mm["player"]["layer_schedule"]
    by_id = {lay["id"]: lay for lay in mm["layers"]}
    bad: List[str] = []
    max_err = 0.0
    seen_layers: List[str] = []
    for f, lay_m, px_m in zip(meas["frames"], meas["layer"], meas["px"]):
        t = f / tr.fps
        want = mmr._layer_at(sched, t)
        if lay_m != want:
            bad.append(f"f{f} (t={t:.2f}s): active layer {lay_m!r}, layer_schedule says {want!r}")
            continue
        seen_layers.append(lay_m)
        if px_m is None:
            bad.append(f"f{f}: no player pixel recorded")
            continue
        x, y = (float(v) for v in tr.root(actor, t)[:2])
        u, v = mmr.project(by_id[want], x, y)
        err = math.hypot(px_m[0] - u, px_m[1] - v)
        max_err = max(max_err, err)
        if err > MINIMAP_TOL_PX:
            bad.append(f"f{f}: player drawn at {px_m} vs root/yaw re-projected ({u:.1f},{v:.1f}), err {err:.2f}px")
    fail_if(bool(bad), "minimap off the declared layer_schedule / affine: " + "; ".join(bad[:10]))
    return {"frames": len(meas["frames"]), "max_err_px": round(max_err, 2), "layers_seen": sorted(set(seen_layers))}


def check_minimap_trail(tr, ws: dict) -> dict:
    """The trail only grows: once a (layer, frame) point is drawn it must stay in every later frame's prefix
    (checked indirectly — the measured active layer at frame f must already appear in the layer_schedule
    entry covering f, i.e. render/minimap.py drew a true prefix, not a window)."""
    d = _ws(tr)
    meas = d.get("minimap")
    if not meas or not meas.get("frames"):
        return {"note": "not measured yet"}
    mm = ws["minimap"]
    sched = mm["player"]["layer_schedule"]
    frames, layers = meas["frames"], meas["layer"]
    bad = []
    if frames != sorted(frames):
        bad.append("frames not in increasing order — the trail prefix would not be monotonic")
    for f, lay in zip(frames, layers):
        t = f / tr.fps
        if mmr._layer_at(sched, t) != lay:
            bad.append(f"f{f}: drawn layer {lay!r} not the scheduled one — trail could jump to an unvisited layer")
            break
    fail_if(bool(bad), "minimap trail not a clean prefix: " + "; ".join(bad))
    return {"frames": len(frames)}


def _named(fn, name: str, doc: str):
    fn.__name__ = fn.__qualname__ = name
    fn.__doc__ = doc
    return fn


def follows_tests(seed: dict, mine: dict) -> List:
    """[world_state].role = advice: one L1 test per item of the storyboard's suggestion and per item the Coder
    added. It fails while the Coder's world_state.json differs from the suggestion - the Coder states its reason
    with report_spec_issue (a dispute), the Verifier judges the change against the brief."""
    devs = {(d["group"], d["id"]): d for d in wsm.deviations(wsm._strip(seed), mine)}
    keys = list(wsm._items(wsm._strip(seed))) + [k for k in devs if k not in wsm._items(wsm._strip(seed))]
    out = []
    for g, i in keys:
        d = devs.get((g, i))

        def t(tr, d=d):
            fail_if(d is not None, "" if d is None else (
                f"world state {d['group']}:{d['id']} {d['change']} vs the storyboard's suggestion (storyboard "
                f"{json.dumps(d['seed'], ensure_ascii=False)[:400]} -> yours {json.dumps(d['coder'], ensure_ascii=False)[:400]})"
                ": keep it only with a reason (report_spec_issue on this test)"))
            return {"follows": True}
        out.append(_named(t, wsm.follows_test_name(g, i),
                          f"[harness] world state {g}:{i} follows the storyboard's suggestion"))
    return out


def world_state_tests(ws: dict, seed: Optional[dict] = None) -> List:
    """The checks of the declaration that renders (+ advice mode: whether it follows the suggestion). Bindings and
    HUD elements are one test each, so a dispute / a reinstatement concerns exactly one item."""
    if not ws:
        return follows_tests(seed, ws) if seed else []

    def test_scene_world_state_keys(tr):
        return check_keys(tr, ws)

    def test_scene_world_state_continuous(tr):
        return check_continuous(tr, ws)

    test_scene_world_state_keys.__doc__ = "[harness] world-state values at the declared key times (±tol)"
    test_scene_world_state_continuous.__doc__ = "[harness] world states monotonic as declared, no jump at cuts"
    out = [test_scene_world_state_keys, test_scene_world_state_continuous]
    for b in ws.get("bindings") or []:
        out.append(_named(lambda tr, b=b: check_bindings(tr, {**ws, "bindings": [b]}),
                          f"test_scene_world_state_binding__{b['id']}",
                          f"[harness] {b['target']}.{b['channel']} follows state {b['state']} (engine boxes)"))
    for el in ws.get("hud") or []:
        out.append(_named(lambda tr, el=el: check_hud(tr, {**ws, "hud": [el]}),
                          f"test_scene_world_state_hud__{el['id']}",
                          f"[harness] HUD {el['id']} bar fill (measured pixels) = declared {el.get('state')}"))
    if (ws.get("minimap") or {}).get("player"):
        def test_scene_world_state_minimap(tr):
            return check_minimap(tr, ws)

        def test_scene_world_state_minimap_trail(tr):
            return check_minimap_trail(tr, ws)

        test_scene_world_state_minimap.__doc__ = "[harness] minimap player px/layer = root/yaw re-projected through the affine"
        test_scene_world_state_minimap_trail.__doc__ = "[harness] minimap trail is a clean prefix (no reset, no unvisited layer)"
        out.extend([test_scene_world_state_minimap, test_scene_world_state_minimap_trail])
    if seed:
        out += follows_tests(seed, ws)
    return out
