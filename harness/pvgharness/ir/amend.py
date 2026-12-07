"""Coder plan amendments: the Coder may change the control plan itself, inside a fixed scope.

A plan that the take cannot follow (a root path through a set piece, a segment that starts before the person
can be there, a prop parked where someone walks) used to cost a whole round: report_plan_issue, a replan, the
next round. The Coder sees these on its own dry_run (FAILS ON PLAN SEED, the gate, the trace), so it may fix
them in the plan directly -- with the same gate behind it: the take is still checked against the plan, the
plan is just the amended one.

Scope (everything else stays the Planner's -- report_plan_issue):
  retime     a person's motion segment: WHEN it happens and how it joins its neighbours (its interval); the
             segment's root / yaw / phase curves are carried along by a linear time map. What the action IS
             never changes (action, intent, the HY motion prior): a segment that carries a motion prior can only
             be SHIFTED (same duration), together with every other segment of the same HY clip, and its
             reference card / curve move with it. In [hy_motion].mode = "lock" a pose-locked segment cannot be
             retimed (its baked asset is world-timed): use the pose knobs (tempo / align) or report_plan_issue.
  root_path  a person's root path (and yaw) inside one segment; the keys span exactly the segment.
  object     a non-person entity: rest position / yaw, its path keys, its carry (attachment) intervals.
Out of scope: cameras, shots / cut points, the world duration, ids, categories, actions, intents, priors.

Rigour:
  - a batch applies completely or not at all (worked on a copy); unknown ops / fields are rejected, never guessed;
  - each op is checked on its own (scope, ids, times inside the world, keys spanning the segment), the result as a
    plan: ControlIR.validate + plan_check -- a batch that adds a failing plan check (a root jump at a join, an
    overlap, a segment too short to observe, an event out of order) is rejected with the failing check ids;
  - a Planner-authored hard constraint on a touched object keeps its modification_scope;
  - accepted batches are recorded (01_ir/coder_amendments.json: round, reason, ops, before / after of every touched
    object), the IR revision goes up, the IR's provenance lists them, the Verifier's review is shown them;
  - derived host files follow at once: shot_code/ir_plan.json, the HY reference cards / curves (shifted),
    motion_routes.json and the simple-proxy sidecar;
  - after a replan a batch is re-applied only if the Planner left every object it touched exactly as it was
    before the amendment; otherwise the Planner's newer decision wins, the batch is dropped and the Coder told.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .compiler import compile_ir, plan_check
from .model import ControlIR, IRError

RECORD = "coder_amendments.json"
SCHEMA = "pvg-coder-amendments/1"
EPS = 1e-6
OPS = {
    "retime": {"op", "motion", "interval"},
    "root_path": {"op", "motion", "path", "yaw"},
    "object": {"op", "object", "position", "yaw", "path", "attachment"},
}
OBJECT_CATEGORIES_EXCLUDED = ("person", "ground", "swarm")
# world-time fields of the HY reference artefacts (card / curve / route span); clip-source times (src0_s,
# src_window_s, ...) are not world time and never move
TIME_SCALARS = {"t", "t0", "t1", "peak_s", "beat_s", "at_s"}
TIME_PAIRS = {"interval_s", "window_s", "span_s"}


class AmendError(ValueError):
    pass


# ----------------------------------------------------------------------------- small helpers
def record_path(p) -> Path:
    return Path(p.ir_dir) / RECORD


def load_record(p) -> dict:
    try:
        doc = json.loads(record_path(p).read_text())
    except (OSError, ValueError):
        doc = None
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        return {"schema": SCHEMA, "batches": [], "dropped": []}
    doc.setdefault("batches", [])
    doc.setdefault("dropped", [])
    return doc


def _save_record(p, doc: dict) -> None:
    record_path(p).write_text(json.dumps(doc, indent=1, ensure_ascii=False))


def _num(v, what: str) -> float:
    if isinstance(v, bool):
        raise AmendError(f"{what}: not a number ({v!r})")
    try:
        x = float(v)
    except (TypeError, ValueError):
        raise AmendError(f"{what}: not a number ({v!r})")
    if x != x or x in (float("inf"), float("-inf")):
        raise AmendError(f"{what}: not finite")
    return x


def _keys(rows, width: int, what: str) -> List[dict]:
    """[[t, v...], ...] -> curve keys; t strictly increasing, every value finite."""
    if not isinstance(rows, list) or len(rows) < 2:
        raise AmendError(f"{what}: at least two keys [[t, ...], ...]")
    out = []
    for i, r in enumerate(rows):
        if not isinstance(r, (list, tuple)) or len(r) != width + 1:
            raise AmendError(f"{what}[{i}]: expected [t, {', '.join(['v'] * width)}]")
        t = _num(r[0], f"{what}[{i}].t")
        vals = [_num(v, f"{what}[{i}]") for v in r[1:]]
        if out and t <= out[-1]["t"] + EPS:
            raise AmendError(f"{what}: times must increase ({out[-1]['t']:g} then {t:g})")
        out.append({"t": t, "value": vals if width > 1 else vals[0]})
    return out


def _remap_curves(obj, f) -> None:
    """Every curve ({"keys": [{"t": ...}]}) inside a motion: t -> f(t)."""
    if isinstance(obj, dict):
        ks = obj.get("keys")
        if isinstance(ks, list) and ks and all(isinstance(k, dict) and "t" in k for k in ks):
            for k in ks:
                k["t"] = f(float(k["t"]))
        for v in obj.values():
            if isinstance(v, (dict, list)) and v is not ks:
                _remap_curves(v, f)
    elif isinstance(obj, list):
        for v in obj:
            _remap_curves(v, f)


def shift_times(obj, dt: float):
    """World-time fields of a HY card / curve / route span moved by dt (in place; returns obj)."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in TIME_SCALARS and isinstance(v, (int, float)) and not isinstance(v, bool):
                obj[k] = round(float(v) + dt, 6)
            elif k in TIME_PAIRS and isinstance(v, list) and len(v) == 2 \
                    and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v):
                obj[k] = [round(float(x) + dt, 6) for x in v]
            else:
                shift_times(v, dt)
    elif isinstance(obj, list):
        for v in obj:
            shift_times(v, dt)
    return obj


def _routes(p) -> Optional[dict]:
    try:
        return json.loads((Path(p.ir_dir) / "motion_routes.json").read_text())
    except (OSError, ValueError):
        return None


def prior_groups(p, ir: dict) -> Tuple[Dict[str, frozenset], set]:
    """({motion id: the motion ids generated in the same HY clip}, {motion ids with a pose lock}).
    A motion with a reference card but no known group is a group of its own."""
    from ..motion import reference

    groups: Dict[str, frozenset] = {}
    routes = _routes(p) or {}
    for s in (routes.get("hy_motion") or {}).get("spans") or []:
        if s.get("status") in ("reference", "bound") and s.get("motion_ids"):
            g = frozenset(s["motion_ids"])
            for mid in g:
                groups[mid] = groups.get(mid, frozenset()) | g
    for mid in reference.load_index(p):
        groups.setdefault(mid, frozenset([mid]))
    locked = {m["id"] for m in ir.get("motions", []) if m.get("pose_source")}
    for mid in locked:
        groups.setdefault(mid, frozenset([mid]))
    return groups, locked


def _scope_ok(ir: dict, touched: Dict[str, List[str]]) -> None:
    """Planner-authored hard constraints keep their modification_scope (as IRTools does for agent edits)."""
    for c in ir.get("constraints") or []:
        if c.get("strength", "hard") != "hard":
            continue
        hit = set(c.get("subject_ids") or []) & set(touched)
        if not hit:
            continue
        allowed = (c.get("modification_scope") or {}).get("fields") or []
        for oid in sorted(hit):
            for f in touched[oid]:
                if not any(f == a or f.startswith(a + ".") for a in allowed):
                    raise AmendError(f"hard constraint {c['id']} on {oid} does not allow changing {f} "
                                     f"(allowed: {allowed or 'nothing'}): report_plan_issue instead")


# ----------------------------------------------------------------------------- ops
def _motion(ir: dict, mid) -> dict:
    m = next((m for m in ir.get("motions", []) if m["id"] == mid), None)
    if m is None:
        raise AmendError(f"unknown motion {mid!r}; motions: {[m['id'] for m in ir.get('motions', [])][:40]}")
    return m


def _retime(ir: dict, op: dict, shifts: Dict[str, Tuple[list, list]]) -> List[str]:
    m = _motion(ir, op.get("motion"))
    iv = op.get("interval")
    if not isinstance(iv, list) or len(iv) != 2:
        raise AmendError(f"retime {m['id']}: interval is [t0, t1]")
    t0, t1 = _num(iv[0], "interval[0]"), _num(iv[1], "interval[1]")
    if not (-EPS <= t0 < t1 <= float(ir["world_duration"]) + EPS):
        raise AmendError(f"retime {m['id']}: need 0 <= t0 < t1 <= {ir['world_duration']:g} s (got [{t0:g}, {t1:g}])")
    o0, o1 = float(m["interval"][0]), float(m["interval"][1])
    k = (t1 - t0) / (o1 - o0)
    _remap_curves({k_: v for k_, v in m.items() if k_ != "interval"}, lambda t: t0 + (t - o0) * k)
    m["interval"] = [t0, t1]
    shifts[m["id"]] = ([o0, o1], [t0, t1])
    return [f"motions.{m['id']}.interval"]


def _root_path(ir: dict, op: dict) -> List[str]:
    m = _motion(ir, op.get("motion"))
    t0, t1 = float(m["interval"][0]), float(m["interval"][1])
    fields = []
    for key, width, field in (("path", 3, "root_path"), ("yaw", 1, "root_orientation")):
        if op.get(key) is None:
            continue
        ks = _keys(op[key], width, f"root_path {m['id']}.{key}")
        if abs(ks[0]["t"] - t0) > EPS or abs(ks[-1]["t"] - t1) > EPS:
            raise AmendError(f"root_path {m['id']}.{key}: keys must start at the segment start {t0:g} and end at "
                             f"its end {t1:g} (retime the segment first, in the same batch, to move them)")
        m[field] = {"keys": ks, "interpolation": (m.get(field) or {}).get("interpolation", "linear")}
        fields.append(f"motions.{m['id']}.{field}")
    if not fields:
        raise AmendError(f"root_path {m['id']}: give path and / or yaw")
    end_p, end_y = m["root_path"]["keys"][-1]["value"], m["root_orientation"]["keys"][-1]["value"]
    for c in m.get("end_condition") or []:     # the segment's own end condition follows its new end
        if c.get("kind") == "position":
            c.setdefault("params", {})["target"] = list(end_p)
        elif c.get("kind") == "facing":
            c.setdefault("params", {})["target"] = float(end_y)
    start_p = m["root_path"]["keys"][0]["value"]
    d = [end_p[0] - start_p[0], end_p[1] - start_p[1]]
    n = (d[0] ** 2 + d[1] ** 2) ** 0.5
    if n > 1e-6 and "direction" in m:
        m["direction"] = [d[0] / n, d[1] / n, 0.0]
    return fields + [f"motions.{m['id']}.end_condition"]


def _object(ir: dict, op: dict) -> List[str]:
    oid = op.get("object")
    e = next((e for e in ir.get("entities", []) if e["id"] == oid), None)
    if e is None:
        raise AmendError(f"unknown object {oid!r}")
    if e.get("category") in OBJECT_CATEGORIES_EXCLUDED:
        raise AmendError(f"object {oid}: category {e.get('category')} is not an object you may amend "
                         "(people move through retime / root_path)")
    fields, W = [], float(ir["world_duration"])
    if op.get("position") is not None or op.get("yaw") is not None:
        it = e.setdefault("initial_transform", {"position": [0.0, 0.0, 0.0], "orientation": 0.0, "scale": [1, 1, 1]})
        if op.get("position") is not None:
            pos = op["position"]
            if not isinstance(pos, list) or len(pos) != 3:
                raise AmendError(f"object {oid}.position is [x, y, z]")
            it["position"] = [_num(v, f"object {oid}.position") for v in pos]
        if op.get("yaw") is not None:
            it["orientation"] = _num(op["yaw"], f"object {oid}.yaw")
        fields.append(f"entities.{oid}.initial_transform")
    if op.get("path") is not None:
        if op["path"] == []:
            e.pop("transform", None)
            e.pop("transform_interval", None)
        else:
            ks = _keys(op["path"], 3, f"object {oid}.path")
            if ks[0]["t"] < -EPS or ks[-1]["t"] > W + EPS:
                raise AmendError(f"object {oid}.path: keys must lie in [0, {W:g}] s")
            tr = dict(e.get("transform") or {})
            tr["position"] = {"keys": ks, "interpolation": "linear"}
            e["transform"], e["transform_interval"] = tr, [ks[0]["t"], ks[-1]["t"]]
        fields.append(f"entities.{oid}.transform")
    if op.get("attachment") is not None:
        rows = op["attachment"] if isinstance(op["attachment"], list) else [None]
        out = []
        for i, a in enumerate(rows):
            if not isinstance(a, dict) or set(a) - {"to", "interval", "offset", "rot", "after"}:
                raise AmendError(f"object {oid}.attachment[{i}]: {{to, interval, offset?, rot?, after?}}")
            to, _, joint = str(a.get("to", "")).partition(".")
            who = next((x for x in ir.get("entities", []) if x["id"] == to), None)
            if who is None or who.get("category") != "person" or not joint:
                raise AmendError(f"object {oid}.attachment[{i}].to must be '<person id>.<joint>'")
            iv = a.get("interval")
            if not isinstance(iv, list) or len(iv) != 2:
                raise AmendError(f"object {oid}.attachment[{i}].interval is [t0, t1] or [t0, null]")
            a0 = _num(iv[0], "attachment t0")
            a1 = None if iv[1] is None else _num(iv[1], "attachment t1")
            if a0 < -EPS or (a1 is not None and (a1 <= a0 or a1 > W + EPS)):
                raise AmendError(f"object {oid}.attachment[{i}].interval: 0 <= t0 < t1 <= {W:g}")
            if a.get("after", "track") not in ("track", "hold"):
                raise AmendError(f"object {oid}.attachment[{i}].after is 'track' or 'hold'")
            row = {"to": f"{to}.{joint}", "interval": [a0, a1], "after": a.get("after", "track")}
            for k in ("offset", "rot"):
                if a.get(k) is not None:
                    if not isinstance(a[k], list) or len(a[k]) != 3:
                        raise AmendError(f"object {oid}.attachment[{i}].{k} is [x, y, z]")
                    row[k] = [_num(v, f"attachment {k}") for v in a[k]]
            out.append(row)
        if out:
            e["attachment"] = sorted(out, key=lambda r: r["interval"][0])
        else:
            e.pop("attachment", None)
        fields.append(f"entities.{oid}.attachment")
    if not fields:
        raise AmendError(f"object {oid}: give position / yaw / path / attachment")
    return fields


def _failing(ir: dict) -> Dict[str, str]:
    rep = plan_check(copy.deepcopy(ir))
    return {r["id"]: r.get("message", "") for r in rep["constraint_results"]
            if r["verdict"] != "pass" and r.get("strength", "hard") == "hard"}


def plan_amendment(p, ir: dict, ops: list) -> Tuple[dict, Dict[str, List[str]], Dict[str, Tuple[list, list]]]:
    """-> (amended IR copy, {object id: changed fields}, {motion id: (old interval, new interval)}).
    Raises AmendError with the reason when anything is out of scope or the result is a worse plan."""
    if not isinstance(ops, list) or not ops:
        raise AmendError("changes: a non-empty list of ops")
    new = copy.deepcopy(ir)
    touched: Dict[str, List[str]] = {}
    shifts: Dict[str, Tuple[list, list]] = {}
    for i, op in enumerate(ops):
        if not isinstance(op, dict) or op.get("op") not in OPS:
            raise AmendError(f"change {i}: op must be one of {sorted(OPS)} (got {str(op)[:120]})")
        extra = set(op) - OPS[op["op"]]
        if extra:
            raise AmendError(f"change {i} ({op['op']}): unknown field(s) {sorted(extra)}; "
                             f"allowed {sorted(OPS[op['op']])}")
        if op["op"] == "retime":
            if op.get("motion") in shifts:
                raise AmendError(f"change {i}: {op.get('motion')} is retimed twice in one batch")
            f = _retime(new, op, shifts)
        elif op["op"] == "root_path":
            f = _root_path(new, op)
        else:
            f = _object(new, op)
        oid = f[0].split(".")[1]
        touched.setdefault(oid, [])
        touched[oid] += [x for x in f if x not in touched[oid]]
    if _snapshot(new, touched) == _snapshot(ir, touched):
        raise AmendError("nothing to change: the plan already has these values")
    # what an action IS stays: a motion prior moves as a whole clip, never stretched; a pose lock does not move
    groups, locked = prior_groups(p, ir)
    from ..motion import reference

    for mid, (o, n) in shifts.items():
        if mid in locked and reference.mode() != "reference":
            raise AmendError(f"retime {mid}: it carries a pose lock ([hy_motion].mode = lock) whose asset is "
                             "world-timed - use pose_knobs.json (tempo / align.at_s) or report_plan_issue")
        g = groups.get(mid)
        if not g:
            continue
        if abs((n[1] - n[0]) - (o[1] - o[0])) > EPS:
            raise AmendError(f"retime {mid}: it carries a motion prior, so only its time may move, not its length "
                             f"({o[1] - o[0]:g} s -> {n[1] - n[0]:g} s would change the action); keep the duration")
        dt = n[0] - o[0]
        for other in sorted(g):
            if other not in shifts or abs((shifts[other][1][0] - shifts[other][0][0]) - dt) > EPS:
                raise AmendError(f"retime {mid}: {sorted(g)} are one generated motion clip - shift all of them by "
                                 f"the same {dt:+g} s in this batch")
    _scope_ok(ir, touched)
    try:
        ControlIR.from_dict(copy.deepcopy(new)).validate()
    except IRError as exc:
        raise AmendError("the amended plan is invalid: " + "; ".join(
            f"{d.get('code')}: {d.get('message')} {d.get('ids') or ''}" for d in exc.diagnostics)[:1500])
    before, after = _failing(ir), _failing(new)
    worse = {k: v for k, v in after.items() if k not in before}
    if worse:
        raise AmendError("the amended plan fails plan checks the current plan passes (fix them in the same batch, "
                         "e.g. move the neighbouring segment's end to the new start): "
                         + "; ".join(f"{k}: {v}" for k, v in list(worse.items())[:8]))
    try:                                   # it must lower to the Coder's ir_plan.json, before anything is written
        compile_ir(ControlIR.from_dict(copy.deepcopy(new)), None, allow_unverified=True)
    except (IRError, ValueError, KeyError, IndexError, TypeError) as exc:
        raise AmendError(f"the amended plan cannot be lowered: {type(exc).__name__}: {exc}"[:800])
    return new, touched, shifts


# ----------------------------------------------------------------------------- commit + derived files
def _snapshot(ir: dict, ids) -> dict:
    out = {}
    for group in ("motions", "entities"):
        for x in ir.get(group, []):
            if x["id"] in ids:
                out[f"{group}.{x['id']}"] = copy.deepcopy(x)
    return out


def _commit(p, ir: dict, new: dict, note: dict) -> int:
    new["revision"] = int(ir.get("revision") or 0) + 1
    prov = new.setdefault("provenance", {})
    prov.setdefault("coder_amendments", []).append(note)
    ControlIR.from_dict(new).save(p.ir_path)
    return new["revision"]


def _motion_intervals(p) -> Dict[str, list]:
    return {m["id"]: [float(m["interval"][0]), float(m["interval"][1])]
            for m in json.loads(Path(p.ir_path).read_text()).get("motions", [])}


def _sync_derived(p) -> List[str]:
    """Align the host's derived files with the CURRENT plan (idempotent: each is moved by its own offset to the
    plan, so a file the router just rewrote for the Planner's timing and one already aligned both end right):
    HY reference cards / curves, motion_routes.json (+ the simple-proxy sidecar) and shot_code/ir_plan.json."""
    done = []
    from ..motion import reference

    ivs = _motion_intervals(p)
    ref = reference.ref_dir(p)
    for mid in reference.load_index(p):
        f = ref / f"{mid}.card.json"
        if mid not in ivs or not f.is_file():
            continue
        card = json.loads(f.read_text())
        dt = ivs[mid][0] - float(card["interval_s"][0])
        if abs(dt) <= EPS:
            continue
        f.write_text(json.dumps(shift_times(card, dt), indent=2, ensure_ascii=False))
        c = ref / f"{mid}.curve.json"
        if c.is_file():
            c.write_text(json.dumps(shift_times(json.loads(c.read_text()), dt), indent=2, ensure_ascii=False))
        done.append(f"reference {mid} {dt:+g} s")
    routes = _routes(p)
    if routes is not None:
        moved: Dict[str, float] = {}
        segs = {s.get("motion_id"): s for s in routes.get("segments") or []}
        for mid, s in segs.items():
            if mid in ivs and s.get("interval_s") and any(abs(a - b) > EPS for a, b in zip(s["interval_s"], ivs[mid])):
                moved[mid] = ivs[mid][0] - float(s["interval_s"][0])
                s["interval_s"] = list(ivs[mid])
        for s in list((routes.get("hy_motion") or {}).get("spans") or []) + list(routes.get("hard_spans") or []):
            ids = s.get("motion_ids") or []
            if not any(m in moved for m in ids):
                continue
            dts = {round(moved.get(m, 0.0), 6) for m in ids}
            if len(dts) == 1:                                  # the whole span moved as one
                shift_times(s, next(iter(dts)))
            else:                                              # members moved apart (no prior): the hull
                hull = [segs[m]["interval_s"] for m in ids if m in segs]
                if hull:
                    s["interval_s"] = [min(i[0] for i in hull), max(i[1] for i in hull)]
        if moved:
            (Path(p.ir_dir) / "motion_routes.json").write_text(json.dumps(routes, indent=2, ensure_ascii=False))
            done.append("motion_routes.json")
            try:
                from ..motion import simple

                if simple.write(p, routes):
                    done.append("simple proxy")
            except (OSError, ValueError, AttributeError) as e:
                p.log("coder", "amend: simple proxy refresh failed", error=f"{type(e).__name__}: {e}"[:300])
    if Path(p.code_dir).exists():
        if reference.load_index(p):
            reference.sync_code(p)
        from .. import assist
        from .skeleton import seed

        lens = []
        if assist.enabled("optics") and Path(p.storyboard).exists():
            from ..storyboard import shot_lens

            lens = shot_lens(Path(p.storyboard).read_text(), fps=float(json.loads(Path(p.ir_path).read_text())["fps"]))
        seed(p.ir_path, p.code_dir, lens=lens)
        done.append("shot_code/ir_plan.json")
    return done


def planner_ir(p, ir: dict) -> dict:
    """The Planner's plan under the recorded amendments (for the motion router / HY: they keep seeing the timing they
    were made for, so a shift does not regenerate a clip or re-tier a segment). Unchanged when the IR is not exactly
    the amended one."""
    doc = load_record(p)
    if not doc["batches"]:
        return ir
    out = copy.deepcopy(ir)
    for b in reversed(doc["batches"]):
        ids = {k.split(".", 1)[1] for k in b["after"]}
        if _snapshot(out, ids) != b["after"]:
            return ir
        for key, obj in b["before"].items():
            group, oid = key.split(".", 1)
            rows = out.get(group, [])
            i = next(i for i, x in enumerate(rows) if x["id"] == oid)
            rows[i] = copy.deepcopy(obj)
    return out


def apply(p, ops: list, reason: str) -> str:
    """The Coder's amend_plan: -> message for the Coder (accepted, or the exact reason nothing changed)."""
    if not str(reason or "").strip():
        return "NOT APPLIED (nothing changed): give the reason (what the plan gets wrong, the storyboard / dry_run evidence)."
    try:
        ir = json.loads(Path(p.ir_path).read_text())
        new, touched, shifts = plan_amendment(p, ir, ops)
    except AmendError as e:
        p.log("coder", "plan amendment rejected", error=str(e)[:600])
        return f"NOT APPLIED (nothing changed): {e}"
    except (OSError, ValueError) as e:
        return f"NOT APPLIED (nothing changed): the plan could not be read ({type(e).__name__}: {e})"
    note = {"round": getattr(p, "round", None), "reason": str(reason)[:1500], "ops": copy.deepcopy(ops),
            "from_revision": ir.get("revision")}
    rev = _commit(p, ir, new, note)
    doc = load_record(p)
    doc["batches"].append({**note, "to_revision": rev, "before": _snapshot(ir, touched),
                           "after": _snapshot(new, touched)})
    _save_record(p, doc)
    derived = _sync_derived(p)
    p.log("coder", "plan amended", revision=rev, touched=sorted(touched), reason=str(reason)[:500], derived=derived)
    return (f"APPLIED: plan revision {ir.get('revision')} -> {rev}; changed "
            + ", ".join(f"{k} ({', '.join(f.split('.')[-1] for f in v)})" for k, v in touched.items())
            + f". Updated: {', '.join(derived) or 'the plan'}. The gate now checks the take against this plan - "
              "dry_run to see it.")


def reapply(p, log=None) -> List[str]:
    """After every plan step (kept or re-planned): put the recorded amendments back on a plan that lost them and
    re-align the derived files. A batch whose objects the Planner changed is dropped (the Planner's newer decision
    wins) and listed for the Coder. Idempotent."""
    doc = load_record(p)
    if not doc["batches"] or not Path(p.ir_path).exists():
        return []
    kept, notes = [], []
    for b in doc["batches"]:
        ir = json.loads(Path(p.ir_path).read_text())
        ids = {k.split(".", 1)[1] for k in b["before"]}
        now = _snapshot(ir, ids)
        if now == b["after"]:
            kept.append(b)
            continue
        base = {k: b[k] for k in ("round", "reason", "ops")}
        if now != b["before"]:
            changed = sorted(k for k in b["before"] if now.get(k) != b["before"][k])
            doc["dropped"].append({**base, "why": "the Planner changed " + ", ".join(changed)})
            notes.append(f"dropped amendment ({b['reason'][:120]}): the Planner re-planned {', '.join(changed)}")
            continue
        try:
            new, touched, shifts = plan_amendment(p, ir, b["ops"])
        except AmendError as e:
            doc["dropped"].append({**base, "why": str(e)[:500]})
            notes.append(f"dropped amendment ({b['reason'][:120]}): {e}"[:400])
            continue
        b["to_revision"] = _commit(p, ir, new, {**base, "reapplied": True})
        kept.append(b)
        notes.append(f"re-applied amendment ({b['reason'][:120]})")
    doc["batches"] = kept
    _save_record(p, doc)
    if kept:                       # the router / HY just rewrote their files for the Planner's timing
        _sync_derived(p)
    if log:
        for n in notes:
            log("plan amendments", note=n)
    return notes


def summary(p, limit: int = 1800) -> str:
    """Active amendments + the ones a replan dropped (the Coder's round prompt, the Verifier's review)."""
    doc = load_record(p)
    rows = [f"- r{b.get('round')}: {json.dumps(b['ops'], ensure_ascii=False)[:300]} -- {b['reason'][:200]}"
            for b in doc["batches"]]
    gone = [f"- DROPPED r{d.get('round')}: {json.dumps(d['ops'], ensure_ascii=False)[:200]} ({d['why'][:160]})"
            for d in doc.get("dropped") or []]
    if not rows and not gone:
        return ""
    return ("PLAN AMENDMENTS by the Coder (the gate checks the take against the amended plan):\n"
            + "\n".join(rows + gone))[:limit]
