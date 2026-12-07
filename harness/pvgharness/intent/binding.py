"""Grounding -> IR binding (Planner side), the intent coverage table and the Coder guidance.

Only imported when [ref_grounder] + [ir] are on and 00_intent/grounding.json is a valid (status ok) document.

The Planner chooses what the Grounder must not: the world frame of each plan picture (``set_frame_map``), which IR
entity / camera a grounding symbol is (``bind_symbol``) and, where the timeline leaves it open, the time window.
Every numeric constraint parameter is then GENERATED here from the grounding (regions -> world polygons, bearings ->
yaw, stated ranges); the Planner never types a number that the picture / text fixed. A rotated plan rectangle stays a
polygon (no enlarged AABB).

``coverage()`` re-derives every grounding constraint from the CURRENT grounding + recorded bindings and compares it
with the IR, so a lost intent, a hard candidate demoted to guidance, a bound intent whose constraint was edited /
removed, and constraints from an older grounding digest are all detected (rows fail -> hold, never approved).
"""
from __future__ import annotations

import copy
import json
import math
from typing import Dict, List, Optional

from .grounding import COMPASS, canonical, picture_use, plan_frame, scale_of

SCHEMA_STATE = "pvg-grounding-binding/1.0"
ROOT_RADIUS_M = 0.22        # person root disc for route clearance (half a body width): an approximation, labelled
ROUTE_MAX_SPEED = 2.5       # m/s: anti-teleport bound on grounding routes (a walk never exceeds it)
APPROX_REL_TOL = 0.10       # "约 / approx" stated sizes: ±10 % (harness default, recorded in the constraint)
EXACT_TOL_M = 0.05          # stated sizes without "approx": ±5 cm modelling tolerance (harness default)
DISPOSITIONS = ("bound", "guidance", "covered_by", "deferred_user", "unplannable")
PERSON_CATS = {"person"}
NONPERSON_CATS = {"ground", "box", "prop", "building", "car", "tree", "animal", "effect"}
# params each generator consumes: whatever else an intent says is NOT gated (-> Coder guidance, visual review)
USED_KEYS = {"placement": {"region", "regions", "interval_s", "mode"},
             "exclusion": {"region", "regions", "interval_s", "mode"},
             "facing": {"bearing", "tol_deg", "tol_basis", "interval_s"},
             "route": {"phases", "avoid", "segment", "legend", "color", "style", "direction_basis", "no_teleport"},
             "camera": {"position_region", "bearing", "tol_deg", "pitch", "must_see", "must_not_see", "lens_mm"},
             "shot_sequence": {"order", "segments"},
             "prop_state": {"on", "interval_s", "at_s"},
             "size": {"size_m", "approx"},
             "speed": set()}
OBSERVER = {"region_at": "actual root (person) / prop root pos_t|loc / bbox centre (labelled)",
            "facing_within": "actual root yaw (persons)", "route_sequence": "actual root per frame (root disc, not body)",
            "camera_pose_region": "actual camera matrix (position + heading / tilt)",
            "screen_region": "actual projection of body points (person) / bbox (prop) for a whole-frame must-see, "
                             "else actor root / prop root (bbox-centre fallback) (plan layer: planned root / "
                             "origin); frustum only, no occlusion",
            "not_in_view": "actual projection of body points / bbox grid + screen rays (no occlusion)",
            "shot_sequence": "actual shot frames + cut points (+ per-shot camera matrices when the plan owns the "
                             "camera)", "intent_param": "IR value + actual lens / root / bbox"}


class BindError(ValueError):
    pass


def _r(x, n=6):
    return round(float(x), n)


def rescale_windows(wins, T: float, whole: bool = True):
    """Shot windows read off the reference (a storyboard sheet's "26-30 s / 30-35 s" panels, a 15 s board for a
    6 s clip) live on the REFERENCE's timeline, not the clip's: map them linearly onto 0..T when they run past
    the clip end. whole: the sequence is every shot of the plan, so its first window starts the clip (lo -> 0);
    otherwise only the scale is changed (0 -> 0). None = already on the clip's timeline (left as given)."""
    got = [w for w in wins if w is not None]
    if not got or T <= 0:
        return None
    lo, hi = min(float(w[0]) for w in got), max(float(w[1]) for w in got)
    if hi <= T + max(0.5, 0.05 * T):
        return None
    a = lo if whole else 0.0
    if hi - a <= 1e-9:
        return None
    return [None if w is None else [_r((float(w[0]) - a) / (hi - a) * T), _r((float(w[1]) - a) / (hi - a) * T)]
            for w in wins]


class GroundingBinder:
    def __init__(self, doc: dict, state: Optional[dict] = None):
        self.doc = doc
        self.digest = doc.get("digest")
        st = state or {}
        self.frame_maps: Dict[int, dict] = {int(k): v for k, v in (st.get("frame_maps") or {}).items()}
        self.symbols: Dict[str, str] = dict(st.get("symbols") or {})
        self.decl: Dict[str, dict] = {k: dict(v) for k, v in (st.get("dispositions") or {}).items()}
        self.state_digest = st.get("digest")
        self._intents = {i["id"]: i for i in doc.get("intents") or []}
        self._regions = {r["id"]: r for r in doc.get("regions") or []}
        self._ents = {e["sym"]: e for e in doc.get("entities") or []}
        self._cams = {c["sym"]: c for c in doc.get("cameras") or []}
        self._segs = {s["id"]: s for s in (doc.get("timeline") or {}).get("segments") or []}

    # ------------------------------------------------------------------ state
    def state(self) -> dict:
        return {"schema": SCHEMA_STATE, "path": "00_intent/grounding.json", "digest": self.digest,
                "frame_maps": {str(k): v for k, v in sorted(self.frame_maps.items())}, "symbols": dict(self.symbols),
                "dispositions": copy.deepcopy(self.decl)}

    def intent(self, iid: str) -> dict:
        if iid not in self._intents:
            raise BindError(f"unknown intent {iid!r}; call list_grounding()")
        return self._intents[iid]

    def item(self, iid: str) -> Optional[dict]:
        d = self.doc
        for group in ("intents", "regions", "observations", "text_spans", "conflicts", "frames"):
            for x in d.get(group) or []:
                if x.get("id") == iid:
                    return x
        return self._ents.get(iid) or self._cams.get(iid) or self._segs.get(iid)

    # ------------------------------------------------------------------ frames
    def set_frame_map(self, picture_n: int, kind: str, theta_deg: float, translation, scale=None) -> dict:
        pu = picture_use(self.doc, int(picture_n))
        if not pu:
            raise BindError(f"picture {picture_n} has no grounding")
        frames = [f for f in self.doc.get("frames") or [] if f.get("picture_n") == int(picture_n)
                  and f.get("kind") == "plan_normalized"]
        if not frames:
            raise BindError(f"picture {picture_n} ({pu.get('kind')}) has no plan frame: no world mapping")
        if len(frames) > 1:
            raise BindError(f"picture {picture_n} has several plan frames; unsupported")
        fr = frames[0]
        sc = scale_of(self.doc, fr["id"])
        try:
            th = float(theta_deg)
            tr = [float(x) for x in (translation if translation is not None else [0, 0, 0])]
        except (TypeError, ValueError):
            raise BindError("theta_deg must be a number and translation [x, y, z]")
        if len(tr) != 3 or not all(math.isfinite(x) for x in tr + [th]):
            raise BindError("theta_deg / translation must be finite, translation = [x, y, z]")
        if kind == "plan_affine_axis":
            if pu.get("kind") != "orthographic_plan_diagram" or sc.get("status") != "text_dims_per_axis":
                raise BindError(f"plan_affine_axis needs an orthographic plan diagram with a text_dims_per_axis scale "
                                f"(picture {picture_n}: {pu.get('kind')}, scale {sc.get('status')}); keep its intents "
                                "relational (declare_intent) instead of inventing metres")
            s = [float(x) for x in sc["candidate_m_per_unit"]]
            if scale is not None and [float(x) for x in scale] != s:
                raise BindError(f"scale is fixed by the grounding ({s} m per unit, from the user's stated sizes)")
        elif kind == "rigid_z":
            if sc.get("status") != "sidecar_metric":
                raise BindError("rigid_z needs a metric (sidecar) plan frame; use plan_affine_axis for a plan diagram")
            s = [1.0, 1.0]
            if scale is not None and [float(x) for x in scale] != s:
                raise BindError("rigid_z has no scale")
        else:
            raise BindError("kind must be plan_affine_axis or rigid_z")
        axes = fr.get("axes") or {}
        cu, cv = COMPASS.get(axes.get("u")), COMPASS.get(axes.get("v"))
        if cu is not None and cv is not None and (cv - cu) % 360 != 90:
            raise BindError(f"plan frame {fr['id']} axes {axes} are mirrored (v is not u + 90°): unsupported")
        auto = translation is None
        fm = {"kind": kind, "picture_n": int(picture_n), "frame": fr["id"], "theta_deg": th, "scale_m": s,
              "translation_m": tr, "u_compass_deg": cu, "translation_auto": auto,
              "basis": f"scale {sc.get('status')} {s}; theta chosen by the Planner; translation "
                       + ("fitted from the bound symbols" if auto else "chosen by the Planner")}
        self.frame_maps[int(picture_n)] = fm
        return fm

    def fit_translation(self, picture_n: int, ir) -> Optional[dict]:
        """The translation that puts the bound symbols' plan regions on their IR entities (theta / scale as set).

        A plan's (u, v) origin is a corner of the drawing, while the Director builds the set around the world
        origin; a frame map left at translation [0, 0, 0] shifted every region by half the room (live d9,
        2026-11-01: +2.7 / +2.4 m -> static gate HARD_CONFLICT, 20 grounding rows failed). Anchor: the 'room'
        symbol when bound (its rectangle is the drawing's frame, its entity is the floor). Else the median over
        bound furniture / structure / door symbols whose region no other symbol shares (props share the counter's
        region; persons move). None when nothing usable is bound yet."""
        fm = self.frame_maps.get(int(picture_n))
        if not fm:
            return None
        pos = {}
        for e in (ir.entities if hasattr(ir, "entities") else ir.get("entities") or []):
            p = (e.get("initial_transform") or {}).get("position")
            if p is not None and len(p) >= 2:
                pos[e["id"]] = (float(p[0]), float(p[1]))
        share: Dict[str, int] = {}
        for e in self._ents.values():
            if e.get("region"):
                share[e["region"]] = share.get(e["region"], 0) + 1
        zero = dict(fm, translation_m=[0.0, 0.0, 0.0])
        rows: Dict[str, tuple] = {}
        for sym, iid in sorted(self.symbols.items()):
            e = self._ents.get(sym) or {}
            kind, r = e.get("kind"), self._regions.get(e.get("region"))
            if iid not in pos or not r or r.get("frame") != fm["frame"] or kind in ("person", "prop"):
                continue
            if kind != "room" and share.get(e["region"], 0) > 1:
                continue
            if r.get("aabb_uv"):
                u0, v0, u1, v1 = r["aabb_uv"]
                cu, cv = (u0 + u1) / 2.0, (v0 + v1) / 2.0
            elif r.get("polygon_uv"):
                cu = sum(float(p[0]) for p in r["polygon_uv"]) / len(r["polygon_uv"])
                cv = sum(float(p[1]) for p in r["polygon_uv"]) / len(r["polygon_uv"])
            else:
                continue
            x, y = self._apply(zero, cu, cv)
            rows[sym] = (kind, (pos[iid][0] - x, pos[iid][1] - y))
        if not rows:
            return None
        room = [o for k, o in rows.values() if k == "room"]
        if room:
            off, basis = room[0], "room rectangle on its floor entity"
        else:
            def med(v):
                v = sorted(v)
                return v[len(v) // 2] if len(v) % 2 else (v[len(v) // 2 - 1] + v[len(v) // 2]) / 2.0
            off = (med([o[0] for _, o in rows.values()]), med([o[1] for _, o in rows.values()]))
            basis = f"median over {len(rows)} bound set pieces"
        resid = {s: _r(math.hypot(o[0] - off[0], o[1] - off[1]), 2) for s, (_, o) in rows.items()}
        return {"translation": [_r(off[0], 4), _r(off[1], 4)], "basis": basis, "residual_m": resid}

    def _fm_for_frame(self, frame_id: str) -> dict:
        fr = plan_frame(self.doc, frame_id)
        fm = self.frame_maps.get(fr.get("picture_n"))
        if fm is None or fm["frame"] != frame_id:
            raise BindError(f"no frame map for {frame_id} (picture {fr.get('picture_n')}): call set_frame_map first")
        return fm

    @staticmethod
    def _apply(fm, u, v):
        x, y = fm["scale_m"][0] * float(u), fm["scale_m"][1] * float(v)
        a = math.radians(fm["theta_deg"])
        return [_r(math.cos(a) * x - math.sin(a) * y + fm["translation_m"][0]),
                _r(math.sin(a) * x + math.cos(a) * y + fm["translation_m"][1])]

    def region_poly(self, ref: str) -> tuple:
        """(polygon in world XY, frame map, region id). ``ref``: a region id or an entity sym (its region)."""
        rid = ref
        if ref in self._ents:
            rid = self._ents[ref].get("region")
            if not rid:
                raise BindError(f"entity {ref} has no region in the grounding")
        r = self._regions.get(rid)
        if r is None:
            raise BindError(f"unknown region {ref!r}")
        fm = self._fm_for_frame(r["frame"])
        if r.get("aabb_uv"):
            u0, v0, u1, v1 = r["aabb_uv"]
            pts = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
        else:
            pts = [tuple(p) for p in r["polygon_uv"]]
        return [self._apply(fm, u, v) for u, v in pts], fm, rid

    def bearing_yaw(self, frame_id: str, bearing: str) -> float:
        fm = self._fm_for_frame(frame_id)
        if fm.get("u_compass_deg") is None:
            raise BindError(f"plan frame {frame_id} has no compass axes: bearings cannot be mapped")
        if bearing not in COMPASS:
            raise BindError(f"bearing {bearing!r} unknown")
        return _r((fm["theta_deg"] + COMPASS[bearing] - fm["u_compass_deg"]) % 360.0, 4)

    def _plan_frame_id(self, intent) -> str:
        params = intent.get("params") or {}
        for ref in [*(params.get(k) for k in ("region", "position_region")),
                    *(params.get("regions") or [])]:
            if isinstance(ref, str):
                rid = self._ents[ref]["region"] if ref in self._ents else ref
                if rid in self._regions:
                    return self._regions[rid]["frame"]
        for s in intent.get("subject") or []:
            e = self._ents.get(s) or {}
            if e.get("region") in self._regions:
                return self._regions[e["region"]]["frame"]
        f = params.get("frame")
        if f:
            return f
        plans = [f["id"] for f in self.doc.get("frames") or [] if f.get("kind") == "plan_normalized"]
        if len(plans) == 1:
            return plans[0]
        raise BindError(f"{intent['id']}: cannot tell which plan frame it refers to")

    # ------------------------------------------------------------------ symbols
    def bind_symbol(self, sym: str, ir_id: str, ir) -> str:
        if sym in self._cams:
            if not any(c["id"] == ir_id for c in ir.cameras):
                raise BindError(f"{sym} is a camera; {ir_id!r} is not an IR camera (set_camera first)")
        elif sym in self._ents:
            e = next((e for e in ir.entities if e["id"] == ir_id), None)
            if e is None:
                raise BindError(f"{ir_id!r} is not an IR entity (add_entity first)")
            want = PERSON_CATS if self._ents[sym]["kind"] == "person" else NONPERSON_CATS
            if e["category"] not in want:
                raise BindError(f"{sym} is a {self._ents[sym]['kind']}; IR entity {ir_id} is a {e['category']}")
        else:
            raise BindError(f"unknown grounding symbol {sym!r}")
        other = next((s for s, i in self.symbols.items() if i == ir_id and s != sym), None)
        if other:
            raise BindError(f"{ir_id} is already bound to {other} (one symbol per IR id)")
        old = self.symbols.get(sym)
        if old and old != ir_id:
            users = [i for i, d in self.decl.items() if d.get("disposition") == "bound" and sym in (d.get("symbols") or {})]
            if users:
                raise BindError(f"{sym} is bound to {old} and used by {users}; rebind those after changing it")
        self.symbols[sym] = ir_id
        return f"ok: {sym} -> {ir_id}"

    def _ir_of(self, sym: str, used: dict) -> str:
        if sym not in self.symbols:
            raise BindError(f"symbol {sym} is not bound to an IR id (bind_symbol first)")
        used[sym] = self.symbols[sym]
        return self.symbols[sym]

    # ------------------------------------------------------------------ time
    def _seg_window(self, sid):
        s = self._segs.get(sid)
        if s is None:
            raise BindError(f"unknown segment {sid}")
        return [float(s["interval_s"][0]), float(s["interval_s"][1])]

    def window(self, intent, ir, t0=None, t1=None) -> tuple:
        """(window, chosen_by): the grounding timeline wins; the Planner may only fill a window it leaves open."""
        p, T, dt = intent["params"], float(ir.world_duration), 1.0 / ir.fps
        given = None
        if p.get("interval_s") is not None:
            given = [float(x) for x in p["interval_s"]]
        elif p.get("at_s") is not None:
            a = float(p["at_s"])
            given = [a, a + dt] if a + dt <= T + 1e-9 else [a - dt, a]
        elif intent.get("segment") or isinstance(p.get("segment"), str):
            given = self._seg_window(intent.get("segment") or p["segment"])
        elif (p.get("then") or {}).get("until_s") is not None and not isinstance(p.get("on"), str):
            if t0 is None:
                raise BindError(f"{intent['id']}: the grounding gives only the end ({p['then']['until_s']} s); give t0")
            if t1 is not None and float(t1) != float(p["then"]["until_s"]):
                raise BindError(f"{intent['id']}: the grounding fixes t1 = {p['then']['until_s']} s")
            t1 = float(p["then"]["until_s"])
        if given is not None:
            if t0 is not None or t1 is not None:
                if [float(t0 if t0 is not None else given[0]), float(t1 if t1 is not None else given[1])] != given:
                    raise BindError(f"{intent['id']}: the grounding fixes the window {given}; do not override it")
            w, by = given, "grounding"
        elif t0 is not None and t1 is not None:
            w, by = [float(t0), float(t1)], "planner"
        elif t0 is not None or t1 is not None:
            raise BindError("give both t0 and t1, or neither")
        else:
            w, by = [0.0, T], "whole_clip"
        if not (0 <= w[0] < w[1] <= T + 1e-9):
            raise BindError(f"{intent['id']}: window {w} must be a positive interval inside 0..{T:g} s")
        return [_r(w[0]), _r(min(w[1], T))], by

    # ------------------------------------------------------------------ generation
    def frame_unmappable(self, intent) -> Optional[str]:
        """Why no frame map can place this intent's plan picture in the world (None = it can, or it needs none).

        set_frame_map only maps an orthographic plan diagram with the user's stated sizes (plan_affine_axis) or a
        metric sidecar frame (rigid_z). An intent drawn on any other picture (an unscaled perspective photo) has no
        world geometry the Planner could bind, so reporting it unplannable is the correct answer - holding the take
        for it vetoed every take of d8lv (2026-11-01, three routes drawn on an annotated photo)."""
        if not self.can_generate(intent):
            return None
        try:
            fid = self._plan_frame_id(intent)
        except BindError:
            return None
        return self._frame_unmappable(fid)

    def _frame_unmappable(self, frame_id) -> Optional[str]:
        """Why no frame map can place this plan frame's picture (None = set_frame_map can map it / no such frame)."""
        fr = plan_frame(self.doc, frame_id)
        if not fr:
            return None
        n = fr.get("picture_n")
        kind, sc = picture_use(self.doc, int(n)).get("kind") if n is not None else None, \
            scale_of(self.doc, fr["id"]).get("status")
        if sc == "sidecar_metric" or (kind == "orthographic_plan_diagram" and sc == "text_dims_per_axis"):
            return None
        return f"picture {n} is a {kind or 'picture'} with scale {sc or 'none'}: no frame map can place it"

    def can_generate(self, intent) -> bool:
        k, p = intent["kind"], intent.get("params") or {}
        if k in ("placement", "exclusion"):
            return bool(p.get("region") or p.get("regions"))
        if k == "facing":
            return p.get("bearing") in COMPASS and p.get("tol_deg") is not None
        if k == "route":
            return bool(p.get("phases"))
        if k == "camera":
            return bool(p.get("position_region") or p.get("must_see") or p.get("must_not_see") or p.get("lens_mm"))
        if k == "shot_sequence":
            return bool(p.get("order"))
        if k == "prop_state":
            return isinstance(p.get("on"), str) or isinstance((p.get("then") or {}).get("on"), str)
        if k == "size":
            return bool(p.get("size_m"))
        if k == "speed":
            return any(str(x).endswith("_mps") for x in p)
        return False

    def strength(self, intent) -> str:
        return "hard" if intent["enforce"] == "hard_candidate" and intent["status"] == "ready" else "soft"

    def generate(self, iid: str, ir, t0=None, t1=None, targets=None) -> tuple:
        """(constraints, record) for one intent; raises BindError with what is missing."""
        it = self.intent(iid)
        if not self.can_generate(it):
            raise BindError(f"{iid} ({it['kind']}) has no registered predicate form; declare_intent it")
        k, p = it["kind"], it["params"]
        used: dict = {}
        w, by = self.window(it, ir, t0, t1)
        st = self.strength(it)
        out: List[dict] = []
        fms: Dict[str, dict] = {}

        def C(suffix, pred, params, interval=None):
            out.append({"id": f"gi_{iid}" + (f"__{suffix}" if suffix else ""), "predicate": pred, "params": params,
                        "interval": list(interval or w), "strength": st})

        def poly(ref):
            P, fm, rid = self.region_poly(ref)
            fms[str(fm["picture_n"])] = fm
            return P

        subjects = list(it.get("subject") or [])
        if targets is not None:
            if not targets or len(targets) != len(set(targets)):
                raise BindError(f"{iid}: targets must be nonempty and unique")
            if k != "speed" and set(targets) != set(subjects):
                raise BindError(f"{iid}: targets must cover every subject exactly once ({subjects})")
            if k != "speed":
                targets = list(subjects)  # per-subject regions keep the Grounder's canonical order
        if k != "speed" and (not subjects or len(subjects) != len(set(subjects))):
            raise BindError(f"{iid}: geometry subjects must be nonempty and unique")
        if k in ("placement", "exclusion", "prop_state"):
            subj = [s for s in subjects if s in self._ents] if targets is None else list(targets)
            if k == "prop_state":
                regs = [p.get("on") or p["then"]["on"]] * len(subj)
            elif p.get("regions"):
                regs = list(p["regions"])
                if len(regs) != len(subj):
                    raise BindError(f"{iid}: {len(regs)} regions for {len(subj)} subjects")
            else:
                regs = [p["region"]] * len(subj)
            mode = p.get("mode", "outside" if k == "exclusion" else "inside")
            for s, reg in zip(subj, regs):
                ir_id = self._ir_of(s, used)
                C(ir_id, "region_at", {"target": ir_id, "region_poly": poly(reg), "mode": mode, "region": reg})
        elif k == "facing":
            yaw = self.bearing_yaw(self._plan_frame_id(it), p["bearing"])
            for s in subjects if targets is None else targets:
                ir_id = self._ir_of(s, used)
                C(ir_id, "facing_within", {"target": ir_id, "yaw_deg": yaw, "tol_deg": float(p["tol_deg"]),
                                           "bearing": p["bearing"]})
        elif k == "route":
            if len(subjects) != 1:
                raise BindError(f"{iid}: a route has exactly one subject")
            ir_id = self._ir_of(subjects[0], used)
            seq: List[str] = []
            for ph in p["phases"]:
                for key in ("from", "to", "at"):
                    if isinstance(ph.get(key), str) and (not seq or seq[-1] != ph[key]):
                        seq.append(ph[key])
            avoid = [a for a in p.get("avoid") or [] if a not in seq]   # a region on the route cannot also be avoided
            C("", "route_sequence", {"target": ir_id, "regions": [poly(r) for r in seq], "region_ids": seq,
                                     "avoid": [poly(a) for a in avoid], "avoid_ids": avoid, "radius_m": ROOT_RADIUS_M,
                                     "max_speed_mps": ROUTE_MAX_SPEED})
        elif k == "camera":
            if len(subjects) != 1 or subjects[0] not in self._cams:
                raise BindError(f"{iid}: a camera intent has exactly one camera subject")
            cam = self._ir_of(subjects[0], used)
            if p.get("position_region"):
                prm = {"camera_id": cam, "region_poly": poly(p["position_region"]), "region": p["position_region"]}
                if p.get("bearing"):
                    if p.get("tol_deg") is None:
                        raise BindError(f"{iid}: bearing without tol_deg")
                    prm.update(yaw_deg=self.bearing_yaw(self._plan_frame_id(it), p["bearing"]), tol_deg=float(p["tol_deg"]))
                if p.get("pitch") in ("down", "up"):
                    prm["pitch_sign"] = -1 if p["pitch"] == "down" else 1
                C("pose", "camera_pose_region", prm)
            shots = sorted((s for s in ir.shots if s["camera_id"] == cam), key=lambda s: s["output_interval"][0])
            if p.get("must_see") and not shots:
                raise BindError(f"{iid}: camera {cam} has no shot yet (add_shot first)")
            for tgt in p.get("must_see") or []:
                tid = self._ir_of(tgt, used)
                for s in shots:
                    a, b = max(w[0], s["output_interval"][0]), min(w[1], s["output_interval"][1])
                    if a < b:
                        C(f"see_{tid}_{s['id']}", "screen_region", {"camera_id": cam, "target": tid, "region": [0, 0, 1, 1],
                                                                  "shot_id": s["id"]}, [_r(a), _r(b)])
            for tgt in p.get("must_not_see") or []:
                tid = self._ir_of(tgt, used)
                C(f"hide_{tid}", "not_in_view", {"camera_id": cam, "target": tid})
            if p.get("lens_mm"):
                C("focal", "intent_param", {"ir_path": f"cameras.{cam}.intrinsics.focal",
                                            "range": [float(p["lens_mm"][0]), float(p["lens_mm"][-1])]})
        elif k == "shot_sequence":
            cams = [self._ir_of(s, used) for s in p["order"]]
            wins = [self._seg_window(sid) if sid else None for sid in (p.get("segments") or [None] * len(cams))]
            prm = {"cameras": cams, "windows": wins}
            scaled = rescale_windows(wins, float(ir.world_duration), whole=len(cams) == len(ir.shots))
            if scaled is not None:
                prm.update(windows=scaled, windows_src=wins, rescaled=True)
            C("", "shot_sequence", prm)
        elif k == "size":
            if len(subjects) != 1:
                raise BindError(f"{iid}: a size intent has exactly one subject")
            ir_id = self._ir_of(subjects[0], used)
            vals = sorted([float(x) for x in p["size_m"][:2]], reverse=True)
            rng = [[_r(v * (1 - APPROX_REL_TOL)), _r(v * (1 + APPROX_REL_TOL))] if p.get("approx") else
                   [_r(v - EXACT_TOL_M), _r(v + EXACT_TOL_M)] for v in vals]
            C("", "intent_param", {"ir_path": f"entities.{ir_id}.size_xy_sorted", "range": rng,
                                   "tol_basis": f"harness default: ±{APPROX_REL_TOL:.0%} for approx, else ±{EXACT_TOL_M} m"})
        elif k == "speed":
            key = next(x for x in p if str(x).endswith("_mps"))
            rng = [float(p[key][0]), float(p[key][-1])]
            action = key[:-4] if key[:-4] in ("walk", "run") else None
            people = [self._ir_of(s, used) for s in subjects]
            ms = [m for m in ir.motions if m["actor_id"] in people and (action is None or m["action"] == action)]
            if targets is not None:
                unknown = [t for t in targets if t not in {m["id"] for m in ms}]
                if unknown:
                    raise BindError(f"targets {unknown} are not {action or ''} motions of {people}")
                ms = [m for m in ms if m["id"] in targets]
            if not ms:
                raise BindError(f"{iid}: no {action or ''} motion of {people} to bind")
            for m in sorted(ms, key=lambda m: m["id"]):
                C(m["id"], "intent_param", {"ir_path": f"motions.{m['id']}.mean_speed", "range": rng}, m["interval"])
        if not out:
            raise BindError(f"{iid}: binding produced zero constraints")
        for c in out:
            c["source_intent"] = {"intent_id": iid, "grounding_digest": self.digest, "frame_maps": fms or None,
                                  "symbols": dict(used), "window": w, "window_by": by, "disposition": "bound"}
        rec = {"disposition": "bound", "constraints": [c["id"] for c in out], "symbols": used, "window": w,
               "window_by": by, "t0": t0, "t1": t1, "targets": list(targets) if targets is not None else None,
               "digest": self.digest}
        return out, rec

    # ------------------------------------------------------------------ declarations
    def declare(self, iid: str, disposition: str, note: str, applies_to, ir, covered_by=None, unobservable=None) -> tuple:
        it = self.intent(iid)
        if disposition not in DISPOSITIONS or disposition == "bound":
            raise BindError(f"disposition must be one of {[d for d in DISPOSITIONS if d != 'bound']} (bind with "
                            "bind_grounding_intent)")
        warn = ""
        if disposition == "deferred_user" and it["status"] != "needs_user":
            raise BindError(f"{iid} is {it['status']}: only an undecided (needs_user) intent can be deferred to the user")
        if disposition == "guidance":
            ids = {x["id"] for g in ("entities", "cameras", "motions", "shots") for x in getattr(ir, g)}
            applies = list(applies_to or [])
            if it.get("subject") and not applies:
                raise BindError("guidance needs applies_to: the IR ids it shapes (entities / cameras / motions)")
            bad = [a for a in applies if a not in ids]
            if bad:
                raise BindError(f"applies_to {bad} are not IR ids")
            if not (note or "").strip():
                raise BindError("guidance needs a concrete note (what the Coder must do)")
            if it["enforce"] == "hard_candidate" and self.can_generate(it):
                warn = " WARNING: a hard candidate with a registered predicate demoted to guidance FAILS coverage"
                why = None if it.get("blocking") else self.frame_unmappable(it)
                if why:
                    warn += (f" - but {why}: declare it \"unplannable\" instead (recorded as advisory, not a veto), "
                             "and plan it from the text's numbers")
        if disposition == "covered_by":
            cov = list(covered_by or [])
            if not cov or any(c not in self._intents or c == iid for c in cov):
                raise BindError("covered_by needs other grounding intent ids")
        rec = {"disposition": disposition, "note": (note or "")[:1500], "applies_to": list(applies_to or []),
               "covered_by": list(covered_by or []), "unobservable": [str(x) for x in unobservable or []],
               "digest": self.digest}
        self.decl[iid] = rec
        return rec, warn

    # ------------------------------------------------------------------ coverage
    def coverage(self, ir) -> dict:
        """Deterministic coverage table of every grounding intent against the IR (ControlIR or dict)."""
        from ..ir.model import ControlIR

        ir = ControlIR.from_dict(ir) if isinstance(ir, dict) else ir
        prov = (ir.provenance or {}).get("reference_grounding") or {}
        cons = [c for c in ir.constraints if (c.get("source_intent") or {}).get("grounding_digest") is not None]
        by_intent: Dict[str, List[dict]] = {}
        for c in cons:
            by_intent.setdefault(c["source_intent"].get("intent_id"), []).append(c)
        rows, stale = [], []
        if prov.get("digest") is not None and prov.get("digest") != self.digest:
            stale.append(f"IR provenance digest {str(prov.get('digest'))[:12]} != grounding {str(self.digest)[:12]}")
        old = sorted({c["id"] for c in cons if c["source_intent"]["grounding_digest"] != self.digest})
        if old:
            stale.append(f"constraints from another grounding digest: {old[:10]}")
        for it in self.doc.get("intents") or []:
            iid = it["id"]
            d = self.decl.get(iid)
            mine = by_intent.pop(iid, [])
            row = {"intent_id": iid, "kind": it["kind"], "enforce": it["enforce"], "status": it["status"],
                   "blocking": it.get("blocking"), "disposition": (d or {}).get("disposition"),
                   "constraints": sorted(c["id"] for c in mine), "verdict": "pass", "reason": ""}

            def fail(why):
                row.update(verdict="fail", reason=why)

            if it["kind"] == "frame_orientation":
                row["disposition"] = "frame_map"
                try:        # params.frame is optional: the subject's region / the only plan frame name it
                    fid = (it.get("params") or {}).get("frame") or self._plan_frame_id(it)
                    n = plan_frame(self.doc, fid).get("picture_n")
                except BindError as e:
                    fail(str(e))
                else:
                    why = None if it.get("blocking") else self._frame_unmappable(fid)
                    if n not in self.frame_maps and why:    # nothing to map: the text / layout carries it (d8lv)
                        row.update(verdict="advisory", reason=f"{why}: the orientation is carried by the text and "
                                                              "the set layout, not a frame map")
                    elif n not in self.frame_maps:
                        fail(f"no frame map for picture {n}")
                    elif self.frame_maps[n].get("u_compass_deg") is None:
                        fail("frame map has no compass orientation")
            elif d is None:
                fail("no disposition (intent dropped)" + (f"; stray constraints {row['constraints']}" if mine else ""))
            elif d.get("digest") != self.digest:
                fail("disposition recorded against another grounding digest")
            elif d["disposition"] == "bound":
                try:
                    exp, _ = self.generate(iid, ir, d.get("t0"), d.get("t1"), d.get("targets"))
                except BindError as e:
                    exp, why = None, str(e)
                if exp is None:
                    fail(f"cannot re-derive its constraints: {why}")
                elif not exp:
                    fail("bound intent has zero generated constraints")
                else:
                    want = {c["id"]: canonical({k: c[k] for k in ("predicate", "params", "interval", "strength")}) for c in exp}
                    have = {c["id"]: canonical({k: c.get(k) for k in ("predicate", "params", "interval", "strength")})
                            for c in mine}
                    missing = sorted(set(want) - set(have))
                    extra = sorted(set(have) - set(want))
                    diff = sorted(k for k in set(want) & set(have) if want[k] != have[k])
                    if missing or extra or diff:
                        fail(f"bound but the IR does not hold what the grounding implies: missing {missing[:6]}, "
                             f"unexpected {extra[:6]}, changed {diff[:6]} (edited constraint, stale frame map / symbol "
                             "binding / shots)")
            elif d["disposition"] == "covered_by" and it["enforce"] == "hard_candidate" and self.can_generate(it):
                fail("hard candidate with a registered predicate must be bound, not claimed covered_by")
            elif d["disposition"] == "guidance":
                if it["enforce"] == "hard_candidate" and self.can_generate(it):
                    fail("hard candidate with a registered predicate demoted to guidance")
                elif it.get("subject") and not d.get("applies_to"):
                    fail("guidance without the IR ids it applies to")
                else:
                    ids = {x["id"] for g in ("entities", "cameras", "motions", "shots") for x in getattr(ir, g)}
                    bad = [a for a in d.get("applies_to") or [] if a not in ids]
                    if bad:
                        fail(f"guidance applies to unknown IR ids {bad}")
            elif d["disposition"] == "deferred_user":
                if it["status"] != "needs_user":
                    fail("deferred to the user but the grounding says it is ready")
                else:
                    row["reason"] = "open: the user decides (holds approval)"
            elif d["disposition"] == "unplannable":
                why = None if it.get("blocking") else self.frame_unmappable(it)
                if why:     # the harness itself cannot map it: evidence on the record, not a veto (d8lv, 2026-11-01)
                    row.update(verdict="advisory", reason=f"reported unplannable ({why}): " + (d.get("note") or ""))
                else:
                    fail("reported unplannable: " + (d.get("note") or ""))
            if mine and (d or {}).get("disposition") not in ("bound",) and row["verdict"] in ("pass", "advisory"):
                fail(f"constraints {row['constraints']} exist but the intent is declared {d['disposition']}")
            rows.append(row)
        done = {r["intent_id"]: r for r in rows}
        for r in rows:            # covered_by: second pass, the covering intents must hold
            d = self.decl.get(r["intent_id"]) or {}
            if d.get("disposition") == "covered_by" and r["verdict"] == "pass" and d.get("digest") == self.digest:
                bad = [c for c in d.get("covered_by") or [] if done.get(c, {}).get("verdict") != "pass"
                       or done.get(c, {}).get("disposition") not in ("bound", "deferred_user", "frame_map")]
                if bad:
                    r.update(verdict="fail", reason=f"covered_by {bad}, which are not bound / passing")
        if by_intent:
            rows.append({"intent_id": None, "kind": None, "verdict": "fail", "constraints": sorted(
                c["id"] for v in by_intent.values() for c in v), "reason": "constraints cite intents the grounding does not have"})
        if stale:
            rows.append({"intent_id": None, "kind": "grounding_digest", "verdict": "fail", "reason": "; ".join(stale)})
        return {"schema": "pvg-intent-coverage/1.0", "grounding_digest": self.digest, "ir_revision": ir.revision,
                "rows": rows, "n": len(rows), "n_fail": sum(r["verdict"] == "fail" for r in rows),
                "n_advisory": sum(r["verdict"] == "advisory" for r in rows),
                "open_items": (self.doc.get("open_items") or {})}

    # ------------------------------------------------------------------ Coder guidance
    def coder_guidance(self, ir, cov: dict) -> dict:
        from ..ir.model import ControlIR

        ir = ControlIR.from_dict(ir) if isinstance(ir, dict) else ir
        obs = {o["id"]: o for o in self.doc.get("observations") or []}
        gi = [c for c in ir.constraints if (c.get("source_intent") or {}).get("grounding_digest") == self.digest]

        def targets_of(c):
            p = c.get("params") or {}
            return {x for x in (p.get("target"), p.get("camera_id")) if x}

        def aspect(c):
            p, (a, b) = c.get("params") or {}, c["interval"]
            pred = c["predicate"]
            if pred == "region_at":
                s = f"{p['target']} position {p.get('mode', 'inside')} {p.get('region')} over [{a:g},{b:g}] s (position only)"
            elif pred == "facing_within":
                s = f"{p['target']} root yaw {p['yaw_deg']:g}±{p['tol_deg']:g}° over [{a:g},{b:g}] s"
            elif pred == "route_sequence":
                s = (f"{p['target']} root passes {'→'.join(p.get('region_ids') or [])} in order over [{a:g},{b:g}] s, "
                     f"root disc {p['radius_m']:g} m clear of {p.get('avoid_ids')}, no jump > {p.get('max_speed_mps')} m/s")
            elif pred == "camera_pose_region":
                s = f"{p['camera_id']} position in {p.get('region')}" + (
                    f", heading {p['yaw_deg']:g}±{p['tol_deg']:g}°" if p.get("yaw_deg") is not None else "")
            elif pred == "screen_region":
                s = f"{p['target']} projects inside {p['camera_id']}'s frame in shot {p.get('shot_id')} (no occlusion test)"
            elif pred == "not_in_view":
                s = f"{p['target']} not projected into {p['camera_id']}'s frame (no occlusion test)"
            elif pred == "shot_sequence":
                s = f"shot cameras in order {p['cameras']}"
            else:
                s = f"{p['ir_path']} within {p['range']}"
            return {"aspect": s, "constraints": [c["id"]], "strength": c.get("strength", "hard"),
                    "observer": OBSERVER.get(pred, "")}

        def evidence(it):
            ids = (it.get("basis") or {}).get("obs") or []
            crops = sorted({(obs.get(o, {}).get("evidence") or {}).get("crop") for o in ids} - {None})
            return {"obs": ids, "text": (it.get("basis") or {}).get("text") or [], "crops": crops}

        out = []
        for r in cov["rows"]:
            iid = r.get("intent_id")
            if not iid:
                continue
            it, d = self.intent(iid), self.decl.get(iid) or {}
            p = it.get("params") or {}
            disp = r.get("disposition")
            unverified = []
            if disp == "bound":
                mine = [c for c in gi if c["source_intent"]["intent_id"] == iid]
                applies = sorted({t for c in mine for t in targets_of(c)})
                for key, v in p.items():
                    if key not in USED_KEYS.get(it["kind"], set()):
                        unverified.append({"aspect": f"{key}: {json.dumps(v, ensure_ascii=False)[:200]}",
                                           "status": "visual_review", "why": "no registered observer for this aspect"})
                for ph in p.get("phases") or []:
                    if ph.get("act"):
                        where = ph.get("at") or f"{ph.get('from')}→{ph.get('to')}"
                        unverified.append({"aspect": f"{where}: {ph['act']}", "status": "visual_review",
                                           "why": "route gate checks the root path only, not the action"})
                if not unverified:
                    continue
                verified = [aspect(c) for c in mine]
            elif disp in ("guidance", "deferred_user", "covered_by", "unplannable"):
                applies = list(d.get("applies_to") or [])
                verified = [aspect(c) for c in gi if targets_of(c) & set(applies)]
                unverified.append({"aspect": f"{it['kind']}: {json.dumps(p, ensure_ascii=False)[:300]}", "status": "visual_review",
                                   "why": f"no registered observer for {it['kind']}" if disp == "guidance" else disp})
                unverified += [{"aspect": u, "status": "unobservable", "why": "declared unobservable by the Planner"}
                               for u in d.get("unobservable") or []]
            else:
                continue
            out.append({"id": f"G_{iid}", "from_intent": iid, "kind": it["kind"], "disposition": disp,
                        "status": it["status"], "blocking": it.get("blocking"), "applies_to": applies,
                        "text": (d.get("note") or it.get("note") or "")[:600], "params": p, "evidence": evidence(it),
                        "verified_aspects": verified, "unverified_aspects": unverified})
        return {"schema": "pvg-coder-guidance/1.0", "grounding_digest": self.digest, "ir_revision": ir.revision,
                "meaning": "verified_aspects = the properties a CONTROL PLAN GATE row checks on the actual trace (listing "
                           "them is not a claim that they pass); unverified_aspects = visual_review (Verifier looks) or "
                           "unobservable (nobody checks). A position row never checks orientation, state or contact.",
                "gated_constraints": sorted(c["id"] for c in gi), "open_items": self.doc.get("open_items") or {},
                "guidance": out}


def load_valid(prod) -> Optional[dict]:
    """The grounding document if it is usable downstream (status ok, digest intact), else None."""
    from .grounder_agent import _context, load_grounding
    from .grounding import grounding_digest

    doc = load_grounding(prod)
    if not doc or doc.get("status") != "ok" or not doc.get("digest"):
        return None
    body = {k: v for k, v in doc.items() if k not in ("digest", "producer")}
    if grounding_digest(body) != doc["digest"]:
        return None
    try:
        import hashlib
        from pathlib import Path

        allowed = (prod.root / "00_intent/crops").resolve()
        for cid, crop in (doc.get("crops") or {}).items():
            path = (prod.root / crop.get("path", "")).resolve()
            if path.parent != allowed or path.name != f"{cid}.png" or not path.is_file():
                return None
            if hashlib.sha256(path.read_bytes()).hexdigest() != crop.get("sha256"):
                return None
        return doc if doc.get("inputs") == _context(prod)["inputs"] else None
    except (OSError, ValueError):
        return None


COVERAGE_FILE = "intent_coverage.json"
GUIDANCE_FILE = "coder_guidance.json"


def write_reports(prod, binder: GroundingBinder, ir) -> dict:
    """01_ir/intent_coverage.json + 01_ir/coder_guidance.json from the current grounding and IR (deterministic)."""
    cov = binder.coverage(ir)
    gd = binder.coder_guidance(ir, cov)
    prod.ir_dir.mkdir(parents=True, exist_ok=True)
    (prod.ir_dir / COVERAGE_FILE).write_text(json.dumps(cov, indent=1, ensure_ascii=False))
    (prod.ir_dir / GUIDANCE_FILE).write_text(json.dumps(gd, indent=1, ensure_ascii=False))
    return cov


CODER_CROP_KINDS = {"identity", "set_dressing", "prop_attribute", "prop_state"}   # appearance / dressing evidence only
MAX_CODER_CROPS = 4


def coder_block(prod) -> tuple:
    """(REFERENCE GROUNDING task block, evidence crop paths) for the Coder; (None, []) when the Grounder never ran."""
    from .grounder_agent import load_grounding
    from .grounding import director_summary

    raw = load_grounding(prod)
    if raw is None or raw.get("status") == "not_requested":
        return None, []
    doc = load_valid(prod)
    if doc is None:
        from .ground import unavailable_holds

        reason = raw.get("reason") if raw.get("status") == "unavailable" else "invalid"
        return (f"REFERENCE GROUNDING unavailable ({reason or 'invalid'}): there is no validated reading of "
                "the pictures; follow the CONTROL PLAN and the storyboard"
                + (" (this take cannot be approved)." if unavailable_holds(reason) else ".")), []
    gpath = prod.ir_dir / GUIDANCE_FILE
    gd = None
    if gpath.is_file():
        try:
            gd = json.loads(gpath.read_text())
        except ValueError:
            gd = None
    if gd is None or gd.get("grounding_digest") != doc["digest"]:
        return (director_summary(doc) + "\nNo plan binds this grounding yet: the CONTROL PLAN (if any) decides the "
                "geometry; implement the rest as described."), []
    oi = doc.get("open_items") or {}
    L = [f"REFERENCE GROUNDING (read-only: reference/grounding.json digest {doc['digest'][:12]}, "
         "reference/intent_coverage.json, reference/coder_guidance.json):",
         "- Geometry, positions, routes, cameras and shot order are in the CONTROL PLAN. Do not re-measure them from "
         "the pictures; if a picture contradicts the plan, call report_plan_issue naming the intent id.",
         f"- Gated grounding constraints (CONTROL PLAN GATE rows): {', '.join(gd.get('gated_constraints') or []) or 'none'}",
         f"- Open user decisions (follow the plan's provisional default; do not decide them): "
         f"{', '.join(oi.get('blocking') or []) or 'none'}" + (f"; advisory: {', '.join(oi['advisory'])}" if oi.get("advisory") else ""),
         "- Guidance you must implement (reference/coder_guidance.json). Gate rows check only the 'verified' aspects "
         "(and only that they are checked, not that they pass yet); everything under 'NOT verified' is judged by the "
         "Verifier's visual review or by nobody (unobservable). A position row never checks orientation, state or "
         "contact:"]
    crops: List[str] = []
    for g in gd.get("guidance") or []:
        what = g.get("text") or json.dumps(g.get("params"), ensure_ascii=False)
        L.append(f"  {g['id']} [{g['kind']}{', OPEN' if g.get('status') == 'needs_user' else ''}] -> "
                 f"{', '.join(g.get('applies_to') or []) or '-'}: {what[:300]}")
        ver = "; ".join(f"{a['aspect']} <- {','.join(a['constraints'])}" for a in g.get("verified_aspects") or []) or "none"
        unv = "; ".join(f"{a['aspect']} ({a['status']})" for a in g.get("unverified_aspects") or []) or "none"
        L.append(f"    verified: {ver[:600]} | NOT verified: {unv[:600]}")
        if g.get("kind") in CODER_CROP_KINDS:
            for cid in (g.get("evidence") or {}).get("crops") or []:
                c = (doc.get("crops") or {}).get(cid)
                f = prod.root / c["path"] if c else None
                if f is not None and f.is_file() and str(f) not in crops and len(crops) < MAX_CODER_CROPS:
                    crops.append(str(f))
    if crops:
        L.append(f"- EVIDENCE CROPS attached after the reference pictures ({len(crops)}): native-resolution details of "
                 "the props / dressing above, for appearance only.")
    return "\n".join(L), crops
