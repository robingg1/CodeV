"""Planner: user brief + Director storyboard -> control_ir.json (the executable control contract).

Sits between the Director and the Coder (IR entry point P1). It builds the IR only through IRTools
transactions (stable IDs, revision CAS, validation on every edit) and closes the loop with plan_check
before the Coder starts. Every number it fills in that the brief / storyboard do not state is recorded
as an assumption with its source. A storyboard that cannot be planned is routed back to the Director.

Inputs it may see: the brief (Production.prompt), the storyboard, reference pictures. NOT the bench GT,
inputs/source.json, spec_test.py or any earlier scene code -- the IR must be a plan, not a copy of a take.
"""
from __future__ import annotations

import json
import logging
import math
import re
import time
import uuid
from pathlib import Path
from typing import List, Optional

from .. import config
from ..ir.compiler import plan_check
from ..ir.model import ControlIR, IRError
from ..ir.tools import IRTools
from ..llm import LLMBackend, LLMError, LLMQuotaError
from ..output import save_version
from ..render.scene_dsl.pvgdsl.frame_axis import DEFAULT_FPS, n_frames_of
from .workspace import Production

log = logging.getLogger("pvg.planner")
PROMPTS = Path(__file__).with_name("prompts")
MAX_STEPS = 80
ACTIONS = ("walk", "run", "turn", "hold", "stand")
CONSTRAINT_KINDS = ("screen_region", "projected_motion", "axis_side")
SOURCES = ("brief", "storyboard", "planner_assumption")
# Reference-intent grounder (+ IR) only: the extra predicate / provenance source. waypoint_at is written by
# bind_intent from the sidecar's numbers (never typed in by the Planner through add_constraint).
CONSTRAINT_KINDS_WITH_INTENT = CONSTRAINT_KINDS + ("waypoint_at",)
SOURCES_WITH_INTENT = SOURCES + ("reference_intent",)
# Grounder agent (+ IR) only: grounding predicates are written by bind_grounding_intent (never by add_constraint).
SOURCE_GROUNDING = "reference_grounding"
FRAME_FIT_WARN_M = 0.5      # a Planner-given plan translation this far from the symbols' fit gets a warning
DEFAULT_RESOLUTION = [1344, 768]


def _keys(value, t0: float, t1: float, dims: int, what: str) -> dict:
    """[[t, v...], ...] or a constant [v...] / v -> curve with explicit endpoint keys."""
    if not isinstance(value, list) or not value or not isinstance(value[0], list):
        v = value if dims > 1 else float(value[0] if isinstance(value, list) else value)
        if dims > 1 and (not isinstance(v, list) or len(v) != dims):
            raise ValueError(f"{what}: constant must be a list of {dims} numbers")
        return {"keys": [{"t": t0, "value": v}, {"t": t1, "value": v}], "interpolation": "linear"}
    keys = []
    for row in value:
        if len(row) != dims + 1:
            raise ValueError(f"{what}: every key is [t, {', '.join('v' * dims)}] ({dims + 1} numbers), got {row}")
        keys.append({"t": float(row[0]), "value": [float(x) for x in row[1:]] if dims > 1 else float(row[1])})
    if abs(keys[0]["t"] - t0) > 1e-9 or abs(keys[-1]["t"] - t1) > 1e-9:
        raise ValueError(f"{what}: keys must start at t0={t0:g} and end at t1={t1:g} (got {keys[0]['t']:g}..{keys[-1]['t']:g})")
    return {"keys": keys, "interpolation": "linear"}


# kinematics findings measured through the planned camera: advisory when the camera is the Coder's ([ir].camera_owner)
_CAMERA_FINDINGS = ("framing", "camera_turn")


def _kin_blocks(f: dict) -> bool:
    if not f.get("block"):
        return False
    return not (f.get("kind") in _CAMERA_FINDINGS and config.camera_by_coder())


class PlannerTools:
    """The Planner's tool surface: thin, documented wrappers over IRTools (ctx / request ids filled in)."""

    def __init__(self, prod: Production, ir_path: Path, resolution: List[int]):
        self.prod, self.path, self.resolution = prod, ir_path, list(resolution)
        self.conflicts: List[dict] = []
        self.deviations: List[dict] = []      # [plan_assist].numeric_conflicts: accepted, never sent to the Director
        self.kin_seen: set = set()
        self.intended: List[dict] = []         # kinematics findings the Planner declared as the design
        self.assumptions: List[dict] = []
        self.ir_tools: Optional[IRTools] = None
        self.sources = SOURCES
        self.intent_doc: Optional[dict] = None          # 00_intent/reference_intent.json (grounder on + intents)
        self.intent_frames: dict = {}                   # picture_n -> frame_map used by every binding of it
        self.intent_unplannable: dict = {}              # intent_id -> reason
        self.ws_on = False                              # world-state tools exposed (a declaration exists)
        if getattr(prod, "ref_grounder_enabled", False):   # imported only when on: default Planner unchanged
            from ..intent.ground import load_intents

            doc = load_intents(prod)
            if doc and any(i.get("bindable") for i in doc.get("intents", [])):
                self.intent_doc, self.sources = doc, SOURCES_WITH_INTENT
        if ir_path.exists():
            self.ir_tools = IRTools(ControlIR.load(ir_path), ir_path, authority="planner")
            self.assumptions = list((self.ir_tools.ir.provenance or {}).get("assumptions", []))
            self.intended = list((self.ir_tools.ir.provenance or {}).get("kinematics_intended", []))
        elif prod.duration_sec:
            self._new(prod.duration_sec)
        if self.intent_doc and self.ir_tools:          # replan: keep the transforms / reports of the last session
            ri = (self.ir_tools.ir.provenance or {}).get("reference_intent") or {}
            self.intent_frames = {int(k): v for k, v in (ri.get("frame_map") or {}).items()}
            self.intent_unplannable = dict(ri.get("unplannable") or {})
        self.binder = None                              # Grounder agent document (grounder + IR + valid grounding)
        self._frame_fit_warned: set = set()             # (picture, suggested translation) already warned about
        if getattr(prod, "ref_grounder_enabled", False) and prod.images:
            from ..intent.binding import load_valid

            gdoc = load_valid(prod)
            if gdoc is not None:
                from ..intent.binding import GroundingBinder

                state = (self.ir_tools.ir.provenance or {}).get("reference_grounding") if self.ir_tools else None
                self.binder = GroundingBinder(gdoc, state)
                self.sources = tuple(self.sources) + (SOURCE_GROUNDING,)

    # ------------------------------------------------------------------ plumbing
    def _new(self, seconds: float) -> None:
        name = re.sub(r"[^A-Za-z0-9_]+", "_", self.prod.root.name).strip("_") or "production"
        ir = ControlIR(id=f"{name}_ir", world_duration=float(seconds), fps=DEFAULT_FPS, entry="make_spec.py")
        ir.validate()
        ir.save(self.path)
        self.ir_tools = IRTools(ir, self.path, authority="planner")

    def _call(self, name: str, *args) -> str:
        if self.ir_tools is None:
            return "ERROR: no timeline yet — call set_timeline(world_duration) first."
        t = self.ir_tools
        with t.lock:                    # read the revision and apply under one lock (IRTools.lock is reentrant)
            ctx = {"ir_id": t.ir.id, "request_id": uuid.uuid4().hex, "expected_revision": t.ir.revision}
            res = getattr(t, name)(ctx, *args)
        if res.get("ok"):
            return f"ok (revision {res['value']['new_revision']})"
        return "REJECTED: " + "; ".join(f"{d['code']}: {d['message']}" for d in res["error"])

    def _need(self) -> Optional[str]:
        return None if self.ir_tools else "ERROR: no timeline yet — call set_timeline(world_duration) first."

    # ------------------------------------------------------------------ tools
    def set_timeline(self, world_duration: float) -> str:
        """Fix the clip length (seconds) when the harness has not given a target length. Only allowed while
        the plan is still empty.

        Args:
            world_duration: clip length in seconds, from the brief / storyboard.
        """
        if self.prod.duration_sec:
            return f"ERROR: the length is fixed by the harness: {self.prod.duration_sec:g} s"
        if self.ir_tools and (self.ir_tools.ir.entities or self.ir_tools.ir.shots):
            return "ERROR: the timeline can only be set while the plan is empty"
        if not world_duration or world_duration <= 0:
            return "ERROR: world_duration must be > 0"
        self._new(world_duration)
        return f"ok: {world_duration:g} s @ {DEFAULT_FPS:g} fps"

    def show_plan(self) -> str:
        """The current plan as JSON (revision, entities, motions, cameras, shots, constraints, assumptions)."""
        if self._need():
            return self._need()
        d = self.ir_tools.ir.to_dict()
        d["provenance"] = {**(d.get("provenance") or {}), "assumptions": self.assumptions}
        text = json.dumps(d, ensure_ascii=False)
        return text if len(text) < 30000 else text[:30000] + "…(truncated)"

    def add_entity(self, entity_id: str, category: str, position: list, yaw: float = 0.0,
                   height: float = 0.0, size: list = None, note: str = "") -> str:
        """Create one stable entity (identity that the gate tracks in every frame).

        Args:
            entity_id: stable id used everywhere downstream (storyboard Cast id for people, e.g. "P1").
            category: person | ground | box | prop | car | tree | building | animal | effect.
            position: initial [x, y, z] in metres (Z up; people: the ground point under the pelvis, z=0).
            yaw: initial heading in degrees, counter-clockwise from +X.
            height: body height in metres (required for person).
            size: [sx, sy, sz] metres for box/ground/prop, if the storyboard gives it.
            note: short description (what it is, from the storyboard) for the Coder.
        """
        obj = {"id": entity_id, "category": category, "parent": None, "owner": None,
               "initial_transform": {"position": [float(x) for x in position], "orientation": float(yaw), "scale": [1, 1, 1]}}
        if category == "person":
            obj.update(height=float(height), rig="humanoid")
        if size:
            obj["size"] = [float(x) for x in size]
        if note:
            obj["note"] = note
        return self._call("spawn_object", obj, [])

    def set_motion(self, motion_id: str, actor_id: str, t0: float, t1: float, action: str,
                   path: list, yaw: list, intent: str = "", speed_min: float = None,
                   speed_max: float = None, beat_s: float = None) -> str:
        """Plan one root-motion segment of a person (upsert by motion_id). The gate checks the actual root
        path (≤2 cm), yaw (≤1°) and the progress of this action (±2 frames) over [t0, t1].

        One segment = one action at ONE constant speed along straight pieces. If the speed changes
        (accelerate, decelerate, stop), split it into several segments that meet exactly (same position
        and yaw at the shared time). Segments of one person must not overlap.

        Args:
            motion_id: stable id, e.g. "P1_runup".
            actor_id: the person entity id.
            t0: start time (s).
            t1: end time (s).
            action: walk | run (root moves at constant speed) | turn (yaw changes) | hold | stand (root still).
                These name what the root does; the body performance (kick, wave, jump, dance step) goes into intent.
            path: root positions as keys [[t, x, y, z], ...] from t0 to t1 (straight pieces between keys),
                or one [x, y, z] for a stationary root.
            yaw: body heading keys [[t, deg], ...] from t0 to t1, or [deg] for a constant heading.
                Degrees CCW from +X; a turn's signed sweep is the difference (e.g. 90 -> 270 turns left 180°).
            intent: what the body does in this segment, for the Coder (e.g. "right-foot instep kick at 2.0 s").
            speed_min: declared lower bound of the mean horizontal speed (m/s), only if brief/storyboard states one.
            speed_max: declared upper bound of the mean horizontal speed (m/s), only if brief/storyboard states one.
            beat_s: the instant the move LANDS (a strike / chop / kick / punch / throw hits, a block meets the
                blow), in [t0, t1]. The body's strongest burst is timed onto it; give it for every striking move.
        """
        if self._need():
            return self._need()
        if action not in ACTIONS:
            return f"ERROR: action must be one of {ACTIONS}; put the performance ({action}) into intent"
        try:
            t0, t1 = float(t0), float(t1)
            root = _keys(path, t0, t1, 3, "path")
            orient = _keys(yaw, t0, t1, 1, "yaw")
        except (ValueError, TypeError, IndexError) as e:
            return f"ERROR: {e}"
        P = [k["value"] for k in root["keys"]]
        T = [k["t"] for k in root["keys"]]
        seg = [math.dist(a[:2], b[:2]) for a, b in zip(P, P[1:])]
        dist = sum(seg)
        ys = [k["value"] for k in orient["keys"]]
        fps = self.ir_tools.ir.fps
        if action in ("walk", "run"):
            if dist < 0.05:
                return f"ERROR: {action} needs root displacement (got {dist:.3f} m); use hold/stand/turn"
            arc = [0.0]
            for s in seg:
                arc.append(arc[-1] + s)
            worst = max(abs(a / dist - (t - t0) / (t1 - t0)) for a, t in zip(arc, T)) * (t1 - t0) * fps
            if worst > 1.0:
                speeds = [f"{s / (b - a):.2f}" for s, a, b in zip(seg, T, T[1:])]
                return (f"ERROR: speed is not constant along this {action} (piece speeds {speeds} m/s, "
                        f"{worst:.1f} frames off a uniform pace). Split it into one segment per speed.")
            d = [P[-1][0] - P[0][0], P[-1][1] - P[0][1], 0.0]
            n = math.hypot(d[0], d[1])
            direction = [d[0] / n, d[1] / n, 0.0] if n > 1e-9 else [0.0, 0.0, 0.0]
        else:
            direction = [0.0, 0.0, 0.0]
            if action in ("hold", "stand") and (dist > 0.02 or max(ys) - min(ys) > 1.0):
                return f"ERROR: {action} keeps the root still (moved {dist:.3f} m, yaw range {max(ys) - min(ys):.1f}°)"
            if action == "turn" and abs(ys[-1] - ys[0]) < 1.0:
                return "ERROR: turn needs a yaw change of at least 1°"
        motion = {"id": motion_id, "actor_id": actor_id, "interval": [t0, t1], "action": action,
                  "frame": {"kind": "world", "binding": "frozen"}, "root_path": root, "root_orientation": orient,
                  "phase": {"keys": [{"t": t0, "value": 0.0}, {"t": t1, "value": 1.0}], "interpolation": "linear"},
                  "direction": direction,
                  "end_condition": [{"kind": "position", "params": {"target": P[-1], "tolerance": 0.02}},
                                    {"kind": "facing", "params": {"target": ys[-1], "tolerance": 1.0}}]}
        if speed_min is not None or speed_max is not None:
            motion["speed_range"] = {"min": speed_min, "max": speed_max, "scope": "mean", "metric": "horizontal"}
        if intent:
            motion["intent"] = intent
        if beat_s is not None:
            try:
                beat_s = float(beat_s)
            except (TypeError, ValueError):
                return "ERROR: beat_s must be a time in seconds"
            if not t0 <= beat_s <= t1:
                return f"ERROR: beat_s {beat_s:g} must lie inside the segment [{t0:g}, {t1:g}]"
            motion["beat_s"] = beat_s
        return self._call("put_motion", motion, [])

    def set_object_path(self, object_id: str, path: list, yaw: list = None) -> str:
        """Move and / or turn a non-person entity (ball, car, revolving door, fan, swinging gate). An object
        with no path stays exactly where it is placed for the whole video - a note saying it moves moves nothing.

        Args:
            object_id: existing non-person entity id.
            path: keys [[t, x, y, z], ...] (straight pieces between keys); before the first / after the last
                key the object stays at that key. Turning in place: two keys at the same position, e.g.
                [[0, 0, 0, 0], [10, 0, 0, 0]].
            yaw: heading in degrees: [deg] (constant; omit = 0) or keys [[t, deg], ...] from the path's first to
                last time (unwrapped, + = counter-clockwise; a door turning 30 deg/s for 10 s: [[0, 0], [10, 300]]).
        """
        if self._need():
            return self._need()
        try:
            t0, t1 = float(path[0][0]), float(path[-1][0])
            curve = _keys(path, t0, t1, 3, "path")
            if isinstance(yaw, str):
                yaw = json.loads(yaw)
            if isinstance(yaw, list) and yaw and isinstance(yaw[0], list):
                ori = _keys(yaw, t0, t1, 1, "yaw")
            else:
                ori = float((yaw[0] if yaw else 0.0) if isinstance(yaw, list) else (yaw or 0.0))
        except (ValueError, TypeError, IndexError) as e:
            return f"ERROR: {e}"
        return self._call("set_transform", object_id, [t0, t1],
                          {"position": curve, "orientation": ori, "scale": [1, 1, 1]}, {"kind": "world"}, [])

    def carry(self, object_id: str, actor_id: str, t0: float, t1: float = -1.0, joint: str = "r_hand",
              after: str = "track") -> str:
        """A person holds / carries / wears an object from t0 to t1: the object rides on that joint (the hand
        moves it, so it can never fly off on its own path). Call once per carry interval; calling it again for
        the same object and joint with an overlapping interval replaces that interval. Where the object rests
        before t0 and after t1 is its set_object_path / placement (keys inside [t0, t1) are ignored).

        Args:
            object_id: the non-person object (bag, staff, cup, helmet).
            actor_id: the person carrying it.
            t0: pick-up time (the hand is on the object).
            t1: release time; -1 = carried to the end.
            joint: r_hand | l_hand (held), or the joint it hangs on / is worn at (l_elbow for a bag on the
                forearm, head for a hat, spine for a backpack).
            after: "track" (default) = after t1 the object goes to where its path / placement puts it (set a
                path key there: on the counter, on the floor); "hold" = it stays exactly where it was released
                (only when that spot is a support).
        """
        if self._need():
            return self._need()
        try:
            e = self.ir_tools.ir.get("entities", object_id)
        except Exception as exc:  # noqa: BLE001
            return f"ERROR: {exc}"
        end = None if t1 is None or float(t1) < 0 else float(t1)
        new = {"to": f"{actor_id}.{joint}", "interval": [float(t0), end], "offset": [0.0, 0.0, 0.0],
               "after": after}

        def overlaps(a):
            b0, b1 = a["interval"]
            return a["to"] == new["to"] and (end is None or b0 < end) and (b1 is None or float(t0) < b1)

        keep = [a for a in (e.get("attachment") or []) if not overlaps(a)]
        return self._call("set_attachment", object_id, keep + [new])

    def static_objects(self) -> list:
        """Non-person objects the plan never moves or turns (no path / yaw keys, not carried by anyone)."""
        return [e["id"] for e in self.ir_tools.ir.entities
                if e["category"] not in ("person", "swarm") and not e.get("transform")
                and not e.get("attachment")]

    def set_camera(self, camera_id: str, t0: float, t1: float, position: list, look_at: list,
                   focal_mm: list, smooth: bool = False, fstop: float = None, roll: list = None) -> str:
        """Plan one camera over [t0, t1] (upsert). The gate checks the actual per-frame camera matrix and lens.

        Args:
            camera_id: stable id, e.g. "C1".
            t0: start (s), at or before the first shot that uses it.
            t1: end (s), at or after the last shot that uses it.
            position: [x, y, z] (static) or keys [[t, x, y, z], ...] from t0 to t1.
            look_at: [x, y, z] aim point (static) or keys [[t, x, y, z], ...] from t0 to t1.
            focal_mm: focal length in mm on a 36x24 mm film gate: [mm] (constant) or keys [[t, mm], ...].
            smooth: true = ease in/out between keys (smoothstep) instead of constant-velocity pieces.
            fstop: aperture, only if the storyboard specifies it.
            roll: rotation about the sight axis in degrees, + = counter-clockwise, unwrapped: [deg] (constant dutch
                angle) or keys [[t, deg], ...] from t0 to t1 (camera over 0-20 s with one barrel roll at 8.6-10.2 s:
                [[0, 0], [8.6, 0], [10.2, 360], [20, 360]]). Omit for a level camera.
        """
        if self._need():
            return self._need()
        try:
            t0, t1 = float(t0), float(t1)
            pos = _keys(position, t0, t1, 3, "position")
            aim = _keys(look_at, t0, t1, 3, "look_at")
            focal = _keys(focal_mm, t0, t1, 1, "focal_mm")
            rollc = _keys(roll, t0, t1, 1, "roll") if roll is not None else None
        except (ValueError, TypeError, IndexError) as e:
            return f"ERROR: {e}"
        if smooth:
            pos["interpolation"] = aim["interpolation"] = "smoothstep"
            if rollc:
                rollc["interpolation"] = "smoothstep"
        intr = {"focal": focal, "sensor": [36, 24], "crop": [0, 0, 1, 1], "resolution": self.resolution,
                "projection": "perspective", "sensor_fit": "AUTO"}
        optics = {"fstop": float(fstop)} if fstop else {}
        ext = {"position": pos, "look_at": aim, **({"roll": rollc} if rollc else {})}
        return self._call("set_camera_path", camera_id, [t0, t1], ext, intr, optics,
                          {"kind": "world", "binding": "frozen"}, [], [])

    def add_shot(self, shot_id: str, t0: float, t1: float, camera_id: str, visible_entities: list = None) -> str:
        """Add / replace one shot of the output timeline. Shots must tile [0, duration] exactly, in order.

        Args:
            shot_id: stable id, e.g. "S1" (storyboard shot number order).
            t0: shot start (s).
            t1: shot end (s); the next shot starts here.
            camera_id: the camera that films it (its interval must cover the shot).
            visible_entities: entity ids the storyboard says this shot must show.
        """
        shot = {"id": shot_id, "output_interval": [float(t0), float(t1)], "camera_id": camera_id,
                "world_time_map": {"mode": "live"}, "visible_entities": list(visible_entities or [])}
        return self._call("add_shot", "upsert", shot, [])

    def add_constraint(self, constraint_id: str, kind: str, params: dict, t0: float, t1: float) -> str:
        """Add a hard camera/composition requirement the storyboard states (checked statically now and on the
        actual trace later).

        Args:
            constraint_id: stable id, e.g. "S1_P1_left_third".
            kind: screen_region | projected_motion | axis_side.
            params: screen_region: {"camera_id": "C1", "target": "P1" or [x,y,z], "region": [x0,y0,x1,y1]}
                (normalised screen, x right, y DOWN; a person target is the ground point under the pelvis).
                projected_motion: {"camera_id": "C1", "target": "P1", "x": 1 or -1, "y": 1/-1/null,
                "min_delta": 0.05} (screen direction the target moves over [t0, t1]).
                axis_side: {"camera_ids": ["C1", "C2"], "axis": [[x,y,z], [x,y,z]], "side": 1 or -1}
                (180-degree rule: every camera stays on one side of the action axis; 1 = left of a->b).
            t0: start of the window (s).
            t1: end of the window (s).
        """
        if kind not in CONSTRAINT_KINDS:
            return f"ERROR: kind must be one of {CONSTRAINT_KINDS}"
        if not isinstance(params, dict):
            return "ERROR: params must be an object"
        c = {"id": constraint_id, "predicate": kind, "params": params, "interval": [float(t0), float(t1)],
             "strength": "hard"}
        return self._call("put_constraint", c)

    def remove(self, group: str, object_id: str) -> str:
        """Delete one object from the plan (fails while something still references it).

        Args:
            group: entities | motions | cameras | shots | constraints.
            object_id: its stable id.
        """
        return self._call("remove", group, object_id)

    def note_assumption(self, topic: str, value: str, source: str) -> str:
        """Record where a planned number came from. Call it for EVERY value the brief / storyboard do not state
        literally (positions you laid out, speeds, timings, camera placement, lens).

        Args:
            topic: what it is, e.g. "P1 run-up start position" or "C2 focal".
            value: the value and, if derived, how (e.g. "[-2.9,-4.1,0]: 5 m behind the spot along the 55° approach").
            source: brief | storyboard | planner_assumption.
        """
        if source not in self.sources:
            return f"ERROR: source must be one of {self.sources}"
        self.assumptions = [a for a in self.assumptions if a["topic"] != topic] + \
            [{"topic": topic, "value": value, "source": source}]
        return f"recorded ({len(self.assumptions)} assumptions)"

    def check_plan(self) -> str:
        """Run the static plan gate (IDs, coverage, segment joins, speeds, end conditions, shot tiling, camera
        constraints) and list everything that does not pass. Fix and re-check until it is clean."""
        if self._need():
            return self._need()
        rep = plan_check(self.checked_ir())
        bad = [r for r in rep["constraint_results"] if r["verdict"] != "pass"]
        if self.binder:
            bad += [r for r in self.coverage_rows() if r["verdict"] != "pass"]
        bad += [{"id": "world_state", "verdict": "fail", "message": e} for e in self.world_state_errors()]
        note = ""
        from ..ir import kinematics as K

        if K.plan_assist("kinematics_check") and K.plan_assist("fixer"):      # legacy: the host repairs first
            try:
                found = K.measure(self.checked_ir())
                residual = K.fix(self.checked_ir())[2] if found else found
            except Exception as e:  # noqa: BLE001 — an advisory check must not break the gate
                found, residual = [], []
                log.warning("kinematics check failed: %s", e)
            hostfix = [f for f in found if f["id"] not in {r["id"] for r in residual}]
            # a blocking residual blocks once; re-checked unchanged it is the Planner's call (note_assumption)
            block = [r for r in residual if _kin_blocks(r) and r["id"] not in self.kin_seen]
            self.kin_seen |= {r["id"] for r in residual}
            bad += [{"id": r["id"], "verdict": "fail", "message": r["message"]} for r in block]
            lines = [f"- {f['id']}: host fixes after planning ({f['message']})" for f in hostfix]
            lines += [f"- {r['id']}: advisory ({r['message']})" for r in residual if r not in block]
            if lines:
                note = "\nKINEMATICS (no action needed):\n" + "\n".join(lines[:20])
        elif K.plan_assist("kinematics_check"):
            try:
                found = K.measure(self.checked_ir())
            except Exception as e:  # noqa: BLE001 — an advisory check must not break the gate
                found = []
                log.warning("kinematics check failed: %s", e)
            declared = {x["finding"]: x["reason"] for x in self.intended}
            todo = [f for f in found if f["id"] not in declared]
            bad += [{"id": f["id"], "verdict": "fail", "message": f"{f['message']}. Fix: {K.options(f)}"}
                    for f in todo if _kin_blocks(f)]
            lines = [f"- {f['id']}: {f['message']}. Options: {K.options(f)}" for f in todo if not _kin_blocks(f)]
            lines += [f"- {f['id']}: declared intended ({declared[f['id']]})" for f in found if f["id"] in declared]
            if lines:
                note = ("\nKINEMATICS (measured on the plan; yours to fix or declare_intended):\n"
                        + "\n".join(lines[:20]))
        still = self.static_objects()
        if still:
            note += ("\nSTATIC OBJECTS (no path / yaw keys - they stay put for the whole video): "
                     + ", ".join(still[:40]) + (f" ... {len(still) - 40} more" if len(still) > 40 else "")
                     + ". A description in a note does not move anything: an object a PERSON holds, carries, wears, "
                       "picks up or puts down needs carry() (the hand moves it; set_object_path only says where it "
                       "rests before / after); an object that moves or turns by itself (a revolving door, a "
                       "wheel, a ball in flight, a car) needs set_object_path.")
        try:
            from ..ir.storyboard_check import diff_storyboard_vs_ir, format_mismatches

            sb_text = self.prod.read(self.prod.storyboard) if self.prod.storyboard.exists() else ""
            if sb_text:
                mismatches = diff_storyboard_vs_ir(sb_text, self.ir_tools.ir.to_dict())
                if mismatches:
                    note += ("\nSTORYBOARD NUMBERS (advisory, not blocking — a transcription slip while "
                             "copying storyboard numbers into set_camera is a common bug, double check "
                             "these against the storyboard):\n"
                             + "\n".join(f"- {l}" for l in format_mismatches(mismatches)[:20]))
        except Exception as e:  # noqa: BLE001 — an advisory check must not break the gate
            log.warning("storyboard numeric check failed: %s", e)
        if not bad:
            return f"PLAN GATE PASS (revision {self.ir_tools.ir.revision}, {len(rep['constraint_results'])} checks)" + note
        return "PLAN GATE BLOCKED:\n" + "\n".join(
            f"- {r['id']}: {r['verdict']} {r.get('message', '')}"
            + (f" measured={json.dumps(r.get('measured'))[:200]}" if r.get("measured") is not None else "")
            + (f" target={json.dumps(r.get('target'))[:120]}" if r.get("target") is not None else "")
            for r in bad[:40]) + note

    # ------------------------------------------------------------------ kinematics repairs (the Planner's call)
    def _repair(self, name: str, fn, group: str, obj_id: str, *args) -> str:
        """Run a kinematics repair on the plan and commit the one changed object through the normal edit path;
        rejected (plan unchanged) when it makes the static gate fail something new."""
        from ..ir import kinematics as K

        if self._need():
            return self._need()
        t = self.ir_tools
        with t.lock:
            cur = t.ir.to_dict()
            try:
                new, report = fn(cur, obj_id, *args)
            except ValueError as e:
                return f"REJECTED: {e}"
            new_fail = K.gate_fails(new) - K.gate_fails(cur)
            if new_fail:
                return (f"REJECTED (plan unchanged): it would fail {', '.join(sorted(new_fail))}; measured {report}. "
                        "Edit the keys yourself or choose other numbers.")
            obj = next(x for x in new[group] if x["id"] == obj_id)

            def apply(candidate):
                t._put(candidate, group, obj, "replace")
                return [obj_id], [group]

            ctx = {"ir_id": t.ir.id, "request_id": uuid.uuid4().hex, "expected_revision": t.ir.revision}
            res = t._edit(name, ctx, {"group": group, "object": obj}, apply)
        if not res.get("ok"):
            return "REJECTED: " + "; ".join(f"{d['code']}: {d['message']}" for d in res["error"])
        return f"ok (revision {res['value']['new_revision']}): {json.dumps(report, ensure_ascii=False)}"

    def even_root_pace(self, motion_id: str) -> str:
        """Re-time a motion's root-path keys so its moving stretches share one pace (same path, same endpoints
        and holds; yaw / phase keys follow). For a "root pace uneven" finding that is NOT the design.

        Args:
            motion_id: the motion whose root path to even.
        """
        from ..ir import kinematics as K

        return self._repair("even_root_pace", K.even_root_pace, "motions", motion_id)

    def smooth_camera(self, camera_id: str, t0: float = -1.0, t1: float = -1.0, max_deg_s: float = 150.0) -> str:
        """Low-pass a camera's path where it turns faster than max_deg_s (a pop / jerk), inside [t0, t1)
        (both -1 = the whole camera). Fails when a 1 s average cannot tame it (then re-key it or cut).

        Args:
            camera_id: the camera.
            t0: window start in seconds (-1 = whole camera).
            t1: window end in seconds (-1 = whole camera).
            max_deg_s: turn-rate limit to bring it under.
        """
        from ..ir import kinematics as K

        win = (None, None) if t0 < 0 or t1 < 0 else (t0, t1)
        return self._repair("smooth_camera", K.smooth_camera, "cameras", camera_id, *win, max_deg_s)

    def pull_back_camera(self, camera_id: str, factor: float) -> str:
        """Move a camera back along its view line: every position key goes to factor x its distance from the
        look-at point (1 < factor <= 3). Reports who is out of frame before / after.

        Args:
            camera_id: the camera.
            factor: distance multiplier, e.g. 1.3.
        """
        from ..ir import kinematics as K

        return self._repair("pull_back_camera", K.pull_back_camera, "cameras", camera_id, factor)

    def declare_intended(self, finding_id: str, reason: str) -> str:
        """A KINEMATICS finding of check_plan is the design, not a mistake (a sprint start, a whip pan / fast
        orbit the storyboard asks for, a person entering / leaving the frame): record it; it stops blocking.

        Args:
            finding_id: the id check_plan printed, e.g. "kinematics:camera_turn:cam_shot1@0".
            reason: why it is intended, citing the storyboard / brief.
        """
        if not finding_id.startswith("kinematics:"):
            return "ERROR: only check_plan KINEMATICS findings (ids starting with kinematics:) can be declared"
        if not reason.strip():
            return "ERROR: give the reason (the storyboard / brief line it follows)"
        self.intended = [x for x in self.intended if x["finding"] != finding_id] + \
            [{"finding": finding_id, "reason": reason.strip()}]
        return f"recorded ({len(self.intended)} declared)"

    def report_storyboard_conflict(self, description: str, evidence: str) -> str:
        """The storyboard cannot be planned as written (e.g. the action does not fit its time, two shots
        contradict each other, a required number is impossible). It goes back to the Director; do not paper
        over it with an invented plan.

        Args:
            description: what is contradictory or impossible.
            evidence: the storyboard lines / numbers involved.
        """
        from ..ir import kinematics as K

        if K.plan_assist("numeric_conflicts") and description.lstrip().lower().startswith("[numeric]"):
            self.deviations.append({"description": description, "evidence": evidence})
            return ("accepted as a planning-level deviation (not sent to the Director): plan the nearest feasible "
                    "numbers and record them with note_assumption")
        self.conflicts.append({"description": description, "evidence": evidence})
        return "recorded: sent to the Director after this session"

    # ------------------------------------------------------------------ world state (Director extracts, Planner validates)
    def preload_world_state(self) -> Optional[str]:
        """Start from the Director's ## World State of the CURRENT storyboard version (a revised storyboard replaces
        the plan's copy). Returns a one-line note for the task, or None when neither declares one."""
        from .. import worldstate as wsm

        if self.ir_tools is None:
            return None
        sb_ws, errs = wsm.parse_storyboard(self.prod.read(self.prod.storyboard)) if self.prod.storyboard.exists() else (None, [])
        cur = self.ir_tools.ir.world_state or {}
        if sb_ws is None and not cur:
            return None
        if sb_ws is not None and cur.get("storyboard_version") != self.prod.storyboard_version:
            sb_ws.update(source="ir", storyboard_version=self.prod.storyboard_version)
            if not sb_ws.get("ref_resolution"):
                sb_ws["ref_resolution"] = list(self.resolution)
            self._call("put_world_state", sb_ws)
        return ("WORLD STATE: the Director extracted " + self._ws_summary()
                + (f" (parse problems: {'; '.join(errs)})" if errs else "")
                + ". Validate it against the BRIEF (show_world_state / check_world_state): every changing quantity the "
                  "brief gives, its numbers exact; add_entity every binding target. Fix it with set_state / set_hud / "
                  "set_binding / remove_world_state_item.")

    def _ws(self) -> dict:
        from .. import worldstate as wsm

        return wsm.normalize(self.ir_tools.ir.world_state or {"states": [], "hud": [], "bindings": []})

    def _ws_summary(self) -> str:
        ws = self._ws()
        return (f"{len(ws['states'])} states ({', '.join(s['id'] for s in ws['states']) or '-'}), "
                f"{len(ws['hud'])} HUD elements, {len(ws['bindings'])} bindings")

    def _put_ws(self, ws: dict) -> str:
        from .. import worldstate as wsm

        ws.setdefault("source", "ir")
        if not ws.get("ref_resolution"):
            ws["ref_resolution"] = list(self.resolution)
        ws["storyboard_version"] = (self.ir_tools.ir.world_state or {}).get("storyboard_version",
                                                                            self.prod.storyboard_version)
        return self._call("put_world_state", wsm.normalize(ws))

    def _put_ws_item(self, group: str, item: dict) -> str:
        if self._need():
            return self._need()
        ws = self._ws()
        ids = [x["id"] for x in ws[group]]
        if item["id"] in ids:                    # keep the order (HUD colour defaults follow it)
            ws[group][ids.index(item["id"])] = item
        else:
            ws[group].append(item)
        return self._put_ws(ws)

    def show_world_state(self) -> str:
        """The plan's world-state declaration as JSON (states with keys, HUD elements, world bindings)."""
        if self._need():
            return self._need()
        return json.dumps(self._ws(), ensure_ascii=False)

    def set_state(self, state_id: str, keys: list, unit: str = "", label: str = "", range: list = None,
                  interp: str = "linear", monotonic: str = "none", tol: float = 0.0) -> str:
        """Create / replace one world state: an abstract quantity that changes over the clip (HP, water depth,
        heat, fire energy, snow depth, time of day). Keep the brief's numbers exactly.

        Args:
            state_id: stable id, e.g. "ship_hp".
            keys: [[t_seconds, value], ...] in time order (at least the first and the last time the brief gives).
            unit: unit text, e.g. "%", "m", "h".
            label: human name (HUD label default), e.g. "SHIP HP".
            range: [lo, hi] (needed for a HUD bar: fill = (v-lo)/(hi-lo)).
            interp: linear | hold | smoothstep.
            monotonic: inc | dec | none (as the brief says: "never increases" = dec).
            tol: tolerance in the unit (the brief's, e.g. 2 for "±2 %"); 0 = 2 % of the range.
        """
        try:
            item = {"id": state_id, "keys": [[float(k[0]), float(k[1])] for k in keys], "unit": unit,
                    "label": label or state_id, "range": [float(range[0]), float(range[1])] if range else None,
                    "interp": interp, "monotonic": monotonic, "tol": float(tol) if tol else None, "max_step": None}
        except (TypeError, ValueError, IndexError) as e:
            return f"ERROR: {e}"
        return self._put_ws_item("states", item)

    def set_hud(self, hud_id: str, state: str, kind: str, rect: list, label: str = "", color: list = None,
                format: str = "") -> str:
        """Create / replace one HUD element (drawn by the harness, fixed on screen).

        Args:
            hud_id: stable id, e.g. "hp_bar".
            state: the state id it shows.
            kind: bar | text.
            rect: [x0, y0, x1, y1] pixels at the declaration's ref_resolution (the brief's canvas).
            label: on-screen ASCII text, e.g. "SHIP HP".
            color: [r, g, b] 0..255 of the fill / text.
            format: text only, e.g. "{label} {v:.0f}%" or "{v:clock}".
        """
        try:
            item = {"id": hud_id, "state": state, "kind": kind, "rect": [float(x) for x in rect], "label": label,
                    "color": [int(c) for c in color] if color else None, "format": format}
        except (TypeError, ValueError) as e:
            return f"ERROR: {e}"
        return self._put_ws_item("hud", item)

    def set_binding(self, binding_id: str, state: str, target: str, channel: str, map: list,
                    color: list = None) -> str:
        """Create / replace one world binding: a set piece that must SHOW the state (water surface, snow layer,
        fire glow, sun). The target must be an entity of this plan (add_entity it).

        Args:
            binding_id: stable id, e.g. "water_level".
            state: the state id.
            target: entity id or "entity.part"; "world" for sun_strength / env_intensity / background.
            channel: pos_x | pos_y | pos_z (metres added) | scale | scale_x | scale_y | scale_z | visible | color |
                emissive | sun_strength | env_intensity | background.
            map: [[state_value, output], ...] increasing in state value; output a number or [r, g, b].
            color: emissive only: glow colour [r, g, b].
        """
        try:
            item = {"id": binding_id, "state": state, "target": target, "channel": channel,
                    "map": [[float(m[0]), m[1]] for m in map or []], "color": [int(c) for c in color] if color else None}
        except (TypeError, ValueError, IndexError) as e:
            return f"ERROR: {e}"
        return self._put_ws_item("bindings", item)

    def remove_world_state_item(self, group: str, item_id: str) -> str:
        """Remove one world-state item.

        Args:
            group: states | hud | bindings.
            item_id: its id.
        """
        if self._need():
            return self._need()
        if group not in ("states", "hud", "bindings"):
            return "ERROR: group must be states | hud | bindings"
        ws = self._ws()
        ws[group] = [x for x in ws[group] if x["id"] != item_id]
        return self._put_ws(ws)

    def world_state_errors(self) -> List[str]:
        from .. import worldstate as wsm

        if self.ir_tools is None or not self.ir_tools.ir.world_state:
            return []
        ir = self.ir_tools.ir
        return wsm.validate(self._ws(), ir.world_duration, [e["id"] for e in ir.entities] + ["world"], self.resolution,
                            moving=self._moving_entities())

    def _moving_entities(self) -> dict:
        """{entity id: how it moves} as the lowering will build it (a held prop, a path) - the same rule
        worldstate.inject_dsl applies at render time, so a pos_* binding on a moving entity is fixed here."""
        from .. import worldstate as wsm
        from ..ir.compiler import _track

        ir = self.ir_tools.ir
        out = {}
        for e in ir.entities:
            if e.get("attachment"):
                out[e["id"]] = "is held (attachment)"
                continue
            try:
                how = wsm.entity_moves({"track": _track(ir, e)})
            except Exception:  # noqa: BLE001 - an incomplete plan is reported by check_plan, not here
                continue
            if how:
                out[e["id"]] = how
        return out

    def check_world_state(self) -> str:
        """Validate the world state: key times inside the clip, keys consistent with monotonic / range, HUD rects
        inside the frame, binding targets are entities of the plan, map shapes per channel."""
        if self._need():
            return self._need()
        if not self.ir_tools.ir.world_state:
            return "no world state declared"
        errs = self.world_state_errors()
        if not errs:
            return "WORLD STATE OK: " + self._ws_summary()
        return "WORLD STATE BLOCKED:\n" + "\n".join(f"- {e}" for e in errs)

    # ------------------------------------------------------------------ reference intent (grounder + IR only)
    def required_intents(self) -> List[str]:
        """User-authored, bound intents the IR can enforce: each must be bound (or reported unplannable)."""
        return [i["id"] for i in (self.intent_doc or {}).get("intents", [])
                if i.get("bindable") and i.get("status") == "bound" and i.get("authority") == "user_authored"
                and i.get("kind") in CONSTRAINT_KINDS_WITH_INTENT]

    def intent_provenance(self) -> dict:
        doc = self.intent_doc or {}
        return {"path": "00_intent/reference_intent.json", "digest": doc.get("digest"), "revision": 1,
                "frame_map": {str(k): v for k, v in self.intent_frames.items()},
                "required": self.required_intents(), "unplannable": dict(self.intent_unplannable)}

    def checked_ir(self):
        """The IR plan_check sees: with the reference-intent record (required ids) while the session runs."""
        if not self.intent_doc and not self.binder:
            return self.ir_tools.ir
        d = self.ir_tools.ir.to_dict()
        if self.intent_doc:
            d["provenance"] = {**(d.get("provenance") or {}), "reference_intent": self.intent_provenance()}
        if self.binder:
            d["provenance"] = {**(d.get("provenance") or {}), "reference_grounding": self.binder.state()}
        return d

    def list_intents(self) -> str:
        """The user's reference intents parsed from the coordinate sidecar of an annotated picture
        (00_intent/reference_intent.json): id, kind, time, position in the sidecar's own frame, tolerance, status.
        Every intent with status "bound" and bindable=true must be bound with bind_intent (or reported with
        report_intent_unplannable); "needs_user" ones are the user's open decisions — do not decide them."""
        rows = []
        for i in self.intent_doc.get("intents", []):
            m = i.get("metric") or {}
            rows.append({"id": i["id"], "kind": i["kind"], "picture_n": i.get("picture_n"), "status": i.get("status"),
                         "bindable": i.get("bindable"), "t": m.get("t"), "position_sidecar": m.get("position"),
                         "tol_m": m.get("tol_m"), "statement": i.get("statement"), "why": i.get("why"),
                         "bound_as": next((c["id"] for c in (self.ir_tools.ir.constraints if self.ir_tools else [])
                                           if (c.get("source_intent") or {}).get("intent_id") == i["id"]), None)})
        return json.dumps({"intents": rows, "frame_maps": self.intent_frames,
                           "open_conflicts": [c["id"] for c in self.intent_doc.get("conflicts", [])
                                              if not c.get("decided_by")]}, ensure_ascii=False)

    def bind_intent(self, intent_id: str, target: str, theta_deg: float = 0.0, translation: list = None) -> str:
        """Bind one waypoint intent into the plan as a hard waypoint_at constraint. The sidecar position is mapped
        into the plan's world by ONE rigid transform per picture: rotate by theta_deg about +Z, then translate
        (no scale, no mirror). Use the same theta/translation for every waypoint of a picture. The plan must then
        actually pass there: target's planned position at t within the tolerance (check_plan verifies it).

        Args:
            intent_id: id from list_intents (status "bound", kind waypoint_at).
            target: the entity id that follows the drawn path (e.g. the drone prop or a person).
            theta_deg: rotation about +Z (degrees, CCW) from the sidecar frame to the plan's world.
            translation: [x, y, z] metres added after the rotation (the plan-world position of the sidecar origin).
        """
        if self._need():
            return self._need()
        it = next((i for i in self.intent_doc.get("intents", []) if i["id"] == intent_id), None)
        if it is None:
            return f"ERROR: unknown intent {intent_id!r}; call list_intents()"
        if it.get("kind") != "waypoint_at" or not it.get("bindable"):
            return f"ERROR: {intent_id} ({it.get('kind')}) has no IR predicate in this version; leave it"
        if it.get("status") != "bound":
            return f"ERROR: {intent_id} is {it.get('status')} ({it.get('why', '')}): the user decides it, not the plan"
        if not any(e["id"] == target for e in self.ir_tools.ir.entities):
            return f"ERROR: unknown entity {target!r}; add_entity first"
        try:
            th = float(theta_deg)
            tr = [float(x) for x in (translation if translation is not None else [0, 0, 0])]
            if len(tr) != 3 or not all(math.isfinite(x) for x in tr + [th]):
                raise ValueError("translation must be [x, y, z]")
        except (TypeError, ValueError) as e:
            return f"ERROR: {e}"
        fm = {"kind": "rigid_z", "theta_deg": th, "translation_m": tr, "scale": 1.0}
        n = it.get("picture_n")
        if n in self.intent_frames and self.intent_frames[n] != fm:
            return (f"ERROR: picture {n} is already bound with {self.intent_frames[n]}; one rigid transform per "
                    "picture (rebind the others first if you change it)")
        m = it["metric"]
        c, s = math.cos(math.radians(th)), math.sin(math.radians(th))
        p = m["position"]
        pos = [c * p[0] - s * p[1] + tr[0], s * p[0] + c * p[1] + tr[1], p[2] + tr[2]]
        ir = self.ir_tools.ir
        t = float(m["t"])
        if not 0 <= t <= ir.world_duration:
            return f"ERROR: intent time {t:g} s is outside the clip (0..{ir.world_duration:g} s)"
        dt = 1.0 / ir.fps            # IR intervals cannot be zero-length: a ±1-frame window around the instant
        con = {"id": "wp_" + intent_id, "predicate": "waypoint_at",
               "params": {"target": target, "t": t, "position": [round(x, 6) for x in pos], "tol_m": float(m["tol_m"]),
                          "source_position": list(p)},
               "interval": [max(0.0, t - dt), min(ir.world_duration, t + dt)], "strength": "hard",
               "source_intent": {"intent_id": intent_id, "reference_intent_digest": self.intent_doc.get("digest"),
                                 "revision": 1, "frame_map": fm}}
        res = self._call("put_constraint", con)
        if res.startswith("ok"):
            self.intent_frames[n] = fm
            self.intent_unplannable.pop(intent_id, None)
        return res + f" — {con['id']}: {target} at t={t:g} s must be within {m['tol_m']:g} m of {con['params']['position']}"

    def report_intent_unplannable(self, intent_id: str, reason: str) -> str:
        """A bound reference intent cannot be planned (e.g. it contradicts the storyboard's set or another
        intent). It stays open: the take can be previewed but not approved until the user resolves it.

        Args:
            intent_id: id from list_intents.
            reason: why it cannot be planned (name the conflicting ids / numbers).
        """
        self.intent_unplannable[intent_id] = reason[:1000]
        return "recorded: stays open (not approved until the user decides)"

    # ------------------------------------------------------------------ reference grounding (Grounder agent + IR only)
    def coverage_rows(self) -> List[dict]:
        """intent_coverage:<id> rows (soft: they hold approval, they do not starve the take of dailies)."""
        cov = self.binder.coverage(self.checked_ir())
        return [{"id": f"intent_coverage:{r['intent_id'] or r.get('kind') or 'orphan'}",
                 "verdict": "pass" if r["verdict"] == "advisory" else r["verdict"], "strength": "soft",
                 "message": ("advisory: " if r["verdict"] == "advisory" else "") + (r.get("reason") or r.get("disposition") or ""),
                 "measured": {"disposition": r.get("disposition"), "constraints": r.get("constraints")}}
                for r in cov["rows"]]

    def list_grounding(self, kind: str = "") -> str:
        """The Grounder agent's reading of the reference pictures (00_intent/grounding.json): picture uses, plan
        frames + scale, symbols (entities / cameras), timeline segments, intents (id, kind, subjects, enforce, status)
        with their current disposition, and the open user items. Every intent needs a disposition: bind it with
        bind_grounding_intent, or declare_intent (guidance / covered_by / deferred_user / unplannable).

        Args:
            kind: optional intent kind filter (placement, route, camera, ...); "" = all.
        """
        b, d = self.binder, self.binder.doc
        cov = {r["intent_id"]: r for r in b.coverage(self.checked_ir())["rows"]} if self.ir_tools else {}
        rows = [{"id": i["id"], "kind": i["kind"], "subject": i.get("subject"), "segment": i.get("segment"),
                 "enforce": i["enforce"], "status": i["status"], "blocking": i.get("blocking"),
                 "has_predicate": b.can_generate(i), "disposition": (b.decl.get(i["id"]) or {}).get("disposition"),
                 "coverage": (cov.get(i["id"]) or {}).get("verdict"), "params": i.get("params"),
                 **({"unmappable": u} if (u := b.frame_unmappable(i)) else {})}
                for i in d.get("intents") or [] if not kind or i["kind"] == kind]
        out = {"digest": b.digest,
               "pictures": [{"picture_n": p["picture_n"], "kind": p["kind"], "uses": p["uses"]} for p in d.get("picture_uses") or []],
               "plan_frames": [{"id": f["id"], "picture_n": f["picture_n"], "axes": f.get("axes"),
                                "scale": scale_of_doc(d, f["id"])} for f in d.get("frames") or [] if f.get("kind") == "plan_normalized"],
               "frame_maps": b.frame_maps, "symbols": {**{e["sym"]: e["kind"] for e in d.get("entities") or []},
                                                       **{c["sym"]: "camera" for c in d.get("cameras") or []}},
               "bound_symbols": b.symbols,
               "segments": [{"id": s["id"], "interval_s": s["interval_s"]} for s in (d.get("timeline") or {}).get("segments") or []],
               "intents": rows, "open_items": d.get("open_items")}
        text = json.dumps(out, ensure_ascii=False)
        return text if len(text) < 40000 else text[:40000] + "…(truncated: filter by kind)"

    def show_grounding_item(self, item_id: str) -> str:
        """Full JSON of one grounding item: an intent, region, observation, text span, conflict, entity / camera sym or
        segment.

        Args:
            item_id: e.g. "I_route_red", "RG_counter", "K1", "A_zhou".
        """
        x = self.binder.item(item_id)
        return json.dumps(x, ensure_ascii=False) if x is not None else f"ERROR: unknown grounding item {item_id!r}"

    def set_frame_map(self, picture_n: int, kind: str, theta_deg: float = 0.0, translation: list = None,
                      scale: list = None) -> str:
        """Place a plan picture in the plan's world: world_xy = Rz(theta_deg) · (scale ⊙ [u, v]) + translation.
        kind "plan_affine_axis" (orthographic plan diagram; the per-axis scale comes from the user's stated sizes in
        the grounding — leave scale empty or repeat it exactly) or "rigid_z" (metric sidecar frame, no scale).
        Photos get no frame map. Changing it re-derives every constraint already bound from that picture.

        Args:
            picture_n: the plan picture.
            kind: plan_affine_axis | rigid_z.
            theta_deg: rotation about +Z (degrees, CCW) of the plan's u axis in the world.
            translation: [x, y, z] metres: where the plan's (u, v) = (0, 0) lands - a CORNER of the drawing, not
                its centre. Omit it and the harness fits it (and refits after every bind_symbol): the room
                symbol's rectangle onto its floor entity, else the median over the bound set pieces.
            scale: optional; must equal the grounding's per-axis metres per unit.
        """
        from ..intent.binding import BindError

        if self._need():
            return self._need()
        try:
            fm = self.binder.set_frame_map(picture_n, kind, theta_deg, translation, scale)
        except BindError as e:
            return f"ERROR: {e}"
        note = self._refit_frames(rederive=False)
        msgs = self._rederive()
        return f"ok: {json.dumps(fm)}" + note + ("\nre-derived: " + "; ".join(msgs) if msgs else "")

    def _rederive(self) -> List[str]:
        return [f"{iid}: " + self._bind(iid, d.get("t0"), d.get("t1"), d.get("targets"))
                for iid, d in list(self.binder.decl.items()) if d.get("disposition") == "bound"]

    def _refit_frames(self, rederive: bool = True) -> str:
        """Fit an omitted frame-map translation to the symbols bound so far; for a translation the Planner gave,
        warn (once per suggestion) when it leaves the bound set pieces far from their plan regions."""
        msgs, changed = [], False
        warned = self._frame_fit_warned
        for n, fm in sorted(self.binder.frame_maps.items()):
            fit = self.binder.fit_translation(n, self.ir_tools.ir)
            if not fit:
                continue
            tx, ty = fit["translation"]
            cur = list(fm.get("translation_m") or [0.0, 0.0, 0.0])
            off = math.hypot(tx - cur[0], ty - cur[1])
            far = sorted((s for s, d in fit["residual_m"].items() if d > FRAME_FIT_WARN_M),
                         key=lambda s: -fit["residual_m"][s])
            far_txt = (f"; set pieces off their plan region: "
                       + ", ".join(f"{s} {fit['residual_m'][s]} m" for s in far[:5])) if far else ""
            if fm.get("translation_auto"):
                if off > 1e-3:
                    fm["translation_m"] = [tx, ty, cur[2] if len(cur) > 2 else 0.0]
                    changed = True
                    msgs.append(f"picture {n}: translation fitted to [{tx}, {ty}] ({fit['basis']}){far_txt}")
            elif off > FRAME_FIT_WARN_M and (n, tx, ty) not in warned:
                warned.add((n, tx, ty))
                msgs.append(f"WARNING: picture {n}: with translation {cur[:2]} the bound set pieces sit {off:.2f} m "
                            f"off their plan regions; translation [{tx}, {ty}, 0] would align them ({fit['basis']}) "
                            f"- or omit translation and the harness fits it{far_txt}")
        if changed and rederive:
            redo = self._rederive()
            if redo:
                msgs.append("re-derived: " + "; ".join(redo))
        return ("\n" + "\n".join(msgs)) if msgs else ""

    def bind_symbol(self, sym: str, ir_id: str) -> str:
        """Say which IR entity / camera a grounding symbol is (one symbol per IR id; a person symbol needs a person
        entity, a camera symbol an IR camera).

        Args:
            sym: grounding symbol, e.g. "A_zhou", "E_counter", "CAM1".
            ir_id: the IR entity / camera id you created for it.
        """
        from ..intent.binding import BindError

        if self._need():
            return self._need()
        try:
            res = self.binder.bind_symbol(sym, ir_id, self.ir_tools.ir)
        except BindError as e:
            return f"ERROR: {e}"
        return res + self._refit_frames()

    def _bind(self, intent_id, t0=None, t1=None, targets=None) -> str:
        from ..intent.binding import BindError

        try:
            cons, rec = self.binder.generate(intent_id, self.ir_tools.ir, t0, t1, targets)
        except BindError as e:
            return f"ERROR: {e}"
        old = [c["id"] for c in self.ir_tools.ir.constraints
               if (c.get("source_intent") or {}).get("intent_id") == intent_id and c["id"] not in rec["constraints"]
               and (c.get("source_intent") or {}).get("grounding_digest") is not None]
        res = []
        for c in cons:
            r = self._call("put_constraint", c)
            if not r.startswith("ok"):
                return f"{c['id']}: {r}"
        for cid in old:
            res.append(self._call("remove", "constraints", cid))
        self.binder.decl[intent_id] = rec
        if rec["window_by"] == "planner" or rec.get("targets") is not None:
            topic = f"{intent_id} binding choice"
            self.assumptions = [a for a in self.assumptions if a["topic"] != topic] + [
                {"topic": topic, "value": f"window {rec['window']} s" + (f", targets {rec['targets']}" if rec.get("targets")
                                                                           is not None else ""),
                 "source": SOURCE_GROUNDING}]
        return f"ok: {len(cons)} constraint(s) {rec['constraints']} ({cons[0]['strength'] if cons else '-'}, window " \
               f"{rec['window']} s by {rec['window_by']})" + (f"; removed stale {old}" if old else "")

    def bind_grounding_intent(self, intent_id: str, t0: float = None, t1: float = None, targets: list = None) -> str:
        """Turn one grounding intent into IR constraints. The harness GENERATES every number (region polygons through
        your frame map, bearings -> yaw, stated ranges, the timeline's window); you only give what the grounding
        leaves open. Needs the frame map and bind_symbol for every symbol it mentions; camera must_see rows are made
        per shot of that camera, so add the shots first (and re-bind after changing shots). Undecided (needs_user)
        intents bind as soft provisional rows and stay open.

        Args:
            intent_id: grounding intent id.
            t0: window start (s) — only if the grounding's timeline does not fix it (recorded as an assumption).
            t1: window end (s) — same.
            targets: optional subset: subject symbols (placement / prop_state) or motion ids (speed); recorded.
        """
        if self._need():
            return self._need()
        return self._bind(intent_id, t0, t1, targets)

    def declare_intent(self, intent_id: str, disposition: str, note: str = "", applies_to: list = None,
                       covered_by: list = None, unobservable: list = None) -> str:
        """Record how a grounding intent is handled when it is not bound: "guidance" (the Coder implements it, the
        Verifier reviews it; give the IR ids it applies to and a concrete note), "covered_by" (other intents' bound
        constraints carry it; list them), "deferred_user" (an undecided needs_user intent: the user decides; the
        take cannot be approved), "unplannable" (cannot be planned; say why — blocks approval, EXCEPT when the harness
        cannot map the intent's picture at all - an unscaled photo / annotated picture, list_grounding shows
        "unmappable": then it is recorded as advisory, not a veto). A hard candidate that has a registered predicate
        must be bound: demoting it to guidance fails coverage; if it is "unmappable", declare it unplannable instead
        and plan it from the text's numbers.

        Args:
            intent_id: grounding intent id.
            disposition: guidance | covered_by | deferred_user | unplannable.
            note: what the Coder must do / why.
            applies_to: IR ids (entities / cameras / motions / shots) the guidance shapes.
            covered_by: grounding intent ids that cover it (covered_by only).
            unobservable: aspects nobody can check (e.g. "the other stones stay put").
        """
        from ..intent.binding import BindError

        if self._need():
            return self._need()
        try:
            rec, warn = self.binder.declare(intent_id, disposition, note, applies_to, self.ir_tools.ir, covered_by,
                                            unobservable)
        except BindError as e:
            return f"ERROR: {e}"
        return f"recorded: {intent_id} -> {rec['disposition']}{warn}"

    def tools(self) -> list:
        tools = [self.set_timeline, self.show_plan, self.add_entity, self.set_motion, self.set_object_path,
                 self.set_camera, self.add_shot, self.add_constraint, self.remove, self.note_assumption,
                 self.check_plan, self.report_storyboard_conflict, self.carry]
        from ..ir import kinematics as K

        if K.plan_assist("kinematics_check") and not K.plan_assist("fixer"):
            tools += [self.even_root_pace, self.smooth_camera, self.pull_back_camera, self.declare_intended]
        if self.intent_doc:
            tools += [self.list_intents, self.bind_intent, self.report_intent_unplannable]
        if self.binder:
            tools += [self.list_grounding, self.show_grounding_item, self.set_frame_map, self.bind_symbol,
                      self.bind_grounding_intent, self.declare_intent]
        if self.ws_on:
            tools += [self.show_world_state, self.set_state, self.set_hud, self.set_binding,
                      self.remove_world_state_item, self.check_world_state]
        return tools


def scale_of_doc(doc: dict, frame_id: str) -> dict:
    from ..intent.grounding import scale_of

    s = scale_of(doc, frame_id)
    return {"status": s.get("status"), "m_per_unit": s.get("candidate_m_per_unit")}


class Planner:
    role = "planner"

    def __init__(self, llm: LLMBackend, prod: Production):
        self.llm, self.prod = llm, prod

    @property
    def can_see(self) -> bool:
        return config.vision_enabled() and bool(getattr(self.llm, "supports_images", False))

    def _resolution(self) -> List[int]:
        res = (self.prod.source or {}).get("target_resolution") or []
        return [int(x) for x in res] if len(res) == 2 and all(res) else list(DEFAULT_RESOLUTION)

    def plan(self, reason: str = "") -> dict:
        """One planning session; returns {"release_gate", "revision", "conflicts", "summary"}."""
        if getattr(self.prod, "planner_lite", False):   # [ir].planner = lite; None = no usable stage -> full session
            from .lite_planner import plan_lite

            res = plan_lite(self, reason)
            if res is not None:
                return res
        p, t0 = self.prod, time.time()
        p.ir_dir.mkdir(parents=True, exist_ok=True)
        tools = PlannerTools(p, p.ir_path, self._resolution())
        revising = p.ir_path.exists() and p.ir_version > 0
        parts = [f"BRIEF (the user's prompt):\n{p.prompt}"]
        if p.duration_sec:
            parts.append(f"TARGET LENGTH (fixed by the harness): {p.duration_sec!r} s @ {DEFAULT_FPS:g} fps; "
                         f"{n_frames_of(p.duration_sec)} frames. Time intervals are half-open; "
                         "do not round their endpoints to milliseconds.")
        else:
            parts.append("No target length given: call set_timeline(<seconds from the storyboard>) first.")
        parts.append(f"OUTPUT RESOLUTION: {tools.resolution[0]}x{tools.resolution[1]} (already set on every camera).")
        parts.append(f"\nSTORYBOARD v{p.storyboard_version}:\n{p.read(p.storyboard)}")
        if revising:
            parts.append(f"\nA plan already exists (revision {tools.ir_tools.ir.revision}); the storyboard was revised"
                         + (f" ({reason})" if reason else "") + ". Call show_plan(), then change only what the new "
                         "storyboard changes; keep stable ids of everything that stays.")
        else:
            parts.append("\nThe plan is empty: build it from the storyboard.")
        from ..ir import kinematics as K

        if K.plan_assist("numeric_conflicts"):
            parts.append("\nPLANNING TOLERANCE: this plan drives a proxy for a video model. A storyboard NUMBER you can "
                         "only meet within ~25% (a speed, distance, duration, angle) is not a conflict: plan the nearest "
                         "feasible value, note_assumption it, and if you report it at all start the description with "
                         "\"[numeric]\" (recorded, not sent back). Report_storyboard_conflict without that tag only "
                         "for what cannot be planned at all (missing / contradictory action, place, person, shot).")
        if K.plan_assist("fixer"):
            parts.append("The host re-times uneven root pace, smooths short camera whips and pulls the camera back for "
                         "framing after you finish (check_plan lists these as KINEMATICS): do not hand-tune them.")
        elif K.plan_assist("kinematics_check"):
            parts.append("KINEMATICS: check_plan measures root pace, camera turn rate and framing on the plan. Each "
                         "finding is yours to decide: fix it (even_root_pace / smooth_camera / pull_back_camera do "
                         "the arithmetic and report before / after, or edit the keys yourself), or "
                         "declare_intended(finding_id, reason) when the storyboard wants it (a sprint start, a whip "
                         "pan, a fast orbit, an entrance). The host does not change the plan after you.")
        refs = p.image_paths_small(1024) if p.images and self.can_see else []
        if refs:
            parts.append(f"\nREFERENCE PICTURES attached (image 1 … image {len(refs)}): use them for the set layout only.")
        ws_note = tools.preload_world_state()
        if ws_note:
            tools.ws_on = True
            parts.append("\n" + ws_note)
        if tools.intent_doc:
            parts.append("\nREFERENCE INTENT: the user drew the path on a picture and gave its coordinates "
                         "(00_intent/reference_intent.json). Call list_intents(), place the set so the path fits, bind "
                         "every bound waypoint intent with bind_intent (one rigid transform per picture, no scale) and "
                         "plan the target through them; report_intent_unplannable if one cannot be planned. Record the "
                         "transform with note_assumption(source=\"reference_intent\").")
        if tools.binder:
            parts.append("\nREFERENCE GROUNDING: a vision Grounder read the pictures into 00_intent/grounding.json "
                         f"(digest {tools.binder.digest[:12]}). Call list_grounding(). Lay the set out so its intents "
                         "hold; set_frame_map for each plan picture, bind_symbol every symbol you build, then give EVERY "
                         "intent a disposition: bind_grounding_intent (the harness generates the numbers) or "
                         "declare_intent. An intent list_grounding marks \"unmappable\" (its picture is an unscaled photo / "
                         "annotated picture: no frame map can place it) cannot be bound: declare it unplannable "
                         "(advisory, not a veto) and lay the set out from the text's numbers. "
                         "Do not decide open user items: follow the grounding's default_candidate "
                         "provisionally and record it with note_assumption(source=\"reference_grounding\"). check_plan() "
                         "also lists intent_coverage rows that fail.")
        parts.append("\nFinish when check_plan() passes (or a conflict is reported), then write a short summary.")
        system = (PROMPTS / "planner.md").read_text()
        session: dict = {}
        summary, error = "Planner session aborted", None
        try:
            kw = {"images": refs} if refs else {}
            summary = self.llm.run_agent(system, "\n".join(parts), tools.tools(), session=session, max_steps=MAX_STEPS,
                                         timeout=p.budget_for(keep=p.reserve + 240, floor=120), **kw)
        except LLMQuotaError:          # quota used up: the production pauses; the plan is redone on --resume
            raise
        except LLMError as e:
            error = summary = f"{type(e).__name__}: {e}"
        except Exception as e:  # noqa: BLE001 — a backend bug must not lose the plan written so far
            log.exception("planner session failed")
            error = summary = f"{type(e).__name__}: {e}"
        return self._finish(tools, t0, revising, reason, summary, error, session, refs)

    def _finish(self, tools: PlannerTools, t0: float, revising: bool, reason: str, summary, error: Optional[str],
                session: dict, refs: list, model: Optional[str] = None, extra_prov: Optional[dict] = None,
                log_extra: Optional[dict] = None) -> dict:
        """Provenance, plan report, version and log of one planning session (full or lite)."""
        p = self.prod
        log_model = self.llm.model_used if model is None else model
        if model is None:
            model = self.llm.model_used or getattr(self.llm, "spec", "")
        result = {"release_gate": False, "revision": None, "conflicts": tools.conflicts, "summary": str(summary)[:2000],
                  "deviations": tools.deviations}
        if tools.ir_tools is not None:
            prov = {"author": "planner", "model": model,
                    "inputs": {"brief": "inputs/prompt.txt", "storyboard_version": p.storyboard_version,
                               "images": list(p.images) if refs else []},
                    "not_read": ["bench GT", "inputs/source.json", "spec_test.py", "earlier scene code"],
                    "assumptions": tools.assumptions}
            if tools.intended:
                prov["kinematics_intended"] = tools.intended
            if extra_prov:
                prov.update(extra_prov)
            if tools.intent_doc:
                prov["reference_intent"] = tools.intent_provenance()
                prov["inputs"]["reference_intent"] = "00_intent/reference_intent.json"
            if p.ref_grounder_enabled and p.images:
                previous = tools.ir_tools.ir.provenance or {}
                prov = {**previous, **prov, "inputs": {**(previous.get("inputs") or {}), **prov["inputs"]}}
                from ..intent.ground import load_intents

                current_sidecar = load_intents(p)
                if current_sidecar is not None and tools.intent_doc is None:
                    prov["reference_intent"] = {"path": "00_intent/reference_intent.json",
                                                "digest": current_sidecar.get("digest"), "required": []}
                    prov["inputs"]["reference_intent"] = "00_intent/reference_intent.json"
                if tools.binder:
                    prov["reference_grounding"] = tools.binder.state()
                    prov["inputs"]["reference_grounding"] = "00_intent/grounding.json"
                else:
                    prov.pop("reference_grounding", None)
                    prov["inputs"].pop("reference_grounding", None)
            ctx = {"ir_id": tools.ir_tools.ir.id, "request_id": uuid.uuid4().hex,
                   "expected_revision": tools.ir_tools.ir.revision}
            tools.ir_tools.set_provenance(ctx, prov)
            rep = plan_check(tools.ir_tools.ir)
            result.update(release_gate=rep["release_gate"], revision=tools.ir_tools.ir.revision,
                          failures=[f"{r['id']}: {r['verdict']} {r.get('message', '')}"
                                    for r in rep["constraint_results"] if r["verdict"] != "pass"])
            result["world_state_errors"] = tools.world_state_errors()
            if tools.binder:
                from ..intent.binding import write_reports

                write_reports(p, tools.binder, tools.ir_tools.ir)
                rep["constraint_results"] += [{**r, "tested_frames": [], "required_frames": [], "target": None,
                                               "tolerance": None} for r in tools.coverage_rows()]
            p.ir_version += 1
            save_version(p.ir_path, p.ir_dir, p.ir_version, ".json",
                         f"storyboard v{p.storyboard_version}" + (f" — {reason}" if reason else ""), ".notes.md")
            (p.ir_dir / "plan_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False, default=str))
        p.ir_storyboard_version = p.storyboard_version
        p.log("planner", "plan revised" if revising else "plan written", started=t0, model=log_model,
              revision=result["revision"], release_gate=result["release_gate"], conflicts=len(tools.conflicts),
              n_assumptions=len(tools.assumptions), session_id=session.get("session_id"),
              llm_tag=f"planner_v{p.ir_version}", summary=result["summary"][:1500],
              error=error[:2000] if error else None, **(log_extra or {}))
        return result
