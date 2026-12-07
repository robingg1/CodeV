"""Serializable control contract. All canonical coordinates are metres, Z-up, yaw degrees."""
from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..render.scene_dsl.pvgdsl.frame_axis import n_frames_of


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def diagnostic(code: str, message: str, ids=(), field=None, window=None) -> dict:
    return {"code": code, "message": message, "object_ids": list(ids), "constraint_ids": [],
            "field": field, "world_window": window, "witness_frame": None}


class IRError(ValueError):
    def __init__(self, diagnostics):
        self.diagnostics = diagnostics if isinstance(diagnostics, list) else [diagnostics]
        super().__init__("; ".join(f"{x['code']}: {x['message']}" for x in self.diagnostics))


def curve(value, t0=0.0, t1=None, interpolation="linear") -> dict:
    keys = [{"t": t0, "value": copy.deepcopy(value)}]
    if t1 is not None:
        keys.append({"t": t1, "value": copy.deepcopy(value)})
    return {"keys": keys, "interpolation": interpolation}


def sample(c: dict, t: float):
    """Clamped continuous evaluation; hold keys switch exactly at their own time."""
    keys = c["keys"]
    if t <= keys[0]["t"]:
        return copy.deepcopy(keys[0]["value"])
    if t >= keys[-1]["t"]:
        return copy.deepcopy(keys[-1]["value"])
    i = next(i for i in range(1, len(keys)) if t < keys[i]["t"])
    a, b = keys[i - 1], keys[i]
    mode = c.get("interpolation", "linear")
    if mode == "hold":
        return copy.deepcopy(a["value"])
    w = (t - a["t"]) / (b["t"] - a["t"])
    if mode == "smoothstep":
        w = w * w * (3 - 2 * w)
    x = np.asarray(a["value"], float) * (1 - w) + np.asarray(b["value"], float) * w
    return float(x) if x.ndim == 0 else x.tolist()


@dataclass
class ControlIR:
    id: str
    world_duration: float
    fps: float = 24.0
    version: str = "pvg-control-ir/1"
    revision: int = 0
    coordinates: str = "world_z_up"
    units: dict = field(default_factory=lambda: {"length": "m", "time": "s", "angle": "deg"})
    entities: list[dict] = field(default_factory=list)
    motions: list[dict] = field(default_factory=list)
    cameras: list[dict] = field(default_factory=list)
    events: list[dict] = field(default_factory=list)
    shots: list[dict] = field(default_factory=list)
    constraints: list[dict] = field(default_factory=list)
    dependencies: list[dict] = field(default_factory=list)
    provenance: dict = field(default_factory=dict)
    entry: str = "make_spec.py"
    # Director-extracted, Planner-validated world-state declaration (pvgharness/worldstate.py): states / hud /
    # bindings. Optional; checked by worldstate.validate (PlannerTools.check_world_state), not by validate().
    world_state: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict) -> "ControlIR":
        unknown = set(data) - set(cls.__dataclass_fields__)
        if unknown:
            raise IRError(diagnostic("UNSUPPORTED_CAPABILITY", f"unknown IR fields: {sorted(unknown)}"))
        try:
            ir = cls(**copy.deepcopy(data))
        except TypeError as exc:
            raise IRError(diagnostic("SCHEMA_ERROR", str(exc))) from exc
        ir.validate()
        return ir

    @classmethod
    def load(cls, path: str | Path) -> "ControlIR":
        return cls.from_dict(json.loads(Path(path).read_text()))

    def to_dict(self) -> dict:
        return {k: copy.deepcopy(getattr(self, k)) for k in self.__dataclass_fields__}

    def save(self, path: str | Path):
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False, allow_nan=False))

    @property
    def nframes(self) -> int:
        return n_frames_of(self.world_duration, self.fps)

    def get(self, group: str, id: str) -> dict:
        for obj in getattr(self, group):
            if obj["id"] == id:
                return obj
        raise IRError(diagnostic("UNKNOWN_ID", f"unknown {group} id {id!r}", [id]))

    def validate(self):
        errors = []
        def err(code, msg, ids=(), fld=None):
            errors.append(diagnostic(code, msg, ids, fld))
        if not isinstance(self.id, str) or not self.id.strip():
            err("SCHEMA_ERROR", "IR id must be a nonempty string")
        if self.version != "pvg-control-ir/1":
            err("UNSUPPORTED_CAPABILITY", f"unsupported version {self.version!r}")
        if self.coordinates != "world_z_up" or self.units != {"length": "m", "time": "s", "angle": "deg"}:
            err("UNIT_OR_FRAME_ERROR", "expected right-handed Z-up, metres/seconds/degrees")
        if (not isinstance(self.revision, int) or self.revision < 0 or not np.isfinite(self.fps)
                or self.fps <= 0 or not np.isfinite(self.world_duration) or self.world_duration <= 0):
            err("SCHEMA_ERROR", "revision/fps/duration invalid")
        if not isinstance(self.world_state, dict):
            err("SCHEMA_ERROR", "world_state must be an object {states, hud, bindings}")
        groups = ("entities", "motions", "cameras", "events", "shots", "constraints", "dependencies")
        all_ids = set()
        by_group = {}
        for group in groups:
            by_group[group] = {}
            for obj in getattr(self, group):
                id = obj.get("id")
                if not isinstance(id, str) or not id.strip():
                    err("SCHEMA_ERROR", f"{group} needs an explicit stable id")
                    continue
                if id in all_ids:
                    err("ID_CONFLICT", f"duplicate stable id {id!r}", [id])
                all_ids.add(id)
                by_group[group][id] = obj
                for key in ("interval", "output_interval"):
                    if key in obj:
                        v = obj[key]
                        if (not isinstance(v, (list, tuple)) or len(v) != 2 or not all(np.isfinite(v))
                                or not 0 <= v[0] < v[1] <= self.world_duration + 1e-9):
                            err("TIME_ERROR", f"invalid {key}: {v!r}", [id], key)
        def ref(id, group, owner):
            if id not in by_group[group]:
                err("UNKNOWN_ID", f"{owner} references unknown {group} id {id!r}", [owner, id])
        for e in self.entities:
            id = e.get("id")
            if e.get("category") not in {"person", "ground", "car", "tree", "building", "box", "animal", "effect", "prop", "swarm"}:
                err("UNSUPPORTED_CAPABILITY", f"unsupported entity category {e.get('category')!r}", [id])
            if e.get("parent") is not None:
                ref(e["parent"], "entities", id)
            if e.get("owner") is not None:
                ref(e["owner"], "entities", id)
            if e.get("category") == "person" and (not np.isfinite(e.get("height", 0)) or e.get("height", 0) <= 0):
                err("SCHEMA_ERROR", "person needs positive height", [id])
            if "initial_transform" not in e:
                err("SCHEMA_ERROR", "entity needs explicit initial_transform", [id])
            for att in e.get("attachment", []):
                ref(att.get("to", "").split(".")[0], "entities", id)
        for m in self.motions:
            id = m.get("id")
            ref(m.get("actor_id"), "entities", id)
            for key in ("interval", "root_path", "root_orientation", "action", "phase", "frame"):
                if key not in m:
                    err("SCHEMA_ERROR", f"motion needs {key}", [id], key)
            if m.get("actor_id") in by_group["entities"] and by_group["entities"][m["actor_id"]].get("category") != "person":
                err("WRITE_CONFLICT", "Motion root controls only persons", [id])
        for cam in self.cameras:
            id = cam.get("id")
            for key in ("interval", "extrinsics", "intrinsics", "frame"):
                if key not in cam:
                    err("SCHEMA_ERROR", f"camera needs {key}", [id], key)
            intr = cam.get("intrinsics", {})
            for key in ("focal", "sensor", "crop", "resolution", "projection", "sensor_fit"):
                if key not in intr:
                    err("SCHEMA_ERROR", f"camera intrinsics needs resolved {key}", [id], key)
            if intr.get("projection", "perspective") != "perspective":
                err("UNSUPPORTED_CAPABILITY", "orthographic projection not implemented", [id])
            if "sensor" in intr and intr["sensor"] != [36, 24]:
                err("UNSUPPORTED_CAPABILITY", "backend profile currently supports 36x24 mm sensor", [id])
            if "crop" in intr and intr["crop"] != [0, 0, 1, 1]:
                err("UNSUPPORTED_CAPABILITY", "cropped film gate not implemented", [id])
        for ev in self.events:
            id = ev.get("id")
            if ev.get("kind") not in {"instant", "interval", "state_transition"}:
                err("SCHEMA_ERROR", "event kind must be instant/interval/state_transition", [id])
            if "at" in ev and (not np.isfinite(ev["at"]) or not 0 <= ev["at"] <= self.world_duration):
                err("TIME_ERROR", "event at outside world duration", [id])
            if "at" not in ev and "interval" not in ev:
                err("SCHEMA_ERROR", "event needs at or interval", [id])
            for dep in ev.get("dependencies", []):
                ref(dep, "events", id)
            for part in ev.get("participants", []):
                ref(part, "entities", id)
            for c in ev.get("contacts", []):
                ref(c.get("a"), "entities", id)
                ref(c.get("b"), "entities", id)
                if c.get("mode") not in {"ik", "attach", "observe"}:
                    err("UNSUPPORTED_CAPABILITY", "contact mode requires ik/attach/observe", [id])
                if "tol" not in c:
                    err("SCHEMA_ERROR", "contact tolerance must be explicitly approved", [id])
        for shot in self.shots:
            id = shot.get("id")
            ref(shot.get("camera_id"), "cameras", id)
            mapping = shot.get("world_time_map", {"mode": "live"})
            if mapping.get("mode") != "live":
                err("UNSUPPORTED_CAPABILITY", "replay/snapshot world-time execution not implemented", [id])
            for entity in shot.get("visible_entities", []):
                ref(entity, "entities", id)
        for dep in self.dependencies:
            for node in (dep.get("predecessor", {}), dep.get("successor", {})):
                if node.get("kind") not in {"motion", "event", "constraint"}:
                    err("SCHEMA_ERROR", "dependency node kind invalid", [dep.get("id")])
                else:
                    ref(node.get("id"), node["kind"] + "s", dep.get("id"))
        def visit_graph(graph, code):
            active, done = set(), set()
            def visit(node):
                if node in active:
                    err(code, f"cycle at {node!r}", [node])
                    return
                if node in done:
                    return
                active.add(node)
                for target in graph.get(node, []):
                    visit(target)
                active.remove(node)
                done.add(node)
            for node in graph:
                visit(node)
        visit_graph({e["id"]: [e["parent"]] if e.get("parent") else [] for e in self.entities if "id" in e}, "PARENT_CYCLE")
        # Copy: appending below must not mutate the event's own dependencies list.
        graph = {e["id"]: list(e.get("dependencies", [])) for e in self.events if "id" in e}
        for dep in self.dependencies:
            a, b = dep.get("predecessor", {}).get("id"), dep.get("successor", {}).get("id")
            if a and b:
                graph.setdefault(b, []).append(a)
        visit_graph(graph, "DEPENDENCY_CYCLE")
        def curves(node, path=""):
            if isinstance(node, dict):
                if "keys" in node:
                    keys = node["keys"]
                    if node.get("interpolation", "linear") not in {"hold", "linear", "smoothstep"}:
                        err("UNSUPPORTED_CAPABILITY", f"unsupported curve interpolation at {path}")
                    if not keys or any("t" not in k or "value" not in k for k in keys):
                        err("SCHEMA_ERROR", f"curve needs nonempty t/value keys at {path}")
                    elif any(not np.isfinite(k["t"]) for k in keys) or any(a["t"] >= b["t"] for a, b in zip(keys, keys[1:])):
                        err("TIME_ERROR", f"curve times must be strictly increasing at {path}")
                    elif any(not np.isfinite(np.asarray(k["value"], float)).all() for k in keys):
                        err("SCHEMA_ERROR", f"curve values must be finite at {path}")
                else:
                    for k, v in node.items():
                        curves(v, f"{path}.{k}")
            elif isinstance(node, list):
                for i, v in enumerate(node):
                    curves(v, f"{path}[{i}]")
        # world_state keys are [t, v] pairs with their own validator (worldstate.validate), not IR curves
        curves({k: v for k, v in self.to_dict().items() if k != "world_state"})
        if errors:
            raise IRError(errors)
        return self


IR = ControlIR
