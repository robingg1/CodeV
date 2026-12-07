"""Revision-aware Agent tool facade; failures commit neither IR nor partial objects."""
from __future__ import annotations

import copy
import functools
import inspect
import json
import threading
from pathlib import Path

from .compiler import WORLD, contract_check, plan_check
from .model import ControlIR, IRError, curve, diagnostic, digest, sample


MVP_TOOLS = ("spawn_object", "set_transform", "set_root_path", "turn_to", "play_action",
             "set_camera_path", "look_at", "add_event", "add_shot", "add_dependency",
             "check_collision", "check_camera_track", "check_event_order",
             "render_proxy", "render_preview", "extract_trace")


def _transaction(fn):
    @functools.wraps(fn)
    def wrapped(self, ctx, *args, **kwargs):
        payload = inspect.signature(fn).bind(self, ctx, *args, **kwargs)
        payload.apply_defaults()
        data = {k: v for k, v in payload.arguments.items() if k != "self"}
        return self._edit(fn.__name__, ctx, data, lambda candidate: fn(self, ctx, *args, _candidate=candidate, **kwargs))
    # Internal candidate injection is deliberately excluded from the agent schema.
    wrapped.__signature__ = inspect.signature(fn).replace(parameters=[p for p in inspect.signature(fn).parameters.values() if p.name != "_candidate"])
    return wrapped


class IRTools:
    def __init__(self, ir: ControlIR | dict, path: str | Path | None = None, *, authority: str = "agent"):
        """authority: "agent" (Coder/others: existing hard constraints are immutable) or "planner" (the
        plan layer itself, which is the approval authority for hard constraints it authors)."""
        if authority not in {"agent", "planner"}:
            raise ValueError(f"unknown IR edit authority {authority!r}")
        self.ir = ControlIR.from_dict(ir) if isinstance(ir, dict) else ControlIR.from_dict(ir.to_dict())
        self.path = Path(path) if path else None
        self.authority = authority
        self.requests = {}
        if self.path and self.path.with_suffix(".requests.json").exists():
            self.requests = json.loads(self.path.with_suffix(".requests.json").read_text())
        self.dirty = True
        # check-revision -> apply -> commit must be atomic: concurrent edits that all passed the CAS against
        # the same revision used to overwrite each other while every one of them reported "ok".
        self.lock = threading.RLock()

    def tools(self):
        return [getattr(self, name) for name in MVP_TOOLS]

    @staticmethod
    def _error(code, message, ids=()):
        return {"ok": False, "error": [diagnostic(code, message, ids)]}

    def _edit(self, name, ctx, data, apply):
        with self.lock:
            return self._edit_locked(name, ctx, data, apply)

    def _edit_locked(self, name, ctx, data, apply):
        if ctx.get("ir_id") != self.ir.id:
            return self._error("UNKNOWN_ID", "EditCtx.ir_id does not match document")
        request = ctx.get("request_id")
        if not isinstance(request, str) or not request:
            return self._error("SCHEMA_ERROR", "EditCtx requires nonempty request_id")
        try:
            fingerprint = digest({"tool": name, "payload": data})
        except (ValueError, TypeError) as exc:
            return self._error("SCHEMA_ERROR", str(exc))
        if request in self.requests:
            old = self.requests[request]
            return copy.deepcopy(old["result"]) if old["hash"] == fingerprint else self._error("IDEMPOTENCY_CONFLICT", "request_id reused with another payload")
        if ctx.get("expected_revision") != self.ir.revision:
            return self._error("REVISION_CONFLICT", f"expected {ctx.get('expected_revision')}, actual {self.ir.revision}")
        candidate = ControlIR.from_dict(self.ir.to_dict())
        try:
            ids, fields = apply(candidate)
            # Existing hard constraints are immutable through agent editing APIs.
            oldhard = {c["id"]: c for c in self.ir.constraints if c.get("strength", "hard") == "hard"} \
                if self.authority == "agent" else {}
            new = {c["id"]: c for c in candidate.constraints}
            for id, constraint in oldhard.items():
                if new.get(id) != constraint:
                    raise IRError(diagnostic("HARD_CONFLICT", "hard constraint changes need a separately approved plan revision", [id]))
                subjects = set(constraint.get("subject_ids", []))
                if subjects.intersection(ids):
                    scope = constraint.get("modification_scope", {})
                    allowed = scope.get("fields", [])
                    if not all(any(f == a or f.startswith(a + ".") for a in allowed) for f in fields):
                        raise IRError(diagnostic("OUT_OF_SCOPE", "patch outside hard constraint modification_scope", ids))
            candidate.validate()
            # Do not require a complete renderable scene while tools are building it, but
            # enforce root-writer conflicts immediately (the compile gate rechecks everything).
            for i, m in enumerate(candidate.motions):
                for other in candidate.motions[i+1:]:
                    if m["actor_id"] == other["actor_id"] and max(m["interval"][0],other["interval"][0]) < min(m["interval"][1],other["interval"][1])-1e-9:
                        raise IRError(diagnostic("WRITE_CONFLICT", "overlapping actor root writes", [m["id"],other["id"]]))
            changed = candidate.to_dict() != self.ir.to_dict()
            candidate.revision = self.ir.revision + int(changed)
            result = {"ok": True, "value": {"new_revision": candidate.revision, "object_ids": ids,
                       "constraint_ids": [c["id"] for c in candidate.constraints], "changed_fields": fields if changed else [],
                       "compile_required": bool(changed), "diagnostics": [], "dirty_dependencies": ids if changed else []}}
        except IRError as exc:
            return {"ok": False, "error": exc.diagnostics}
        except (KeyError, TypeError, ValueError) as exc:
            return self._error("SCHEMA_ERROR", str(exc))
        if self.path:
            candidate.save(self.path)
        self.ir = candidate
        self.dirty |= changed
        self.requests[request] = {"hash": fingerprint, "result": copy.deepcopy(result)}
        if self.path:
            self.path.with_suffix(".requests.json").write_text(json.dumps(self.requests, indent=2, allow_nan=False))
        return result

    def _put(self, ir, group, obj, mode="upsert"):
        obj = copy.deepcopy(obj)
        existing = next((x for x in getattr(ir,group) if x["id"]==obj["id"]),None)
        if mode == "create" and existing is not None:
            if existing == obj:
                return
            raise IRError(diagnostic("ID_CONFLICT", "stable ID already contains different content", [obj["id"]]))
        if mode == "replace" and existing is None:
            raise IRError(diagnostic("UNKNOWN_ID", "replace requires an existing stable ID", [obj["id"]]))
        if mode not in {"upsert","create","replace"}:
            raise IRError(diagnostic("SCHEMA_ERROR", "mode must be create or replace"))
        if existing is not None:
            getattr(ir,group).remove(existing)
        getattr(ir,group).append(obj)

    def _constraints(self, ir, constraints):
        for c in constraints:
            self._put(ir,"constraints",c,mode="create")

    @_transaction
    def spawn_object(self, ctx: dict, object: dict, constraints: list, *, _candidate=None) -> dict:
        """Create a stable Actor/Object; same ID and same content is an idempotent no-op."""
        self._put(_candidate,"entities",object,"create"); self._constraints(_candidate,constraints)
        return [object["id"]],["entities."+object["id"]]

    @_transaction
    def set_transform(self, ctx: dict, object_id: str, interval: list, transform: dict,
                      frame: dict, constraints: list, *, _candidate=None) -> dict:
        """Set a non-person object transform; actor root must use Motion tools."""
        e=_candidate.get("entities",object_id)
        if e["category"]=="person":
            raise IRError(diagnostic("WRITE_CONFLICT","actor roots require set_root_path",[object_id]))
        if frame.get("kind")!="world":
            raise IRError(diagnostic("UNSUPPORTED_CAPABILITY","non-world object transform not implemented",[object_id]))
        # an attached (carried) object keeps its transform keys for the time it is NOT carried: where it rests
        # before the pick-up and where it lands after the release; inside a carry interval the hand wins
        e["transform"]=copy.deepcopy(transform); e["transform_interval"]=interval
        self._constraints(_candidate,constraints)
        return [object_id],[f"entities.{object_id}.transform"]

    @_transaction
    def set_attachment(self, ctx: dict, object_id: str, attachment: list, *, _candidate=None) -> dict:
        """Replace a non-person object's carry intervals: [{"to": "<person>.<joint>", "interval": [t0, t1|None],
        "offset": [x,y,z], "rot": [rx,ry,rz], "after": "track"|"hold"}] (empty list = carried by nobody)."""
        e=_candidate.get("entities",object_id)
        if e["category"]=="person":
            raise IRError(diagnostic("WRITE_CONFLICT","a person cannot be carried as an object",[object_id]))
        out=[]
        for a in attachment:
            to,_,joint=str(a.get("to","")).partition(".")
            who=_candidate.get("entities",to)
            if who.get("category")!="person" or not joint:
                raise IRError(diagnostic("SCHEMA_ERROR","attachment.to must be '<person id>.<joint>'",[object_id]))
            iv=list(a.get("interval") or [])
            if len(iv)!=2 or iv[1] is not None and float(iv[1])<=float(iv[0]):
                raise IRError(diagnostic("SCHEMA_ERROR","attachment.interval is [t0, t1 > t0] or [t0, null]",[object_id]))
            if a.get("after","track") not in ("track","hold"):
                raise IRError(diagnostic("SCHEMA_ERROR","attachment.after is 'track' or 'hold'",[object_id]))
            out.append({"to":f"{to}.{joint}","interval":[float(iv[0]),None if iv[1] is None else float(iv[1])],
                        **{k:[float(v) for v in a[k]] for k in ("offset","rot") if a.get(k) is not None},
                        "after":a.get("after","track")})
        if out:
            e["attachment"]=sorted(out,key=lambda a:a["interval"][0])
        else:
            e.pop("attachment",None)
        return [object_id],[f"entities.{object_id}.attachment"]

    @_transaction
    def set_root_path(self, ctx: dict, motion_id: str, actor_id: str, interval: list,
                      path: dict, frame: dict, direction: list, orientation: dict,
                      speed_range: dict, end_condition: list, constraints: list, *, _candidate=None) -> dict:
        """Upsert a root Motion; local poses are preserved and cannot write root."""
        try: m=copy.deepcopy(_candidate.get("motions",motion_id))
        except IRError: m={"id":motion_id,"action":"hold","phase":curve(0,interval[0],interval[1],"hold")}
        if m.get("actor_id",actor_id)!=actor_id:
            raise IRError(diagnostic("WRITE_CONFLICT","motion cannot change actor identity",[motion_id]))
        m.update(actor_id=actor_id,interval=interval,root_path=path,root_orientation=orientation,
                 frame=frame,direction=direction,speed_range=speed_range,end_condition=end_condition)
        self._put(_candidate,"motions",m); self._constraints(_candidate,constraints)
        return [motion_id,actor_id],[f"motions.{motion_id}.{key}" for key in ("root_path","root_orientation","interval","speed_range","end_condition")]

    @_transaction
    def turn_to(self, ctx: dict, motion_id: str, actor_id: str, interval: list,
                target_orientation: float, signed_delta_deg: list, frame: dict,
                root_policy: str, angle_profile: dict, end_condition: list,
                constraints: list, *, _candidate=None) -> dict:
        """Set signed Z turn; three-axis turns return unsupported rather than dropping axes."""
        if len(signed_delta_deg)!=3 or abs(signed_delta_deg[0])+abs(signed_delta_deg[1])>1e-9:
            raise IRError(diagnostic("UNSUPPORTED_CAPABILITY","three-axis turns not implemented",[motion_id]))
        if frame.get("kind")!="world":
            raise IRError(diagnostic("UNSUPPORTED_CAPABILITY","turn_to supports resolved world only",[motion_id]))
        m=copy.deepcopy(_candidate.get("motions",motion_id)); delta=signed_delta_deg[2]
        start=sample(m["root_orientation"],interval[0])
        if abs((start+delta-target_orientation+180)%360-180)>1e-6:
            raise IRError(diagnostic("HARD_CONFLICT","target and signed accumulated rotation disagree",[motion_id]))
        if root_policy=="stationary":
            p=sample(m["root_path"],interval[0])
            if any(sum((a-b)**2 for a,b in zip(k["value"],p))>1e-12 for k in m["root_path"]["keys"]):
                raise IRError(diagnostic("HARD_CONFLICT","stationary turn conflicts with existing displacement",[motion_id]))
        elif root_policy!="existing_path":
            raise IRError(diagnostic("SCHEMA_ERROR","unknown root_policy",[motion_id]))
        if m["actor_id"]!=actor_id or m["interval"]!=interval:
            raise IRError(diagnostic("WRITE_CONFLICT","turn interval/actor must match root motion",[motion_id]))
        m["root_orientation"]={"interpolation":angle_profile.get("interpolation","linear"),"keys":[{"t":k["t"],"value":start+delta*k["value"]} for k in angle_profile["keys"]]}
        m["action"]="turn"; m["phase"]=angle_profile; m["end_condition"]=end_condition
        self._put(_candidate,"motions",m); self._constraints(_candidate,constraints)
        return [motion_id,actor_id],[f"motions.{motion_id}.root_orientation"]

    @_transaction
    def play_action(self, ctx: dict, motion_id: str, actor_id: str, interval: list,
                    action: str, phase: dict, pose_source: dict, root_motion_id: str,
                    joint_mask: list, transition: dict | None, end_condition: list,
                    constraints: list, *, _candidate=None) -> dict:
        """Attach cached local pose/phase to an existing root Motion; never launches prior inference."""
        if motion_id!=root_motion_id:
            raise IRError(diagnostic("UNSUPPORTED_CAPABILITY","separate pose-layer motion IDs are not implemented; use existing root ID",[motion_id]))
        m=_candidate.get("motions",root_motion_id)
        if m["actor_id"]!=actor_id or m["interval"]!=interval:
            raise IRError(diagnostic("WRITE_CONFLICT","action must match parent root interval/actor",[motion_id]))
        if pose_source:
            if pose_source.get("root_policy")!="plan_override":
                raise IRError(diagnostic("HARD_CONFLICT","pose source cannot own root",[motion_id]))
            if not Path(pose_source.get("asset","")).is_file():
                raise IRError(diagnostic("PRIOR_ASSET_MISSING","cached pose asset missing",[motion_id]))
        elif action not in {"walk","run","hold","stand","turn"}:
            raise IRError(diagnostic("UNSUPPORTED_CAPABILITY","action requires registered cached pose source",[motion_id]))
        if "pelvis" in joint_mask:
            raise IRError(diagnostic("HARD_CONFLICT","global pelvis orientation is not a local pose DOF",[motion_id]))
        m.update(action=action,phase=phase,pose_source=pose_source,joint_mask=joint_mask,transition=transition or {},end_condition=end_condition)
        self._constraints(_candidate,constraints)
        return [motion_id,actor_id],[f"motions.{motion_id}.local_pose",f"motions.{motion_id}.phase"]

    @_transaction
    def set_camera_path(self, ctx: dict, camera_id: str, interval: list, extrinsics: dict,
                        intrinsics: dict, optics: dict, frame: dict, composition: list,
                        constraints: list, *, _candidate=None) -> dict:
        """Create/update resolved camera path and physical film gate."""
        obj={"id":camera_id,"interval":interval,"extrinsics":extrinsics,"intrinsics":intrinsics,
             "optics":optics,"frame":frame,"composition":composition}
        self._put(_candidate,"cameras",obj); self._constraints(_candidate,constraints)
        return [camera_id],[f"cameras.{camera_id}.extrinsics",f"cameras.{camera_id}.intrinsics"]

    @_transaction
    def look_at(self, ctx: dict, camera_id: str, interval: list, target: dict,
                target_binding: str, offset: dict, frame: dict, up: list,
                constraints: list, *, _candidate=None) -> dict:
        """Change only target/orientation; position and focal remain unchanged."""
        cam=_candidate.get("cameras",camera_id)
        if frame.get("kind")!="world" or target_binding not in {"frozen","dynamic"}:
            raise IRError(diagnostic("UNSUPPORTED_CAPABILITY","look_at supports explicit world target binding",[camera_id]))
        if any(k["value"]!=offset["keys"][0]["value"] for k in offset["keys"]):
            raise IRError(diagnostic("UNSUPPORTED_CAPABILITY","time-varying look_at offset not yet implemented",[camera_id]))
        if interval!=cam["interval"]:
            raise IRError(diagnostic("UNSUPPORTED_CAPABILITY","partial-interval look_at edits unsupported",[camera_id]))
        cam["target_binding"]={"target":target,"binding":target_binding,"offset":offset["keys"][0]["value"],"anchor_world_time":interval[0]}
        cam["up"]=up; self._constraints(_candidate,constraints)
        return [camera_id],[f"cameras.{camera_id}.target_binding",f"cameras.{camera_id}.extrinsics.orientation"]

    @_transaction
    def add_event(self, ctx: dict, mode: str, event: dict, constraints: list, *, _candidate=None) -> dict:
        """Create or completely replace an explicit Event; no automatic completed state."""
        if event.get("status") in {"active","completed"} or event.get("actual_start") is not None or event.get("actual_end") is not None:
            raise IRError(diagnostic("HARD_CONFLICT","agents may plan but not fabricate observed completion",[event["id"]]))
        self._put(_candidate,"events",event,mode); self._constraints(_candidate,constraints)
        return [event["id"]],[f"events.{event['id']}"]

    @_transaction
    def add_shot(self, ctx: dict, mode: str, shot: dict, constraints: list, *, _candidate=None) -> dict:
        """Create/replace a shot reading shared world state; replay/snapshot unsupported."""
        self._put(_candidate,"shots",shot,mode); self._constraints(_candidate,constraints)
        return [shot["id"]],[f"shots.{shot['id']}"]

    @_transaction
    def add_dependency(self, ctx: dict, mode: str, dependency_id: str, predecessor: dict,
                       successor: dict, relation: str, lag_range: list, *, _candidate=None) -> dict:
        """Create/replace an explicit DAG dependency with lag in seconds."""
        if relation not in {"before_start","after_completion","requires_pass"}:
            raise IRError(diagnostic("SCHEMA_ERROR","unknown dependency relation",[dependency_id]))
        if len(lag_range)!=2 or lag_range[0]>lag_range[1]:
            raise IRError(diagnostic("SCHEMA_ERROR","lag_range must be ordered",[dependency_id]))
        obj={"id":dependency_id,"predecessor":predecessor,"successor":successor,"relation":relation,"lag_range":lag_range}
        self._put(_candidate,"dependencies",obj,mode)
        return [dependency_id],[f"dependencies.{dependency_id}"]

    def _planner_only(self, ids):
        if self.authority != "planner":
            raise IRError(diagnostic("OUT_OF_SCOPE", "only the plan layer may write whole motions / remove / provenance", ids))

    @_transaction
    def put_motion(self, ctx: dict, motion: dict, constraints: list, *, _candidate=None) -> dict:
        """Plan layer: upsert one complete Motion (root path, orientation, action, phase) atomically."""
        self._planner_only([motion.get("id")])
        if motion.get("action") not in {"walk", "run", "hold", "stand", "turn"} and not motion.get("pose_source"):
            raise IRError(diagnostic("UNSUPPORTED_CAPABILITY", "action requires registered cached pose source", [motion.get("id")]))
        if _candidate.get("entities", motion["actor_id"]).get("category") != "person":
            raise IRError(diagnostic("WRITE_CONFLICT", "Motion root controls only persons", [motion["id"]]))
        self._put(_candidate, "motions", motion); self._constraints(_candidate, constraints)
        return [motion["id"], motion["actor_id"]], [f"motions.{motion['id']}"]

    @_transaction
    def remove(self, ctx: dict, group: str, object_id: str, *, _candidate=None) -> dict:
        """Plan layer: delete one stable object; anything still referencing it fails validation."""
        self._planner_only([object_id])
        if group not in {"entities", "motions", "cameras", "events", "shots", "constraints", "dependencies"}:
            raise IRError(diagnostic("SCHEMA_ERROR", f"unknown group {group!r}", [object_id]))
        getattr(_candidate, group).remove(_candidate.get(group, object_id))
        return [object_id], [f"{group}.{object_id}"]

    @_transaction
    def put_constraint(self, ctx: dict, constraint: dict, *, _candidate=None) -> dict:
        """Plan layer: upsert one constraint (the plan is the approval authority for its own hard constraints)."""
        self._planner_only([constraint.get("id")])
        self._put(_candidate, "constraints", constraint)
        return [constraint["id"]], [f"constraints.{constraint['id']}"]

    @_transaction
    def put_world_state(self, ctx: dict, world_state: dict, *, _candidate=None) -> dict:
        """Plan layer: replace the world-state declaration (states / hud / bindings)."""
        self._planner_only([])
        _candidate.world_state = copy.deepcopy(world_state)
        return [], ["world_state"]

    @_transaction
    def set_provenance(self, ctx: dict, provenance: dict, *, _candidate=None) -> dict:
        """Plan layer: replace the provenance record (inputs, assumptions)."""
        self._planner_only([])
        _candidate.provenance = copy.deepcopy(provenance)
        return [], ["provenance"]

    def _read(self, ctx, artifact):
        if ctx.get("ir_id")!=self.ir.id or ctx.get("revision")!=self.ir.revision:
            raise IRError(diagnostic("REVISION_CONFLICT","ReadCtx must address current IR revision"))
        if artifact.get("ir_revision")!=self.ir.revision:
            raise IRError(diagnostic("REVISION_CONFLICT","artifact belongs to another IR revision"))
        trace=Path(artifact.get("trace_ref", ""))
        if not trace.is_file():
            raise IRError(diagnostic("BACKEND_FAILED","actual artifact trace_ref missing"))
        import hashlib
        if artifact.get("trace_hash")!=hashlib.sha256(trace.read_bytes()).hexdigest():
            raise IRError(diagnostic("ARTIFACT_HASH_MISMATCH","trace hash differs from immutable artifact"))
        from ..checks import Trace
        return Trace(trace)

    def check_collision(self, ctx: dict, artifact: dict, object_ids: list, interval: list,
                        constraint_ids: list, observation: dict) -> dict:
        """Collision dispatch is not implemented; this is an explicit unsupported result."""
        return self._error("UNSUPPORTED_CAPABILITY","IR collision dispatch unavailable; production must also run the unchanged builtin interpenetration checks",object_ids)

    def check_camera_track(self, ctx: dict, artifact: dict, camera_id: str, interval: list,
                           constraint_ids: list, observation: dict) -> dict:
        """Check actual per-frame matrices/focal/projection against IR without changing camera."""
        try:
            tr=self._read(ctx,artifact)
            self.ir.get("cameras",camera_id)
            if observation.get("side")!="compiled_trace":
                return self._error("UNSUPPORTED_CAPABILITY","camera track supports compiled_trace only")
            report=contract_check(self.ir,tr,artifact.get("aliases"))
            return {"ok":True,"value":report}
        except IRError as exc: return {"ok":False,"error":exc.diagnostics}

    def check_event_order(self, ctx: dict, artifact: dict, event_ids: list, dependency_ids: list,
                          interval: list, observation: dict) -> dict:
        """Require actual Event observations before order; missing observations never pass."""
        try:
            tr=self._read(ctx,artifact)
            for id in event_ids: self.ir.get("events",id)
            for id in dependency_ids: self.ir.get("dependencies",id)
            if observation.get("side")!="compiled_trace":
                return self._error("UNSUPPORTED_CAPABILITY","event order supports compiled_trace only")
            report=contract_check(self.ir,tr,artifact.get("aliases"))
            return {"ok":True,"value":report}
        except IRError as exc: return {"ok":False,"error":exc.diagnostics}

    def render_proxy(self, ctx: dict, compiled: dict, backend: str, entry: str, channels: list,
                     resolution: list, request_id: str, output_policy: str) -> dict:
        """Rasterization belongs to the production frozen-bake adapter; no silent direct run."""
        return self._error("UNSUPPORTED_CAPABILITY","standalone render tool requires frozen-bake production adapter; no renderer called")

    def render_preview(self, ctx: dict, compiled: dict, backend: str, entry: str, output_frames: list,
                       resolution: list, channels: list, request_id: str, output_policy: str) -> dict:
        """Never renders unverified code or quietly re-bakes a frozen contract."""
        return self._error("UNSUPPORTED_CAPABILITY","standalone preview tool requires frozen-bake production adapter; no renderer called")

    def extract_trace(self, ctx: dict, artifact: dict, ids: list, world_interval: list, fields: list) -> dict:
        """Read actual immutable arrays; unsupported fields produce diagnostics, not zero arrays."""
        try:
            tr=self._read(ctx,artifact)
            from ..render.scene_dsl.pvgdsl.frame_axis import event_window
            f0,f1=event_window(*world_interval,tr.fps,tr.n_frames)
            if f0<0 or f1>=tr.n_frames:
                return self._error("TIME_ERROR","trace slice outside rendered world interval")
            values={}; missing=[]
            aliases=artifact.get("aliases",{}).get("entities",{})
            allowed={"root","yaw","quat","rot_cum","joints","visible","bbox_min_t","bbox_max_t","pos_t","centroid"}
            for id in ids:
                backend=aliases.get(id,id)
                obj=tr.actors.get(backend) or tr.props.get(backend) or tr.swarms.get(backend)
                if obj is None:
                    missing.append(diagnostic("UNKNOWN_ID",f"actual trace lacks {id}",[id])); continue
                values[id]={}
                for field in fields:
                    if field not in allowed or field not in obj:
                        missing.append(diagnostic("UNSUPPORTED_CAPABILITY",f"trace field {field!r} unavailable for {id}",[id],field)); continue
                    data=obj[field]
                    if isinstance(data,dict):
                        values[id][field]={k:v[f0:f1+1] for k,v in data.items()}
                    else: values[id][field]=data[f0:f1+1]
            return {"ok":True,"value":{"revision":self.ir.revision,"artifact_hash":artifact.get("hash"),
                    "world_frames":list(range(f0,f1+1)),"output_to_world_map":{"mode":"live"},"values":values,
                    "missing_fields":missing,"provenance":{"source":"actual_artifact"}}}
        except IRError as exc: return {"ok":False,"error":exc.diagnostics}

    def set_pose(self, *args, **kwargs):
        return self._error("UNSUPPORTED_CAPABILITY","set_pose convenience tool not implemented")

    def orbit(self, *args, **kwargs):
        return self._error("UNSUPPORTED_CAPABILITY","orbit convenience tool not implemented; use explicit camera curves")

    def follow_target(self, *args, **kwargs):
        return self._error("UNSUPPORTED_CAPABILITY","follow_target convenience tool not implemented; use explicit curves")

    def set_object_state(self, *args, **kwargs):
        return self._error("UNSUPPORTED_CAPABILITY","runtime state tool not implemented")
