"""Deterministic lowering and conservative pre-raster control gates (no model calls)."""
from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np

from .. import config
from ..checks import Trace
from ..checks.ir import phase_report, required_contact_report, required_events_test
from ..render.scene_dsl.pvgdsl.frame_axis import event_window
from .model import ControlIR, IRError, curve, diagnostic, digest, sample


WORLD = {"kind": "world", "binding": "frozen"}
JOINTS = {"pelvis", "spine", "chest", "neck", "head"} | {
    f"{side}_{part}" for side in ("l", "r") for part in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle")}
SOCKETS = {"l_hand", "r_hand", "l_foot", "r_foot", "root"}


def _motion_router_on():
    return config.motion_router_enabled() and config.ir_enabled()


def _camera_by_coder():
    return config.camera_by_coder()


# constraint kinds measured through a camera: with [ir].camera_owner = "coder" their plan-layer rows (evaluated on the
# planned, i.e. seed, camera) are advisory; the actual-trace rows of contract_check stay hard
_CAMERA_KINDS = {"screen_region", "projected_motion", "axis_side", "camera_pose_region", "not_in_view"}


def _fail(code, message, ids=(), field=None):
    raise IRError(diagnostic(code, message, ids, field))


def _yaw(rotation):
    if isinstance(rotation, (float, int)):
        return float(rotation)
    if isinstance(rotation, dict) and "yaw" in rotation:
        return float(rotation["yaw"])
    _fail("UNSUPPORTED_CAPABILITY", "first compiler supports signed yaw only, not quaternion/three-axis rotation")


def _rot(yaw):
    a = math.radians(yaw)
    return np.asarray([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])


def _frame(ir, frame):
    if frame.get("kind") == "world":
        if frame.get("id") is not None:
            _fail("UNIT_OR_FRAME_ERROR", "world frame cannot have an entity id")
        return np.zeros(3), np.eye(3), 0.0
    if frame.get("kind") != "actor_local" or frame.get("binding") != "frozen":
        _fail("UNSUPPORTED_CAPABILITY", "only world and frozen actor-local frame resolution implemented")
    if frame.get("anchor_world_time") is None:
        _fail("UNIT_OR_FRAME_ERROR", "frozen local frame requires anchor_world_time")
    e = ir.get("entities", frame.get("id"))
    t = frame["anchor_world_time"]
    motions = [m for m in ir.motions if m["actor_id"] == e["id"] and m["interval"][0] <= t <= m["interval"][1]]
    if motions:
        m = motions[0]
        if m["frame"].get("kind") != "world":
            _fail("UNSUPPORTED_CAPABILITY", "local anchor referencing another local motion is unsupported")
        p, y = sample(m["root_path"], t), _yaw(sample(m["root_orientation"], t))
    else:
        p = e["initial_transform"]["position"]
        y = _yaw(e["initial_transform"]["orientation"])
    return np.asarray(p), _rot(y), y


def resolve(ir: ControlIR | dict) -> ControlIR:
    ir = ControlIR.from_dict(ir) if isinstance(ir, dict) else ControlIR.from_dict(ir.to_dict())
    for e in ir.entities:
        if e.get("parent") is not None:
            _fail("UNSUPPORTED_CAPABILITY", "entity parent hierarchy must be flattened by the approved plan", [e["id"]])
        _yaw(e["initial_transform"]["orientation"])
        if e.get("pose", {}).get("pelvis") not in (None, [0, 0, 0]):
            _fail("HARD_CONFLICT", "global orientation cannot be written into pose.pelvis", [e["id"]])
        for name in e.get("pose", {}):
            if name not in JOINTS:
                _fail("UNKNOWN_PART", f"unknown rig joint {name!r}", [e["id"]])
    for m in ir.motions:
        p, r, yaw = _frame(ir, m["frame"])
        for key in m["root_path"]["keys"]:
            key["value"] = (p + r @ np.asarray(key["value"], float)).tolist()
        for key in m["root_orientation"]["keys"]:
            key["value"] = _yaw(key["value"]) + yaw
        if m.get("direction") is not None:
            m["direction"] = (r @ np.asarray(m["direction"], float)).tolist()
        m["source_frame"] = copy.deepcopy(m["frame"])
        m["frame"] = copy.deepcopy(WORLD)
        if "pose_source" in m and m["pose_source"]:
            source = m["pose_source"]
            if source.get("root_policy") != "plan_override":
                _fail("HARD_CONFLICT", "pose asset root must be overridden by the plan", [m["id"]])
            asset = Path(source.get("asset", ""))
            if not asset.is_file():
                _fail("PRIOR_ASSET_MISSING", f"cached local pose asset not found: {asset}", [m["id"]])
            import json, hashlib
            if hashlib.sha256(asset.read_bytes()).hexdigest() != source.get("hash"):
                _fail("RETARGET_INVALID", "pose source SHA256 differs from approved asset", [m["id"]])
            data = json.loads(asset.read_text())
            if data.get("rig") != "humanoid" or data.get("coordinates") != "cwm_local_xyz_deg":
                _fail("RETARGET_INVALID", "pose asset must contain retargeted CWM local Euler curves", [m["id"]])
            if _motion_router_on():
                from ..motion.pose import load_pose_asset

                try:
                    load_pose_asset(source, m.get("joint_mask"), m["interval"], ir.fps)
                except (ValueError, KeyError, TypeError, OSError) as exc:
                    _fail("RETARGET_INVALID", str(exc), [m["id"]])
            m["local_pose"] = data["local_rotations"]
        for joint in m.get("local_pose", {}):
            if joint not in JOINTS or joint == "pelvis":
                _fail("UNKNOWN_PART" if joint != "pelvis" else "HARD_CONFLICT", f"unsupported local pose joint {joint!r}", [m["id"]])
        if m.get("joint_targets"):
            _fail("UNSUPPORTED_CAPABILITY", "joint_targets must be represented by registered Event contacts", [m["id"]])
    for cam in ir.cameras:
        p, r, yaw = _frame(ir, cam["frame"])
        for key in cam["extrinsics"]["position"]["keys"]:
            key["value"] = (p + r @ np.asarray(key["value"], float)).tolist()
        if cam["frame"].get("kind") != "world":
            _fail("UNSUPPORTED_CAPABILITY", "local-frame camera orientation not implemented", [cam["id"]])
        if not any(k in cam["extrinsics"] for k in ("look_at", "orientation")) and not cam.get("target_binding"):
            _fail("SCHEMA_ERROR", "camera needs explicit look_at/orientation/target_binding", [cam["id"]])
    for ev in ir.events:
        for contact in ev.get("contacts", []):
            for key, part in (("a", "part_a"), ("b", "part_b")):
                e = ir.get("entities", contact[key])
                valid = JOINTS | SOCKETS if e["category"] == "person" else {"root"} | {x["name"] for x in e.get("parts", [])}
                if contact.get(part) not in valid:
                    _fail("UNKNOWN_PART", f"{contact[key]} has no canonical part {contact.get(part)!r}", [ev["id"]])
    ir.validate()
    return ir


def _motion(ir, actor, t):
    ms = sorted((m for m in ir.motions if m["actor_id"] == actor), key=lambda m: m["interval"][0])
    for m in ms:
        if m["interval"][0] <= t < m["interval"][1]:
            return m
    return next((m for m in reversed(ms) if m["interval"][1] <= t), None)


def entity_position(ir, id, t):
    e = ir.get("entities", id)
    if e["category"] == "person":
        m = _motion(ir, id, t)
        return np.asarray(sample(m["root_path"], t) if m else e["initial_transform"]["position"], float)
    transform = e.get("transform", {})
    return np.asarray(sample(transform["position"], t) if "position" in transform else e["initial_transform"]["position"], float)


def point(ir, target, t):
    if isinstance(target, (list, tuple)):
        return np.asarray(target, float)
    if isinstance(target, dict):
        if "world" in target:
            return np.asarray(target["world"], float)
        return point(ir, target["entity"] + "." + target.get("part", "root"), t) + np.asarray(target.get("offset", [0, 0, 0]), float)
    # Stable entity ids may contain dots; exact entity match takes precedence.
    if any(e["id"] == target for e in ir.entities):
        return entity_position(ir, target, t)
    entity, sep, part = target.partition(".")
    if part != "root":
        _fail("UNSUPPORTED_CAPABILITY", "part projection requires actual FK trace; use explicit world point for static gate", [entity])
    return entity_position(ir, entity, t)


def camera_matrix(ir, cam, t):
    p = np.asarray(sample(cam["extrinsics"]["position"], t), float)
    binding = cam.get("target_binding")
    if binding:
        tt = t if binding.get("binding", "dynamic") == "dynamic" else binding.get("anchor_world_time", cam["interval"][0])
        target = point(ir, binding["target"], tt) + np.asarray(binding.get("offset", [0, 0, 0]), float)
    elif "look_at" in cam["extrinsics"]:
        target = np.asarray(sample(cam["extrinsics"]["look_at"], t), float)
    else:
        # Camera rotations are heading/tilt/roll, NOT actor Euler angles.
        h, elev, roll = np.radians(sample(cam["extrinsics"]["orientation"], t))
        fwd = np.asarray([math.cos(elev) * math.cos(h), math.cos(elev) * math.sin(h), math.sin(elev)])
        right = np.asarray([math.sin(h), -math.cos(h), 0])
        up = np.cross(right, fwd)
        R = np.column_stack((right * math.cos(roll) + up * math.sin(roll),
                             -right * math.sin(roll) + up * math.cos(roll), -fwd))
        M = np.eye(4); M[:3, :3] = R; M[:3, 3] = p
        return M
    fwd = target - p
    norm = np.linalg.norm(fwd)
    up = np.asarray(cam.get("up", [0, 0, 1]), float)
    if norm < 1e-8 or np.linalg.norm(np.cross(fwd, up)) < 1e-8:
        _fail("HARD_CONFLICT", "camera target coincides with position or up is parallel to sight axis", [cam["id"]])
    fwd /= norm
    right = np.cross(fwd, up); right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    roll = math.radians(camera_roll(cam, t))            # about the sight axis, + = CCW (same as the branch above)
    if roll:
        right, up = right * math.cos(roll) + up * math.sin(roll), -right * math.sin(roll) + up * math.cos(roll)
    M = np.eye(4); M[:3, :3] = np.column_stack((right, up, -fwd)); M[:3, 3] = p
    return M


def camera_roll(cam, t) -> float:
    """Roll (deg, unwrapped) of an aimed camera: extrinsics.roll curve, or orientation[2]; 0 if neither."""
    ext = cam["extrinsics"]
    if "roll" in ext:
        return float(sample(ext["roll"], t))
    if "orientation" in ext:
        return float(sample(ext["orientation"], t)[2])
    return 0.0


def _camera_trace(ir, cam):
    intr = cam["intrinsics"]
    return {"matrix_world": [camera_matrix(ir, cam, f / ir.fps).tolist() for f in range(ir.nframes)],
            "lens": [sample(intr["focal"], f / ir.fps) for f in range(ir.nframes)],
            "sensor_width": intr["sensor"][0], "sensor_fit": intr["sensor_fit"]}


def _planned_trace(ir):
    res = ir.cameras[0]["intrinsics"]["resolution"] if ir.cameras else [1344, 768]
    return Trace({"meta": {"fps": ir.fps, "frame_range": [0, ir.nframes - 1], "frames": ir.nframes, "resolution": res},
                  "actors": {}, "props": {}, "shots": [], "cameras": {c["id"]: _camera_trace(ir, c) for c in ir.cameras}})


def _json_safe(x):
    """NaN / inf -> None, recursively: a point behind the lens projects to NaN, and one NaN in a measured list made
    every strict (allow_nan=False) report / manifest write crash the render and its rescue (2gqffzk37mdc)."""
    if isinstance(x, (float, np.floating)):
        return float(x) if math.isfinite(float(x)) else None
    if isinstance(x, dict):
        return {k: _json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_safe(v) for v in x]
    if isinstance(x, np.ndarray):
        return _json_safe(x.tolist())
    return x


def _result(id, verdict, message="", measured=None, target=None, tolerance=None, frames=(), strength="hard"):
    return {"id": id, "verdict": verdict, "strength": strength, "message": message,
            "measured": _json_safe(measured), "target": _json_safe(target), "tolerance": _json_safe(tolerance),
            "tested_frames": list(frames), "required_frames": list(frames)}


def _report(ir, results, observation):
    return {"revision": ir.revision, "observation": observation, "constraint_results": results,
            "release_gate": all(r["verdict"] == "pass" for r in results if r.get("strength", "hard") == "hard")}


def _constraint(c):
    pred = c.get("predicate")
    if isinstance(pred, dict):
        return pred["kind"], {**pred.get("params", {}), **c.get("params", {})}
    return pred, c.get("params", {})


def _camera_constraints(ir, tr, aliases=None, static=False):
    results = []
    for c in ir.constraints:
        kind, p = _constraint(c)
        if kind not in {"screen_region", "projected_motion", "axis_side"}:
            continue
        ids = p.get("camera_ids", [p.get("camera_id")])
        interval = c.get("interval", [0, ir.world_duration])
        f0, f1 = event_window(*interval, ir.fps, ir.nframes)
        frames = list(range(f0, min(f1 + 1, ir.nframes)))
        try:
            values = []
            verdicts = []
            for camera_id in ids:
                cam = aliases.get("cameras", {}).get(camera_id, camera_id) if aliases else camera_id
                if isinstance(cam, dict):
                    cam = cam.get(p.get("shot_id")) if p.get("shot_id") else next(iter(cam.values())) if len(cam) == 1 else None
                if cam not in tr.cameras:
                    _fail("UNKNOWN_ID", f"missing camera alias {camera_id!r}")
                if kind == "screen_region" and not static and _whole_frame(p.get("region")) \
                        and (c.get("source_intent") or {}).get("grounding_digest"):
                    # grounding must_see ("C3 must see A"): a ROOT point is the feet of a person / the centre of a
                    # big prop, off screen in every MS-to-CU or wide plaza shot that plainly shows them — judge the
                    # body points (head, or >= MUST_SEE_BODY of them, on screen) / the bbox, like not_in_view does
                    target = (aliases or {}).get("entities", {}).get(p["target"], p["target"])
                    values = _must_see_rows(tr, cam, target, frames, ir.fps)
                    share = sum(v[1] for v in values) / max(len(values), 1)
                    passed = bool(values) and share >= MUST_SEE_SHARE
                    values = {"observer": "body_points" if target in tr.actors else "bbox", "seen_share": round(share, 3),
                              "need": MUST_SEE_SHARE, "unseen_frames": [v[0] for v in values if not v[1]][:12]}
                elif kind == "screen_region":
                    region = p["region"]
                    for f in frames:
                        t = f / ir.fps
                        if not static and (c.get("source_intent") or {}).get("grounding_digest"):
                            target = (aliases or {}).get("entities", {}).get(p["target"], p["target"])
                            P = tr.root(target, t) if target in tr.actors else tr.prop_root(target, t)
                            if P is None:
                                P = tr.point(target, t)
                        else:
                            P = point(ir, p["target"], t) if static else tr.point(p["target"], t)
                        x, y, d = tr.project(cam, P, t)
                        values.append([f, x, y, d])
                    passed = all(np.isfinite([x, y, d]).all() and d > 0 and region[0] <= x <= region[2] and region[1] <= y <= region[3] for _, x, y, d in values)
                elif kind == "projected_motion":
                    # Project both positions with the SAME camera to isolate world motion from camera drift.
                    t0, t1 = p.get("motion_interval", interval)
                    P0 = point(ir, p["target"], t0) if static else tr.point(p["target"], t0)
                    P1 = point(ir, p["target"], t1) if static else tr.point(p["target"], t1)
                    x0, y0, d0 = tr.project(cam, P0, t0); x1, y1, d1 = tr.project(cam, P1, t0)
                    dx, dy = x1 - x0, y1 - y0
                    values = {"dx": dx, "dy": dy}
                    margin = p.get("min_delta", 0)
                    passed = (np.isfinite([dx, dy]).all() and d0 > 0 and d1 > 0
                              and (p.get("x") is None or dx * p["x"] > margin)
                              and (p.get("y") is None or dy * p["y"] > margin))
                else:
                    a, b = p["axis"]
                    a, b = np.asarray(a), np.asarray(b)
                    v = b - a
                    if np.linalg.norm(v[:2]) < 1e-8:
                        _fail("HARD_CONFLICT", "action axis has zero horizontal length")
                    side = p.get("side")
                    for f in frames:
                        C = tr.cam_pos(cam, f / ir.fps) - a
                        values.append(float(v[0] * C[1] - v[1] * C[0]))
                    if side is None and values:
                        side = 1 if values[0] > 0 else -1
                    passed = all(v * side > p.get("margin", 1e-8) for v in values)
                verdicts.append(passed)
            results.append(_result(c["id"], "pass" if verdicts and all(verdicts) else "fail", kind, values, p, c.get("tolerance"), frames, c.get("strength", "hard")))
        except (IRError, KeyError, IndexError, TypeError, ValueError) as exc:
            results.append(_result(c["id"], "unsupported" if static else "unobservable", str(exc), strength=c.get("strength", "hard")))
    return results


def _rigid_z(frame_map, p):
    th = math.radians(float(frame_map.get("theta_deg", 0.0)))
    t = np.asarray(frame_map.get("translation_m", [0, 0, 0]), float)
    x, y, z = (float(v) for v in p)
    return np.asarray([math.cos(th) * x - math.sin(th) * y, math.sin(th) * x + math.cos(th) * y, z]) + t


def _waypoint_plan_rows(ir):
    """waypoint_at (reference intent): static residual of the planned target position at t, the declared frame map
    must be rigid (rotation about Z + translation, scale exactly 1), and every required intent must be bound."""
    results = []
    bound = set()
    for c in ir.constraints:
        kind, p = _constraint(c)
        if kind != "waypoint_at":
            continue
        src = c.get("source_intent") or {}
        bound.add(src.get("intent_id"))
        strength = c.get("strength", "hard")
        fm = src.get("frame_map")
        if fm is not None:
            rigid = fm.get("kind") == "rigid_z" and abs(float(fm.get("scale", 1.0)) - 1.0) <= 1e-12
            ok = rigid
            if rigid and p.get("source_position") is not None:
                d = float(np.linalg.norm(_rigid_z(fm, p["source_position"]) - np.asarray(p["position"], float)))
                ok = d <= 1e-6
            results.append(_result(f"frame_map:{c['id']}", "pass" if ok else "fail",
                                   "sidecar -> IR frame map is one rigid transform (no scale) and reproduces position",
                                   fm, strength=strength))
        try:
            t = float(p["t"])
            P = point(ir, p["target"], t)
            err = float(np.linalg.norm(P - np.asarray(p["position"], float)))
            tol = float(p["tol_m"])
            results.append(_result(c["id"], "pass" if err <= tol else "fail", "planned target position at t (waypoint_at)",
                                   {"err_m": err, "planned": P.tolist()}, p["position"], tol,
                                   [int(round(t * ir.fps))], strength))
        except (IRError, KeyError, TypeError, ValueError) as exc:
            results.append(_result(c["id"], "fail", f"waypoint_at plan check: {exc}", strength=strength))
    ri = (ir.provenance or {}).get("reference_intent") or {}
    for iid in ri.get("required") or []:
        why = (ri.get("unplannable") or {}).get(iid)
        ok = iid in bound
        # soft: an unbound user intent does not starve the take of dailies, it only blocks approval (plan issue)
        results.append(_result(f"intent_bound:{iid}", "pass" if ok else "fail",
                               "user-authored reference intent bound into the plan" if ok else
                               ("reported unplannable: " + why if why else "user-authored reference intent not bound"),
                               strength="soft"))
    return results


def plan_check(ir: ControlIR | dict) -> dict:
    try:
        ir = resolve(ir)
    except IRError as exc:
        revision = ir.get("revision", 0) if isinstance(ir, dict) else ir.revision
        return {"revision": revision, "observation": "plan", "constraint_results": [
            _result(f"resolve:{i}", "unsupported" if d["code"] == "UNSUPPORTED_CAPABILITY" else "fail", f"{d['code']}: {d['message']}")
            for i, d in enumerate(exc.diagnostics)], "release_gate": False}
    results = [_result("resolve", "pass", "stable IDs, frames, units and DAG validated")]
    for e in ir.entities:
        ms = sorted((m for m in ir.motions if m["actor_id"] == e["id"]), key=lambda m: m["interval"][0])
        for a, b in zip(ms, ms[1:]):
            if a["interval"][1] > b["interval"][0] + 1e-9:
                results.append(_result(f"root_write:{a['id']}:{b['id']}", "fail", "overlapping root write intervals"))
            if abs(a["interval"][1] - b["interval"][0]) <= 1e-9:
                tau = b["interval"][0]
                dp = np.asarray(sample(a["root_path"], tau)) - np.asarray(sample(b["root_path"], tau))
                dy = sample(a["root_orientation"], tau) - sample(b["root_orientation"], tau)
                tol = b.get("transition", {}).get("position_tolerance", 0.01)
                yt = b.get("transition", {}).get("yaw_tolerance", 1.0)
                passed = abs(dp[2]) <= 0.01 and np.linalg.norm(dp) <= tol and abs(dy) <= yt
                results.append(_result(f"join:{a['id']}:{b['id']}", "pass" if passed else "fail", "analytic one-sided C0 limits (not adjacent-frame dz)",
                                       {"delta_xyz": dp.tolist(), "signed_yaw_delta": dy}, tolerance={"xyz_m": tol, "z_m": 0.01, "yaw_deg": yt}))
    n_frames = int(round(ir.world_duration * ir.fps))
    for m in ir.motions:
        t0, t1 = m["interval"]
        # The actual-trace phase observer needs >= 2 frame samples; a shorter segment would pass here and then
        # block every take at the pre-raster gate as "unobservable". Catch it while the Planner can still merge it.
        f0, f1 = event_window(t0, t1, ir.fps, n_frames)
        if len(range(f0, min(f1 + 1, n_frames))) < 2:
            results.append(_result(f"observable:{m['id']}", "fail",
                                   f"segment {t0:g}-{t1:g} s covers fewer than 2 frames at {ir.fps:g} fps; "
                                   "merge it into a neighbour or lengthen it"))
        for fld in ("root_path", "root_orientation", "phase"):
            c = m[fld]
            if c["keys"][0]["t"] > t0 + 1e-9 or c["keys"][-1]["t"] < t1 - 1e-9:
                results.append(_result(f"coverage:{m['id']}:{fld}", "fail", "curve lacks explicit action endpoints"))
        phases = [k["value"] for k in m["phase"]["keys"]]
        results.append(_result(f"phase_plan:{m['id']}", "pass" if all(0 <= x <= 1 for x in phases) and all(a <= b for a, b in zip(phases, phases[1:])) else "fail", "phase range and monotonicity (not observation)"))
        times = sorted({t0, t1} | {k["t"] for k in m["root_path"]["keys"] if t0 <= k["t"] <= t1})
        P = np.asarray([sample(m["root_path"], t) for t in times])
        speed = m.get("speed_range")
        if speed:
            dims = 2 if speed.get("metric") == "horizontal" else 3
            distances = np.linalg.norm(np.diff(P[:, :dims], axis=0), axis=1)
            vals = [float(sum(distances) / (t1 - t0))] if speed.get("scope") == "mean" else (distances / np.diff(times)).tolist()
            if speed.get("scope") == "instant" and m["root_path"].get("interpolation", "linear") != "linear":
                results.append(_result(f"speed:{m['id']}", "unsupported", "instant speed for nonlinear curves requires analytic evaluator"))
            else:
                passed = all((speed.get("min") is None or v >= speed["min"] - 1e-9) and (speed.get("max") is None or v <= speed["max"] + 1e-9) for v in vals)
                results.append(_result(f"speed:{m['id']}", "pass" if passed else "fail", "plan speed range", vals, speed))
        for condition in m.get("end_condition", []):
            p = condition.get("params", {})
            kind = condition["kind"]
            if kind == "position":
                residual = float(np.linalg.norm(P[-1] - np.asarray(p["target"])))
            elif kind == "facing":
                residual = abs((sample(m["root_orientation"], t1) - p["target"] + 180) % 360 - 180)
            else:
                continue
            results.append(_result(f"endpoint:{m['id']}:{kind}", "pass" if residual <= p["tolerance"] else "fail", "endpoint residual", residual, p["target"], p["tolerance"]))
    def node_times(node):
        obj = ir.get(node["kind"] + "s", node["id"])
        return obj.get("interval", [obj.get("at", 0), obj.get("at", 0)])
    for dependency in ir.dependencies:
        a0, a1 = node_times(dependency["predecessor"])
        b0, b1 = node_times(dependency["successor"])
        relation = dependency["relation"]
        if relation == "requires_pass":
            continue
        lag = b0 - (a1 if relation == "after_completion" else a0)
        low, high = dependency["lag_range"]
        results.append(_result(f"dependency:{dependency['id']}", "pass" if low <= lag <= high else "fail", "declared dependency lag feasibility", lag, dependency["lag_range"]))
    for ev in ir.events:
        start = ev.get("at", ev.get("interval", [0, 0])[0])
        for dep in ev.get("dependencies", []):
            before = ir.get("events", dep)
            end = before.get("at", before.get("interval", [0, 0])[1])
            results.append(_result(f"event_dag:{dep}:{ev['id']}", "pass" if end <= start + 1e-9 else "fail", "required predecessor completion before start", {"predecessor_end": end, "successor_start": start}))
    shots = sorted(ir.shots, key=lambda s: s["output_interval"][0])
    if not shots:
        results.append(_result("shot_coverage", "fail", "at least one explicit shot required"))
    else:
        gap = shots[0]["output_interval"][0] != 0 or abs(shots[-1]["output_interval"][1] - ir.world_duration) > 1e-9 or any(abs(a["output_interval"][1] - b["output_interval"][0]) > 1e-9 for a, b in zip(shots, shots[1:]))
        results.append(_result("shot_coverage", "fail" if gap else "pass", "output timeline coverage"))
        for shot in shots:
            cam = ir.get("cameras", shot["camera_id"])
            a, b = shot["output_interval"]
            if cam["interval"][0] > a or cam["interval"][1] < b:
                results.append(_result(f"shot_camera:{shot['id']}", "fail", "camera interval does not cover shot"))
            mapping = shot.get("world_time_map", {})
            if mapping.get("keys") and any(abs(k["output_t"] - k["world_t"]) > 1e-9 for k in mapping["keys"]):
                results.append(_result(f"time_map:{shot['id']}", "unsupported", "ellipsis world-time map lowering not implemented"))
    try:
        results.extend(_camera_constraints(ir, _planned_trace(ir), static=True))
    except IRError as exc:
        results.append(_result("camera_geometry", "fail", str(exc)))
    results.extend(_waypoint_plan_rows(ir))
    results.extend(_grounding_plan_rows(ir))
    if _camera_by_coder():
        cam_ids = {c["id"] for c in ir.constraints if _constraint(c)[0] in _CAMERA_KINDS}
        for r in results:
            if r["id"] in cam_ids and r.get("strength", "hard") == "hard":
                r["strength"] = "soft"
                r["message"] = f"{r.get('message', '')} [advisory: camera_owner=coder, checked on the actual trace]"
    return _report(ir, results, "plan")


# ----------------------------------------------------------------------------------- reference-grounding predicates
# Written only by the Planner's grounding binding tools (agents/planner.py, intent/binding.py); an IR without them is
# checked exactly as before. Every predicate is registered in BOTH layers: plan_check (planned roots / props / cameras)
# and contract_check (actual Trace.roots / prop_root / cam_mats / project). Missing data -> unobservable, never pass.
GROUNDING_PREDICATES = ("region_at", "facing_within", "route_sequence", "camera_pose_region", "not_in_view",
                        "shot_sequence", "intent_param")
_PLAN_EVALUATED = {"screen_region", "projected_motion", "axis_side", "waypoint_at"}   # rows plan_check evaluates elsewhere


def _angdiff(a, b):
    if not np.isfinite([float(a), float(b)]).all():
        raise ValueError("orientation observer lacks finite yaw")
    return abs((float(a) - float(b) + 180.0) % 360.0 - 180.0)


def _poly(p):
    P = np.asarray(p, float)
    if P.ndim != 2 or P.shape[0] < 3 or P.shape[1] != 2 or not np.isfinite(P).all():
        raise ValueError("region polygon needs >= 3 finite [x, y] points")
    return P


def _inside(q, P) -> bool:
    x, y = float(q[0]), float(q[1])
    ins = False
    for (x0, y0), (x1, y1) in zip(P, np.roll(P, -1, axis=0)):
        if (y0 > y) != (y1 > y) and x < x0 + (y - y0) * (x1 - x0) / (y1 - y0):
            ins = not ins
    return ins


def _poly_dist(q, P) -> float:
    """0 inside (boundary included), else the distance to the polygon's edges (metres, XY)."""
    q = np.asarray(q[:2], float)
    if q.shape != (2,) or not np.isfinite(q).all():
        raise ValueError("region observer lacks finite XY coordinates")
    best = float("inf")
    for a, b in zip(P, np.roll(P, -1, axis=0)):
        ab = b - a
        w = float(np.clip(np.dot(q - a, ab) / max(np.dot(ab, ab), 1e-18), 0.0, 1.0))
        best = min(best, float(np.linalg.norm(q - (a + w * ab))))
    return 0.0 if best <= 1e-9 or _inside(q, P) else best


def _frames_of(ir, interval):
    f0, f1 = event_window(*interval, ir.fps, ir.nframes)
    return list(range(f0, min(f1 + 1, ir.nframes)))


def _plan_yaw(ir, id, t):
    e = ir.get("entities", id)
    if e["category"] == "person":
        m = _motion(ir, id, t)
        if m:
            return float(sample(m["root_orientation"], t))
    tf = e.get("transform", {})
    if "orientation" in tf:
        return float(sample(_const_curve(tf["orientation"]), t))
    return _yaw(e["initial_transform"]["orientation"])


def _cam_frames_plan(ir, camera_id, interval):
    """Frames where camera_id films (its shots) inside interval; a camera without shots: its own interval."""
    want = set(_frames_of(ir, interval))
    shots = [s for s in ir.shots if s["camera_id"] == camera_id]
    if not shots:
        cam = ir.get("cameras", camera_id)
        return sorted(want & set(_frames_of(ir, cam["interval"])))
    return sorted(want & {f for s in shots for f in _frames_of(ir, s["output_interval"])})


def _cam_windows_actual(ir, tr, camera_id, interval, aliases):
    """[(trace camera name, frames)] of camera_id's shots inside interval (DSL: one trace camera per shot)."""
    want = set(_frames_of(ir, interval))
    al = (aliases or {}).get("cameras", {}).get(camera_id, camera_id)
    out = []
    for s in sorted((s for s in ir.shots if s["camera_id"] == camera_id), key=lambda s: s["output_interval"][0]):
        name = al.get(s["id"]) if isinstance(al, dict) else al
        frames = sorted(want & set(_frames_of(ir, s["output_interval"])))
        if frames:
            out.append((name, frames))
    if not ir.shots or not any(s["camera_id"] == camera_id for s in ir.shots):
        name = next(iter(al.values())) if isinstance(al, dict) and len(al) == 1 else al
        out.append((name, sorted(want)))
    return out


def _g_points_plan(ir, target, frames):
    return np.asarray([entity_position(ir, target, f / ir.fps)[:2] for f in frames], float)


def _g_points_actual(tr, eid, frames):
    """(observer, Nx2 xy) of a target on the actual trace: actor root, prop root (pos_t / loc), else the bbox centre
    (a labelled, biased observer)."""
    if eid in tr.actors:
        roots = tr.roots(eid)
        if len(roots) <= max(frames):
            raise ValueError("actual root trace lacks required frames")
        return "actor_root", roots[frames, :2]
    if eid in tr.props:
        if tr.prop_root(eid, frames[0] / tr.fps) is not None:
            return "prop_root", np.asarray([tr.prop_root(eid, f / tr.fps)[:2] for f in frames], float)
        return "bbox_center", np.asarray([tr.point(eid, f / tr.fps)[:2] for f in frames], float)
    raise KeyError(f"target {eid!r} not in the actual trace")


def _region_rows(p, pts, frames, fps):
    P = _poly(p["region_poly"])
    tol = float(p.get("tol_m", 0.0))
    want_in = p.get("mode", "inside") == "inside"
    d = np.asarray([_poly_dist(q, P) for q in pts])
    ok = (d <= tol) if want_in else (d > tol)
    bad = [frames[k] for k in np.nonzero(~ok)[0]]
    return not bad, {"bad_frames": bad[:8], "n_bad": len(bad), "max_dist_m": float(d.max()) if len(d) else None,
                     "first_bad_s": bad[0] / fps if bad else None}


def _route_eval(p, pts, frames, fps):
    if not len(pts) or not np.isfinite(pts).all():
        raise ValueError("route observer lacks finite root samples")
    regions = [_poly(r) for r in p.get("regions") or []]
    avoid = [_poly(a) for a in p.get("avoid") or []]
    radius = float(p.get("radius_m", 0.0))
    vmax = p.get("max_speed_mps")
    nxt, clash, fast = 0, [], []
    for k, q in enumerate(pts):
        if k and vmax is not None:
            v = float(np.linalg.norm(q - pts[k - 1])) * fps / max(frames[k] - frames[k - 1], 1)
            if v > float(vmax):
                fast.append([frames[k], round(v, 3)])
        while nxt < len(regions) and _poly_dist(q, regions[nxt]) <= 0.0:
            nxt += 1
        for j, A in enumerate(avoid):
            dd = _poly_dist(q, A)
            if dd < radius:
                clash.append([frames[k], j, round(dd, 3)])
    ok = nxt == len(regions) and not clash and not fast
    return ok, {"regions_reached": f"{nxt}/{len(regions)}", "clearance_violations": clash[:5], "n_clearance": len(clash),
                "speed_violations": fast[:5], "n_speed": len(fast),
                "observer_note": "root disc of radius_m vs avoid footprints: an approximation, not a whole-body contact test"}


def _pose_eval(p, mats, frames):
    P = _poly(p["region_poly"])
    worst_yaw, worst_tilt, outside = 0.0, None, []
    for f, M in zip(frames, mats):
        M = np.asarray(M, float)
        if M.shape != (4, 4) or not np.isfinite(M).all():
            raise ValueError("camera observer lacks a finite 4x4 matrix")
        pos, fwd = M[:3, 3], -M[:3, 2]
        if _poly_dist(pos, P) > float(p.get("tol_m", 0.0)):
            outside.append(f)
        h = math.degrees(math.atan2(fwd[1], fwd[0]))
        tilt = math.degrees(math.atan2(fwd[2], math.hypot(fwd[0], fwd[1])))
        if p.get("yaw_deg") is not None:
            worst_yaw = max(worst_yaw, _angdiff(h, p["yaw_deg"]))
        if p.get("pitch_sign"):
            worst_tilt = tilt if worst_tilt is None else (max(worst_tilt, tilt) if p["pitch_sign"] < 0 else min(worst_tilt, tilt))
    ok = not outside and (p.get("yaw_deg") is None or worst_yaw <= float(p.get("tol_deg", 0)))
    if p.get("pitch_sign") and worst_tilt is not None:
        ok = ok and worst_tilt * float(p["pitch_sign"]) > 0
    return ok, {"frames_outside_region": outside[:8], "n_outside": len(outside), "max_heading_err_deg": worst_yaw,
                "extreme_tilt_deg": worst_tilt}


MUST_SEE_SHARE, MUST_SEE_BODY = 0.6, 0.3    # = checks.shot_contract FOCUS_SHARE / BODY_IN (one ruler)


def _whole_frame(region) -> bool:
    return region is not None and [float(v) for v in region] == [0.0, 0.0, 1.0, 1.0]


def _must_see_rows(tr, cam, target, frames, fps):
    """[[frame, seen]] for a must-see target: a person is seen when its head or >= MUST_SEE_BODY of its body
    points project into the frame (and it is on set); a prop when any part of its bbox is in view."""
    out = []
    for f in frames:
        t = f / fps
        if target in tr.actors:
            if not tr.visible(target, t):
                out.append([f, False])
                continue
            pts = tr.body_points(target, t) if tr.actors[target].get("joints") else [tr.root(target, t)]
            share = sum(_in_view(tr.project(cam, q, t)) for q in pts) / max(len(pts), 1)
            try:
                head = _in_view(tr.project(cam, tr.point(f"{target}.head", t), t))
            except (KeyError, ValueError, IndexError):
                head = False
            out.append([f, bool(head or share >= MUST_SEE_BODY)])
        elif target in tr.props:
            out.append([f, bool(_box_in_view(tr, cam, *tr.prop_bbox(target, t), t))])
        else:
            raise KeyError(f"target {target!r} not in the actual trace")
    return out


def _in_view(xyd):
    x, y, d = xyd
    return bool(np.isfinite([x, y]).all() and d > 0 and 0 <= x <= 1 and 0 <= y <= 1)


def _box_in_view(tr, cam, lo, hi, t, n=5) -> bool:
    """An AABB is in view if a point of an n^3 grid on it projects into the frame, or a ray through a 3x3 grid of
    screen points hits it (a box close to the lens can fill the frame with every sample point outside)."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    if not np.isfinite([lo, hi]).all() or not np.isfinite(tr.cam_matrix(cam, t)).all():
        raise ValueError("not_in_view observer lacks finite bbox / camera data")
    g = [np.linspace(lo[k], hi[k], n) for k in range(3)]
    if any(_in_view(tr.project(cam, [x, y, z], t)) for x in g[0] for y in g[1] for z in g[2]):
        return True
    M = tr.cam_matrix(cam, t)
    R, C, fx = M[:3, :3], M[:3, 3], tr.fx(cam, t)
    for sx in (0.02, 0.5, 0.98):
        for sy in (0.02, 0.5, 0.98):
            d = R @ np.asarray([(sx * tr.W - tr.W / 2) / fx, -(sy * tr.H - tr.H / 2) / fx, -1.0])
            with np.errstate(divide="ignore", invalid="ignore"):
                t0, t1 = (lo - C) / d, (hi - C) / d
            tn, tf = np.nanmax(np.minimum(t0, t1)), np.nanmin(np.maximum(t0, t1))
            if tf >= max(tn, 1e-6):
                return True
    return False


def _shot_order_plan(ir, p):
    shots = sorted(ir.shots, key=lambda s: s["output_interval"][0])
    cams = [s["camera_id"] for s in shots]
    ok = cams == list(p["cameras"]) and (not p.get("shots") or [s["id"] for s in shots] == list(p["shots"]))
    # a shot sits in its window up to a tolerance, and a GAP between two windows belongs to the earlier one: a
    # reference timeline is rounded and gappy ("0-2, 5-8, 8-12 s") and no gapless shot list fits it exactly
    from ..intent.binding import rescale_windows

    wins = list(p.get("windows") or [])
    scaled = None if p.get("rescaled") else rescale_windows(wins, float(ir.world_duration),
                                                            whole=len(p["cameras"]) == len(shots))
    wins = scaled or wins           # plans bound before the rescale (reference timeline past the clip end)
    late, cuts = [], []
    given = [(k, w) for k, w in enumerate(wins[:len(shots)]) if w is not None]
    for j, (k, w) in enumerate(given):
        s, w0, w1 = shots[k], float(w[0]), float(w[1])
        nxt = [float(v[0]) for _, v in given[j + 1:] if float(v[0]) >= w1 - 1e-9]    # the next window after this one
        end = max(w1, nxt[0]) if nxt else w1
        tol = max(CUT_TOL_S, CUT_TOL_REL * (w1 - w0))
        a, b = (float(x) for x in s["output_interval"])
        cuts.append({"shot": s["id"], "interval": [a, b], "window": [w0, round(end, 6)], "tol_s": round(tol, 3)})
        if a < w0 - tol or b > end + tol:
            late.append(s["id"])
    return ok and not late, {"planned_cameras": cams, "planned_shots": [s["id"] for s in shots], "outside_window": late,
                             "cuts": cuts, **({"windows_rescaled": scaled} if scaled else {})}


CUT_TOL_S, CUT_TOL_REL = 0.5, 0.15     # shot_sequence: a shot may overhang its window by this much


def _param_path(ir, path):
    parts = path.split(".")
    if len(parts) == 4 and parts[0] == "cameras" and parts[2:] == ["intrinsics", "focal"]:
        return "focal", parts[1]
    if len(parts) == 3 and parts[0] == "entities" and parts[2] == "size_xy_sorted":
        return "size", parts[1]
    if len(parts) == 3 and parts[0] == "motions" and parts[2] == "mean_speed":
        return "speed", parts[1]
    raise ValueError(f"intent_param path {path!r} is not supported")


def _in_range(v, rng):
    if isinstance(rng[0], (list, tuple)):
        return len(v) == len(rng) and all(lo - 1e-9 <= x <= hi + 1e-9 for x, (lo, hi) in zip(v, rng))
    return rng[0] - 1e-9 <= v <= rng[1] + 1e-9


def _intent_param_plan(ir, c, p):
    kind, id = _param_path(ir, p["ir_path"])
    if kind == "focal":
        vals = [float(k["value"]) for k in ir.get("cameras", id)["intrinsics"]["focal"]["keys"]]
        return all(_in_range(v, p["range"]) for v in vals), vals
    if kind == "size":
        size = ir.get("entities", id).get("size")
        if not size:
            raise ValueError(f"entity {id} has no size")
        v = sorted([float(size[0]), float(size[1])], reverse=True)
        return _in_range(v, p["range"]), v
    m = ir.get("motions", id)
    t0, t1 = m["interval"]
    times = sorted({t0, t1} | {k["t"] for k in m["root_path"]["keys"] if t0 <= k["t"] <= t1})
    P = np.asarray([sample(m["root_path"], t)[:2] for t in times])
    v = float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum() / (t1 - t0))
    return _in_range(v, p["range"]), v


def _grounding_plan_rows(ir):
    results = []
    for c in ir.constraints:
        kind, p = _constraint(c)
        if kind not in GROUNDING_PREDICATES:
            # plan_check has no generic unknown-predicate row; a grounding-sourced row the plan layer cannot evaluate
            # must not pass silently (rows without a grounding source keep the old behaviour)
            if (c.get("source_intent") or {}).get("grounding_digest") is not None and kind not in _PLAN_EVALUATED:
                results.append(_result(c["id"], "unsupported", f"predicate {kind!r} has no plan-layer evaluator",
                                       strength=c.get("strength", "hard")))
            continue
        strength = c.get("strength", "hard")
        frames = _frames_of(ir, c.get("interval", [0, ir.world_duration]))
        try:
            if kind == "region_at":
                ok, m = _region_rows(p, _g_points_plan(ir, p["target"], frames), frames, ir.fps)
            elif kind == "facing_within":
                err = [_angdiff(_plan_yaw(ir, p["target"], f / ir.fps), p["yaw_deg"]) for f in frames]
                ok, m = bool(err) and max(err) <= float(p["tol_deg"]), {"max_err_deg": max(err) if err else None}
            elif kind == "route_sequence":
                ok, m = _route_eval(p, _g_points_plan(ir, p["target"], frames), frames, ir.fps)
            elif kind == "camera_pose_region":
                cam = ir.get("cameras", p["camera_id"])
                fr = _cam_frames_plan(ir, p["camera_id"], c["interval"])
                if not fr:
                    raise ValueError(f"camera {p['camera_id']} films no frame inside the interval")
                ok, m = _pose_eval(p, [camera_matrix(ir, cam, f / ir.fps) for f in fr], fr)
            elif kind == "not_in_view":
                tr = _planned_trace(ir)
                fr = _cam_frames_plan(ir, p["camera_id"], c["interval"])
                ent = ir.get("entities", p["target"])
                size = ent.get("size")
                if not size or ent.get("parts") or ent.get("preset"):
                    results.append(_result(c["id"], "unobservable", "not_in_view: no reliable planned entity extent; "
                                           "a root outside the frame does not prove the entity is outside", strength=strength))
                    continue
                seen = []
                for f in fr:
                    t = f / ir.fps
                    origin = entity_position(ir, p["target"], t)
                    if size:
                        corners = np.asarray([[x, y, z] for x in (-size[0] / 2, size[0] / 2)
                                              for y in (-size[1] / 2, size[1] / 2) for z in (0, size[2])])
                        corners = corners @ _rot(_plan_yaw(ir, p["target"], t)).T + origin
                        visible = _box_in_view(tr, p["camera_id"], corners.min(0), corners.max(0), t)
                    else:
                        visible = _in_view(tr.project(p["camera_id"], origin, t))
                    if visible:
                        seen.append(f)
                ok, m = bool(fr) and not seen, {"frames_in_view": seen[:8], "n_in_view": len(seen), "n_frames": len(fr),
                                                "note": "sampled planned bbox + screen rays; frustum only, no occlusion or exact intersection proof"}
            elif kind == "shot_sequence":
                ok, m = _shot_order_plan(ir, p)
            else:
                ok, m = _intent_param_plan(ir, c, p)
            results.append(_result(c["id"], "pass" if ok else "fail", f"{kind} (plan)", m, p, p.get("tol_deg"),
                                   frames, strength))
        except (IRError, KeyError, IndexError, TypeError, ValueError) as exc:
            results.append(_result(c["id"], "fail", f"{kind} plan check: {exc}", strength=strength))
    return results


def _grounding_actual_rows(ir, tr, aliases=None):
    results = []
    ents = (aliases or {}).get("entities", {})
    coder_cam = _camera_by_coder()
    for c in ir.constraints:
        kind, p = _constraint(c)
        if kind not in GROUNDING_PREDICATES:
            continue
        strength = c.get("strength", "hard")
        frames = _frames_of(ir, c.get("interval", [0, ir.world_duration]))
        try:
            if not frames or max(frames) >= tr.n_frames:
                raise ValueError("actual trace lacks the constraint's frames")
            if kind == "region_at":
                observer, pts = _g_points_actual(tr, ents.get(p["target"], p["target"]), frames)
                ok, m = _region_rows(p, pts, frames, tr.fps)
                m["observer"] = observer
                if observer == "bbox_center":
                    m["observer_note"] = ("the trace keeps no root for this (static) prop: the world-AABB centre is "
                                          "used, biased for asymmetric / rotated props; position only")
            elif kind == "facing_within":
                eid = ents.get(p["target"], p["target"])
                if eid not in tr.actors:
                    raise KeyError(f"no actual yaw observer for {p['target']!r} (persons only)")
                err = [_angdiff(y, p["yaw_deg"]) for y in tr.yaws(eid)[frames]]
                ok, m = max(err) <= float(p["tol_deg"]), {"max_err_deg": max(err), "observer": "actor_yaw"}
            elif kind == "route_sequence":
                eid = ents.get(p["target"], p["target"])
                if eid not in tr.actors:
                    raise KeyError(f"route target {p['target']!r} is not an actor in the actual trace")
                ok, m = _route_eval(p, tr.roots(eid)[frames, :2], frames, tr.fps)
            elif kind == "camera_pose_region":
                ok, m = True, {"windows": []}
                for name, fr in _cam_windows_actual(ir, tr, p["camera_id"], c["interval"], aliases):
                    if name not in tr.cameras:
                        raise KeyError(f"actual camera {name!r} for {p['camera_id']} missing")
                    o, mm = _pose_eval(p, tr.cam_mats(name)[fr], fr)
                    ok = ok and o
                    m["windows"].append({"camera": name, **mm})
                if not m["windows"]:
                    raise ValueError(f"camera {p['camera_id']} films no frame inside the interval")
            elif kind == "not_in_view":
                eid = ents.get(p["target"], p["target"])
                ent = ir.get("entities", p["target"])
                if not ent.get("size") or ent.get("parts") or ent.get("preset"):
                    raise ValueError("no reliable planned entity extent; root-only exclusion is not observable")
                seen, n = [], 0
                for name, fr in _cam_windows_actual(ir, tr, p["camera_id"], c["interval"], aliases):
                    if name not in tr.cameras:
                        raise KeyError(f"actual camera {name!r} for {p['camera_id']} missing")
                    for f in fr:
                        t = f / tr.fps
                        if eid in tr.actors:
                            pts = tr.body_points(eid, t) if tr.actors[eid].get("joints") else [tr.root(eid, t)]
                            vis = any(_in_view(tr.project(name, q, t)) for q in pts)
                        elif eid in tr.props:
                            vis = _box_in_view(tr, name, *tr.prop_bbox(eid, t), t)
                        else:
                            raise KeyError(f"target {p['target']!r} not in the actual trace")
                        n += 1
                        if vis:
                            seen.append(f)
                if not n:
                    raise ValueError(f"camera {p['camera_id']} films no frame inside the interval")
                ok, m = not seen, {"frames_in_view": seen[:8], "n_in_view": len(seen), "n_frames": n,
                                   "note": "actual projection of body points / bbox grid + screen rays into the bbox; no occlusion test"}
            elif kind == "shot_sequence":
                shots = sorted(ir.shots, key=lambda s: s["output_interval"][0])
                plan_ok, m = _shot_order_plan(ir, p)
                starts, bad = [], []
                for s in shots:
                    sid = (aliases or {}).get("shots", {}).get(s["id"], s["id"])
                    exp = list(event_window(*s["output_interval"], ir.fps, ir.nframes))
                    act = tr.shots.get(sid, {}).get("frames")
                    if act is None:
                        raise KeyError(f"actual shot {sid!r} missing")
                    name = (aliases or {}).get("cameras", {}).get(s["camera_id"], s["camera_id"])
                    name = name.get(s["id"]) if isinstance(name, dict) else name
                    fr = list(range(exp[0], exp[1] + 1))
                    cam = ir.get("cameras", s["camera_id"])
                    if coder_cam:   # the planned camera is a seed (cf. camera_track): order + cut frames only
                        if name not in tr.cameras:
                            raise KeyError(f"actual camera {name!r} for {s['camera_id']} missing")
                        res = None
                    else:
                        res = float(np.max(np.abs(tr.cam_mats(name)[fr] - np.asarray([camera_matrix(ir, cam, f / ir.fps) for f in fr]))))
                    if act != exp or (res is not None and res > cam.get("matrix_tolerance", 1e-5)):
                        bad.append({"shot": s["id"], "frames": act, "expected": exp, "matrix_residual": res})
                    starts.append(act[0])
                ok = plan_ok and not bad and all(a < b for a, b in zip(starts, starts[1:]))
                m.update(actual_mismatch=bad[:5], **({"matrix": "not compared (camera_owner=coder)"} if coder_cam else {}))
            else:
                pk, id = _param_path(ir, p["ir_path"])
                if pk == "focal":
                    vals = []
                    for name, fr in _cam_windows_actual(ir, tr, id, c["interval"], aliases):
                        vals += [float(v) for v in np.asarray(tr.cameras[name]["lens"])[fr]]
                    if not vals:
                        raise ValueError(f"no actual lens samples for camera {id}")
                    ok, m = all(_in_range(v, p["range"]) for v in vals), {"min": min(vals), "max": max(vals)}
                elif pk == "size":
                    eid = ents.get(id, id)
                    yaw = _plan_yaw(ir, id, frames[0] / ir.fps)
                    if eid not in tr.props or _angdiff(yaw, round(yaw / 90.0) * 90.0) > 0.5:
                        raise ValueError(f"size of {id}: no axis-aligned actual bbox (yaw {yaw:g}°) to measure")
                    lo, hi = tr.prop_bbox(eid, frames[0] / tr.fps)
                    v = sorted((np.asarray(hi) - np.asarray(lo))[:2].tolist(), reverse=True)
                    ok, m = _in_range(v, p["range"]), {"bbox_xy_sorted": v, "observer": "axis-aligned bbox extent"}
                else:
                    mo = ir.get("motions", id)
                    eid = ents.get(mo["actor_id"], mo["actor_id"])
                    fr = _frames_of(ir, mo["interval"])
                    R = tr.roots(eid)[fr, :2]
                    v = float(np.linalg.norm(np.diff(R, axis=0), axis=1).sum() / max((fr[-1] - fr[0]) / tr.fps, 1e-9))
                    ok, m = _in_range(v, p["range"]), {"mean_speed_mps": v, "observer": "actual root"}
            results.append(_result(c["id"], "pass" if ok else "fail", f"{kind} (actual)", m, p, p.get("tol_deg"),
                                   frames, strength))
        except (IRError, KeyError, IndexError, TypeError, ValueError) as exc:
            results.append(_result(c["id"], "unobservable", f"{kind}: {exc}", strength=strength))
    return results


def _const_curve(value):
    """Transform orientation/scale may be authored as a plain scalar/vector constant."""
    return value if isinstance(value, dict) and "keys" in value else curve(value)


def _track(ir, e):
    rows = []
    pose_pipeline = (e["category"] == "person" and _motion_router_on()
                     and any(m["actor_id"] == e["id"] and m.get("pose_source") for m in ir.motions))
    if pose_pipeline:
        from ..motion.pose import procedural_gait

        gait = procedural_gait([entity_position(ir, e["id"], f / ir.fps) for f in range(ir.nframes)],
                               ir.fps, e.get("height"))
    for f in range(ir.nframes):
        t = f / ir.fps
        tf = e["initial_transform"]
        row = {"t": t, "pos": entity_position(ir, e["id"], t).tolist(), "yaw": _yaw(tf["orientation"])}
        if e["category"] == "person":
            m = _motion(ir, e["id"], t)
            if m:
                row["yaw"] = sample(m["root_orientation"], t)
                # Labels are compiler metadata only; never accepted as observed phase evidence.
                row["action"] = m["action"]
                pose = {j: sample(c, t) for j, c in m.get("local_pose", {}).items()}
                if pose_pipeline:
                    active = m["interval"][0] <= t < m["interval"][1]
                    if active and m.get("pose_source"):
                        pose = {j: pose[j] for j in m["joint_mask"]}
                    elif not (active and m.get("local_pose")):
                        pose = copy.deepcopy(e["pose"]) if "pose" in e else gait[f]
                if pose or pose_pipeline:
                    row["pose"] = pose
            elif pose_pipeline:
                row["pose"] = copy.deepcopy(e["pose"]) if "pose" in e else gait[f]
        transform = e.get("transform", {})
        if "orientation" in transform:
            row["yaw"] = sample(_const_curve(transform["orientation"]), t)
        if "scale" in transform:
            row["scale"] = sample(_const_curve(transform["scale"]), t)
        if "visibility" in e:
            row["visible"] = bool(sample(e["visibility"], t))
        rows.append(row)
    return rows


def _safe_resolution(res) -> list:
    """A resolution the renderer can actually encode.

    ffmpeg/libx264 refuses an odd height ("height not divisible by 2"), and a Planner that writes
    the ASPECT RATIO as the resolution ([16, 9]) renders a 16x9 frame: every rescue attempt of the
    round then dies in the mp4 write and the case is lost. Too small to be a frame size = use the
    default; otherwise round down to even.
    """
    try:
        w, h = int(res[0]), int(res[1])
    except (TypeError, ValueError, IndexError, KeyError):
        return [1344, 768]
    if w < 64 or h < 64:
        return [1344, 768]
    return [w - (w % 2), h - (h % 2)]


def _default_camera(ir, camera_id):
    """A plan without any camera would fail the bake ('camera: needs keys[] with pos') and lose the
    whole round, so the host supplies one: a wide 35 mm three-quarter view of the plan's roots.
    The framing is almost certainly wrong and the Verifier says so - but the take still renders."""
    pts = []
    for e in ir.entities:
        root = (e.get("root") or {}).get("position")
        if root:
            pts.append([float(v) for v in (root[0]["value"] if isinstance(root, list) else root)[:3]])
    cx = sum(p[0] for p in pts) / len(pts) if pts else 0.0
    cy = sum(p[1] for p in pts) / len(pts) if pts else 0.0
    cz = max((p[2] for p in pts), default=1.0)
    t_end = float(ir.nframes) / float(ir.fps)
    return {"id": camera_id, "intrinsics": {"focal": curve(35.0, 0.0, t_end), "resolution": [1344, 768]},
            "extrinsics": {"position": curve([cx, cy - 9.0, cz + 2.0], 0.0, t_end),
                           "look_at": curve([cx, cy, cz], 0.0, t_end)},
            "interval": [0.0, t_end], "up": [0.0, 0.0, 1.0]}


def lower_dsl(ir):
    if not ir.cameras:                        # host-side fallback: never lose a round to a missing camera
        wanted = (ir.shots[0].get("camera_id") if ir.shots else None) or "cam_default"
        ir.cameras.append(_default_camera(ir, wanted))
    scene = {"name": ir.id, "fps": ir.fps, "nframes": ir.nframes,
             "preview_resolution": _safe_resolution(ir.cameras[0]["intrinsics"]["resolution"]),
             "entities": [], "shots": [], "camera": {"keys": []}, "contacts": []}
    aliases = {"entities": {}, "cameras": {}, "shots": {}, "contacts": {}}
    if any((c.get("source_intent") or {}).get("grounding_digest") for c in ir.constraints):
        scene["reference_grounding_trace"] = True
    if _motion_router_on() and any(m.get("pose_source") for m in ir.motions):
        scene["motion_pose_trace"] = True
    for e in ir.entities:
        if e["category"] == "swarm":
            _fail("UNSUPPORTED_CAPABILITY", "registered swarm primitive requires main.js entry", [e["id"]])
        item = {k: copy.deepcopy(e[k]) for k in ("id", "category", "height", "rig", "size", "color", "parts", "pose", "plant", "preset", "preset_params") if k in e}
        item["track"] = _track(ir, e)
        if e.get("attachment"):
            item["attach"] = []
            for a in e["attachment"]:
                to, _, joint = a["to"].partition(".")
                item["attach"].append({"to": to, "joint": joint or "root", "t0": a["interval"][0], "t1": a["interval"][1],
                                       **{k: a[k] for k in ("offset", "rot", "after") if k in a}})
        scene["entities"].append(item)
        aliases["entities"][e["id"]] = e["id"]
    any_roll = any(abs(camera_roll(c, f / ir.fps)) > 1e-8 for c in ir.cameras for f in range(ir.nframes))
    any_up = any(c.get("up") is not None and list(c["up"]) != [0, 0, 1] and "orientation" not in c["extrinsics"]
                 for c in ir.cameras)
    for i, shot in enumerate(sorted(ir.shots, key=lambda s: s["output_interval"][0]), 1):
        cam = ir.get("cameras", shot["camera_id"])
        f0, f1 = event_window(*shot["output_interval"], ir.fps, ir.nframes)
        scene["shots"].append({"shot": i, "start_frame": f0, "end_frame": f1})
        aliases["shots"][shot["id"]] = f"shot{i}"
        aliases["cameras"].setdefault(cam["id"], {})[shot["id"]] = f"cam_shot{i}"
        for f in range(f0, f1 + 1):
            t = f / ir.fps
            M = camera_matrix(ir, cam, t)
            row = {"t": t, "pos": M[:3, 3].tolist(), "look_at": (M[:3, 3] - M[:3, 2]).tolist(), "lens": sample(cam["intrinsics"]["focal"], t)}
            # The DSL holds a field's nearest key outside the keys that carry it, so once any camera rolls (or has
            # a custom up) every key carries the field — otherwise a level camera inherits a neighbour's roll.
            if any_roll:
                row["roll"] = camera_roll(cam, t)
            if any_up:
                row["up"] = [float(x) for x in (cam.get("up") if "orientation" not in cam["extrinsics"]
                                                and cam.get("up") is not None else [0, 0, 1])]
            optics = cam.get("optics", {})
            row.update({k: v for k, v in optics.items() if k in {"fstop", "white_balance_k", "focus_target", "focus_distance", "ev"}})
            if "exposure_s" in optics:
                row["shutter_angle"] = 360 * ir.fps * optics["exposure_s"]
            scene["camera"]["keys"].append(row)
    if not scene["camera"]["keys"]:
        # No shots at all (the plan kept its entities but no shot / camera): the bake needs at least
        # one camera key, so hold the default view for the whole clip instead of losing the round.
        cam = ir.cameras[0]
        for f in (0, max(0, ir.nframes - 1)):
            t = f / ir.fps
            M = camera_matrix(ir, cam, t)
            scene["camera"]["keys"].append(
                {"t": t, "pos": M[:3, 3].tolist(), "look_at": (M[:3, 3] - M[:3, 2]).tolist(),
                 "lens": sample(cam["intrinsics"]["focal"], t)})
    for ev in ir.events:
        for i, c in enumerate(ev.get("contacts", [])):
            if c["mode"] == "observe":
                continue
            t0, t1 = ev["interval"] if "interval" in ev else [ev["at"], ev["at"] + 1 / ir.fps]
            item = {**copy.deepcopy(c), "t0": t0, "t1": t1}
            item.pop("id", None)
            scene["contacts"].append(item)
            aliases["contacts"][f"{ev['id']}:{i}"] = {"a": c["a"], "b": c["b"], "part_a": c["part_a"], "part_b": c["part_b"], "t0": t0, "t1": t1}
    return scene, aliases


def lower_mainjs(ir):
    import json
    js = lambda x: json.dumps(x, ensure_ascii=False, allow_nan=False)
    res = ir.cameras[0]["intrinsics"]["resolution"] if ir.cameras else [1344, 768]
    lines = ["import * as pk from 'pvgkit';", f"const W = pk.world({js({'fps': ir.fps, 'resolution': res, 'duration': ir.world_duration})});"]
    aliases = {"entities": {}, "cameras": {}, "shots": {}, "contacts": {}}
    for i, e in enumerate(ir.entities):
        id = e["id"]; tf = e["initial_transform"]; var = f"e{i}"
        aliases["entities"][id] = id
        if e.get("attachment") or e.get("transform") or e.get("visibility"):
            _fail("UNSUPPORTED_CAPABILITY", "main.js dynamic objects/attachments require a registered lowering primitive", [id])
        if e["category"] == "swarm":
            primitive = e.get("primitive", {})
            if primitive.get("kind") != "pvgkit.swarm":
                _fail("UNSUPPORTED_CAPABILITY", "swarm requires registered pvgkit.swarm primitive", [id])
            p = copy.deepcopy(primitive["params"])
            leader = p.pop("leader_keys", None)
            if leader is None:
                _fail("SCHEMA_ERROR", "registered swarm requires explicit leader_keys", [id])
            lines.append(f"const l{i} = pk.path_leader({js(leader)});")
            lines.append(f"pk.swarm({js(id)}, {{...{js(p)}, leader:l{i}}});")
        elif e["category"] == "person":
            if abs(tf["position"][2]) > 1e-9 or e.get("pose"):
                _fail("UNSUPPORTED_CAPABILITY", "native main.js persons support upright ground locomotion only", [id])
            lines.append(f"const {var}=pk.actor({js(id)}, {js({'height': e['height'], 'pos': tf['position'][:2], 'yaw': _yaw(tf['orientation'])})});")
            for m in sorted((m for m in ir.motions if m["actor_id"] == id), key=lambda m: m["interval"][0]):
                if m.get("local_pose") or m.get("pose_source") or m["action"] not in {"walk", "run", "hold", "stand", "turn"}:
                    _fail("UNSUPPORTED_CAPABILITY", "unsupported native locomotion/pose action", [m["id"]])
                t0, t1 = m["interval"]; p0 = np.asarray(sample(m["root_path"], t0)); p1 = np.asarray(sample(m["root_path"], t1))
                y0, y1 = sample(m["root_orientation"], t0), sample(m["root_orientation"], t1)
                if m["root_path"].get("interpolation", "linear") != "linear" or len(m["root_path"]["keys"]) > 2 or abs(p0[2]) + abs(p1[2]) > 1e-9:
                    _fail("UNSUPPORTED_CAPABILITY", "main.js native motion requires two-key linear ground path", [m["id"]])
                distance = float(np.linalg.norm(p1 - p0))
                if m["action"] in {"walk", "run"}:
                    if abs(y1 - y0) > 1e-9:
                        _fail("UNSUPPORTED_CAPABILITY", "combined native translation and turning unsupported", [m["id"]])
                    direction = math.degrees(math.atan2(p1[1] - p0[1], p1[0] - p0[0])) - y0
                    lines.append(f"{var}.{m['action']}({distance}, {js({'t0': t0, 'duration': t1-t0, 'direction': direction, 'ramp': 0})});")
                elif m["action"] == "turn":
                    if distance > 1e-9:
                        _fail("HARD_CONFLICT", "turn action must be stationary", [m["id"]])
                    lines.append(f"{var}.turn({y1-y0}, {js({'t0':t0, 'duration':t1-t0, 'curve':'linear'})});")
                else:
                    if distance > 1e-9 or abs(y1-y0) > 1e-9:
                        _fail("HARD_CONFLICT", "hold action cannot move", [m["id"]])
                    lines.append(f"{var}.wait({t1-t0}, {js({'t0':t0})});")
        elif e["category"] == "ground":
            lines.append(f"const {var}=pk.set.box({js(id)}, {js({'size': [*e.get('size', [160,160])[:2], 0.01], 'pos':tf['position'], 'yaw':_yaw(tf['orientation']), 'semantic':'terrain'})});")
        elif e.get("parts"):
            lines.append(f"const {var}=pk.entity({js(id)}, {js({'pos':tf['position'], 'yaw':_yaw(tf['orientation']), 'parts':e['parts']})});")
        elif e["category"] in {"box", "building", "prop"}:
            lines.append(f"const {var}=pk.set.box({js(id)}, {js({'size':e['size'], 'pos':tf['position'], 'yaw':_yaw(tf['orientation']), 'semantic':'building_structure' if e['category']=='building' else 'prop'})});")
        else:
            _fail("UNSUPPORTED_CAPABILITY", f"unsupported main.js entity {e['category']}", [id])
    for i, cam in enumerate(ir.cameras):
        aliases["cameras"][cam["id"]] = cam["id"]
        var = f"c{i}"
        lines.append(f"const {var}=pk.camera({js(cam['id'])});")
        for f in range(ir.nframes):
            t = f / ir.fps; M = camera_matrix(ir, cam, t); v = -M[:3, 2]
            h, elev = math.degrees(math.atan2(v[1], v[0])), math.degrees(math.atan2(v[2], math.hypot(v[0], v[1])))
            roll = camera_roll(cam, t)
            lines.append(f"{var}.place({js(M[:3,3].tolist())}, {js({'t':t,'heading':h,'tilt':elev,'roll':roll,'focal':sample(cam['intrinsics']['focal'],t)})});")
        optics = cam.get("optics", {})
        params = {k: v for k, v in optics.items() if k in {"fstop", "white_balance_k", "focus_target", "focus_distance"}}
        if "exposure_s" in optics:
            params["shutter"] = optics["exposure_s"]
        if params:
            lines.append(f"{var}.lens_params({js(params)});")
    for shot in ir.shots:
        i = next(i for i, c in enumerate(ir.cameras) if c["id"] == shot["camera_id"])
        lines.append(f"pk.shot({js(shot['id'])}, c{i}, {js(shot['output_interval'])});")
        aliases["shots"][shot["id"]] = shot["id"]
    if any(e.get("contacts") for e in ir.events):
        _fail("UNSUPPORTED_CAPABILITY", "main.js contact events must be lowered through DSL")
    return "\n".join(lines) + "\n", aliases


def compile_ir(ir: ControlIR | dict, code_dir: str | Path | None = None, *, allow_unverified: bool = False) -> dict:
    """Resolve -> static gate -> lower. Actual probe gate is a separate required transaction step."""
    import json
    report = plan_check(ir)
    if not report["release_gate"] and not allow_unverified:
        _fail("HARD_CONFLICT", "static IR gate blocked: " + "; ".join(f"{r['id']}: {r['message']}" for r in report["constraint_results"] if r["verdict"] != "pass"))
    ir = resolve(ir)
    if ir.entry == "make_spec.py":
        scene, aliases = lower_dsl(ir)
        files = {"scene.json": json.dumps(scene, indent=2, allow_nan=False)}
    elif ir.entry == "main.js":
        source, aliases = lower_mainjs(ir)
        files = {"main.js": source}
    else:
        _fail("UNSUPPORTED_CAPABILITY", f"unsupported entry {ir.entry}")
    manifest = {"id": ir.id, "ir_revision": ir.revision, "entry": ir.entry, "compiled_hash": digest(files),
                "alias_hash": digest(aliases), "checker_hash": digest(ir.constraints), "aliases": aliases,
                "plan_report": report, "pre_raster_gate": "pending", "files": list(files),
                "defaults": {"sampling": "every=1", "root_z_join_tolerance_m": 0.01, "phase_tolerance_frames": 2,
                             "world_time": "identity_live_only", "pose_root_policy": "plan_override"}}
    if code_dir is not None:
        d = Path(code_dir); d.mkdir(parents=True, exist_ok=True)
        for name, content in files.items():
            (d / name).write_text(content)
        (d / "control_ir.json").write_text(json.dumps(ir.to_dict(), indent=2, allow_nan=False))
        (d / "ir_manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False))
    return {**manifest, "lowered_files": files}


def _waypoint_actual_rows(ir, tr, aliases=None, search_s=0.5):
    """waypoint_at on the actual trace: ||observed(target, round(t*fps)) - position|| <= tol. Observer: actor root,
    else the prop's exported root (pos_t / loc), else the bbox centre (marked, with its half extent: a biased
    observer). Closest approach within ±search_s is reported as a diagnostic only."""
    results = []
    for c in ir.constraints:
        kind, p = _constraint(c)
        if kind != "waypoint_at":
            continue
        strength = c.get("strength", "hard")
        target = p.get("target")
        eid = aliases.get("entities", {}).get(target, target) if aliases else target
        try:
            t, P, tol = float(p["t"]), np.asarray(p["position"], float), float(p["tol_m"])
            if eid in tr.actors:
                observer, obs = "actor_root", lambda tt: tr.root(eid, tt)
            elif eid in tr.props and tr.prop_root(eid, t) is not None:
                observer, obs = "prop_root", lambda tt: tr.prop_root(eid, tt)
            elif eid in tr.props:
                observer, obs = "bbox_center", lambda tt: tr.point(eid, tt)
            else:
                _fail("UNKNOWN_ID", f"waypoint target {target!r} not in the actual trace")
            f = tr.frame(t)
            err = float(np.linalg.norm(obs(f / tr.fps) - P))
            near = [(float(np.linalg.norm(obs(k / tr.fps) - P)), k)
                    for k in range(tr.frame(max(0.0, t - search_s)), tr.frame(t + search_s) + 1)]
            ca, cf = min(near)
            measured = {"observer": observer, "err_at_t_m": err, "frame": f, "closest_approach_m": ca,
                        "closest_dt_s": cf / tr.fps - t}
            if observer == "bbox_center":
                lo, hi = tr.prop_bbox(eid, t)
                measured["bbox_half_extent_m"] = ((np.asarray(hi) - np.asarray(lo)) / 2).tolist()
            results.append(_result(c["id"], "pass" if err <= tol else "fail", f"waypoint_at (observer={observer})",
                                   measured, P.tolist(), tol, [f], strength))
        except (IRError, KeyError, IndexError, TypeError, ValueError) as exc:
            results.append(_result(c["id"], "unobservable", str(exc), strength=strength))
    return results


def contract_check(ir: ControlIR | dict, trace: Trace | dict | str | Path, aliases: dict | None = None) -> dict:
    """Gate actual evaluated roots/cameras, never a trace manufactured from the plan."""
    ir = resolve(ir)
    tr = trace if isinstance(trace, Trace) else Trace(trace)
    results = []
    passed = tr.n_frames == ir.nframes and tr.fps == ir.fps
    results.append(_result("actual_timeline", "pass" if passed else "fail", "actual frame count/fps", [tr.n_frames, tr.fps], [ir.nframes, ir.fps]))
    # A plan without cameras is an issue of its own (lower_dsl supplies a default view so the take
    # still renders): there is nothing to check the resolution against, and crashing here - or
    # reporting it unobservable, which fails the contract gate - would lose the round instead.
    if ir.cameras:
        expected_resolution = ir.cameras[0]["intrinsics"]["resolution"]
        results.append(_result("actual_resolution", "pass" if [tr.W,tr.H] == expected_resolution else "fail", "resolved projection resolution", [tr.W,tr.H], expected_resolution))
    for e in ir.entities:
        eid = aliases.get("entities", {}).get(e["id"], e["id"]) if aliases else e["id"]
        pool = tr.actors if e["category"] == "person" else tr.swarms if e["category"] == "swarm" else tr.props
        results.append(_result(f"entity:{e['id']}", "pass" if eid in pool else "unobservable", "stable entity exists in actual trace"))
    for m in ir.motions:
        eid = aliases.get("entities", {}).get(m["actor_id"], m["actor_id"]) if aliases else m["actor_id"]
        f0,f1=event_window(*m["interval"], ir.fps, ir.nframes); frames=list(range(f0,min(f1+1,ir.nframes)))
        try:
            actual = tr.roots(eid)
            if len(actual) < ir.nframes:
                _fail("TRACE_INCOMPLETE", "root trace lacks required frames")
            expected = np.asarray([sample(m["root_path"], f/ir.fps) for f in frames])
            errors = np.linalg.norm(actual[frames] - expected, axis=1)
            tol = m.get("path_tolerance", 0.02)
            measured=float(np.max(errors)) if len(errors) else None
            results.append(_result(f"path:{m['id']}", "pass" if measured is not None and measured<=tol else "fail", "actual full XYZ root path", measured, tolerance=tol, frames=frames))
            yaws = tr.yaws(eid)[frames]; ey=np.asarray([sample(m["root_orientation"],f/ir.fps) for f in frames])
            errs=np.abs((yaws-ey+180)%360-180); yt=m.get("yaw_tolerance",1.0)
            results.append(_result(f"orientation:{m['id']}", "pass" if len(errs) and np.max(errs)<=yt else "fail", "actual yaw curve", float(np.max(errs)) if len(errs) else None,tolerance=yt,frames=frames))
            signed_total = sample(m["root_orientation"], m["interval"][1]) - sample(m["root_orientation"], m["interval"][0])
            if abs(signed_total) > 180:
                cumulative = tr.actors[eid].get("rot_cum", {}).get("long")
                if cumulative is None or len(cumulative) < ir.nframes:
                    results.append(_result(f"winding:{m['id']}", "unobservable", "multi-turn yaw requires explicit actual accumulated-rotation trace"))
                else:
                    observed = np.asarray(cumulative)[frames] - cumulative[frames[0]]
                    winding_error = float(np.max(np.abs(observed - (ey - ey[0]))))
                    results.append(_result(f"winding:{m['id']}", "pass" if winding_error <= yt else "fail", "actual signed accumulated yaw, not modulo-360 endpoint", winding_error, tolerance=yt, frames=frames))
        except (IRError, KeyError, IndexError, ValueError) as exc:
            results.append(_result(f"path:{m['id']}", "unobservable", str(exc)))
        if _motion_router_on() and m.get("pose_source"):
            from ..motion.pose import pose_gate

            pose_result = pose_gate(m["pose_source"], tr, eid, m.get("joint_mask"), m["interval"], ir.fps)
            results.append(_result(f"pose:{m['id']}", pose_result["verdict"],
                                   pose_result.get("reason", "direct-parent local SO(3) rotation"),
                                   pose_result, tolerance=2.0, frames=frames))
        phase_motion = {**m, "actor_id": eid}
        observed_phase = phase_report(tr, phase_motion, sample, m.get("phase_tolerance_frames", 2))
        results.append({"strength": "hard", **observed_phase, "id": f"phase:{m['id']}"})
        for condition in m.get("end_condition", []):
            if condition.get("kind") not in {"position", "facing"}:
                results.append(_result(f"end_condition:{m['id']}:{condition.get('kind')}", "unsupported", "end-condition observer not implemented"))
    coder_cam = _camera_by_coder()
    for shot in ir.shots:
        sid=aliases.get("shots",{}).get(shot["id"],shot["id"]) if aliases else shot["id"]
        expected=list(event_window(*shot["output_interval"],ir.fps,ir.nframes))
        actual=tr.shots.get(sid,{}).get("frames")
        results.append(_result(f"shot:{shot['id']}","pass" if actual==expected else "fail","actual shot frame coverage",actual,expected))
        camera_id=shot["camera_id"]
        cid=aliases.get("cameras",{}).get(camera_id,camera_id) if aliases else camera_id
        if isinstance(cid,dict): cid=cid.get(shot["id"])
        cam=ir.get("cameras",camera_id); frames=list(range(expected[0],expected[1]+1))
        try:
            if cid not in tr.cameras: _fail("UNKNOWN_ID", "actual camera alias missing")
            if coder_cam:   # the planned camera is a seed: the shot contract (builtin tests) checks the declaration
                results.append(_result(f"camera_track:{shot['id']}", "pass", "camera_owner=coder: planned matrix not "
                                       "enforced (shot contract builtin tests check the Shot list)", frames=frames))
            else:
                expected_M=np.asarray([camera_matrix(ir,cam,f/ir.fps) for f in frames]); actual_M=tr.cam_mats(cid)[frames]
                residual=float(np.max(np.abs(actual_M-expected_M))); tol=cam.get("matrix_tolerance",1e-5)
                results.append(_result(f"camera_track:{shot['id']}","pass" if residual<=tol else "fail","full per-frame camera matrix",residual,tolerance=tol,frames=frames))
            fc=np.asarray([sample(cam["intrinsics"]["focal"],f/ir.fps) for f in frames]); af=np.asarray(tr.cameras[cid]["lens"])[frames]
            delta=float(np.max(np.abs(fc-af))); results.append(_result(f"focal:{shot['id']}","pass" if delta<=cam.get("focal_tolerance",1.0) else "fail","every-frame focal",delta,tolerance=cam.get("focal_tolerance",1.0),frames=frames))
            intr=cam["intrinsics"]; actual_intr=tr.cameras[cid]
            ok=actual_intr.get("sensor_width")==intr["sensor"][0] and actual_intr.get("sensor_fit","AUTO")==intr["sensor_fit"]
            results.append(_result(f"film_gate:{shot['id']}","pass" if ok else "fail","actual sensor width/fit",[actual_intr.get("sensor_width"),actual_intr.get("sensor_fit","AUTO")],[intr["sensor"][0],intr["sensor_fit"]]))
            for param, requested in cam.get("optics", {}).items():
                field = "shutter_angle" if param == "exposure_s" else param
                target = requested * 360 * ir.fps if param == "exposure_s" else requested
                actual = actual_intr.get(field)
                if not isinstance(actual, list) or len(actual) < ir.nframes:
                    results.append(_result(f"optics:{shot['id']}:{field}", "unobservable", "required optical trace field missing", target=target))
                    continue
                series = [actual[f] for f in frames]
                if isinstance(target, (int, float)):
                    valid = all(v is not None and np.isfinite(v) for v in series)
                    residual = max(abs(v-target) for v in series) if valid else None
                    passed = valid and residual <= 1e-4
                else:
                    residual = series; passed = all(v == target for v in series)
                results.append(_result(f"optics:{shot['id']}:{field}", "pass" if passed else "fail", "every-frame optical metadata (not rendered DOF effect)", residual, target, 1e-4, frames))
        except (IRError,KeyError,ValueError,IndexError) as exc:
            results.append(_result(f"camera_track:{shot['id']}","unobservable",str(exc)))
    results.extend(_camera_constraints(ir,tr,aliases))
    results.extend(_waypoint_actual_rows(ir, tr, aliases))
    results.extend(_grounding_actual_rows(ir, tr, aliases))
    supported={"screen_region","projected_motion","axis_side","waypoint_at",*GROUNDING_PREDICATES}
    # Required events need actual contact solver records or explicit observed event evidence.
    observations=tr.d.get("ir_event_observations", {})
    for ev in ir.events:
        contacts=ev.get("contacts",[])
        if contacts:
            for row in required_contact_report(tr, ev):
                results.append({"strength": "hard", **row, "id": "event:" + row["id"]})
        else:
            obs=observations.get(ev["id"])
            ok=obs and obs.get("status")=="completed" and obs.get("source") not in {None,"plan","compiler_label"}
            results.append(_result(f"event:{ev['id']}","pass" if ok else "unobservable","required non-contact event needs independent actual observation",obs))
        if ev.get("pre") or ev.get("post") or ev.get("effects"):
            results.append(_result(f"state_predicates:{ev['id']}","unsupported","runtime pre/post and atomic state effects evaluator not implemented"))
    if ir.events or ir.dependencies:
        try:
            event_order = required_events_test(ir.events, ir.dependencies)(tr)
            results.append(_result("required_event_order", "pass", "required events and actual DAG/lag", event_order))
        except (AssertionError, KeyError, ValueError) as exc:
            results.append(_result("required_event_order", "fail", str(exc)))
    for c in ir.constraints:
        kind,_=_constraint(c)
        if kind not in supported:
            results.append(_result(c["id"],"unsupported",f"predicate {kind!r} has no registered actual observer",strength=c.get("strength","hard")))
    report = _report(ir,results,"compiled_trace")
    if any((c.get("source_intent") or {}).get("grounding_digest") for c in ir.constraints):
        report["grounding_ir_hash"] = digest(ir.to_dict())
    return report
