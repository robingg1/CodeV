"""World state: scene spec (JSON) -> deterministic per-frame state. Pure Python, no bpy.

Conventions: meters, Z up, entity forward = +X at yaw 0, yaw in degrees in the spec
(radians in baked state), t in seconds, frame i <-> t = i / fps.
"""
import json
import math

import numpy as np

# Semantic IDs (engineering convention; the paper does not publish its palette).
SEMANTIC = {"background": 0, "ground": 1, "person": 2, "car": 3, "tree": 4, "building": 5, "other": 6,
            "animal": 7, "effect": 8, "prop": 9}
PALETTE = {0: (0, 0, 0), 1: (200, 180, 60), 2: (230, 40, 40), 3: (40, 90, 230),
           4: (40, 170, 60), 5: (140, 140, 140), 6: (160, 60, 200),
           7: (230, 140, 40), 8: (255, 80, 200), 9: (60, 200, 220)}
CATEGORIES = {"ground", "person", "car", "tree", "building", "box", "animal", "effect", "prop"}
DEPTH_NEAR, DEPTH_FAR = 0.1, 200.0

# ---- Proxy DSL v2 (astra/PROXY_V2_SPEC.md). Entities using none of these keys take the v1 code path unchanged.
SHAPES = {"box", "sphere", "ellipsoid", "capsule", "cylinder", "cone", "wedge"}
V2_ENTITY_KEYS = {"rig", "parts", "preset", "attach", "rot", "scale", "visible", "pose", "plant"}
V2_TRACK_KEYS = {"rot", "scale", "visible", "pose", "parts"}
PRESETS = {"bird"}


def rgb_color(c):
    """A v2 color is [r,g,b] in 0..255; anything else (e.g. legacy strings like "white") is ignored."""
    if isinstance(c, (list, tuple)) and len(c) == 3 and all(isinstance(v, (int, float)) for v in c):
        return tuple(int(round(v)) for v in c)
    return None


def is_v2(e):
    if any(k in e for k in V2_ENTITY_KEYS):
        return True
    return any(k in key for key in (e.get("track") or []) for k in V2_TRACK_KEYS)


def is_humanoid(e):
    if e.get("rig") in ("humanoid", "humanoid_plus", "humanoid_pro"):
        return True
    return e["category"] == "person" and ("pose" in e or any("pose" in k for k in (e.get("track") or [])))


def rig_kind(e):
    """Skeleton of a humanoid entity: "humanoid_pro" (see proxy_scene/rig.py — the torso / shoulder / gripper geometry is
    drawn) when the spec says so or any of its poses drives a finger; else "humanoid_plus" (spine2 / collars /
    toes, drawn as part of the 17-joint body) when the spec says so or a pose drives one of those; else
    "humanoid"."""
    from proxy_scene import rig
    kind = e.get("rig")
    if kind in (rig.HUMANOID_PLUS, rig.HUMANOID_PRO):
        return kind
    poses = [e.get("pose") or {}] + [k.get("pose") or {} for k in (e.get("track") or [])]
    poses = [p for p in poses if isinstance(p, dict)]
    if any(any(j in p for j in rig.PRO_ONLY) for p in poses):
        return rig.HUMANOID_PRO
    return rig.HUMANOID_PLUS if any(any(j in p for j in rig.PLUS_ONLY) for p in poses) else rig.HUMANOID


def bird_parts(span=1.2, body_len=None, colors=None):
    """Preset bird, facing +X, origin = body center. Wings hinge at the shoulders (pivots); animate with
    track-key parts, e.g. {"wing_l_in": {"rot": [rx,0,0]}} (rx > 0 raises the LEFT wing; the right wing
    rises with rx < 0). Helpers: proxy_scene.motion.wing_flap / bird_pose."""
    S = float(span)
    L = float(body_len) if body_len else 0.38 * S
    col = {"body": (95, 70, 50), "neck": (95, 70, 50), "head": (70, 55, 45), "beak": (235, 180, 40),
           "eye": (15, 15, 15), "wing": (120, 90, 60), "prim": (60, 45, 35), "tail": (80, 60, 45),
           "leg": (220, 160, 50)}
    col.update(colors or {})

    def c(name):
        for pre in sorted(col, key=len, reverse=True):
            if name.startswith(pre):
                return list(col[pre])
        return None
    li, lo = 0.21 * S, 0.17 * S          # inner / outer wing lengths (span-wise)
    ci, co = 0.20 * S, 0.15 * S          # chords
    parts = [
        {"name": "body", "shape": "ellipsoid", "size": [L, 0.34 * L, 0.32 * L], "pos": [0, 0, 0]},
        {"name": "neck", "shape": "ellipsoid", "size": [0.30 * L, 0.20 * L, 0.20 * L], "pos": [0.42 * L, 0, 0.07 * L],
         "rot": [0, -20, 0], "parent": "body"},
        {"name": "head", "shape": "sphere", "size": [0.24 * L] * 3, "pos": [0.16 * L, 0, 0.05 * L], "rot": [0, 20, 0],
         "parent": "neck"},
        {"name": "beak", "shape": "cone", "size": [0.09 * L, 0.09 * L, 0.20 * L], "pos": [0.17 * L, 0, -0.01 * L],
         "rot": [0, 90, 0], "parent": "head"},
        {"name": "eye_l", "shape": "sphere", "size": [0.06 * L] * 3, "pos": [0.06 * L, 0.10 * L, 0.04 * L], "parent": "head"},
        {"name": "eye_r", "shape": "sphere", "size": [0.06 * L] * 3, "pos": [0.06 * L, -0.10 * L, 0.04 * L], "parent": "head"},
    ]
    for side, sy in (("l", 1), ("r", -1)):
        parts += [
            {"name": f"wing_{side}_in", "shape": "box", "size": [ci, li, 0.022 * S],
             "pos": [0.05 * L, sy * (0.13 * L + li / 2), 0.08 * L], "pivot": [0, -sy * li / 2, 0], "parent": "body"},
            {"name": f"wing_{side}_out", "shape": "box", "size": [co, lo, 0.016 * S],
             "pos": [-(ci - co) / 2 + 0.01 * S, sy * (li / 2 + lo / 2), 0], "pivot": [0, -sy * lo / 2, 0],
             "parent": f"wing_{side}_in"},
        ]
        for k in range(1, 5):
            ln = (0.15 - 0.012 * k) * S
            parts.append({"name": f"prim_{side}_{k}", "shape": "box", "size": [0.032 * S, ln, 0.008 * S],
                          "pos": [co / 2 - (k - 0.5) * 0.036 * S, sy * (lo / 2 + ln / 2 - 0.01 * S), 0],
                          "rot": [0, 0, -sy * 9 * (k - 1)], "pivot": [0, -sy * ln / 2, 0], "parent": f"wing_{side}_out"})
    parts.append({"name": "tail", "shape": "box", "size": [0.18 * L, 0.20 * L, 0.03 * L], "pos": [-0.55 * L, 0, 0.02 * L],
                  "parent": "body"})
    for k in range(1, 6):
        a = (k - 3) * 14
        parts.append({"name": f"tail_fan_{k}", "shape": "box", "size": [0.40 * L, 0.07 * L, 0.012 * S],
                      "pos": [-0.25 * L, 0, 0], "rot": [0, 0, a], "pivot": [0.20 * L, 0, 0], "parent": "tail"})
    for side, sy in (("l", 1), ("r", -1)):
        parts.append({"name": f"leg_{side}", "shape": "cylinder", "size": [0.035 * L, 0.035 * L, 0.32 * L],
                      "pos": [-0.10 * L, sy * 0.07 * L, -0.22 * L], "rot": [0, 35, 0], "parent": "body"})
    for p in parts:
        p.setdefault("color", c(p["name"]))
    return parts


def entity_parts(e):
    """Compound parts list of an entity (preset expanded, explicit parts appended). [] if none."""
    parts = []
    if e.get("preset") == "bird":
        pp = e.get("preset_params", {})
        parts = bird_parts(pp.get("span", 1.2), pp.get("body_len"), pp.get("colors"))
    return parts + list(e.get("parts", []))


def part_names(e):
    if is_humanoid(e):
        from proxy_scene import rig
        return set(rig.joint_names(rig_kind(e))) | set(rig.SOCKETS)
    return {p.get("name") for p in entity_parts(e)}


def _vec3(v, n=3):
    return isinstance(v, (list, tuple)) and len(v) == n and all(isinstance(x, (int, float)) for x in v)


def _validate_v2(e, ids, by_id, errs):
    eid = e.get("id")
    if "color" in e and isinstance(e["color"], (list, tuple)) and rgb_color(e["color"]) is None:
        errs.append(f"entity {eid}: color must be [r,g,b] 0..255")
    if "rig" in e and e["rig"] not in ("humanoid", "humanoid_plus", "humanoid_pro"):
        errs.append(f"entity {eid}: rig must be 'humanoid', 'humanoid_plus' or 'humanoid_pro'")
    if "preset" in e and e["preset"] not in PRESETS:
        errs.append(f"entity {eid}: preset must be one of {sorted(PRESETS)}")
    if is_humanoid(e) and ("parts" in e or "preset" in e):
        errs.append(f"entity {eid}: 'parts'/'preset' cannot be combined with a humanoid rig")
    names = []
    for j, p in enumerate(entity_parts(e)):
        nm = p.get("name")
        if not nm or nm in names:
            errs.append(f"entity {eid}: parts[{j}] missing or duplicate name {nm!r}")
        names.append(nm)
        if p.get("shape") not in SHAPES:
            errs.append(f"entity {eid}: part {nm}: shape must be one of {sorted(SHAPES)}")
        sz = p.get("size")
        if not (isinstance(sz, (int, float)) or _vec3(sz)):
            errs.append(f"entity {eid}: part {nm}: size must be [dx,dy,dz] (or a number for sphere)")
        for k in ("pos", "rot", "pivot"):
            if k in p and not _vec3(p[k]):
                errs.append(f"entity {eid}: part {nm}: {k} must be [x,y,z]")
        if p.get("color") is not None and rgb_color(p["color"]) is None:
            errs.append(f"entity {eid}: part {nm}: color must be [r,g,b]")
    for p in entity_parts(e):
        par = p.get("parent")
        if par is not None and par not in names:
            errs.append(f"entity {eid}: part {p.get('name')}: unknown parent {par!r}")
    if not errs and names:
        try:
            _part_order(entity_parts(e))
        except ValueError as ex:
            errs.append(f"entity {eid}: {ex}")
    from proxy_scene import rig
    known = rig.joints_of(rig_kind(e)) if is_humanoid(e) else rig.JOINTS
    for k in e.get("track") or []:
        if "rot" in k and not _vec3(k["rot"]):
            errs.append(f"entity {eid}: track rot must be [rx,ry,rz] degrees")
        if "scale" in k and not (isinstance(k["scale"], (int, float)) or _vec3(k["scale"])):
            errs.append(f"entity {eid}: track scale must be a number or [sx,sy,sz]")
        if "visible" in k and not isinstance(k["visible"], bool):
            errs.append(f"entity {eid}: track visible must be true/false")
        if "pose" in k:
            if not isinstance(k["pose"], dict):
                errs.append(f"entity {eid}: track pose must be {{joint: [rx,ry,rz]}}")
            else:
                for jn, v in k["pose"].items():
                    if jn not in known or not _vec3(v):
                        errs.append(f"entity {eid}: pose joint {jn!r} unknown or not [rx,ry,rz]")
                        break
        if "parts" in k:
            if not isinstance(k["parts"], dict):
                errs.append(f"entity {eid}: track parts must be {{part: {{rot,pos,scale}}}}")
            else:
                for pnm, v in k["parts"].items():
                    if pnm not in names or not isinstance(v, dict) or set(v) - {"rot", "pos", "scale"}:
                        errs.append(f"entity {eid}: track parts key {pnm!r} unknown or bad fields")
                        break
    for a in e.get("attach", []):
        if not isinstance(a, dict) or not isinstance(a.get("t0"), (int, float)):
            errs.append(f"entity {eid}: attach entries need numeric t0")
            continue
        if a.get("t1") is not None and not a["t1"] > a["t0"]:
            errs.append(f"entity {eid}: attach t1 must be null or > t0")
        to = a.get("to")
        if to not in ids or to == eid:
            errs.append(f"entity {eid}: attach.to {to!r} must be another entity id")
        elif a.get("joint") not in (None, "root") and a["joint"] not in part_names(by_id[to]):
            errs.append(f"entity {eid}: attach.joint {a['joint']!r} not a joint/part of {to}")
        for k in ("offset", "rot"):
            if a.get(k) is not None and not _vec3(a[k]):
                errs.append(f"entity {eid}: attach.{k} must be [x,y,z]")
        if a.get("after", "hold") not in ("hold", "track"):
            errs.append(f"entity {eid}: attach.after must be 'hold' or 'track'")


def semantic_of(category):
    return SEMANTIC.get("other" if category == "box" else category, SEMANTIC["other"])


def load_spec(path):
    with open(path) as f:
        spec = json.load(f)
    validate(spec)
    return spec


def validate(spec):
    errs = []
    for k in ("fps", "nframes", "camera", "entities"):
        if k not in spec:
            errs.append(f"missing top-level key '{k}'")
    ids = set()
    for i, e in enumerate(spec.get("entities", [])):
        eid = e.get("id")
        if not eid or eid in ids:
            errs.append(f"entities[{i}]: missing or duplicate id {eid!r}")
        ids.add(eid)
        if e.get("category") not in CATEGORIES:
            errs.append(f"entity {eid}: category must be one of {sorted(CATEGORIES)}")
        track = e.get("track")
        if track is not None:
            ts = [k.get("t") for k in track]
            if not track or None in ts or ts != sorted(ts):
                errs.append(f"entity {eid}: track keys need increasing 't'")
            if "pos" not in track[0]:
                errs.append(f"entity {eid}: first track key needs 'pos'")
        elif "pos" not in e and e.get("category") != "ground" and "attach" not in e:
            errs.append(f"entity {eid}: needs 'pos' (static) or 'track' (dynamic)")
    by_id = {e.get("id"): e for e in spec.get("entities", [])}
    for e in spec.get("entities", []):
        if e.get("category") in CATEGORIES and (is_v2(e) or "color" in e):
            _validate_v2(e, ids, by_id, errs)
    cam = spec.get("camera", {})
    keys = cam.setdefault("keys", [])
    if "follow" not in cam and (not keys or "pos" not in keys[0]):
        errs.append("camera: needs keys[] with 'pos' (or camera.follow)")
    for k in keys:
        la = k.get("look_at")
        if isinstance(la, str) and la not in ids:
            errs.append(f"camera look_at references unknown entity {la!r}")
    if isinstance(cam.get("follow"), dict) and cam["follow"].get("target") not in ids:
        errs.append("camera.follow.target references unknown entity")
    if errs:
        raise ValueError("invalid scene spec:\n  " + "\n  ".join(errs))


def _interp(keys, t, field):
    ks = [k for k in keys if field in k]
    if not ks:
        return None
    if t <= ks[0]["t"]:
        return ks[0][field]
    if t >= ks[-1]["t"]:
        return ks[-1][field]
    for a, b in zip(ks, ks[1:]):
        if a["t"] <= t <= b["t"]:
            u = (t - a["t"]) / (b["t"] - a["t"]) if b["t"] > a["t"] else 1.0
            u = u * u * (3 - 2 * u) if a.get("ease") else u
            va, vb = a[field], b[field]
            if isinstance(va, str):
                return va
            if isinstance(va, (int, float)):
                return va + (vb - va) * u
            return [x + (y - x) * u for x, y in zip(va, vb)]


def entity_height(e):
    if is_humanoid(e):
        return e.get("height", 1.75)
    if "size" not in e and ("parts" in e or "preset" in e):
        return e.get("height", 0.0)
    if e["category"] == "person":
        return e.get("height", 1.75)
    if e["category"] == "tree":
        return e.get("height", 4.0)
    size = e.get("size", [1, 1, 1])
    return size[2] if len(size) > 2 else 0.0


def bake(spec):
    """Return list (len nframes) of {"entities": {id: state}, "camera": {...}}."""
    fps, n = spec["fps"], spec["nframes"]
    frames = [{"entities": {}, "camera": {}} for _ in range(n)]
    v2 = {}
    for e in spec["entities"]:
        if is_v2(e):
            v2[e["id"]] = _bake_v2_own(e, frames, fps, n)
            continue
        track = e.get("track")
        if track is None:
            pos = list(e.get("pos", [0, 0, 0]))
            st = {"pos": pos, "yaw": math.radians(e.get("yaw", 0.0)), "phase": 0.0, "speed": 0.0}
            for fr in frames:
                fr["entities"][e["id"]] = dict(st)
            continue
        poss = [_interp(track, i / fps, "pos") for i in range(n)]
        # entity_height is 0.0 for a part-built entity without a height (a moving floor / ground
        # plate), and 0 makes the gait phase below divide by zero - which failed the whole bake and
        # cost a Coder round its five dry runs (d9_go_club_floorplan). The v2 path already had the
        # fallback; this one did not.
        stride = 1.6 * (entity_height(e) or 1.75) / 1.75  # meters per full gait cycle
        yaw_prev = math.radians(e.get("yaw", 0.0))
        dist = 0.0
        for i in range(n):
            t = i / fps
            a, b = poss[max(i - 1, 0)], poss[min(i + 1, n - 1)]
            dt = (min(i + 1, n - 1) - max(i - 1, 0)) / fps
            vx, vy = (b[0] - a[0]) / dt, (b[1] - a[1]) / dt
            speed = math.hypot(vx, vy)
            yaw = _interp(track, t, "yaw")
            if yaw is not None:
                yaw = math.radians(yaw)
            elif speed > 0.05:
                yaw = math.atan2(vy, vx)
            else:
                yaw = yaw_prev
            yaw_prev = yaw
            if i > 0:
                dist += math.hypot(poss[i][0] - poss[i - 1][0], poss[i][1] - poss[i - 1][1])
            frames[i]["entities"][e["id"]] = {
                "pos": poss[i], "yaw": yaw, "speed": speed,
                "phase": 2 * math.pi * dist / stride,
                "action": _interp(track, t, "action") or "",
            }
    by_id = {e["id"]: e for e in spec["entities"]}
    if v2:
        _resolve_v2(spec, frames, v2, by_id, fps)
    cam = spec["camera"]
    follow = cam.get("follow")
    for i, fr in enumerate(frames):
        t = i / fps

        def anchor(ref):
            if isinstance(ref, str):
                p = fr["entities"][ref]["pos"]
                return [p[0], p[1], p[2] + 0.6 * entity_height(by_id[ref])]
            return ref
        if follow:
            tp = fr["entities"][follow["target"]]["pos"]
            off = _interp(cam["keys"], t, "offset") or follow.get("offset", [-6, 0, 3])
            pos = [tp[j] + off[j] for j in range(3)]
        else:
            pos = _interp(cam["keys"], t, "pos")
        look = _interp(cam["keys"], t, "look_at")
        look = anchor(look) if look is not None else anchor(follow["target"])
        fr["camera"] = {"pos": pos, "look_at": look, "lens": _interp(cam["keys"], t, "lens") or 35.0}
    return frames


# ---------------------------------------------------------------- Proxy DSL v2 bake
def _scale3(v):
    if v is None:
        return [1.0, 1.0, 1.0]
    if isinstance(v, (int, float)):
        return [float(v)] * 3
    return [float(x) for x in v]


def _step(keys, t, field, default):
    """Step (hold) interpolation: value of the last key with that field at or before t (first key before it)."""
    ks = [k for k in keys if field in k]
    if not ks:
        return default
    v = ks[0][field]
    for k in ks:
        if k["t"] <= t + 1e-9:
            v = k[field]
    return v


def _bracket(keys, t, field):
    ks = [k for k in keys if field in k]
    if not ks:
        return None
    if t <= ks[0]["t"]:
        return ks[0], ks[0], 0.0
    if t >= ks[-1]["t"]:
        return ks[-1], ks[-1], 0.0
    for a, b in zip(ks, ks[1:]):
        if a["t"] <= t <= b["t"]:
            u = (t - a["t"]) / (b["t"] - a["t"]) if b["t"] > a["t"] else 1.0
            return a, b, (u * u * (3 - 2 * u) if a.get("ease") else u)


def _lerp(x, y, u):
    if isinstance(x, (int, float)) and isinstance(y, (int, float)):
        return x + (y - x) * u
    return [p + (q - p) * u for p, q in zip(x, y)]


def _interp_pose(keys, t):
    br = _bracket(keys, t, "pose")
    if br is None:
        return None
    a, b, u = br
    pa, pb = a["pose"], b["pose"]
    return {j: _lerp(pa.get(j, [0, 0, 0]), pb.get(j, [0, 0, 0]), u) for j in set(pa) | set(pb)}


def _interp_parts(keys, t):
    br = _bracket(keys, t, "parts")
    if br is None:
        return {}
    a, b, u = br
    pa, pb = a["parts"], b["parts"]
    out = {}
    for nm in set(pa) | set(pb):
        da, db = pa.get(nm, {}), pb.get(nm, {})
        out[nm] = {"rot": _lerp(da.get("rot", [0, 0, 0]), db.get("rot", [0, 0, 0]), u),
                   "pos": _lerp(da.get("pos", [0, 0, 0]), db.get("pos", [0, 0, 0]), u),
                   "scale": _lerp(_scale3(da.get("scale")), _scale3(db.get("scale")), u)}
    return out


def _heading(q):
    m = _rig().q_mat(q)
    return math.atan2(m[1, 0], m[0, 0])


def _rig():
    from proxy_scene import rig
    return rig


def _fl(v):
    return [float(x) for x in v]


def _bake_v2_own(e, frames, fps, n):
    """Root pos/yaw/quat/scale/visible from the entity's own track (before attachments) + per-frame locals."""
    rig = _rig()
    eid, track = e["id"], e.get("track")
    hum = is_humanoid(e)
    ctx = {"static": track is None and not e.get("attach"), "pose": None, "anim": None}
    if track is None:
        pos = [float(x) for x in e.get("pos", [0, 0, 0])]
        q = rig.q_euler(e["rot"]) if "rot" in e else rig.q_yaw(math.radians(e.get("yaw", 0.0)))
        yaw = _heading(q) if "rot" in e else math.radians(e.get("yaw", 0.0))
        for fr in frames:
            fr["entities"][eid] = {"pos": list(pos), "yaw": yaw, "phase": 0.0, "speed": 0.0, "quat": _fl(q),
                                   "scale": _scale3(e.get("scale")), "visible": bool(e.get("visible", True))}
        if hum:
            ctx["pose"] = [dict(e.get("pose", {}))] * n
        ctx["anim"] = [{}] * n
        return ctx
    poss = [_interp(track, i / fps, "pos") for i in range(n)]
    stride = 1.6 * (entity_height(e) or 1.75) / 1.75
    yaw_prev = math.radians(e.get("yaw", 0.0))
    dist = 0.0
    has_pose = "pose" in e or any("pose" in k for k in track)
    poses, anims = [], []
    from proxy_scene import motion
    for i in range(n):
        t = i / fps
        a, b = poss[max(i - 1, 0)], poss[min(i + 1, n - 1)]
        dt = (min(i + 1, n - 1) - max(i - 1, 0)) / fps
        vx, vy = (b[0] - a[0]) / dt, (b[1] - a[1]) / dt
        speed = math.hypot(vx, vy)
        yaw = _interp(track, t, "yaw")
        if yaw is not None:
            yaw = math.radians(yaw)
        elif speed > 0.05:
            yaw = math.atan2(vy, vx)
        else:
            yaw = yaw_prev
        yaw_prev = yaw
        if i > 0:
            dist += math.hypot(poss[i][0] - poss[i - 1][0], poss[i][1] - poss[i - 1][1])
        rot = _interp(track, t, "rot")
        q = rig.q_euler(rot) if rot is not None else rig.q_yaw(yaw)
        phase = 2 * math.pi * dist / stride
        frames[i]["entities"][eid] = {
            "pos": [float(x) for x in poss[i]], "yaw": _heading(q) if rot is not None else yaw, "speed": speed,
            "phase": phase, "action": _interp(track, t, "action") or "", "quat": _fl(q),
            "scale": _scale3(_interp(track, t, "scale")), "visible": bool(_step(track, t, "visible", True))}
        if hum:
            if has_pose:
                p = _interp_pose(track, t)
                poses.append(p if p is not None else dict(e.get("pose", {})))
            else:
                poses.append(motion.walk_cycle(phase, speed))
        anims.append(_interp_parts(track, t))
    ctx["pose"] = poses if hum else None
    ctx["anim"] = anims
    return ctx


def _part_order(parts):
    by = {p["name"]: p for p in parts}
    order, state = [], {}

    def visit(nm):
        if state.get(nm) == 2:
            return
        if state.get(nm) == 1:
            raise ValueError(f"parts parent cycle at {nm!r}")
        state[nm] = 1
        par = by[nm].get("parent")
        if par is not None:
            visit(par)
        state[nm] = 2
        order.append(by[nm])
    for p in parts:
        visit(p["name"])
    return order


def _compound_parts(order, st, anim):
    """World transforms of compound parts. Part scale (track parts.scale) does not propagate to children.
    The entity scale [sx,sy,sz] acts on the whole body in the ROOT frame: part positions are scaled per axis and each
    part's size along its own axes follows (exact when part axes are root-aligned; otherwise the nearest
    rotation+axis-scale of the sheared transform)."""
    rig = _rig()
    rp, rq = np.asarray(st["pos"], float), np.asarray(st["quat"], float)
    sv = np.asarray(st["scale"], float)
    uniform = float(sv.max() - sv.min()) < 1e-12
    k = sum(st["scale"]) / 3.0
    rigid, out = {}, {}
    for p in order:
        an = anim.get(p["name"], {})
        P = np.asarray(p.get("pos", [0, 0, 0]), float) + np.asarray(an.get("pos", [0, 0, 0]), float)
        R = rig.q_euler(p.get("rot", [0, 0, 0]))
        if an.get("rot") is not None:
            R = rig.q_mul(R, rig.q_euler(an["rot"]))
        V = np.asarray(p.get("pivot", [0, 0, 0]), float)
        S = np.asarray(_scale3(an.get("scale")), float)
        loc = P + V - rig.q_rot(R, S * V)
        loc_r = P + V - rig.q_rot(R, V)
        par = p.get("parent")
        if par is None:
            Lp, Qp = np.zeros(3), np.array([1.0, 0, 0, 0])
        else:
            Lp, Qp = rigid[par]
        rigid[p["name"]] = (Lp + rig.q_rot(Qp, loc_r), rig.q_mul(Qp, R))
        eloc, eq = Lp + rig.q_rot(Qp, loc), rig.q_mul(Qp, R)
        if uniform:
            out[p["name"]] = {"pos": _fl(rp + rig.q_rot(rq, k * eloc)), "quat": _fl(rig.q_mul(rq, eq)),
                              "scale": _fl(k * S)}
            continue
        A = np.diag(sv) @ rig.q_mat(eq) @ np.diag(S)        # part linear map in the root frame
        U, _, Vt = np.linalg.svd(A)
        Rp = U @ Vt
        if np.linalg.det(Rp) < 0:
            U[:, -1] *= -1
            Rp = U @ Vt
        out[p["name"]] = {"pos": _fl(rp + rig.q_rot(rq, sv * eloc)), "quat": _fl(rig.q_mul(rq, rig.mat_q(Rp))),
                          "scale": _fl(np.diag(Rp.T @ A))}
    return out


def _resolve_v2(spec, frames, v2, by_id, fps):
    """Attachments (dependency order; chains allowed, cycles rejected), then world transforms of all parts."""
    rig = _rig()
    n = len(frames)
    done, visiting = set(), set()

    def frame_of(eid, joint, i):
        st = frames[i]["entities"][eid]
        if joint in (None, "root"):
            q = st.get("quat") or _fl(rig.q_yaw(st["yaw"]))
            return np.asarray(st["pos"], float), np.asarray(q, float)
        e = by_id[eid]
        if is_humanoid(e) and joint in rig.SOCKETS:
            j, off = rig.SOCKETS[joint]
            p = st["parts"][j]
            q = np.asarray(p["quat"], float)
            s = e.get("height", 1.75) / rig.H_REF
            return np.asarray(p["pos"], float) + rig.q_rot(q, np.asarray(off) * s), q
        p = st["parts"][joint]
        return np.asarray(p["pos"], float), np.asarray(p["quat"], float)

    def attach(e):
        eid = e["id"]
        ivs = sorted(e["attach"], key=lambda a: a["t0"])
        held, rel, prev, last = None, {}, None, None
        for i in range(n):
            t = i / fps
            st = frames[i]["entities"][eid]
            act = None
            for k, a in enumerate(ivs):
                if t >= a["t0"] - 1e-9 and (a.get("t1") is None or t < a["t1"] - 1e-9):
                    act = k
            if prev is not None and act != prev:
                held = last if ivs[prev].get("after", "hold") == "hold" else None
            prev = act
            if act is not None:
                a = ivs[act]
                Pt, Qt = frame_of(a["to"], a.get("joint"), i)
                if act not in rel:
                    cp, cq = held if held is not None else (np.asarray(st["pos"], float), np.asarray(st["quat"], float))
                    qi = rig.q_conj(Qt)
                    off = np.asarray(a["offset"], float) if a.get("offset") is not None else rig.q_rot(qi, cp - Pt)
                    rq = rig.q_euler(a["rot"]) if a.get("rot") is not None else rig.q_mul(qi, cq)
                    rel[act] = (off, rq)
                off, rq = rel[act]
                P, Q = Pt + rig.q_rot(Qt, off), rig.q_mul(Qt, rq)
                last = (P, Q)
            elif held is not None:
                P, Q = held
            else:
                continue
            st["pos"], st["quat"], st["yaw"] = _fl(P), _fl(Q), _heading(Q)

    def finalize(eid):
        if eid in done or eid not in v2:
            return
        if eid in visiting:
            raise ValueError(f"attachment cycle through entity {eid!r}")
        visiting.add(eid)
        e, ctx = by_id[eid], v2[eid]
        for a in e.get("attach", []):
            finalize(a["to"])
        if e.get("attach"):
            attach(e)
        if is_humanoid(e):
            h, plant = e.get("height", 1.75), e.get("plant", True)
            kind = rig_kind(e)
            names = rig.joint_names(kind)
            cache = None
            for i in range(n):
                st = frames[i]["entities"][eid]
                if ctx["static"] and cache is not None:
                    st["parts"] = cache
                    continue
                J = rig.fk(h, st["pos"], st["quat"], ctx["pose"][i], plant, kind)
                st["parts"] = cache = {j: {"pos": _fl(J[j][0]), "quat": _fl(J[j][1]), "scale": [1.0, 1.0, 1.0]}
                                       for j in names}
        else:
            parts = entity_parts(e)
            if parts:
                order = _part_order(parts)
                cache = None
                for i in range(n):
                    st = frames[i]["entities"][eid]
                    if ctx["static"] and cache is not None:
                        st["parts"] = cache
                        continue
                    st["parts"] = cache = _compound_parts(order, st, ctx["anim"][i])
        visiting.discard(eid)
        done.add(eid)

    for e in spec["entities"]:
        finalize(e["id"])
