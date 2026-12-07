"""Simple proxy: collapse easy-routed human motion spans to a rest pose (no limb animation).

**Off by default, and off = the DSL scene is never touched** (``apply`` returns the same object, no file is
written next to the scene code, the renderer takes the identical bake path). On, it is a *host-side
deterministic* rewrite of the Coder's scene.json just before ``proxy_scene.world.bake``, in one of two **case-level**
modes (``decide_mode``), each behind its own switch ([proxy_simple].pure_enabled / mixed_enabled):

  * **pure** — the whole case is easy-tier only (no medium, no hard segment anywhere): every person whose
    *whole* timeline is easy drops its body to a box (``detail``: L1 = two torso OBBs + head OBB + nose cone
    + 8 rigid limb bars; L0 = two torso OBBs + head cone — the three.js DSL's own humanoid detail levels,
    ``render/threejs/dsl_bake.detail_segments``), on top of the pose freeze below.
  * **mixed** — the case has both easy and medium tiers (no hard), and easy time dominates medium time by
    >= ``simple_proxy_mixed_ratio()`` (default 2x): only the pose freeze below applies, body detail is
    **never** dropped (``allow_detail_drop=False``) — a case where one person has real motion to perform
    must not grow box-bodied neighbours just because they happen to be idle the whole time.

Both modes freeze the **body pose**, per frame, to the rest pose (all 16 joints zero; ``pelvis`` is never
written, see ``render/scene_dsl/pvgdsl/preprocess.check_pose_pelvis``), so arms/legs stop swinging and the pelvis
stops bobbing, for every easy span -- by design, this includes locomotion (walk/run/turn: the router's
"easy" tier is not just "standing still", see ``motion/router.py``'s module docstring). The root still moves
along its authored path/yaw at the authored speed; only the limbs stop articulating, which for a "pure"
whole-timeline-easy actor reads as a rigid body translating through the scene. This is an accepted,
intentional simplification for genuinely easy tiers, not a bug: the alternative (keeping full per-frame
animation) was tried and rejected because it defeats the point of the switch -- the Coder must still author
a full gait for a span the whole feature exists to let it skip. ``medium``-tier spans are never touched by
either mode.

Why here and not in the IR or in the Coder's prompt:
  * the IR is the *authority on root motion* (ids, paths, yaw, shots) and rejects unknown top-level fields —
    adding a "render this one as a box" field would change the control contract, the plan hash and every
    gate that reads it, for a purely representational decision;
  * the Coder must not be trusted to "volunteer" not to animate: precision here is not a matter of LLM
    compliance, and a Coder that animates anyway must not be able to break the guarantee;
  * scene.json is the bake's *only* input, so a rewrite there is exact, reproducible and independent of
    which code the Coder wrote.

What never changes (the contract the downstream d1 conditioning depends on): entity ids and order,
``category`` (a person is still a person, so the semantic / instance / depth classes are unchanged),
root ``pos`` / ``yaw`` / ``rot`` / ``scale`` / ``visible``, the camera, the shots, fps and nframes.
The trace keeps all 17 joints (a constant rest pose inside the span); the switch is recorded in
``trace["meta"]["simple_proxy"]`` so every consumer can tell a simplified actor from an animated one.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCHEMA = "pvg-simple-proxy/0.2"
SIDECAR = "simple_proxy.json"          # host-owned, next to the scene code (shot_code/), never written by the Coder
DETAIL_LEVELS = ("Lb", "L1", "L3")     # body of a fully-easy person: Lb = ONE box for the whole body (the
                                       # default and the one we use), L1 = torso/head OBBs + 8 limb bars,
                                       # L3 = the 17-segment rig, only frozen. L0 (two OBBs + head cone) is
                                       # gone: it read as a beaked block, Lb replaced it.

# proxy_scene/rig.py JOINTS minus the root joint. ``pelvis`` is deliberately absent: it composes on top of the
# entity's own yaw/rot, so writing it (even zeros) is rejected by pvgdsl.preprocess.check_pose_pelvis.
JOINTS = ("spine", "chest", "neck", "head",
          "l_shoulder", "l_elbow", "l_wrist", "r_shoulder", "r_elbow", "r_wrist",
          "l_hip", "l_knee", "l_ankle", "r_hip", "r_knee", "r_ankle")


def rest_pose() -> Dict[str, List[float]]:
    """The frozen pose: every joint at rest (arms straight down, legs straight, upright torso)."""
    return {j: [0.0, 0.0, 0.0] for j in JOINTS}


# ------------------------------------------------------------------ plan (routes -> sidecar)
def easy_spans(routes: dict) -> List[dict]:
    """Easy-routed segments of a ``pvg-motion-route/0.1`` document -> one span per (actor, motion).

    ``tier == "easy"`` *and* ``route == "default"`` only: a manual override that sends an easy tier
    anywhere else is not a span this switch may simplify."""
    out = []
    for s in (routes or {}).get("segments") or ():
        if s.get("tier") == "easy" and s.get("route", "default") == "default":
            out.append({"actor_id": s["actor_id"], "motion_id": s.get("motion_id"),
                        "interval_s": [float(s["interval_s"][0]), float(s["interval_s"][1])]})
    return out


def tier_totals(routes: dict) -> Dict[str, float]:
    """Case-wide duration (seconds) summed per tier across every actor. ``easy``/``medium`` only count
    segments still on the default route (same scope as ``easy_spans``: a manual override moves a segment
    out of this switch's authority); ``hard`` always counts — a hard tier is never on the default route,
    so filtering it the same way would always read zero and hide a real hard span from the decision."""
    totals = {"easy_s": 0.0, "medium_s": 0.0, "hard_s": 0.0}
    for s in (routes or {}).get("segments") or ():
        tier = s.get("tier")
        t0, t1 = s["interval_s"]
        dur = float(t1) - float(t0)
        if tier in ("hard", "loco"):          # loco = a prior-bearing lively move: never boxed / frozen
            totals["hard_s"] += dur
        elif tier in ("easy", "medium") and s.get("route", "default") == "default":
            totals[f"{tier}_s"] += dur
    return totals


def decide_mode(routes: dict, ratio: float) -> Optional[str]:
    """Case-level mode from the tier totals (never per-actor: a case is judged as a whole).

    - "pure": the whole case is easy-tier only (no medium, no hard anywhere).
    - "mixed": easy + medium only (no hard), and easy_s >= ratio * medium_s.
    - None: anything else (any hard, or medium not dominated enough, or no easy span at all)."""
    t = tier_totals(routes)
    easy_s, medium_s, hard_s = t["easy_s"], t["medium_s"], t["hard_s"]
    if hard_s > 0 or easy_s <= 0:
        return None
    if medium_s <= 0:
        return "pure"
    return "mixed" if easy_s >= ratio * medium_s else None


def plan(routes: dict, mode: str, detail: Optional[str] = None) -> dict:
    """Routes -> the sidecar document the renderer applies to the scene (seconds, not frames: only the
    bake knows fps / nframes). ``mode`` must be "pure" or "mixed" (see ``decide_mode``); "mixed" never
    allows a body-detail drop, regardless of ``detail``."""
    from .. import config

    if mode not in ("pure", "mixed"):
        raise ValueError(f"mode must be 'pure' or 'mixed', got {mode!r}")
    level = detail or config.simple_proxy_detail()
    if level not in DETAIL_LEVELS:
        raise ValueError(f"detail must be one of {DETAIL_LEVELS}, got {level!r}")
    return {"schema": SCHEMA, "rules_version": routes.get("rules_version"), "ir_sha256": routes.get("ir_sha256"),
            "mode": mode, "detail": level, "allow_detail_drop": mode == "pure", "spans": easy_spans(routes)}


def write(prod, routes: dict) -> Optional[dict]:
    """Write/refresh ``shot_code/simple_proxy.json`` for a production; returns the plan or None (off).

    Decides the case-level mode first (``decide_mode``), then checks only that mode's switch — a case that
    would qualify for "mixed" is not silently rendered "pure" (and vice versa) just because the other
    switch happens to be on."""
    from .. import config

    path = prod.code_dir / SIDECAR
    if not (prod.ir_enabled and prod.motion_router_enabled):
        if path.exists():
            path.unlink()
        return None
    mode = decide_mode(routes, config.simple_proxy_mixed_ratio())
    switch = {"pure": config.simple_proxy_pure_enabled, "mixed": config.simple_proxy_mixed_enabled}.get(mode)
    if mode is None or not switch():
        if path.exists():
            path.unlink()
        return None
    spans = easy_spans(routes)
    if not spans:
        if path.exists():
            path.unlink()
        return None
    doc = plan(routes, mode)
    prod.code_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2, ensure_ascii=False))
    return doc


def enabled() -> bool:
    """Either switch on: ``[proxy_simple].pure_enabled`` / PVG_SIMPLE_PROXY_PURE, or
    ``[proxy_simple].mixed_enabled`` / PVG_SIMPLE_PROXY_MIXED (both off by default)."""
    from .. import config

    return config.simple_proxy_pure_enabled() or config.simple_proxy_mixed_enabled()


def load(code_dir: Path | str) -> Optional[dict]:
    """The sidecar next to the scene code, if the host wrote one (None = nothing to do)."""
    p = Path(code_dir) / SIDECAR
    if not p.exists():
        return None
    doc = json.loads(p.read_text())
    if doc.get("schema") != SCHEMA:
        raise ValueError(f"{p}: expected {SCHEMA}, got {doc.get('schema')!r}")
    if doc.get("mode") not in ("pure", "mixed"):
        raise ValueError(f"{p}: mode must be 'pure' or 'mixed', got {doc.get('mode')!r}")
    if doc.get("detail") not in DETAIL_LEVELS:
        raise ValueError(f"{p}: detail must be one of {DETAIL_LEVELS}, got {doc.get('detail')!r}")
    return doc


# ------------------------------------------------------------------ frames
def _frames(intervals: Sequence[Sequence[float]], fps: float, n: int) -> List[int]:
    """Frame indices covered by the (merged) easy intervals: frame f samples t = f / fps."""
    hit = set()
    for t0, t1 in intervals:
        f0 = max(int(round(t0 * fps)), 0)
        f1 = min(int(round(t1 * fps)), n)          # [t0, t1): the last frame of a 0..n-1 span is n-1
        hit.update(range(f0, max(f1, f0)))
    return sorted(f for f in hit if 0 <= f < n)


def _by_actor(spans: Sequence[dict]) -> Dict[str, List[List[float]]]:
    out: Dict[str, List[List[float]]] = {}
    for s in spans:
        out.setdefault(s["actor_id"], []).append([float(s["interval_s"][0]), float(s["interval_s"][1])])
    return out


# ------------------------------------------------------------------ the transform
def apply(scene: dict, doc: Optional[dict]) -> Tuple[dict, dict]:
    """Rewrite persons' poses inside easy spans. ``doc is None`` (switch off / no easy span) -> identity.

    The report is what the run records (``status.json``, ``trace.meta.simple_proxy``): per actor the
    frozen frame range, the number of track keys rewritten and the body detail it got (None = the
    17-segment rig, only its pose was frozen)."""
    if not doc:
        return scene, {}
    n = int(scene["nframes"])
    fps = float(scene.get("fps", 24))
    detail = doc["detail"]
    allow_drop = doc.get("allow_detail_drop", True)
    by_actor = _by_actor(doc.get("spans") or ())
    report: Dict[str, Any] = {"schema": SCHEMA, "rules_version": doc.get("rules_version"),
                              "ir_sha256": doc.get("ir_sha256"), "mode": doc.get("mode"), "detail": detail,
                              "allow_detail_drop": allow_drop, "fps": fps, "nframes": n,
                              "actors": {}, "spans": list(doc.get("spans") or ())}
    rest = rest_pose()
    for e in scene.get("entities") or ():
        if e.get("category") != "person" or e.get("id") not in by_actor:
            continue
        frames = _frames(by_actor[e["id"]], fps, n)
        if not frames:
            continue
        # A body may only change its detail level for a whole timeline (dsl_bake: levels switch at cuts
        # only), so an actor that is easy for part of the run keeps the 17-segment rig and only freezes.
        # "mixed" mode (allow_drop=False) never drops detail even for a whole-timeline-easy actor: a case
        # that mixes tiers must not grow box-bodied neighbours just because one person stays idle longer.
        level = detail if allow_drop and len(frames) == n and detail != "L3" else None
        track = e.get("track")
        hit = set(frames)
        if not ("pose" in e or any("pose" in k for k in (track or ()))) and len(frames) != n:
            # A body with no pose at all is animated by the bake's own speed-driven gait; giving it pose keys
            # for part of the timeline would freeze the rest of it too (world.bake brackets pose keys), so a
            # part-easy actor is left alone and reported as skipped.
            report["actors"][e["id"]] = {"interval_s": by_actor[e["id"]], "frames": [frames[0], frames[-1] + 1],
                                         "frozen_frames": 0, "keys_rewritten": 0, "detail": None, "rigid": False,
                                         "skipped": "no pose track: freezing a sub-range would freeze the rest too"}
            continue
        if track is None:                      # static person: one pose for the whole run
            e["pose"] = dict(rest)
            keys = n
        else:
            keys = 0
            for i, k in enumerate(track):
                t = float(k["t"]) if "t" in k else i / fps
                if int(round(t * fps)) in hit:
                    k["pose"] = dict(rest)
                    keys += 1
            if not keys and len(frames) == n:   # no key landed inside (sparse track): pin the whole body
                e["pose"] = dict(rest)
                keys = n
        if level:
            e["detail"] = level
        report["actors"][e["id"]] = {"interval_s": by_actor[e["id"]], "frames": [frames[0], frames[-1] + 1],
                                     "frozen_frames": len(frames), "keys_rewritten": keys,
                                     "detail": level, "rigid": True}
    return scene, report


def apply_file(scene_path: Path | str, doc: dict, out_path: Path | str) -> dict:
    """Load -> apply -> write (the renderer keeps the Coder's scene.json as the untouched original)."""
    scene = json.loads(Path(scene_path).read_text())
    scene, report = apply(scene, doc)
    Path(out_path).write_text(json.dumps(scene))
    return report



# ------------------------------------------------------------------ what the agents are told
def simplified_actors(doc: Optional[dict], duration_s: Optional[float] = None) -> Dict[str, dict]:
    """{actor id: {"box": detail level or None, "intervals_s": [[t0, t1], ...]}} the host simplifies.

    ``doc`` is either the sidecar (pre-render: a whole-timeline actor gets the box when the mode allows it and
    ``duration_s`` says the spans cover the take) or the bake report (trace.meta.simple_proxy, exact)."""
    if not doc:
        return {}
    out: Dict[str, dict] = {}
    if isinstance(doc.get("actors"), dict) and doc.get("actors"):          # bake report
        for aid, a in doc["actors"].items():
            if a.get("skipped") or not a.get("frozen_frames"):
                continue
            out[aid] = {"box": a.get("detail"), "intervals_s": [list(map(float, iv)) for iv in a["interval_s"]]}
        return out
    for aid, ivs in _by_actor(doc.get("spans") or ()).items():
        box = None
        if doc.get("allow_detail_drop") and doc.get("detail") != "L3" and duration_s:
            cov = sorted(ivs)
            whole = cov[0][0] <= 1e-6 and cov[-1][1] >= duration_s - 1e-3 and all(
                b[0] <= a[1] + 1e-3 for a, b in zip(cov, cov[1:]))
            box = doc.get("detail") if whole else None
        out[aid] = {"box": box, "intervals_s": [list(map(float, iv)) for iv in ivs]}
    return out


_BOX = {"Lb": "ONE box for the whole body", "L1": "torso / head blocks + rigid limb bars"}


def agent_note(doc: Optional[dict], role: str, duration_s: Optional[float] = None) -> str:
    """The SIMPLE PROXY note for the Coder (role "coder") or the Verifier ("verifier"); "" when nothing is
    simplified. The host's rewrite is deliberate (easy-tier case): neither agent should spend effort on it."""
    acts = simplified_actors(doc, duration_s)
    if not acts:
        return ""
    lines = []
    for aid, a in sorted(acts.items()):
        ivs = ", ".join(f"{t0:g}-{t1:g} s" for t0, t1 in a["intervals_s"])
        lines.append(f"- {aid}: " + (f"the whole take as {_BOX.get(a['box'], a['box'])} (detail {a['box']}), "
                                     "rest pose" if a["box"] else f"rest pose (limbs and head do not move) in {ivs}"))
    mode = (doc or {}).get("mode") or "pure"
    head = (f"SIMPLE PROXY (host, mode {mode}): this case is easy-tier, so the HOST renders these people simplified "
            "ON PURPOSE - it rewrites the scene just before the bake, whatever the code says:\n" + "\n".join(lines))
    from .. import config

    if config.white_model_tint():      # tinted white model: the body's one pale tint stands for its colours
        if role == "coder":
            return (head + "\nThere: do not animate limbs, head turns, hands or a gait, and do not model costume / face "
                    "detail on a box body - it is overwritten. What still renders and is yours: root path, facing, "
                    "timing, body size / height, the body tint, props, set and cameras.")
        return (head + "\nInside these: judge ONLY position, path, facing, timing, body size and the body tint. A "
                "missing limb / head / hand motion or gait, a box instead of a body, costume or face detail, or a "
                "likeness to the reference beyond tint and build is EXPECTED - never raise an issue for it and never "
                "ask for a spec test on joint angles there.")
    if config.white_model():           # white-grey clay proxy: colours are not the Coder's job nor judged
        if role == "coder":
            return (head + "\nThere: do not animate limbs, head turns, hands or a gait, and do not model costume / face "
                    "detail on a box body - it is overwritten. What still renders and is yours: root path, facing, "
                    "timing, body size / height, props, set and cameras.")
        return (head + "\nInside these: judge ONLY position, path, facing, timing and body size. A missing limb / head / "
                "hand motion or gait, a box instead of a body, costume or face detail, or a likeness to the reference "
                "beyond build is EXPECTED - never raise an issue for it and never ask for a spec test on joint angles "
                "there.")
    if role == "coder":
        return (head + "\nThere: do not animate limbs, head turns, hands or a gait, and do not model costume / face "
                "detail on a box body - it is overwritten. What still renders and is yours: root path, facing, timing, "
                "body size / height, main colours, props, set and cameras.")
    return (head + "\nInside these: judge ONLY position, path, facing, timing, body size and main colours. A missing "
            "limb / head / hand motion or gait, a box instead of a body, costume or face detail, or a likeness to "
            "the reference beyond colour and build is EXPECTED - never raise an issue for it and never ask for a spec "
            "test on joint angles there.")
