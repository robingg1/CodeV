"""pvg DSL extensions -> plain CWM DSL v2, run by both backends right before world.bake (bake_trace.py for cwm,
dsl_bake.py for three.js), so Cycles and three.js render the same expanded scene.

    spec, warnings = preprocess.run(spec, scene_path)   # rewrites scene_path (original kept as *.src.json)

Extensions: ``contacts`` (contacts.py) and the humanoid-pose guard (:func:`check_pose_pelvis`). Idempotent.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import List, Optional, Tuple

from proxy_scene import world

from . import contacts


def check_pose_pelvis(spec: dict) -> None:
    """Reject a humanoid ``pose`` that carries a ``pelvis`` key.

    ``pelvis`` is the root joint of the skeleton (``proxy_scene/rig.py`` JOINTS: parent None), so
    ``q_pelvis = q_root ∘ q_euler(pose["pelvis"])`` — a rotation written there is *in addition to* the
    entity's own ``yaw`` / ``rot``. A global heading put in ``pose.pelvis`` therefore double counts: the
    trace's ``yaw`` (root) and ``quat`` (pelvis, which is what ``rot_cum`` and ``body_axis`` read) disagree,
    and the failure surfaces far away as ``assert_yaw_delta`` contradicting ``rot_cum``.

    Every shipped scene is clean (0 hits over the 117 scene.json in output/ + examples/ and over every
    make_spec.py), so this costs nothing today; it exists because the natural mistake when attaching an
    external motion prior is to write its root rotation into ``pose.pelvis``.

    The global heading goes on the entity / track key as ``yaw`` (deg, CCW from +X) or ``rot``
    ([rx, ry, rz] deg or a quaternion). Leave ``pose.pelvis`` out entirely — it defaults to [0, 0, 0]."""
    hits = []
    for e in spec.get("entities") or ():
        if not isinstance(e, dict):
            continue
        for where, pose in _poses(e):
            if isinstance(pose, dict) and "pelvis" in pose:
                hits.append(f"entity {e.get('id')!r} {where}: pose['pelvis'] = {pose['pelvis']}")
    if hits:
        raise ValueError(
            "pose['pelvis'] is not allowed (" + "; ".join(hits[:5])
            + ("…" if len(hits) > 5 else "") + "). In cwm the pelvis is the skeleton's root joint, so a rotation "
            "written there composes ON TOP of the entity's own yaw/rot and the global heading is counted twice: "
            "the trace's root `yaw` and its pelvis `quat` (what rot_cum / body_axis read) then disagree, which "
            "shows up far away as assert_yaw_delta contradicting rot_cum. Put the global heading on the entity / "
            "track key as `yaw` (deg CCW from +X) or `rot`, and omit pose['pelvis'] entirely — even [0, 0, 0] is "
            "rejected: the key is the misconception, and omitting it gives the same FK as writing zero.")


def _poses(e: dict):
    """[(where, pose)] — the entity's static pose and every track key's pose."""
    out = []
    if isinstance(e.get("pose"), dict):
        out.append(("pose", e["pose"]))
    for i, k in enumerate(e.get("track") or ()):
        if isinstance(k, dict) and isinstance(k.get("pose"), dict):
            out.append((f"track[{i}] (t={k.get('t')}) pose", k["pose"]))
    return out


def run(spec: dict, scene_path: Optional[str] = None) -> Tuple[dict, List[str]]:
    check_pose_pelvis(spec)                 # before the expansion: the error names what was authored
    out, warnings = contacts.expand(spec)
    if out is not spec:
        world.validate(out)
        if scene_path:
            p = Path(scene_path)
            src = p.with_suffix(".src.json")
            if not src.exists():
                shutil.copy2(p, src)
            p.write_text(json.dumps(out))
    return out, warnings
