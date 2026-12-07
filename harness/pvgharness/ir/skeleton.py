"""IR → Coder starting point (v2 positioning: IR assists the Coder, it does not replace its code).

``seed`` writes into the Coder's shot_code/:
  ir_plan.json   the deterministic DSL lowering of the IR (per-frame root tracks, camera keys, shots);
                 IR-owned, regenerated whenever the plan revision changes.
  make_spec.py   only if absent: a thin entry that loads ir_plan.json and leaves the expressive layer
                 (poses, clothes, colours, set dressing, lights) to the Coder. Never overwritten.
The gate then checks the Coder's ACTUAL trace against the IR (pipeline.prepare_ir(ir_path=...)).
"""
from __future__ import annotations

import json
from pathlib import Path

from .compiler import compile_ir, lower_dsl, plan_check, resolve
from .model import ControlIR, sample

PLAN_FILE = "ir_plan.json"

CAMERA_IR_OWNED = "object paths, camera pos/look_at/lens per frame,\n  shot boundaries"
CAMERA_CODER_OWNED = ("object paths, camera lens per frame, shot boundaries\n  (camera pos/look_at in ir_plan.json are a SEED "
                      "-- [ir].camera_owner = coder: frame each shot yourself,\n  pvgdsl.camhelp; the shot-contract tests "
                      "check the Shot list's declaration)")
SEED_MARKER = "Scene code seeded from the control IR"   # [assist].edit_only finds the host seed by this line
SEED = '''"""Scene code seeded from the control IR (control_ir.json, revision {rev}).

ir_plan.json is the IR lowering: per-frame root track (pos, yaw) of every person and moving object,
the camera keys (pos, look_at, lens, optics) and the shots. The harness regenerates it whenever the
plan changes -- do not edit it, build on it here.

IR-owned (the pre-raster gate compares the ACTUAL trace with the IR and names what moved):
  entity ids, every person's root pos/yaw per frame, object paths, camera pos/look_at/lens per frame,
  shot boundaries, fps / nframes / resolution.
Yours (the brief and the storyboard decide): body pose per frame (track[i]["pose"]), parts / colours /
clothes (attached entities), extra static set dressing, lights.
"""
import json
import os

spec = json.load(open("ir_plan.json"))
ents = {{e["id"]: e for e in spec["entities"]}}

# ---- expressive layer ---------------------------------------------------------------------------
# e.g. ents["P1"]["color"] = [...]
#      for row in ents["P1"]["track"]:
#          row["pose"] = {{...}}          # local joint angles only; never write global yaw into pose
#      spec["entities"].append({{"id": "bench_01", "category": "box", ...}})   # new static props
# Body first: a held prop is ATTACHED to the hand that holds it ("attach": [{{"to": "P1", "joint": "r_hand",
# "t0": ..., "t1": ..., "offset": [...]}}], motion_prior.hold() builds it) and follows that hand; never key its
# path while held and then IK the arm onto it. Always give "offset" (without it the prop is glued wherever it is
# at t0, even 1 m from the hand). Keep its track keys OUTSIDE the hold: where it rests before / lands after.

json.dump(spec, open(os.environ["PVG_CWM_SCENE_OUT"], "w"))
'''


def aliases(ir: ControlIR | dict) -> dict:
    """IR id -> trace name mapping of the DSL lowering (entities keep their ids; shotN / cam_shotN)."""
    return lower_dsl(resolve(ir))[1]


def seed(ir_path: str | Path, code_dir: str | Path, lens: Optional[List[dict]] = None) -> dict:
    """Write ir_plan.json (always) and a seed make_spec.py (only if missing). Returns a small manifest.

    ``lens`` (storyboard.shot_lens rows, [assist].optics): the storyboard's own focal / f-stop / shutter /
    white-balance / focus numbers are merged into the plan's camera keys — the host knows them, so the Coder
    should not have to retype them (and a wrong value is a bookkeeping slip, not a scene decision). Rows are
    matched to shots by name, else by order, like checks/lens.py.
    """
    ir = ControlIR.load(ir_path)
    if ir.entry != "make_spec.py":
        raise ValueError(f"IR skeleton seeding supports make_spec.py only (IR entry {ir.entry!r})")
    code_dir = Path(code_dir)
    code_dir.mkdir(parents=True, exist_ok=True)
    # The skeleton is a starting point, not a release: a blocked static gate still seeds, the gate blocks later.
    manifest = compile_ir(ir, None, allow_unverified=True)
    scene = manifest["lowered_files"]["scene.json"]
    scene, optics_n = _merge_lens(scene, lens) if lens else (scene, 0)
    (code_dir / PLAN_FILE).write_text(scene)
    wrote_entry = not (code_dir / "make_spec.py").exists()
    if wrote_entry:
        text = SEED.format(rev=ir.revision)
        from .. import config

        if config.camera_by_coder():    # the seed camera keys are a starting point, the camera is the Coder's
            text = text.replace(CAMERA_IR_OWNED, CAMERA_CODER_OWNED)
        (code_dir / "make_spec.py").write_text(text)
    return {"ir_revision": ir.revision, "plan_gate": manifest["plan_report"]["release_gate"],
            "wrote_entry": wrote_entry, "aliases": manifest["aliases"], "lens_keys_seeded": optics_n}


def _merge_lens(scene_text: str, rows: List[dict]) -> Tuple[str, int]:
    """Storyboard lens rows -> the plan's camera keys. -> (scene json text, keys written).

    The storyboard is what checks/lens.py holds the take to ("lens parameters not recorded as the storyboard
    says"), so its numbers win over the IR's own optics where it gives one; a row's ``None`` leaves the IR's
    value alone. Row -> shot by name (``shot2`` -> the scene's 2nd shot), else by order."""
    scene = json.loads(scene_text)
    keys = (scene.get("camera") or {}).get("keys") or []
    shots = scene.get("shots") or []
    if not keys or not shots:
        return scene_text, 0
    by_name = {f"shot{s['shot']}": s for s in shots}
    fps = float(scene.get("fps") or 24.0)
    n = 0
    for k, row in enumerate(rows):
        s = by_name.get(str(row.get("shot") or "").strip()) or (shots[k] if k < len(shots) else None)
        if s is None:
            continue
        patch = {dst: row[src] for src, dst in (("focal", "lens"), ("fstop", "fstop"),
                                                ("shutter_angle", "shutter_angle"),
                                                ("kelvin", "white_balance_k"), ("focus", "focus_target"))
                 if row.get(src) is not None}
        if not patch:
            continue
        for key in keys:
            f = round(float(key.get("t", 0.0)) * fps)
            if int(s["start_frame"]) <= f <= int(s["end_frame"]):
                key.update(patch)
                n += 1
    return (json.dumps(scene, indent=2, allow_nan=False) if n else scene_text), n


def _r(v, n=2):
    return [round(float(x), n) for x in v] if isinstance(v, (list, tuple)) else round(float(v), n)


def summary(ir: ControlIR | dict) -> str:
    """Compact human-readable list of the IR-owned quantities (for the Coder's round task)."""
    ir = ControlIR.from_dict(ir) if isinstance(ir, dict) else ir
    lines = [f"CONTROL IR rev {ir.revision}: {ir.world_duration:g} s @ {ir.fps:g} fps, entry {ir.entry}"]
    for e in ir.entities:
        extra = f" h={e['height']:g} m" if e.get("height") else f" size={e['size']}" if e.get("size") else ""
        p = e["initial_transform"]["position"]
        lines.append(f"  entity {e['id']} ({e['category']}{extra}) at {_r(p)}" + (f" — {e['note']}" if e.get("note") else ""))
    for m in sorted(ir.motions, key=lambda m: (m["actor_id"], m["interval"][0])):
        t0, t1 = m["interval"]
        a, b = sample(m["root_path"], t0), sample(m["root_path"], t1)
        y0, y1 = sample(m["root_orientation"], t0), sample(m["root_orientation"], t1)
        sp = m.get("speed_range") or {}
        lines.append(f"  motion {m['id']}: {m['actor_id']} {m['action']} [{t0:g},{t1:g}] s root {_r(a)}→{_r(b)} "
                     f"yaw {y0:.1f}→{y1:.1f}°" + (f" speed {sp.get('min')}–{sp.get('max')} m/s" if sp else "")
                     + (f" — intent: {m['intent']}" if m.get("intent") else ""))
    for c in ir.cameras:
        f = c["intrinsics"]["focal"]["keys"]
        lines.append(f"  camera {c['id']} [{c['interval'][0]:g},{c['interval'][1]:g}] s focal "
                     + "→".join(f"{k['value']:g}" for k in f) + " mm, "
                     + f"{len(c['extrinsics']['position']['keys'])} position keys"
                     + (" roll " + "→".join(f"{k['t']:g}s:{k['value']:g}°" for k in c["extrinsics"]["roll"]["keys"])
                        if "roll" in c["extrinsics"] else ""))
    for s in sorted(ir.shots, key=lambda s: s["output_interval"][0]):
        lines.append(f"  shot {s['id']} [{s['output_interval'][0]:g},{s['output_interval'][1]:g}] s camera {s['camera_id']}"
                     + (f" must show {', '.join(s['visible_entities'])}" if s.get("visible_entities") else ""))
    for c in ir.constraints:
        lines.append(f"  constraint {c['id']} ({c.get('strength', 'hard')}): {c.get('predicate')} {json.dumps(c.get('params', {}))[:200]}")
    for a in (ir.provenance or {}).get("assumptions", []):
        lines.append(f"  assumption [{a.get('source')}] {a.get('topic')}: {a.get('value')}")
    report = plan_check(ir)
    bad = [r for r in report["constraint_results"] if r["verdict"] != "pass"]
    lines.append(f"  static plan gate: {'pass' if report['release_gate'] else 'BLOCKED'}"
                 + "".join(f"\n    - {r['id']}: {r['verdict']} {r.get('message', '')}" for r in bad[:12]))
    return "\n".join(lines)
