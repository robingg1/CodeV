"""Host side of the three.js backend's CWM-DSL path, and the label post-processing of both paths.

    make_spec.py (host python + vendored proxy_scene, writes $PVG_CWM_SCENE_OUT) | scene.json
      -> dsl_bake.py: proxy_scene.world.bake -> trace.json (render/scene_dsl/trace_map) + dsl/{meta.json,xf.bin,cam.bin}
      -> runner.mjs --dsl: frames/NNNN.png + labels/NNNN.lbl (whole timeline)
      -> frames hard-linked into shots/<shot>/ (output contract), aux/ written by render/proxy_post.py

Dry run (render=False) stops after the bake: no browser at all, so it costs what the cwm backend's
dry run costs (make_spec + world.bake).
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import List, Optional, Sequence

from ..base import RunResult
from ..scene_dsl import runner as cwm_runner
from .. import proxy_post

HERE = Path(__file__).resolve().parent
BAKE = HERE / "dsl_bake.py"


def _status(out_dir: Path, status: dict, log: List[str]) -> None:
    (out_dir / "status.json").write_text(json.dumps(status, indent=2))
    (out_dir / "render.log").write_text("\n".join(log))


def run_dsl(backend, code_dir: Path, out_dir: Path, mode: str = "preview", render: bool = True,
            timeout: float = 900, frames: Optional[List[int]] = None,
            channels: Optional[List[str]] = None) -> RunResult:
    """frames: render only these timeline frames (Coder preview): frames/NNNN.png + labels/NNNN.lbl are
    left as they are (no shots/ dispatch, no aux post-processing)."""
    from . import channels_for, lights_override

    t0 = time.time()
    py = cwm_runner.cwm_python()
    env = cwm_runner._env()
    log: List[str] = []
    status = {"ok": False, "stage": "spec", "error": None, "traceback": None, "shots": [], "timing": {},
              "engine": "threejs-dsl"}

    def fail(stage: str, msg: str, tb: str = "") -> RunResult:
        status.update(ok=False, stage=stage, error=msg[:2000], traceback=(tb or msg)[:4000])
        _status(out_dir, status, log)
        return RunResult(ok=False, returncode=1, out_dir=out_dir, status=status,
                         stdout_tail="\n".join("\n".join(log).splitlines()[-40:]), stderr_tail=(tb or msg)[-4000:],
                         elapsed=time.time() - t0)

    if not py.exists():
        return fail("spec", f"python for make_spec.py / the bake not found: {py} "
                            "(set [render.cwm].python / PVG_CWM_PYTHON)")
    if (code_dir / "make_spec.py").exists():
        ok, scene, err, tb = cwm_runner._exec_spec(code_dir, out_dir, py, timeout, env, log)
        if not ok:
            return fail("spec", err, tb)
    else:
        scene = str(out_dir / "scene.json")
        shutil.copy2(code_dir / "scene.json", scene)
    status["timing"]["spec"] = round(time.time() - t0, 3)

    # world state: transform bindings -> per-frame track keys of the scene (so the bake / trace carries them)
    from ... import worldstate as wsm

    ws = wsm.load(code_dir)
    if ws:
        errs = wsm.validate(ws)
        if errs:
            return fail("world_state", "world_state.json is invalid: " + "; ".join(errs))
        try:
            sc = json.loads(Path(scene).read_text())
            sc, notes = wsm.inject_dsl(sc, ws)
        except wsm.WorldStateError as e:
            return fail("world_state", f"world-state binding cannot be applied to this scene: {e}")
        except (KeyError, ValueError) as e:
            return fail("world_state", f"world-state injection failed: {type(e).__name__}: {e}")
        scene = str(out_dir / "scene_ws.json")
        Path(scene).write_text(json.dumps(sc))
        log.append("===== world state: " + "; ".join(notes or ["no transform bindings"]))
        status["world_state"] = {"source": ws.get("source"), "injected": notes}

    # simple proxy: host-owned collapse of easy-routed spans to a rigid bbox, applied to the Coder's
    # scene.json right before the bake. Off: there is no sidecar, so the scene is byte-identical.
    from ...motion import simple

    sp = simple.load(code_dir) if simple.enabled() else None
    if sp:
        try:
            sc = json.loads(Path(scene).read_text())
            _, report = simple.apply(sc, sp)
        except (KeyError, ValueError, TypeError) as e:
            return fail("simple_proxy", f"the simple-proxy plan cannot be applied to this scene: "
                                        f"{type(e).__name__}: {e}")
        scene = str(out_dir / "scene_sp.json")
        Path(scene).write_text(json.dumps(sc))
        log.append("===== simple proxy: " + json.dumps(report, ensure_ascii=False))
        status["simple_proxy"] = report

    # Compose host-owned prior after Coder scene code, then apply the selected rig and drawn grippers.
    if (Path(code_dir) / "motion_prior").is_dir():
        from ...motion import reference

        try:
            sc = json.loads(Path(scene).read_text())
            report = reference.compose_scene(sc, code_dir)
            sc["motion_pose_trace"] = True
            kinds = reference.rig_actors(code_dir)
            marked = reference.mark_rig(sc, code_dir)
            grip = reference.grip_hands(sc)
            swivel = reference.repair_elbows(sc)
            if swivel:
                report["elbow_swivel_repaired"] = swivel
        except (OSError, ValueError, TypeError, KeyError, IndexError, ImportError) as exc:
            return fail("motion_prior", f"motion prior composition failed: {type(exc).__name__}: {exc}")
        scene = str(out_dir / "scene_mp.json")
        Path(scene).write_text(json.dumps(sc))
        status["motion_prior_compose"] = report
        if marked:
            log.append("===== rig: " + ", ".join(f"{a}={kinds[a]}" for a in marked))
            status["rig_plus"] = {a: kinds[a] for a in marked}
        if grip:
            log.append("===== grip: " + json.dumps(grip, ensure_ascii=False))
            status["grip"] = grip

    t1 = time.time()
    lights = lights_override()
    cmd = [str(py), str(BAKE), "--scene", scene, "--out", str(out_dir)]
    if lights:
        cmd += ["--lights", json.dumps(lights)]
    if not render:
        cmd.append("--no-render-data")
    rc, so, se = cwm_runner._run(cmd, out_dir, max(timeout - (time.time() - t0), 30), env)
    log += ["===== dsl_bake.py", so[-2000:], se[-4000:]]
    if rc != 0 or not (out_dir / "trace.json").exists():
        return fail("bake", f"bake failed (rc={rc}): {se.strip().splitlines()[-1] if se.strip() else so[-500:]}", se)
    if ws:
        wsm.annotate_trace(out_dir / "trace.json", ws)
    trace = json.loads((out_dir / "trace.json").read_text())
    if status.get("simple_proxy") or status.get("motion_prior_compose"):
        if status.get("simple_proxy"):
            trace["meta"]["simple_proxy"] = status["simple_proxy"]
        if status.get("motion_prior_compose"):
            trace["meta"]["motion_prior_compose"] = status["motion_prior_compose"]
        (out_dir / "trace.json").write_text(json.dumps(trace))
    status["shots"] = trace["shots"]
    status["warnings"] = trace["meta"].get("warnings", [])
    status["timing"]["bake"] = round(time.time() - t1, 3)
    if not render:
        status.update(ok=True, stage="done")
        status["timing"]["total"] = round(time.time() - t0, 3)
        _status(out_dir, status, log)
        return RunResult(ok=True, returncode=0, out_dir=out_dir, status=status, elapsed=time.time() - t0)

    channels = list(channels) if channels else channels_for("dsl")
    meta = json.loads((out_dir / "dsl" / "meta.json").read_text())
    if "orient" in channels and not meta.get("persons"):     # orient = body orientation of humanoids only
        channels = [c for c in channels if c != "orient"]
    t2 = time.time()
    rc, so, se = backend.node(code_dir, out_dir, mode, True, max(timeout - (time.time() - t0), 60), channels,
                              dsl_dir=out_dir / "dsl",
                              extra=["--frames", ",".join(str(int(f)) for f in frames)] if frames else None)
    node = backend._result(out_dir, rc, so, se, t2)
    log += ["===== runner.mjs", so[-6000:], se[-4000:]]
    if not node.ok:
        return fail(node.status.get("stage", "render"), node.status.get("error") or "runner failed",
                    node.status.get("traceback") or se)
    status["gl"] = node.status.get("gl")
    status["render_workers"] = node.status.get("render_workers")
    status["timing"]["render"] = round(time.time() - t2, 3)
    status["timing"]["render_detail"] = node.status.get("timing")
    if ws and ws.get("hud") and "shaded" in channels:       # the game HUD, burned in + as a separate layer
        from .. import hud

        t_h = time.time()
        fs = list(frames) if frames else list(range(int(meta["nframes"])))
        items = [(f, out_dir / "frames" / f"{f:04d}.png") for f in fs if (out_dir / "frames" / f"{f:04d}.png").exists()]
        try:
            hud.apply(out_dir, items, ws, aux=not frames)
        except Exception as e:  # noqa: BLE001
            import traceback

            return fail("hud", f"{type(e).__name__}: {e}", traceback.format_exc())
        status["timing"]["hud"] = round(time.time() - t_h, 3)
    if ws and ws.get("minimap") and "shaded" in channels:   # the minimap panel, same two deliveries as the HUD
        from .. import minimap

        t_m = time.time()
        fs = list(frames) if frames else list(range(int(meta["nframes"])))
        items = [(f, out_dir / "frames" / f"{f:04d}.png") for f in fs if (out_dir / "frames" / f"{f:04d}.png").exists()]
        try:
            minimap.apply(out_dir, items, ws, aux=not frames)
        except Exception as e:  # noqa: BLE001
            import traceback

            return fail("minimap", f"{type(e).__name__}: {e}", traceback.format_exc())
        status["timing"]["minimap"] = round(time.time() - t_m, 3)
    if frames:
        status.update(ok=True, stage="done", channels=channels, preview_frames=list(frames))
        status["timing"]["total"] = round(time.time() - t0, 3)
        _status(out_dir, status, log)
        return RunResult(ok=True, returncode=0, out_dir=out_dir, status=status, elapsed=time.time() - t0)
    if "shaded" in channels:
        ok, err = cwm_runner._dispatch(out_dir, trace["shots"], out_dir)
        if not ok:
            return fail("dispatch", err)
    aux: List[str] = []
    if "labels" in channels:
        t3 = time.time()
        meta = json.loads((out_dir / "dsl" / "meta.json").read_text())
        n = meta["nframes"]
        frames = [((out_dir / "frames" / f"{f:04d}.png") if "shaded" in channels else None,
                   out_dir / "labels" / f"{f:04d}.lbl") for f in range(n)]
        try:
            proxy_post.process(out_dir / "aux", frames, tuple(meta["resolution"]), meta["fps"],
                               {int(k): v for k, v in meta["instance_to_semantic"].items()},
                               tuple(meta["proxy_resolution"]), "shaded",
                               meta={"instances": meta["instances"], "lights": meta["lights"],
                                     "renderer": f"pvg three.js ({status.get('gl')})"})
        except Exception as e:  # noqa: BLE001
            import traceback

            return fail("post", f"{type(e).__name__}: {e}", traceback.format_exc())
        if "orient" in channels:
            try:
                proxy_post.process_orient(out_dir / "aux", [out_dir / "labels" / f"{f:04d}.ori" for f in range(n)],
                                          tuple(meta["resolution"]), meta["fps"], tuple(meta["proxy_resolution"]))
            except Exception as e:  # noqa: BLE001
                import traceback

                return fail("orient", f"{type(e).__name__}: {e}", traceback.format_exc())
        try:
            from ..conditions import export_conditions

            export_conditions(out_dir, meta["proxy_resolution"])
            if "scoc" in channels:      # host-side defocus channel: label depth + the trace's lens parameters
                from ..scoc import export_scoc

                export_scoc(out_dir, [out_dir / "labels" / f"{f:04d}.lbl" for f in range(n)],
                            tuple(meta["resolution"]), meta["fps"], tuple(meta["proxy_resolution"]))
        except Exception as e:  # noqa: BLE001
            import traceback

            return fail("conditions", f"{type(e).__name__}: {e}", traceback.format_exc())
        shutil.rmtree(out_dir / "labels", ignore_errors=True)
        aux = [f"aux/{p}" for p in proxy_post.aux_files(out_dir / "aux", tuple(meta["proxy_resolution"]))]
        status["timing"]["post"] = round(time.time() - t3, 3)
    elif "shaded" in channels:          # no labels: still deliver the whole-timeline shaded.mp4
        from ...runtime import media

        (out_dir / "aux").mkdir(exist_ok=True)
        media.frames_to_mp4(out_dir / "frames", out_dir / "aux" / "shaded.mp4", trace["meta"]["fps"], 0)
        aux = ["aux/shaded.mp4"]
    shutil.rmtree(out_dir / "frames", ignore_errors=True)        # shots/ keep the hard links
    status.update(ok=True, stage="done", error=None, traceback=None, aux=aux, channels=channels)
    status["timing"]["total"] = round(time.time() - t0, 3)
    _status(out_dir, status, log)
    return RunResult(ok=True, returncode=0, out_dir=out_dir, status=status,
                     stdout_tail="\n".join("\n".join(log).splitlines()[-40:]), elapsed=time.time() - t0)


def probe(backend, out_dir: Path, frames: List[int], timeout: float = 300) -> list:
    """Evaluated three.js state of an already rendered DSL run (out_dir/dsl kept): per frame the camera
    matrix (Z-up, row-major 4x4), lens and every object's world matrix (3x4) + visibility, in the order of
    dsl/meta.json "objects". Used by tests and reports/repro_compare.py."""
    out_dir = Path(out_dir).resolve()
    tmp = out_dir / "_probe"
    tmp.mkdir(exist_ok=True)
    shutil.copy2(out_dir / "trace.json", tmp / "trace.json")
    rc, so, se = backend.node(out_dir, tmp, "preview", False, timeout, [], dsl_dir=out_dir / "dsl",
                              extra=["--probe", ",".join(str(int(f)) for f in frames)])
    if rc != 0 or not (tmp / "probe.json").exists():
        raise RuntimeError(f"probe failed rc={rc}: {se[-2000:] or so[-2000:]}")
    res = json.loads((tmp / "probe.json").read_text())
    shutil.rmtree(tmp, ignore_errors=True)
    return res


def post_js_labels(out_dir: Path, res: RunResult, channels: Sequence[str] = ()) -> None:
    """main.js scenes with the labels channel: aux/ over the edited reel (shots in list order).
    pvgkit's 12 semantic classes are mapped to CWM's 10 (proxy_post.PVG_TO_CWM)."""
    idx = json.loads((out_dir / "labels" / "index.json").read_text())
    inst = idx.get("instances") or {}
    inst2sem = {int(k): proxy_post.PVG_TO_CWM.get(v.get("semantic"), 6) for k, v in inst.items()}
    frames = [(out_dir / png if (out_dir / png).exists() else None, out_dir / "labels" / f"{key}.lbl")
              for key, _cam, _f, png in idx["frames"]]
    trace = json.loads((out_dir / "trace.json").read_text())
    t = time.time()
    proxy_post.process(out_dir / "aux", frames, tuple(idx["resolution"]), trace["meta"]["fps"], inst2sem,
                       meta={"instances": {v["name"]: int(k) for k, v in inst.items()},
                             "instance_semantic_pvg": {k: v["semantic"] for k, v in inst.items()},
                             "frames_order": "edited reel: trace shots in list order",
                             "reel": [[c, f] for _k, c, f, _p in idx["frames"]]})
    from ..conditions import export_conditions

    export_conditions(out_dir)
    if "scoc" in channels:
        from ..scoc import export_scoc

        export_scoc(out_dir, [out_dir / "labels" / f"{key}.lbl" for key, _c, _f, _p in idx["frames"]],
                    tuple(idx["resolution"]), trace["meta"]["fps"])
    shutil.rmtree(out_dir / "labels", ignore_errors=True)
    res.status["aux"] = [f"aux/{p}" for p in proxy_post.aux_files(out_dir / "aux")]
    res.status.setdefault("timing", {})["post"] = round(time.time() - t, 3)
    (out_dir / "status.json").write_text(json.dumps(res.status, indent=2))
