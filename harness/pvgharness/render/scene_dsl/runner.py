"""Run a CWM route-A proxy render from pvgharness (host side).

Scene code is ``shot_code/make_spec.py``: a Python script that writes the CWM scene DSL
JSON to ``$PVG_CWM_SCENE_OUT``. Everything CWM runs in a subprocess with
``LD_LIBRARY_PATH`` removed (CWM bundles libs that clash with /usr/local/lib — see
code_world_model/bin/blender); pvg's own ``tools/lib`` must NOT be injected.

    dry_run (render=False): exec make_spec.py -> bake trace.json. Pure numpy, no Blender.
    render:                 ... -> bin/cwm-render-par -> frames dispatched per shot
                            -> multi-channel outputs copied to out_dir/aux/
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

from ... import config
from ..base import RunResult, scrubbed_env

HERE = Path(__file__).resolve().parent
BAKE = HERE / "bake_trace.py"

# CWM's extra channels, delivered alongside the shaded video (see out_dir/aux/).
AUX_FILES = ("shaded.mp4", "semantic.mp4", "depth.mp4", "grid.mp4", "labels.json")
AUX_SUFFIXES = (".npz",)

DEFAULT_CWM_ROOT = str(config.PROJECT_DIR.parent / "code_world_model")   # sibling checkout (same layout in a bundle)


def cwm_root() -> Path:
    """CWM checkout — only the Cycles route needs it (bin/cwm-render-par + its Blender); the bake is vendored."""
    return Path(config.setting("render.cwm", "root", DEFAULT_CWM_ROOT, "PVG_CWM_ROOT")).expanduser()


def cwm_python() -> Path:
    """Interpreter for make_spec.py and the bake: needs numpy + the vendored ``proxy_scene`` package (proxy_scene/ in this repo,
    installed with pvgharness), so the host's own python by default."""
    return Path(config.setting("render.cwm", "python", "", "PVG_CWM_PYTHON") or sys.executable).expanduser()


def _env() -> dict:
    """No credentials, and no LD_LIBRARY_PATH at all (CWM's Blender bundles its own libs)."""
    env = scrubbed_env()
    env.pop("LD_LIBRARY_PATH", None)
    env["PYTHONNOUSERSITE"] = "1"
    return env


def _run(cmd: List[str], cwd: Path, timeout: float, env: dict) -> Tuple[int, str, str]:
    try:
        p = subprocess.run(cmd, cwd=str(cwd), env=env, capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired as e:
        so = e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
        return -9, so, f"TIMEOUT after {timeout}s"


def _netns_prefix() -> tuple:
    from ..blender.runner import _netns_prefix as netns     # `unshare -n` when this host allows it

    return netns()


def _exec_spec(code_dir: Path, out_dir: Path, py: Path, timeout: float,
               env: dict, log: List[str]) -> Tuple[bool, str, str, str]:
    """Run make_spec.py (no network when available); it must write the scene DSL to $PVG_CWM_SCENE_OUT.
    -> (ok, scene path, error line, traceback). The traceback is make_spec's stderr tail (<= 4000 chars)
    with absolute paths of the scene code rewritten to shot_code/…, so the Coder sees file + line."""
    entry = code_dir / "make_spec.py"
    if not entry.exists():
        msg = f"{entry} not found — the cwm backend writes scene code as make_spec.py"
        return False, "", msg, msg
    scene = out_dir / "scene.json"
    child = dict(env, PVG_CWM_SCENE_OUT=str(scene),
                 PYTHONPATH=os.pathsep.join(p for p in (str(HERE), env.get("PYTHONPATH", "")) if p))
    rc, so, se = _run([*_netns_prefix(), str(py), str(entry)], code_dir, timeout, child)   # HERE: `import pvgdsl`
    log += ["===== make_spec.py", so[-4000:], se[-4000:]]
    if rc != 0:
        tb = (se.strip() or so.strip())[-4000:].replace(str(code_dir.resolve()) + os.sep, "shot_code/")
        last = tb.splitlines()[-1] if tb else f"rc={rc}"
        return False, "", f"make_spec.py failed (rc={rc}): {last}", tb
    if not scene.exists():
        msg = (f"make_spec.py did not write $PVG_CWM_SCENE_OUT ({scene}). "
               "End the script with: json.dump(spec, open(os.environ['PVG_CWM_SCENE_OUT'],'w'))")
        return False, "", msg, msg
    return True, str(scene), "", ""


def _bake(scene: str, out: Path, py: Path, timeout: float, env: dict, log: List[str]) -> Tuple[bool, str]:
    cmd = [str(py), str(BAKE), "--scene", scene, "--out", str(out)]
    rc, so, se = _run(cmd, out.parent, timeout, env)
    log += ["===== bake_trace.py", so[-2000:], se[-4000:]]
    if rc != 0 or not out.exists():
        return False, f"bake failed (rc={rc}): {se.strip().splitlines()[-1] if se.strip() else so[-500:]}"
    return True, ""


def _shots(trace: Path) -> List[dict]:
    return json.loads(trace.read_text())["shots"]


def _dispatch(render_out: Path, shots: List[dict], out_dir: Path) -> Tuple[bool, str]:
    """frames/NNNN.png (global frame numbers) -> shots/<name>/NNNN.png, hardlinked."""
    src = render_out / "frames"
    for s in shots:
        name, (f0, f1) = s["name"], s["frames"]
        d = out_dir / "shots" / name
        d.mkdir(parents=True, exist_ok=True)
        missing = []
        for f in range(f0, f1 + 1):
            p = src / f"{f:04d}.png"
            if not p.exists():
                missing.append(f)
                continue
            dst = d / f"{f:04d}.png"
            if not dst.exists():
                try:
                    os.link(p, dst)
                except OSError:
                    shutil.copy2(p, dst)
        if missing:
            return False, f"shot {name}: {len(missing)} frames missing from {src} (first: {missing[:8]})"
    return True, ""


def _collect_aux(render_out: Path, out_dir: Path) -> List[str]:
    aux = out_dir / "aux"
    aux.mkdir(parents=True, exist_ok=True)
    got = []
    for name in AUX_FILES:
        p = render_out / name
        if p.exists():
            shutil.copy2(p, aux / name)
            got.append(f"aux/{name}")
    for p in sorted(render_out.glob("*")):
        if p.is_file() and p.name.endswith(AUX_SUFFIXES):
            shutil.copy2(p, aux / p.name)
            got.append(f"aux/{p.name}")
    return got


def run_cwm(code_dir: Path, out_dir: Path, mode: str = "preview", render: bool = True,
            timeout: Optional[int] = None) -> RunResult:
    code_dir, out_dir = Path(code_dir).resolve(), Path(out_dir).resolve()
    root = cwm_root()
    py = cwm_python()
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    timeout = timeout or int(config.setting("render.cwm", "timeout", 1800, "PVG_CWM_TIMEOUT"))
    gpus = str(config.setting("render.cwm", "gpus", "0", "PVG_CWM_GPUS"))
    samples = int(config.setting("render.cwm", "samples", 16, "PVG_CWM_SAMPLES"))
    env = _env()
    t0 = time.time()
    log: List[str] = []
    status = {"ok": False, "stage": "spec", "error": None, "traceback": None, "shots": [], "timing": {}}

    def fail(stage: str, msg: str, tb: str = "") -> RunResult:
        status.update(ok=False, stage=stage, error=msg[:2000], traceback=(tb or "")[:4000])
        (out_dir / "status.json").write_text(json.dumps(status, indent=2))
        (out_dir / "cwm.log").write_text("\n".join(log))
        return RunResult(ok=False, returncode=1, out_dir=out_dir, status=status,
                         stdout_tail="\n".join("\n".join(log).splitlines()[-40:]),
                         stderr_tail=(tb or msg)[-4000:], elapsed=time.time() - t0)

    if not py.exists():
        return fail("spec", f"python for make_spec.py / the bake not found: {py} (set [render.cwm].python / PVG_CWM_PYTHON)")

    ok, scene, err, tb = _exec_spec(code_dir, out_dir, py, timeout, env, log)
    if not ok:
        return fail("spec", err, tb)

    # simple proxy: host-owned collapse of easy-routed spans to a rigid bbox (off: no sidecar, scene untouched).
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

    # Same host-owned reference composition as the three.js DSL path, before either backend bakes.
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

    trace = out_dir / "trace.json"
    ok, err = _bake(scene, trace, py, max(timeout - (time.time() - t0), 30), env, log)
    if not ok:
        return fail("bake", err, err)
    if status.get("simple_proxy") or status.get("motion_prior_compose"):
        doc = json.loads(trace.read_text())
        if status.get("simple_proxy"):
            doc["meta"]["simple_proxy"] = status["simple_proxy"]
        if status.get("motion_prior_compose"):
            doc["meta"]["motion_prior_compose"] = status["motion_prior_compose"]
        trace.write_text(json.dumps(doc))
    shots = _shots(trace)
    status["shots"] = shots
    status["warnings"] = json.loads(trace.read_text())["meta"].get("warnings", [])
    status["timing"]["bake"] = round(time.time() - t0, 3)

    aux: List[str] = []
    if render:
        render_out = out_dir / "cwm_render"
        t1 = time.time()
        cmd = [str(root / "bin" / "cwm-render-par"), "proxy", scene, str(render_out),
               "--gpus", gpus, "--samples", str(samples)]
        rc, so, se = _run(cmd, out_dir, max(timeout - (time.time() - t0), 60), env)
        log += ["===== cwm-render-par", so[-4000:], se[-4000:]]
        status["timing"]["render"] = round(time.time() - t1, 3)
        if rc != 0:
            return fail("render", f"cwm-render-par failed (rc={rc})",
                        (se or so)[-4000:] or "\n".join(log[-10:]))
        ok, err = _dispatch(render_out, shots, out_dir)
        if not ok:
            return fail("dispatch", err, err)
        aux = _collect_aux(render_out, out_dir)
        try:                                   # same engine-independent conditions as the three.js backend
            from ..conditions import export_conditions

            export_conditions(out_dir)
            aux += ["aux/conditions.json"] + [f"aux/{p.name}" for p in (out_dir / "aux").glob("conditions_*.npz")]
        except Exception as e:  # noqa: BLE001
            import traceback

            return fail("conditions", f"{type(e).__name__}: {e}", traceback.format_exc())

    status.update(ok=True, stage="done", error=None, traceback=None, aux=aux)
    status["timing"]["total"] = round(time.time() - t0, 3)
    (out_dir / "status.json").write_text(json.dumps(status, indent=2))
    (out_dir / "cwm.log").write_text("\n".join(log))
    return RunResult(ok=True, returncode=0, out_dir=out_dir, status=status,
                     stdout_tail="\n".join("\n".join(log).splitlines()[-40:]),
                     stderr_tail="", elapsed=time.time() - t0)
