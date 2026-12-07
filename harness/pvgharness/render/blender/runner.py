"""Run scene code in a headless Blender subprocess (separate process, own cwd, timeout,
optional network namespace isolation).

render=True: one process builds + bakes + probes the scene and saves scene.blend, then the frames of
all shots are split into ``render_workers`` contiguous chunks rendered by parallel Blender processes
(pvg.toml [render].workers). render=False (Coder dry run): build + probe only, no render-only baking."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Optional

from ... import config
from ..base import RunResult

HERE = Path(__file__).resolve().parent
ENTRY = HERE / "entry.py"          # runs inside Blender; pvgkit/ lives next to it
CHUNK = HERE / "render_chunk.py"


@lru_cache(maxsize=1)
def _netns_prefix() -> tuple:
    """Use `unshare -n` (no network) if this host allows it."""
    if not config.SANDBOX_NO_NET or not shutil.which("unshare"):
        return ()
    try:
        r = subprocess.run(["unshare", "-n", "true"], capture_output=True, timeout=10)
        return ("unshare", "-n") if r.returncode == 0 else ()
    except Exception:  # noqa: BLE001
        return ()


def _env() -> dict:
    env = {k: v for k, v in os.environ.items() if not k.endswith("_API_KEY")}
    env["LD_LIBRARY_PATH"] = config.EXTRA_LD + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    env["PYTHONNOUSERSITE"] = "1"
    return env


def _run(cmd, cwd, timeout):
    try:
        p = subprocess.run(cmd, cwd=cwd, env=_env(), capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired as e:
        so = e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
        return -9, so, f"TIMEOUT after {timeout}s"


def _chunks(shots, workers: int):
    """Split all shot frames into ≤ workers contiguous jobs of ~equal frame count."""
    frames = [(s, f) for s in shots for f in range(s["frames"][0], s["frames"][1] + 1)]
    if not frames:
        return []
    n = max(1, min(workers, len(frames) // 8 or 1))
    size = -(-len(frames) // n)
    jobs = []
    for k in range(0, len(frames), size):
        part, cur = frames[k:k + size], []
        for s, f in part:
            if cur and cur[-1][0] == s["name"] and cur[-1][3] == f - 1:
                cur[-1][3] = f
            else:
                cur.append([s["name"], s["camera"], f, f])
        jobs.append(cur)
    return jobs


def run_scene(code_dir: Path, out_dir: Path, mode: str = "preview", render: bool = True,
              timeout: Optional[int] = None) -> RunResult:
    code_dir, out_dir = Path(code_dir).resolve(), Path(out_dir).resolve()
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    timeout = timeout or config.RENDER_TIMEOUT
    cmd = [*_netns_prefix(), str(config.BLENDER), "-b", "--factory-startup", "--python-exit-code", "1",
           "-P", str(ENTRY), "--", "--code", str(code_dir), "--out", str(out_dir), "--mode", mode,
           "--pkg", str(HERE), "--no-render"]
    cmd.append("--save-blend" if render else "--dry")
    t0 = time.time()
    rc, so, se = _run(cmd, out_dir, timeout)
    status = json.loads((out_dir / "status.json").read_text()) if (out_dir / "status.json").exists() else {}
    log = [so, "----- stderr -----", se]
    ok = rc == 0 and status.get("ok", False)
    if ok and render:
        t1 = time.time()
        workers = int(config.setting("render", "workers", 6, "PVG_RENDER_WORKERS"))
        jobs = _chunks(status["shots"], workers)
        for j in jobs:
            for row in j:
                row.append(str(out_dir / "shots" / row[0]))

        def go(j):
            c = [*_netns_prefix(), str(config.BLENDER), "-b", str(out_dir / "scene.blend"), "--python-exit-code", "1",
                 "-P", str(CHUNK), "--", "--jobs", json.dumps(j)]
            return _run(c, out_dir, max(timeout - (time.time() - t0), 30))

        with ThreadPoolExecutor(max_workers=len(jobs) or 1) as ex:
            results = list(ex.map(go, jobs))
        bad = [(i, r) for i, r in enumerate(results) if r[0] != 0]
        for i, (crc, cso, cse) in enumerate(results):
            log += [f"===== render chunk {i} rc={crc}", cso[-3000:], cse[-3000:]]
        status["timing"]["render"] = round(time.time() - t1, 3)
        status["render_workers"] = len(jobs)
        if bad:
            ok, rc = False, bad[0][1][0]
            status.update(ok=False, stage="render", error=f"render chunk {bad[0][0]} failed",
                          traceback=bad[0][1][2][-4000:] or bad[0][1][1][-4000:])
        (out_dir / "status.json").write_text(json.dumps(status, indent=2))
    (out_dir / "blender.log").write_text("\n".join(log))
    return RunResult(ok=ok, returncode=rc, out_dir=out_dir, status=status,
                     stdout_tail="\n".join(so.splitlines()[-40:]), stderr_tail="\n".join(se.splitlines()[-60:]),
                     elapsed=time.time() - t0)
