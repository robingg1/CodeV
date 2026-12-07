"""HY-Motion prior producer (host side): isolated HY venv subprocess + content-keyed cache.

The harness never imports torch / hymotion: generation runs ``<hy python> hy_child.py job.json out/`` as an argv
subprocess (no shell) in its own session, fixed thread count, offline env. ``[hy_motion].device`` = "cpu" (default,
CUDA_VISIBLE_DEVICES="") or "cuda" (one GPU: ``gpu`` or the first of the caller's CUDA_VISIBLE_DEVICES; the HY venv's
torch is CPU-only, so ``torch_site`` names a CUDA torch site-packages put first on the child's sys.path).
Nothing is downloaded and nothing starts unless [hy_motion].enabled (+ IR + motion router) asks for it.

Cache key = text, generation duration, source fps, seed, cfg, weight-file content sha256 (once per process per
(path, size, mtime, ctime) - a 4 GB checkpoint is not re-hashed for every request),
model dir, child script sha, converter version, thread count, device. A path alone never keys the cache.
Entries are written to a temp dir and renamed into place (never half-written); a hit re-verifies the npz sha.
Failures raise HYUnavailable (missing interpreter / repo / weights) or HYFailure (timeout, child failure, bad
output) -- the caller turns them into hard_unresolved, never into a pass.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import signal
import subprocess
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from .. import config
from .smplh import CONVERT_VERSION, FPS_SRC, load_npz

GEN_SCHEMA = "pvg-hy-gen/1"
CHILD = Path(__file__).with_name("hy_child.py")
SERVE = Path(__file__).with_name("hy_serve.py")
SERVICE_ENV = "PVG_HY_MOTION_URL"     # unix:/abs/path.sock -> resident service; unset = one child per job
DEFAULT_REPO = str(config.PROJECT_DIR.parent / "HY-Motion-1.0")   # sibling checkout (same layout in a bundle)
DEFAULT_MODEL = "ckpts/tencent/HY-Motion-1.0-Lite"
WEIGHT_FILES = ("config.yml", "latest.ckpt")
MAX_SECONDS = 12.0


class HYUnavailable(RuntimeError):
    """A dependency is missing: no subprocess was started."""


class HYFailure(RuntimeError):
    """The child ran but did not deliver (timeout, non-zero exit, missing / malformed output)."""


def _sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


@dataclass
class HYConfig:
    repo: Path
    python: Path
    model: str = DEFAULT_MODEL
    threads: int = 32
    cfg: float = 5.0
    seeds: tuple = (7, 11, 23)
    timeout: float = 900.0
    cache_dir: Path = field(default_factory=lambda: config.OUTPUT_ROOT / "_hy_motion_cache")
    device: str = "cpu"
    gpu: str = ""
    torch_site: str = ""

    @classmethod
    def from_settings(cls) -> "HYConfig":
        s = lambda key, default, env="": config.setting("hy_motion", key, default, env)  # noqa: E731
        repo = Path(s("repo", DEFAULT_REPO, "PVG_HY_MOTION_REPO"))
        python = s("python", "", "PVG_HY_MOTION_PYTHON")
        cache = s("cache_dir", "", "PVG_HY_MOTION_CACHE")
        seeds = s("seeds", [7, 11, 23])
        if isinstance(seeds, str):
            seeds = [int(x) for x in seeds.split(",") if x.strip()]
        cache_dir = Path(cache) if cache else config.OUTPUT_ROOT / "_hy_motion_cache"
        if not cache_dir.is_absolute():
            cache_dir = config.PROJECT_DIR / cache_dir
        return cls(repo=repo, python=Path(python) if python else repo / ".venv" / "bin" / "python",
                   model=str(s("model", DEFAULT_MODEL, "PVG_HY_MOTION_MODEL")),
                   threads=int(s("threads", 32, "PVG_HY_MOTION_THREADS")), cfg=float(s("cfg", 5.0)),
                   seeds=tuple(int(x) for x in seeds), timeout=float(s("timeout", 900.0, "PVG_HY_MOTION_TIMEOUT")),
                   cache_dir=cache_dir,
                   device="cuda" if str(s("device", "cpu", "PVG_HY_MOTION_DEVICE")).strip().lower().startswith(
                       ("cuda", "gpu")) else "cpu",
                   gpu=str(s("gpu", "", "PVG_HY_MOTION_GPU")).strip(),
                   torch_site=str(s("torch_site", "", "PVG_HY_MOTION_TORCH_SITE")).strip())

    def weight_paths(self) -> list:
        return [self.repo / self.model / f for f in WEIGHT_FILES]

    def check(self) -> None:
        missing = [str(p) for p in (self.python, self.repo / "hymotion", *self.weight_paths(), CHILD)
                   if not p.exists()]
        if self.device == "cuda" and self.torch_site and not Path(self.torch_site).is_dir():
            missing.append(self.torch_site)
        if missing:
            raise HYUnavailable("missing_dependency: " + ", ".join(missing))
        if not os.access(self.python, os.X_OK):
            raise HYUnavailable(f"missing_dependency: not executable {self.python}")
        if (not self.seeds or self.threads < 1 or not math.isfinite(self.timeout) or self.timeout <= 0
                or not math.isfinite(self.cfg)):
            raise HYUnavailable("invalid_config: seeds/threads/timeout/cfg")

    def public(self) -> dict:
        return {"repo": str(self.repo), "python": str(self.python), "model": self.model, "threads": self.threads,
                "cfg": self.cfg, "seeds": list(self.seeds), "timeout_s": self.timeout, "device": self.device}


_SHA_MEMO: dict = {}
MEMO_MIN_BYTES = 64 << 20


def _sha_weight(p: Path) -> str:
    st = p.stat()
    if st.st_size < MEMO_MIN_BYTES:         # small files: always re-hashed (cheap, exact)
        return _sha_file(p)
    k = (str(p.resolve()), st.st_size, st.st_mtime_ns, st.st_ctime_ns)   # ctime: a preserved mtime still moves it
    if k not in _SHA_MEMO:
        _SHA_MEMO[k] = _sha_file(p)
    return _SHA_MEMO[k]


def weights_fingerprint(cfg: HYConfig) -> str:
    """Weight content sha (hashed once per process per (path, size, mtime, ctime))."""
    parts = [f"{p.name}:{_sha_weight(p)}" for p in cfg.weight_paths()]
    return hashlib.sha256("|".join(parts).encode()).hexdigest()


def gen_key(cfg: HYConfig, text: str, duration: float, seed: int, weights: str) -> tuple:
    inputs = {"schema": GEN_SCHEMA, "text": text, "duration_s": round(float(duration), 4), "fps_src": FPS_SRC,
              "seed": int(seed), "cfg": float(cfg.cfg), "weights_sha256": weights, "model": cfg.model,
              "child_sha256": _sha_file(CHILD), "converter": CONVERT_VERSION, "threads": int(cfg.threads),
              "device": cfg.device}
    return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest(), inputs


def _entry(cfg: HYConfig, key: str) -> Path:
    return cfg.cache_dir / "gen" / key[:2] / key


def _cached(cfg: HYConfig, key: str):
    d = _entry(cfg, key)
    try:
        meta = json.loads((d / "meta.json").read_text())
        npz = d / "motion.npz"
        if meta.get("key") == key and _sha_file(npz) == meta.get("npz_sha256"):
            return npz, meta
    except (OSError, ValueError):
        pass
    return None


def _commit(cfg: HYConfig, key: str, inputs: dict, npz: Path, extra: dict) -> Path:
    final = _entry(cfg, key)
    tmp = final.parent / f".{key}.{uuid.uuid4().hex[:8]}.tmp"
    tmp.mkdir(parents=True)
    shutil.copyfile(npz, tmp / "motion.npz")
    meta = {"key": key, "inputs": inputs, "npz_sha256": _sha_file(tmp / "motion.npz"), **extra}
    (tmp / "meta.json").write_text(json.dumps(meta, indent=1, sort_keys=True))
    try:
        os.replace(tmp, final)        # atomic directory rename; an existing valid entry wins
    except OSError:
        shutil.rmtree(tmp, ignore_errors=True)
        if _cached(cfg, key) is None:
            shutil.rmtree(final, ignore_errors=True)
            return _commit(cfg, key, inputs, npz, extra)
    return final / "motion.npz"


def _gpu_free_mib() -> dict:
    """{physical index: free MiB} from nvidia-smi ({} if unavailable)."""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=20)
        return {a.strip(): int(b) for a, b in (l.split(",") for l in r.stdout.strip().splitlines() if "," in l)}
    except (OSError, ValueError, subprocess.SubprocessError):
        return {}


def _gpu_order(cfg: HYConfig) -> list:
    """Candidate GPUs, freest first: cfg.gpu pins one; else the caller's CUDA_VISIBLE_DEVICES, else every GPU.
    Other jobs on this box grab whole GPUs (H3 workers ~125 GiB), so the first visible one is often full."""
    if cfg.gpu:
        return [str(cfg.gpu)]
    vis = [g.strip() for g in (os.environ.get("CUDA_VISIBLE_DEVICES") or "").split(",") if g.strip()]
    free = _gpu_free_mib()
    cands = vis or sorted(free, key=int) or ["0"]
    return sorted(cands, key=lambda g: -free.get(g, 0))


def _service_path() -> str:
    """PVG_HY_MOTION_URL=unix:/abs/path.sock -> that path, else "" (no service)."""
    raw = os.environ.get(SERVICE_ENV, "").strip()
    return raw[5:] if raw.startswith("unix:") else ""


def _child_env(cfg: HYConfig, gpu: str) -> dict:
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu if cfg.device == "cuda" else "",
           "OMP_NUM_THREADS": str(cfg.threads), "MKL_NUM_THREADS": str(cfg.threads),
           "OPENBLAS_NUM_THREADS": str(cfg.threads), "USE_HF_MODELS": "0", "HF_HUB_OFFLINE": "1",
           "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "PYTHONNOUSERSITE": "1"}
    env.pop("PYTHONPATH", None)       # the HY venv must not see the harness packages
    return env


def _spawn_service(cfg: HYConfig, path: str) -> None:
    """Start hy_serve.py detached: one model load, then it serves every later job."""
    gpus = _gpu_order(cfg) if cfg.device == "cuda" else [""]
    env = _child_env(cfg, gpus[0] if gpus else "")
    with open(path + ".log", "ab") as log:
        subprocess.Popen([str(cfg.python), "-u", str(SERVE), path], cwd=str(cfg.repo), env=env,
                         stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                         start_new_session=True)


def _run_service(cfg: HYConfig, job: dict, out: Path, path: str) -> dict:
    """One job against the resident service: no model load, no VRAM spike, serialized by it."""
    import socket

    payload = dict(job, out_dir=str(out))
    t0 = time.time()
    deadline = t0 + max(60.0, min(cfg.timeout, 900.0))
    spawned = False
    while True:
        try:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.settimeout(cfg.timeout)
            sock.connect(path)
            break
        except OSError:
            sock.close()
            if not spawned:
                _spawn_service(cfg, path)      # first caller starts it; a second one just waits
                spawned = True
            if time.time() > deadline:
                raise HYFailure("hy service not reachable at %s (log: %s.log)" % (path, path))
            time.sleep(1.0)
    try:
        sock.sendall(json.dumps(payload).encode() + b"\n")
        buf = b""
        while not buf.endswith(b"\n"):
            chunk = sock.recv(65536)
            if not chunk:
                break
            buf += chunk
        reply = json.loads(buf.decode())
    except (OSError, ValueError) as exc:
        raise HYFailure("hy service transport error: %s: %s" % (type(exc).__name__, exc)) from exc
    finally:
        sock.close()
    if not reply.get("ok"):
        raise HYFailure("hy service failed: %s" % reply.get("error"))
    samples = (reply.get("result") or {}).get("samples") or []
    return {"seconds": round(time.time() - t0, 2), "service": True,
            "log_tail": "hy_serve: %d sample(s) %s" % (len(samples), [s.get("name") for s in samples])}


def _run_child(cfg: HYConfig, job: dict, out: Path) -> dict:
    path = _service_path()
    if path:
        try:
            return _run_service(cfg, job, out, path)
        except HYFailure as exc:
            print("[hy] service unusable (%s) - falling back to a one-shot child" % exc, flush=True)
    if cfg.device != "cuda":
        return _run_child_on(cfg, job, out, "")
    order = _gpu_order(cfg)
    for i, gpu in enumerate(order[:2]):
        try:
            return _run_child_on(cfg, job, out, gpu)
        except HYFailure as exc:
            if i + 1 >= min(2, len(order)) or "OutOfMemory" not in str(exc) and "out of memory" not in str(exc):
                raise
    raise AssertionError("unreachable")


def _run_child_on(cfg: HYConfig, job: dict, out: Path, gpu: str) -> dict:
    job_path = out / "job.json"
    job_path.write_text(json.dumps(job))
    env = _child_env(cfg, gpu)
    argv = [str(cfg.python), "-u", str(CHILD), str(job_path), str(out)]
    t0 = time.time()
    with open(out / "child.log", "wb") as log:
        proc = subprocess.Popen(argv, cwd=str(cfg.repo), env=env, stdout=log, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, start_new_session=True)
        try:
            rc = proc.wait(timeout=cfg.timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)   # only the session this call started
            except ProcessLookupError:
                pass
            proc.wait()
            log.flush()
            tail = (out / "child.log").read_bytes()[-800:].decode(errors="replace")
            raise HYFailure(f"timeout after {cfg.timeout:g}s; diagnostics={out}: {tail}")
    tail = (out / "child.log").read_bytes()[-2000:].decode(errors="replace")
    if rc != 0:
        raise HYFailure(f"child_failed rc={rc}; diagnostics={out}: {tail[-800:]}")
    return {"seconds": round(time.time() - t0, 2), "log_tail": tail[-800:]}


def generate(cfg: HYConfig, text: str, duration: float, log=None) -> dict:
    """seed -> {"npz": Path | None, "cache": "hit"|"miss", "key", "error"?}. Raises HYUnavailable / HYFailure."""
    return generate_many(cfg, [(text, duration)], log=log)[0]


def generate_many(cfg: HYConfig, requests, log=None) -> list:
    """[(text, duration)] -> [seed -> {...}] in order: every missing (request, seed) in ONE child (one model load)."""
    reqs = []
    for text, duration in requests:
        if not text.strip():
            raise HYFailure("empty_text")
        if not 0 < duration <= MAX_SECONDS:
            raise HYFailure(f"duration {duration:g}s outside (0, {MAX_SECONDS:g}]")
        reqs.append((text, float(duration)))
    cfg.check()
    weights = weights_fingerprint(cfg)
    outs, items = [], []
    for r, (text, duration) in enumerate(reqs):
        out, todo = {}, []
        for seed in cfg.seeds:
            key, inputs = gen_key(cfg, text, duration, seed, weights)
            hit = _cached(cfg, key)
            out[seed] = {"key": key, "inputs": inputs, "npz": hit[0] if hit else None,
                         "cache": "hit" if hit else "miss"}
            if not hit:
                todo.append(seed)
        outs.append(out)
        if todo:
            items.append({"text": text, "duration": duration, "seeds": todo, "name": f"r{r}"})
    if items:
        work = cfg.cache_dir / "tmp" / uuid.uuid4().hex
        work.mkdir(parents=True)
        complete = False
        try:
            job = {"repo": str(cfg.repo), "model": cfg.model, "cfg": float(cfg.cfg), "threads": int(cfg.threads),
                   "device": cfg.device, "torch_site": cfg.torch_site, "items": items}
            run = _run_child(cfg, job, work)
            if log:
                log("hy child finished", requests=len(items), seeds=sorted({s for it in items for s in it["seeds"]}),
                    seconds=run["seconds"], device=cfg.device)
            complete = True
            for it in items:
                out = outs[int(it["name"][1:])]
                for seed in it["seeds"]:
                    npz = work / f"{it['name']}_s{seed}.npz"
                    try:
                        load_npz(npz)
                    except (OSError, ValueError, KeyError) as exc:
                        out[seed]["error"] = f"bad_output: {exc}; diagnostics={work}"
                        complete = False
                        continue
                    out[seed]["npz"] = _commit(cfg, out[seed]["key"], out[seed]["inputs"], npz,
                                               {"child_seconds": run["seconds"]})
        finally:
            if complete:
                shutil.rmtree(work, ignore_errors=True)
    return outs
