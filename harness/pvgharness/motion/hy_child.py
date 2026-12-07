"""HY-Motion child process: runs INSIDE the HY-Motion virtualenv, never inside the harness.

    <hy python> hy_child.py <job.json> <out_dir>

Standalone on purpose: imports nothing from pvgharness (the HY venv does not have it) and the harness never
imports torch / hymotion. job.json = {"repo", "model", "cfg", "threads", "device": "cpu"|"cuda", "torch_site",
"items": [{"text", "duration", "seeds": [..], "name"}]} (legacy: top-level "text", "duration", "seeds").
Writes <out_dir>/<name>_s<seed>.npz (legacy: s<seed>.npz) and <out_dir>/result.json, offline; one model load.
"""
import json
import os
import sys
import time

# Executing this file puts motion/ first on sys.path; its select.py must not shadow stdlib select.
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or os.getcwd()) != _SCRIPT_DIR]


def prepare(job):
    """Env + sys.path + cwd for one HY job (device / threads / offline / CUDA torch site)."""
    gpu = job.get("device") == "cuda"
    if not gpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[k] = str(job["threads"])
    os.environ.update(USE_HF_MODELS="0", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    repo = job["repo"]
    sys.path.insert(0, repo)
    os.chdir(repo)                      # HY resolves its checkpoints relative to the repo root
    site = job.get("torch_site") or ""
    if gpu and site:                    # the HY venv's torch is CPU-only: a CUDA torch / torchvision first ...
        import numpy  # noqa: F401      # (numpy / scipy stay the HY venv's own: import numpy before the swap)
        sys.path.insert(0, site)
    import torch
    if gpu and site:
        import torchvision  # noqa: F401
        sys.path.remove(site)           # ... then everything else from the HY venv
        sys.path.append(site)
    torch.set_num_threads(int(job["threads"]))
    print("HY_STAGE torch_imported", flush=True)
    return torch


def load_runtime(job):
    """The one expensive step: build + load T2MRuntime. Returns (runtime, load_seconds)."""
    import torch  # noqa: F401          # already imported by prepare(); here for clarity

    from hymotion.utils.t2m_runtime import T2MRuntime

    model = job["model"]
    gpu = job.get("device") == "cuda"
    t_load = time.time()
    print("HY_STAGE loading_runtime", flush=True)
    rt = T2MRuntime(config_path=f"{model}/config.yml", ckpt_name=f"{model}/latest.ckpt", device_ids=[0] if gpu else [],
                    force_cpu=not gpu,
                    disable_prompt_engineering=True, prompt_engineering_host=None, prompt_engineering_model_path=None)
    rt.load()
    print("HY_STAGE runtime_loaded", flush=True)
    return rt, round(time.time() - t_load, 2)


def run_items(rt, job, out, result=None):
    """Generate every (item, seed) of a job into ``out``; writes result.json and returns it."""
    import torch

    result = dict(result or {})
    result.update({"torch_threads": torch.get_num_threads(), "torch": getattr(torch, "__version__", "?"),
                   "device": "cuda" if job.get("device") == "cuda" else "cpu", "samples": []})
    items = job.get("items") or [{"text": job["text"], "duration": job["duration"], "seeds": job["seeds"], "name": ""}]
    for it in items:
        for seed in it["seeds"]:
            t0 = time.time()
            name = f"{it['name']}_s{seed}" if it.get("name") else f"s{seed}"
            print("HY_STAGE generating", seed, name, flush=True)
            rt.generate_motion(text=it["text"], seeds_csv=str(seed), duration=float(it["duration"]),
                               cfg_scale=float(job["cfg"]), output_format="dict", output_dir=out, output_filename=name)
            produced = os.path.join(out, f"{name}_000.npz")
            if not os.path.isfile(produced):
                raise RuntimeError(f"HY produced no {produced}")
            os.replace(produced, os.path.join(out, f"{name}.npz"))
            result["samples"].append({"name": name, "seed": seed, "sec": round(time.time() - t0, 2)})
            print("HY_DONE", seed, name, flush=True)
    with open(os.path.join(out, "result.json"), "w") as f:
        json.dump(result, f, indent=1)
    return result


def main():
    job_path, out = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
    job = json.load(open(job_path))
    if job.get("out_dir"):              # hy_serve.py passes the output dir inside the job
        out = os.path.abspath(job["out_dir"])
    prepare(job)
    rt, load_s = load_runtime(job)
    run_items(rt, job, out, {"load_s": load_s})


if __name__ == "__main__":
    main()
