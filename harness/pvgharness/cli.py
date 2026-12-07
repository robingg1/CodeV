"""pvg — command line.

  pvg shoot "prompt" [--output RUN_DIR | --name run] [--image 1.png --image 2.png …] [--mode preview|final]
            [--rounds N] [--time-budget S] [--renderer blender] [--llm SPEC] [--llm-<role> SPEC]
            # everything (process + results) goes into RUN_DIR (default <[output].root>/<name|timestamp>)
  pvg shoot --jsonl JOBS.jsonl --id <package_id|asset_id> [--output RUN_DIR] …   # rally / CWM job row
  pvg shoot --output RUN_DIR --resume                  # continue an interrupted / unapproved run in place
  pvg batch prompts.txt [--output PARENT] [--jobs 2] [--image …] [--llm…]  # one RUN_DIR per prompt under PARENT
  pvg reshoot RUN_DIR "note" ["note" …]                 # multi-turn edit, same folder, versions continue
  pvg migrate SRC [DST] | pvg migrate --all [--from productions]   # old productions/<run> → new layout
  pvg render <shot_code_dir> [--out DIR] [--mode final] [--renderer threejs|cwm|blender]   # Artist only
            # (default: pvg.toml [render].backend = threejs; blender when the folder only has main.py;
            #  threejs renders main.js (pvgkit) or make_spec.py / scene.json (CWM proxy DSL) folders)
  pvg check <spec_test.py> <trace.json>                 # Verifier spec only
  pvg backends                                          # list LLM / render backends

LLM SPEC: scheme[:model][?effort=…&thinking=…&timeout=…]
            scheme ∈ codebuddy | copilot | openai | http
Model selection: PVG_LLM sets the default; PVG_LLM_CODER overrides it for the Coder.
Defaults come from pvg.toml (see that file); flags override environment variables override the file.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def _budget(v: str):
    return "auto" if str(v).strip().lower() == "auto" else float(v)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="pvg", description="Programmable white-model previs harness")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("shoot", help="prompt → storyboard → code → render → verify loop")
    s.add_argument("prompt", nargs="?")
    s.add_argument("--image", action="append", default=[],
                   help="reference image; repeat in the order the prompt refers to them (image 1, 2, …)")
    s.add_argument("--output", help="run folder: all process files and results are written here")
    s.add_argument("--name", help="run folder name under [output].root when --output is not given")
    s.add_argument("--resume", action="store_true", help="continue the run in --output instead of starting one")
    s.add_argument("--mode", choices=["preview", "final"], help="default pvg.toml [render].mode")
    s.add_argument("--rounds", type=int, help="default pvg.toml [production].max_rounds")
    s.add_argument("--renderer", help="render backend (default PVG_RENDERER / pvg.toml / threejs)")
    s.add_argument("--time-budget", type=_budget, help='seconds for the whole run, or "auto" (from the storyboard: '
                                                    'shots / cast / length); default pvg.toml; 0 = unlimited')
    s.add_argument("--jsonl", help="job file (rally / CWM jsonl): brief = user_prompt (task_caption is never read), pictures = cond_image, "
                                   "target length = target_video.duration_sec; needs --id")
    s.add_argument("--id", help="package_id (or asset_id) of the --jsonl row")
    _llm_args(s)

    b = sub.add_parser("batch", help="run every prompt of a text file (one per line) concurrently")
    b.add_argument("prompts")
    b.add_argument("--output", help="parent folder of the run folders (default pvg.toml [output].root)")
    b.add_argument("--jobs", type=int, help="default pvg.toml [batch].jobs")
    b.add_argument("--image", action="append", default=[], help="reference images shared by all prompts")
    b.add_argument("--mode", choices=["preview", "final"])
    b.add_argument("--rounds", type=int)
    b.add_argument("--prefix", help="production name prefix (default: prompts file stem)")
    b.add_argument("--time-budget", type=_budget, help="seconds per prompt or auto (default pvg.toml)")
    _llm_args(b)

    r = sub.add_parser("reshoot", help="apply new notes to an existing run folder")
    r.add_argument("production")
    r.add_argument("notes", nargs="+")
    r.add_argument("--rounds", type=int, help="extra Coder rounds (default pvg.toml max_rounds)")
    r.add_argument("--time-budget", type=_budget)
    _llm_args(r)

    rd = sub.add_parser("render", help="render a shot_code folder (Artist only)")
    rd.add_argument("code")
    rd.add_argument("--out")
    rd.add_argument("--mode", choices=["preview", "final"])
    rd.add_argument("--renderer", default=None)
    rd.add_argument("--production", help="existing production metadata for trusted bench builtin gates (read-only)")

    c = sub.add_parser("check", help="run a spec_test.py against a trace.json")
    c.add_argument("spec")
    c.add_argument("trace")

    pf = sub.add_parser("pe-fix", help="rewrite the job's pe_result_online with the delivered white-model take "
                                      "(06_pe/, final/pe_fixed.json); with --out also export a jsonl")
    pf.add_argument("runs", nargs="+", help="run directories (or a parent dir: every child with final/)")
    pf.add_argument("--jsonl", default=None, help="job file holding pe_result_online (default: the run's own)")
    pf.add_argument("--out", default=None, help="write the jsonl rows with pe_result_fixed added")
    pf.add_argument("--reuse", action="store_true", help="keep an existing accepted final/pe_fixed.json")
    pf.add_argument("--workers", type=int, default=4)
    pf.add_argument("--style", default=None, help="restyle the accepted PE into this rendering style (overrides the "
                                                   "row's style_transfer) -> final/pe_styled.json")
    pf.add_argument("--style-only", action="store_true", help="skip the fixer: restyle the existing final/pe_fixed.json")

    sub.add_parser("backends", help="list registered LLM and render backends")

    m = sub.add_parser("migrate", help="convert old productions/<run> folders to the output layout")
    m.add_argument("src", nargs="?")
    m.add_argument("dst", nargs="?")
    m.add_argument("--all", action="store_true", help="migrate every run under --from")
    m.add_argument("--from", dest="src_root", default=None, help="default <project>/productions")

    for parser in (s, b, r, rd):
        parser.add_argument("--ir", action="store_true", default=None,
                            help="compile control_ir.json and enforce actual-trace pre-raster gates")
        parser.add_argument("--ir-allow-unverified", action="store_true", default=None,
                            help="explicitly override failed IR gates; output stays unverified, never approved")
        parser.add_argument("--planner", choices=("full", "lite"), default=None,
                            help="full (default): the Planner LLM builds the IR; lite: the Director writes a stage "
                                 "block, the host compiles it, a Lite Planner patches / grounds what is left")
        parser.add_argument("--camera-owner", choices=("plan", "coder"), default=None,
                            help="plan (default): the gate holds the Coder to the planned camera; coder: the planned "
                                 "camera is a seed, the Coder frames each shot and the shot contract checks it")
    for parser in (s, b, r):
        parser.add_argument("--ref-grounder", action="store_true", default=None,
                            help="reference-intent grounder: detect drawn-intent pictures, parse coordinate sidecars "
                                 "into 00_intent/ (binds them into the IR when --ir is on too)")
    for parser in (s, b, r, rd):
        parser.add_argument("--motion-router", action="store_true", default=None,
                            help="audit IR motion routes and enforce approved pose assets (requires --ir)")
    for parser in (s, b, r):
        parser.add_argument("--hy-motion", action=argparse.BooleanOptionalAction, default=None,
                            help="generate + screen HY-Motion pose priors for routable hard motion spans and bind "
                                 "them into the IR (CPU subprocess; requires --ir --motion-router; default off)")
        parser.add_argument("--motion-prior-v2", action=argparse.BooleanOptionalAction, default=None,
                            help="motion-prior-v2 ([motion_prior_v2]): the plan is a suggestion (Coder / Verifier "
                                 "decide), priors only for techniques + their attached run-up / landing, one HY clip "
                                 "per technique chain, clip-level timing, cross-fades, the clip's own root; every "
                                 "\"auto\" sub-setting follows it (default off = previous behaviour)")
        parser.add_argument("--simple-proxy-pure", action=argparse.BooleanOptionalAction, default=None,
                            help="case is entirely easy-tier: drop every whole-easy person's body to a box "
                                 "(host-side, requires --ir --motion-router; default off = scene untouched)")
        parser.add_argument("--simple-proxy-mixed", action=argparse.BooleanOptionalAction, default=None,
                            help="case mixes easy+medium (no hard) and easy time dominates medium time by "
                                 ">= --simple-proxy-mixed-ratio: freeze easy-tier spans to a rest pose, keep "
                                 "medium spans and body detail untouched (requires --ir --motion-router; "
                                 "default off = scene untouched)")
        parser.add_argument("--simple-proxy-mixed-ratio", type=float, default=None,
                            help="minimum easy_s / medium_s ratio for --simple-proxy-mixed to trigger (default 2.0)")
    a = ap.parse_args(argv)
    if getattr(a, "motion_router", None):
        import os

        os.environ["PVG_MOTION_ROUTER"] = "1"
    if getattr(a, "ref_grounder", None):
        import os

        os.environ["PVG_REF_GROUNDER"] = "1"
    if getattr(a, "ir", None) or getattr(a, "ir_allow_unverified", None):
        import os

        if a.ir:
            os.environ["PVG_IR"] = "1"
        if a.ir_allow_unverified:
            os.environ["PVG_IR_ALLOW_UNVERIFIED"] = "1"
    if getattr(a, "planner", None):
        import os

        os.environ["PVG_IR_PLANNER"] = a.planner
    if getattr(a, "camera_owner", None):
        import os

        os.environ["PVG_IR_CAMERA_OWNER"] = a.camera_owner
        os.environ.pop("_PVG_CAMERA_OWNER_PINNED", None)
    if getattr(a, "motion_prior_v2", None) is not None:
        import os

        os.environ["PVG_MOTION_PRIOR_V2"] = "1" if a.motion_prior_v2 else "0"
        os.environ.pop("_PVG_MOTION_PRIOR_V2_PINNED", None)
    if getattr(a, "simple_proxy_mixed_ratio", None) is not None:
        import os

        os.environ["PVG_SIMPLE_PROXY_MIXED_RATIO"] = str(a.simple_proxy_mixed_ratio)
    if getattr(a, "simple_proxy_pure", None) is not None or getattr(a, "simple_proxy_mixed", None) is not None:
        import os

        from . import config

        fresh = a.cmd == "batch" or (a.cmd == "shoot" and not a.resume)   # resumed runs keep their stored switches
        if getattr(a, "simple_proxy_pure", None) is not None:
            os.environ["PVG_SIMPLE_PROXY_PURE"] = "1" if a.simple_proxy_pure else "0"
        if getattr(a, "simple_proxy_mixed", None) is not None:
            os.environ["PVG_SIMPLE_PROXY_MIXED"] = "1" if a.simple_proxy_mixed else "0"
        if (a.simple_proxy_pure or a.simple_proxy_mixed) and fresh \
                and not (config.ir_enabled() and config.motion_router_enabled()):
            ap.error("--simple-proxy-pure/--simple-proxy-mixed need the control IR and the motion router: "
                     "add --ir --motion-router (or PVG_IR=1 PVG_MOTION_ROUTER=1 / pvg.toml [ir] [motion_router])")
    if getattr(a, "hy_motion", None) is not None:
        import os

        os.environ["PVG_HY_MOTION"] = "1" if a.hy_motion else "0"
        from . import config

        fresh = a.cmd == "batch" or (a.cmd == "shoot" and not a.resume)   # resumed runs keep their stored switches
        if a.hy_motion and fresh and not (config.ir_enabled() and config.motion_router_enabled()):
            ap.error("--hy-motion needs the control IR and the motion router: add --ir --motion-router "
                     "(or PVG_IR=1 PVG_MOTION_ROUTER=1 / pvg.toml [ir] [motion_router])")

    if a.cmd == "shoot":
        from .production import new_run_dir, resume, shoot

        if a.resume:
            if not a.output:
                ap.error("--resume needs --output RUN_DIR")
            prod = resume(Path(a.output), a.rounds, llm=_llm_map(a), time_budget=a.time_budget)
        elif a.jsonl:
            from .sources import load_job

            if not a.id:
                ap.error("--jsonl needs --id <package_id|asset_id>")
            job = load_job(a.jsonl, a.id)
            prod = shoot(job.prompt, job.images + a.image, Path(a.output) if a.output else new_run_dir(a.name or a.id),
                         a.mode, a.rounds, renderer=a.renderer, llm=_llm_map(a), time_budget=a.time_budget,
                         duration_sec=job.duration_sec, source=job.source)
        else:
            if not a.prompt:
                ap.error("prompt is required (or --jsonl FILE --id X, or --output RUN_DIR --resume)")
            prod = shoot(a.prompt, a.image, Path(a.output) if a.output else new_run_dir(a.name), a.mode, a.rounds,
                         renderer=a.renderer, llm=_llm_map(a), time_budget=a.time_budget)
        return _done(prod)
    if a.cmd == "batch":
        return _batch(a)
    if a.cmd == "reshoot":
        from .production import reshoot

        prod = reshoot(Path(a.production), a.notes, a.rounds, llm=_llm_map(a), time_budget=a.time_budget)
        return _done(prod)
    if a.cmd == "render":
        from . import config
        from .agents.artist import Artist
        from .render import get_render_backend

        code = Path(a.code).resolve()
        out = Path(a.out) if a.out else code.parent / "dailies"
        only_py = (code / "main.py").exists() and not any((code / f).exists() for f in
                                                          ("main.js", "make_spec.py", "scene.json"))
        renderer = a.renderer or ("blender" if only_py else config.RENDERER)
        prod = None
        if a.production:
            from .agents.workspace import Production

            prod = Production.load(Path(a.production))
        d = Artist(get_render_backend(renderer), prod=prod,
                   mode=a.mode or config.setting("render", "mode", "preview")).render(code, out.resolve())
        if not d.ok:
            print(d.error, file=sys.stderr)
            return 1
        print(json.dumps({"reel": d.reel, "videos": d.videos, "trace": d.trace, "sheets": d.sheets,
                          "elapsed_s": round(d.elapsed, 1),
                          **({"unverified": d.unverified, "ir": d.ir_report} if d.ir_report else {})}, indent=2))
        return 2 if d.unverified else 0
    if a.cmd == "pe-fix":
        from .pe.cli import pe_fix_main

        return pe_fix_main(a.runs, a.jsonl, a.out, a.reuse, a.workers, style=a.style, style_only=a.style_only)
    if a.cmd == "check":
        from .checks.runner import format_report, run_spec

        rep = run_spec(a.spec, a.trace)
        print(format_report(rep))
        return 0 if rep.get("all_passed") else 1
    if a.cmd == "migrate":
        from . import config
        from .migrate import migrate, migrate_all

        if a.all:
            for src, dst, err in migrate_all(Path(a.src_root) if a.src_root else config.PROJECT_DIR / "productions",
                                             config.OUTPUT_ROOT):
                print(f"{'FAILED ' + err if err else 'ok'}: {src} → {dst}")
            return 0
        if not a.src:
            ap.error("migrate needs SRC (or --all)")
        dst = Path(a.dst) if a.dst else config.OUTPUT_ROOT / Path(a.src).name
        print(migrate(Path(a.src), dst))
        return 0
    if a.cmd == "backends":
        from .llm import registered, spec_for
        from .render import get_render_backend, render_backends

        print("LLM backends:", ", ".join(registered()))
        print("  role defaults:", ", ".join(f"{r}={spec_for(r)}" for r in ("director", "coder", "verifier")))
        print("render backends:", ", ".join(f"{n}{'' if get_render_backend(n).available() else ' (unavailable)'}"
                                            for n in render_backends()))
        return 0
    return 1


def _done(prod) -> int:
    word = {"approved": "APPROVED", "not_approved": "NOT APPROVED"}.get(prod.status, prod.status.upper())
    print(f"{word} — {prod.root}  (video: {prod.root / 'final' / 'video.mp4'})")
    if prod.status == "paused_quota":
        print(f"PAUSED (LLM quota used up) — continue later with: pvg shoot --output {prod.root} --resume")
        return 3
    return 0 if prod.approved else 2


def _batch(a) -> int:
    """Each prompt runs as its own `pvg shoot --output <PARENT>/<name>` process (own folder and
    logs/run.log); --jobs at a time; a summary goes to <PARENT>/batch_<stamp>.json."""
    from . import config

    lines = [ln.strip() for ln in Path(a.prompts).read_text().splitlines()]
    prompts = [ln for ln in lines if ln and not ln.startswith("#")]
    if not prompts:
        print(f"no prompts in {a.prompts}", file=sys.stderr)
        return 1
    parent = Path(a.output).resolve() if a.output else config.OUTPUT_ROOT
    parent.mkdir(parents=True, exist_ok=True)
    jobs = a.jobs or config.setting("batch", "jobs", 2)
    prefix = a.prefix or re.sub(r"\W+", "_", Path(a.prompts).stem)
    stamp = time.strftime("%m%d-%H%M")

    def run(i_prompt):
        i, prompt = i_prompt
        name = f"{prefix}_{i:02d}_{stamp}"
        run_dir = parent / name
        cmd = [sys.executable, "-m", "pvgharness.cli", "shoot", prompt, "--output", str(run_dir)]
        for img in a.image:
            cmd += ["--image", img]
        for flag, v in (("--mode", a.mode), ("--rounds", a.rounds), ("--llm", a.llm), ("--time-budget", a.time_budget),
                        ("--llm-director", a.llm_director), ("--llm-coder", a.llm_coder),
                        ("--llm-verifier", a.llm_verifier), ("--llm-grounder", a.llm_grounder)):
            if v:
                cmd += [flag, str(v)]
        t0 = time.time()
        p = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)  # run.log has it all
        man = run_dir / "manifest.json"
        status = json.loads(man.read_text()).get("status") if man.exists() else "failed"
        return {"name": name, "prompt": prompt[:80], "returncode": p.returncode, "status": status,
                "approved": p.returncode == 0, "seconds": round(time.time() - t0, 1), "run_dir": str(run_dir),
                "video": str(run_dir / "final" / "video.mp4"),
                **({"error": p.stderr[-2000:]} if p.returncode not in (0, 2) else {})}

    print(f"batch: {len(prompts)} prompt(s), {jobs} at a time → {parent}")
    with ThreadPoolExecutor(max_workers=jobs) as ex:
        results = list(ex.map(run, enumerate(prompts, 1)))
    (parent / f"batch_{stamp}.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    for r in results:
        print(f"  {r['name']}: {r['status']} {r['seconds']:.0f}s → {r['run_dir']}")
    return 0 if all(r["approved"] for r in results) else 2


def _llm_args(p) -> None:
    p.add_argument("--llm", help="LLM backend spec for all roles")
    for role in ("director", "coder", "verifier"):
        p.add_argument(f"--llm-{role}", help=f"LLM backend spec for the {role}")
    p.add_argument("--llm-grounder", help="LLM backend spec for the Grounder agent (--ref-grounder with pictures; "
                                          "must see images; not set by --llm)")


def _llm_map(a) -> dict:
    out = {}
    for role in ("director", "coder", "verifier"):
        spec = getattr(a, f"llm_{role}") or a.llm
        if spec:
            out[role] = spec
    if getattr(a, "llm_grounder", None):
        out["grounder"] = a.llm_grounder
    return out


if __name__ == "__main__":
    sys.exit(main())
