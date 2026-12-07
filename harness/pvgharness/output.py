"""Output folder of one generation. The folder is the working directory of the run:

    <run>/
      README.md                 human summary (prompt, result, timing, rounds)
      manifest.json             machine index (schema "pvg-output/1") — downstream tools read only this
      final/                    deliverables: video.mp4, shots/<S>.mp4, contact_sheet.png, trace.json,
                                storyboard.md, spec_test.py, spec_report.txt, review.json, shot_code/,
                                cast.json, downstream_prompt.txt, [scene.blend (gzip)], [frames/<S>/####.png]
      inputs/                   prompt.txt, images/image<N>.*, config.json (effective settings per run)
      01_storyboard/            storyboard.md (current), v<N>.md, v<N>.notes.md (why it was revised)
      02_spec/                  spec_test.py (current), v<N>.py, v<N>.reason.md
      03_code/                  current/ (Coder's working copy), r<N>/ (snapshot per round), r<N>.diff
      04_dailies/r<N>/          video.mp4, shots/<S>.mp4, contact_sheet.png, review_sheets/<S>.png,
                                trace.json, status.json, render.log, dailies.json
      05_reviews/               r<N>.json / r<N>.md (+ r<N>-recheck<K>.* for spec-only re-checks)
      logs/                     events.jsonl, timing.json, run.log, dryrun/, llm/<role_tag>.jsonl, llm/usage.json
      .state/                   state.json, pvg.db (resume state; not for humans)

Retention ([output] in pvg.toml): keep_frames none|final|all, keep_blend none|final|all, copy_llm_log.
"""

from __future__ import annotations

import difflib
import gzip
import hashlib
import json
import re
import shutil
import sys
import time
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from . import config

SCHEMA = "pvg-output/1"


# ----------------------------------------------------------------------------- small helpers
def _now_iso(ts: Optional[float] = None) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(ts if ts is not None else time.time()))


def _rel(prod, p) -> Optional[str]:
    if not p:
        return None
    p = Path(p)
    try:
        return p.resolve().relative_to(prod.root).as_posix()
    except ValueError:
        return str(p)


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    tmp.replace(path)


@lru_cache(maxsize=1)
def harness_version() -> Dict[str, str]:
    h = hashlib.sha1()
    for f in sorted(config.PKG_DIR.rglob("*")):
        if f.is_file() and f.suffix in (".py", ".md") and "__pycache__" not in f.parts:
            h.update(f.relative_to(config.PKG_DIR).as_posix().encode())
            h.update(f.read_bytes())
    try:
        from importlib.metadata import version

        v = version("pvgharness")
    except Exception:  # noqa: BLE001
        v = "dev"
    m = re.search(r"blender-([\d.]+)", str(config.BLENDER))
    return {"pvgharness": v, "code_sha1": h.hexdigest()[:12], "blender": m.group(1) if m else "?"}


def policy(key: str, default: str) -> str:
    v = str(config.setting("output", key, default)).lower()
    return v if v in ("none", "final", "all") else default


# ----------------------------------------------------------------------------- timing
def timing_report(prod) -> dict:
    """Seconds per stage / role from the history (entries logged with ``started=``)."""
    by_stage: Dict[str, float] = {}
    by_role: Dict[str, float] = {}
    rows = []
    for h in prod.history:
        if "seconds" not in h or h["what"] in ("run finished", "delivered"):
            continue
        key = f"{h['who']}: {h['what']}"
        by_stage[key] = round(by_stage.get(key, 0.0) + h["seconds"], 1)
        by_role[h["who"]] = round(by_role.get(h["who"], 0.0) + h["seconds"], 1)
        rows.append({"round": h["round"], "stage": key, "seconds": h["seconds"], "at": h["t"],
                     **{k: h[k] for k in ("dry_runs", "passed", "total", "approved") if k in h}})
    runs = [r["seconds"] for r in prod.runs if r.get("seconds") is not None]
    if not runs:   # legacy productions: wall time from history timestamps
        ts = [h for h in prod.history if "ts" in h]
        if ts:
            first = min(h["ts"] - h.get("seconds", 0) for h in ts)
            runs = [round(max(h["ts"] for h in ts) - first, 1)]
    return {"wall_seconds": round(sum(runs), 1) if runs else None, "runs_seconds": runs,
            "by_role": by_role, "by_stage": by_stage, "steps": rows,
            "note": "by_role sums every step; spec writing runs in parallel with the Coder, so roles can add "
                    "up to more than the wall time"}


# ----------------------------------------------------------------------------- manifest / README
def write_manifest(prod) -> None:
    """Called from Production.save() (under its lock) — must not call save()."""
    fps, res = prod.result.get("fps"), prod.result.get("resolution")
    t = timing_report(prod)
    m = {
        "schema": SCHEMA,
        "run_id": prod.root.name,
        "status": prod.status,
        "approved": prod.approved,
        "created": prod.created,
        "updated": _now_iso(),
        "prompt": prod.prompt,
        "images": list(prod.images),
        "renderer": prod.renderer, "mode": prod.mode, "fps": fps, "resolution": res,
        "llm": {role: {"spec": spec, "model_used": (prod.sessions.get(role) or {}).get("model")
                       or _last_model(prod, role)} for role, spec in prod.llm.items()},
        "rounds": prod.round, "max_rounds": prod.max_rounds,
        "storyboard_version": prod.storyboard_version, "spec_revision": prod.spec_revision,
        "open_issues": len(prod.issues),
        "cast": (prod.result or {}).get("cast"),
        "result": dict(prod.result) if prod.result else None,
        "timing": {"wall_s": t["wall_seconds"], "by_role": t["by_role"]},
        "runs": prod.runs,
        "versions": harness_version(),
        "layout": {"final": "final/", "inputs": "inputs/", "storyboard": "01_storyboard/", "spec": "02_spec/",
                   "code": "03_code/", "dailies": "04_dailies/", "reviews": "05_reviews/", "logs": "logs/"},
    }
    _write_json(prod.root / "manifest.json", m)


def _last_model(prod, role: str) -> Optional[str]:
    for h in reversed(prod.history):
        if h.get("who") == role and h.get("model"):
            return h["model"]
    return None


def write_readme(prod) -> None:
    t = timing_report(prod)
    r = prod.result or {}
    status = {"approved": "✅ 通过", "not_approved": "⚠️ 未通过（已交付当前最好的一版）", "failed": "❌ 失败",
              "paused_quota": "⏸️ LLM 额度用尽，已暂停（pvg shoot --output <本目录> --resume 续跑）",
              "running": "⏳ 运行中", "created": "已创建"}.get(prod.status, prod.status)
    L = [f"# {prod.root.name}", "", f"**状态**：{status}　**Coder 轮数**：{prod.round}　"
         f"**总耗时**：{t['wall_seconds'] or '-'} s", ""]
    L += ["## Prompt", "", "```", prod.prompt.strip(), "```", ""]
    if prod.images:
        L += ["参考图：" + "、".join(f"`{i}`" for i in prod.images), ""]
    L += ["## 结果", ""]
    if r:
        L += [f"- 成片：[`{r.get('video')}`]({r.get('video')})（{r.get('duration_s')} s，"
              f"{r.get('resolution')} @ {r.get('fps')} fps，来自第 {r.get('from_round')} 轮）",
              f"- 各镜头：" + "、".join(f"[`{k}`]({v})" for k, v in (r.get("shots") or {}).items()),
              f"- 联系表：[`{r.get('contact_sheet')}`]({r.get('contact_sheet')})",
              f"- 数值验收：{r.get('spec_passed')}/{r.get('spec_total')}；视觉审片：{r.get('visual')}",
              f"- 引擎轨迹：`{r.get('trace')}`；定稿代码：`final/shot_code/`；分镜：`final/storyboard.md`", ""]
        if r.get("summary"):
            L += ["审片结论：", "", "> " + str(r["summary"]).replace("\n", "\n> "), ""]
        if r.get("issues"):
            L += ["未解决的问题："] + [f"- [{i.get('owner')}/{i.get('category')}] {i.get('description')}"
                                     if isinstance(i, dict) else f"- {i}" for i in r["issues"]] + [""]
    else:
        L += ["（尚无交付物）", ""]
    L += ["## 各轮", "", "| 轮 | 步骤 | 耗时 (s) | 备注 |", "|---|---|---|---|"]
    for s in t["steps"]:
        note = []
        if "dry_runs" in s:
            note.append(f"dry_run {s['dry_runs']} 次")
        if "total" in s:
            note.append(f"spec {s.get('passed')}/{s.get('total')}" + (" ✅" if s.get("approved") else ""))
        L.append(f"| r{s['round']} | {s['stage']} | {s['seconds']} | {'，'.join(note)} |")
    L += ["", "按角色合计（写 spec 与 Coder 并行，合计可能大于总耗时）：" +
          "，".join(f"{k} {v} s" for k, v in t["by_role"].items()), ""]
    L += ["## 模型", ""] + [f"- {role}: `{spec}`" for role, spec in prod.llm.items()] + [""]
    L += ["## 目录", "", "```",
          "final/          交付物（成片、各镜头、联系表、trace、定稿分镜/spec/代码、审片结论）",
          "inputs/         prompt、参考图、本次生效的配置 config.json",
          "01_storyboard/  分镜各版本 v<N>.md（+ 修订原因 v<N>.notes.md）",
          "02_spec/        验收测试各版本 v<N>.py（+ 修改原因 v<N>.reason.md）",
          "03_code/        current/ 工作副本；r<N>/ 每轮快照；r<N>.diff 相对上一轮的改动",
          "04_dailies/     每轮渲染：video.mp4、shots/、contact_sheet.png、trace.json、render.log",
          "05_reviews/     每轮审片 r<N>.json / r<N>.md",
          "logs/           events.jsonl、timing.json、run.log、dryrun/、llm/（模型会话记录与用量）",
          ".state/         续跑用的内部状态",
          "```", ""]
    (prod.root / "README.md").write_text("\n".join(L))


def write_config(prod, backends: Dict[str, object], time_budget: float) -> None:
    """inputs/config.json — the settings this run actually used (CLI > env > pvg.toml > defaults)."""
    cfg = {
        "written": _now_iso(),
        "config_file": str(Path(__import__("os").environ.get("PVG_CONFIG", config.PROJECT_DIR / "pvg.toml"))),
        "llm": {role: {"spec": b.spec, "options": getattr(b, "options", {})} for role, b in backends.items()},
        "vision": config.vision_enabled(),
        "render": {"backend": prod.renderer, "mode": prod.mode, "timeout": config.RENDER_TIMEOUT,
                   "workers": config.setting("render", "workers", 6, "PVG_RENDER_WORKERS")},
        "production": {"time_budget": time_budget, "reserve": prod.reserve, "max_rounds": prod.max_rounds,
                       "dry_run_budget": config.setting("production", "dry_run_budget", 10, "PVG_DRY_RUN_BUDGET"),
                       "coder_new_session": config.setting("production", "coder_new_session", False, "PVG_CODER_NEW_SESSION"),
                       "spec_in_parallel": config.setting("production", "spec_in_parallel", True)},
        "output": {"keep_frames": policy("keep_frames", "none"), "keep_blend": policy("keep_blend", "final"),
                   "copy_llm_log": bool(config.setting("output", "copy_llm_log", True))},
        "white_model": config.white_model(), "white_model_tint": config.white_model_tint_mode(),
        "primitive_props": config.primitive_props(), "verifier": config.verifier_enabled(),
        "pvg_toml": config.file_config(),
    }
    if config.motion_prior_v2():          # v1 runs keep their config.json unchanged
        try:
            cfg["motion_prior_v2"] = config.motion_prior_v2_summary()
        except Exception as exc:  # noqa: BLE001 — a summary must never stop a run
            cfg["motion_prior_v2"] = {"enabled": True, "error": f"{type(exc).__name__}: {exc}"}
    _write_json(prod.inputs_dir / "config.json", cfg)


# ----------------------------------------------------------------------------- versions / snapshots
def save_version(src: Path, dst_dir: Path, n: int, suffix: str, note: str = "", note_suffix: str = "") -> None:
    """Copy the current file to <dst_dir>/v<n><suffix> (+ an optional note file)."""
    if src.exists():
        shutil.copy(src, dst_dir / f"v{n}{suffix}")
    if note:
        (dst_dir / f"v{n}{note_suffix}").write_text(note.strip() + "\n")


DRY_OK = ".dry_ok"     # 03_code/.dry_ok/ = the current round's code as of its last clean dry run


def dry_ok_dir(prod) -> Path:
    return prod.code_root / DRY_OK


def save_dry_ok(prod) -> None:
    """Keep the code a dry run just baked cleanly (replaces the previous one of this round)."""
    dst = dry_ok_dir(prod)
    tmp = dst.with_name(DRY_OK + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    shutil.copytree(prod.code_dir, tmp, ignore=shutil.ignore_patterns("__pycache__", ".*"))
    if dst.exists():
        shutil.rmtree(dst)
    tmp.rename(dst)


def clear_dry_ok(prod) -> None:
    """A new Coder round starts: an earlier round's clean code is not this round's fallback."""
    if dry_ok_dir(prod).exists():
        shutil.rmtree(dry_ok_dir(prod))


def snapshot_code(prod, rnd: int) -> None:
    """03_code/r<rnd>/ = copy of current/; r<rnd>.diff = unified diff against the previous snapshot."""
    dst = prod.code_root / f"r{rnd}"
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(prod.code_dir, dst, ignore=shutil.ignore_patterns("__pycache__", ".*"))
    prev = next((prod.code_root / f"r{k}" for k in range(rnd - 1, 0, -1) if (prod.code_root / f"r{k}").exists()),
                None)
    lines: List[str] = []
    names = sorted({p.relative_to(d).as_posix() for d in (dst, prev) if d for p in d.rglob("*") if p.is_file()})
    for n in names:
        a = (prev / n).read_text(errors="replace").splitlines(True) if prev and (prev / n).exists() else []
        b = (dst / n).read_text(errors="replace").splitlines(True) if (dst / n).exists() else []
        lines += difflib.unified_diff(a, b, f"{prev.name if prev else 'empty'}/{n}", f"r{rnd}/{n}")
    (prod.code_root / f"r{rnd}.diff").write_text("".join(lines) or "(no changes)\n")


def review_paths(prod, rnd: int):
    """05_reviews/r<N>.json, or r<N>-recheck<K>.json when that round was already reviewed."""
    base = prod.reviews_dir / f"r{rnd}"
    if not base.with_suffix(".json").exists():
        return base.with_suffix(".json"), base.with_suffix(".md")
    k = 1
    while (prod.reviews_dir / f"r{rnd}-recheck{k}.json").exists():
        k += 1
    stem = prod.reviews_dir / f"r{rnd}-recheck{k}"
    return stem.with_suffix(".json"), stem.with_suffix(".md")


def review_markdown(result: dict) -> str:
    L = [f"# 审片 r{result.get('round')}：{'通过' if result.get('approved') else '未通过'}", "",
         f"视觉审片：{result.get('visual') or '-'}", "", "## 结论", "", str(result.get("summary") or ""), "",
         "## 数值验收", "", "```", str(result.get("spec_text") or ""), "```", ""]
    if result.get("issues"):
        L += ["## 问题（按负责人）", ""] + [
            f"- **{i.get('owner')}** [{i.get('shot') or '-'}|{i.get('category')}] {i.get('description')}"
            + (f"\n  - 证据：{i.get('evidence')}" if i.get("evidence") else "") for i in result["issues"]] + [""]
    if result.get("infeasible_spec"):
        L += ["## 规格不可行（infeasible_spec：分镜自身数字矛盾，改场景也无法满足）", ""] + [
            f"- **{i.get('owner')}** [{i.get('shot') or '-'}] {i.get('description')}"
            + (f"\n  - 依据：{i.get('evidence')}" if i.get("evidence") else "") for i in result["infeasible_spec"]] + [""]
    if result.get("relaxations"):
        L += ["## 放宽的阈值（不是静默通过）", ""] + [
            f"- **{x['test']}**：{x['what']} {x['old']} → {x['new']} — 理由：{x['reason']}"
            for x in result["relaxations"]] + [""]
    if result.get("notes"):
        L += ["## 备注", ""] + [f"- {n}" for n in result["notes"]] + [""]
    return "\n".join(L)


# ----------------------------------------------------------------------------- delivery
# /255. Measured separation on the 7 delivered cases: a clean delivery is 1.2-1.3 (h264 crf 18 noise) and
# stays < 4 even when the Coder revised the scene after the last preview (camera_bat_onetake f300 = 3.66,
# confirmed clean by size and by three consistent rounds); a degraded frame is 30.5-55. So 8 flags the
# degradation class without failing on codec noise or on a legitimate scene revision.
PREVIEW_TOLERANCE = 8.0


def check_delivered_against_preview(prod, fin: Path, rnd: int) -> dict:
    """Compare the delivered shaded frames against the LAST preview of the delivered round.

    Second net after the runner's size check (runner.mjs). Only the shaded channel degrades — labels /
    semantic / depth / instance / conditions are rendered separately and stay pixel-exact — so the Coder's
    preview frames are an exact reference: same baked scene (cam.bin / xf.bin / meta.json identical), same
    frames. Catches what the size check can miss on the delivered artefacts: a degraded frame that came back
    at half size is rescaled back up to the label resolution by proxy_post, so final/aux/shaded.mp4 looks
    like the right resolution even when the frames were not.

    One failure reaches this check: the page's canvas is backed smaller than the size the renderer asked
    for, while the GL viewport still covers the requested size, so the frame is a 2x zoom of one quarter of
    the shot. Confirmed by fitting the delivered frame against each 2x quadrant of the preview — plaza f478
    1.17 vs 30.53 for the whole frame, soccer f96/f167/f239 1.24-1.39 vs 42.6-47.2, both the bottom-left
    quadrant.

    Two looks that are NOT separate failures, both consequences of that crop:
      - "shading collapsed to one flat colour": averaging the shaded frame over the label pass's instance
        masks converges, because the masks no longer line up with the cropped image and one instance
        usually dominates the labelled pixels (soccer: 26,170 of 30,715 belong to the grass). Measured
        spread ~1 while the frame's own std is 42 — the frame is not flat, the sampling is.
      - "camera pitch shifted, subjects missing": the same crop, seen through the (correct) label channel.

    Only round `rnd`'s LAST preview is comparable: an earlier preview of the same round is an earlier
    revision of the scene code and legitimately differs by ~40/255 (walk5 r1_1 vs final; r1_2 matches).
    """
    import subprocess
    import tempfile
    import numpy as np
    from PIL import Image
    from .runtime import media

    out = {"status": "skipped", "round": rnd}
    prev_root = prod.logs_dir / "preview"
    cands = sorted((int(d.name.split("_")[1]), d) for d in prev_root.glob(f"r{rnd}_*") if d.is_dir()) \
        if prev_root.exists() else []
    if not cands:
        out["reason"] = f"no logs/preview/r{rnd}_* for the delivered round"
        return {"preview_check": out}
    out["preview"] = cands[-1][1].name
    shots_png = sorted(cands[-1][1].glob("shots/*/*.png")) or []
    pngs = sorted(cands[-1][1].glob("frames/*.png")) or shots_png
    if not pngs:
        out["reason"] = "preview run left no frames"
        return {"preview_check": out}
    video = fin / "aux" / "shaded.mp4"
    if not video.exists():
        video = fin / "video.mp4"
    if not video.exists():
        out["reason"] = "no delivered video to compare"
        return {"preview_check": out}
    # main.js: aux/ is over the edited reel, and the preview PNGs are per shot at half resolution, so the
    # timeline frame number has to be mapped to a reel index first.
    reel = None
    if pngs is shots_png:
        lab = fin / "aux" / "labels.json"
        if not lab.exists():
            out["reason"] = "main.js preview without aux/labels.json reel"
            return {"preview_check": out}
        reel = json.loads(lab.read_text()).get("reel") or []
        tr = json.loads((fin / "trace.json").read_text()) if (fin / "trace.json").exists() else {"shots": []}
        cam_of = {s["name"]: s["camera"] for s in tr["shots"]}
    worst, worst_f, resampled = 0.0, None, False
    worst_ref = worst_got = None
    with tempfile.TemporaryDirectory() as tmp:
        for p in pngs:
            f = int(p.stem)
            idx = f
            if reel is not None:
                shot = p.parent.name
                try:
                    idx = reel.index([cam_of.get(shot), f])
                except ValueError:
                    continue                    # this shot's frames are not in the reel: nothing to compare
            frame_png = Path(tmp) / f"{idx:06d}.png"
            subprocess.run([media.ffmpeg_exe(), "-v", "error", "-i", str(video), "-vf", f"select=eq(n\\,{idx})",
                            "-vframes", "1", str(frame_png), "-y"], check=False)
            if not frame_png.exists():
                continue
            ref = np.asarray(Image.open(p).convert("RGB"), np.float64)
            full = Image.open(frame_png).convert("RGB")
            resampled = resampled or full.size != (ref.shape[1], ref.shape[0])
            got = np.asarray(full.resize((ref.shape[1], ref.shape[0]), Image.BOX), np.float64)
            d = float(np.abs(got - ref).mean())
            if d > worst:
                worst, worst_f, worst_ref, worst_got = d, f, ref, got
    if worst_f is None:
        out["reason"] = "no preview frame could be decoded from the delivered video"
        return {"preview_check": out}
    out.update(status="failed" if worst > PREVIEW_TOLERANCE else "ok", resampled=resampled,
               worst_mean_abs_diff=round(worst, 2), worst_frame=worst_f, tolerance=PREVIEW_TOLERANCE,
               video=str(video.relative_to(prod.root)) if video.is_relative_to(prod.root) else str(video))
    if out["status"] == "failed":
        # Say which quarter of the shot the frame is, when it is one: four cheap fits, and it turns the
        # failure from "something is wrong" into "frames from page N are the bottom-left quarter".
        H, W = worst_ref.shape[:2]
        best = (9e9, None)
        for name, (y0, x0) in {"top-left": (0, 0), "top-right": (0, W // 2),
                               "bottom-left": (H // 2, 0), "bottom-right": (H // 2, W // 2)}.items():
            crop = worst_ref[y0:y0 + H // 2, x0:x0 + W // 2]
            up = np.asarray(Image.fromarray(crop.astype("uint8")).resize((W, H), Image.NEAREST), np.float64)
            m = float(np.abs(worst_got - up).mean())
            if m < best[0]:
                best = (m, name)
        out["best_quadrant_fit"] = {"quadrant": best[1], "mean_abs_diff": round(best[0], 2)}
        out["hint"] = (f"the delivered frame is the {best[1]} quarter of the shot, 2x enlarged "
                       f"({best[0]:.2f} vs {worst:.2f} for the whole frame)" if best[0] < worst / 2
                       else "not a clean quarter-crop — compare against the preview by eye")
    return {"preview_check": out}


def finalize(prod, dailies, review: Optional[dict]) -> dict:
    """Build final/ from the delivered dailies (+ the code snapshot of that round) and set prod.result."""
    if dailies.ir_report and (dailies.unverified or not dailies.ir_report.get("release_gate")):
        from . import config
        from .checks.authority import ir_l0_failures

        # [ir].plan_role = advice: a plan difference is information only (production.rescore applies the same
        # rule); the take stays labelled unverified. Here it used to veto a take the review had approved (d6,
        # 2026-11-01: L0 green, picture approved, 0 blocking issues; only actual-vs-plan root path rows failed).
        if not (config.plan_advice() and not ir_l0_failures(dailies.ir_report)):
            prod.approved = False
    fin = prod.final_dir
    if fin.exists():
        shutil.rmtree(fin)
    (fin / "shots").mkdir(parents=True)
    src = Path(dailies.out_dir)
    rnd = int(src.name[1:]) if src.name[1:].isdigit() else prod.round
    if dailies.reel and Path(dailies.reel).exists():
        shutil.copy(dailies.reel, fin / "video.mp4")
    for name, v in dailies.videos.items():
        if Path(v).exists():
            shutil.copy(v, fin / "shots" / f"{name}.mp4")
    for f in ("contact_sheet.png", "trace.json", "ir_report.json"):
        if (src / f).exists():
            shutil.copy(src / f, fin / f)
    aux_src = src / "aux"          # engine-specific extra channels (cwm: depth / semantic / instance)
    if aux_src.exists():
        shutil.copytree(aux_src, fin / "aux", dirs_exist_ok=True)
    code = prod.code_root / f"r{rnd}"
    shutil.copytree(code if code.exists() else prod.code_dir, fin / "shot_code",
                    ignore=shutil.ignore_patterns("__pycache__", ".*"))
    for f in (prod.storyboard, prod.spec):
        if f.exists():
            shutil.copy(f, fin / f.name)
    if review:
        (fin / "spec_report.txt").write_text(str(review.get("spec_text", "")) + "\n")
        _write_json(fin / "review.json", review)
    meta = {}
    if (fin / "trace.json").exists():
        tr = json.loads((fin / "trace.json").read_text())
        meta = {"fps": tr["meta"]["fps"], "resolution": tr["meta"].get("resolution"),
                "duration_s": round(sum(s["t"][1] - s["t"][0] for s in tr["shots"]), 2),
                "shot_list": [{k: s[k] for k in ("name", "camera", "t", "frames") if k in s} for s in tr["shots"]]}
    spec = (review or {}).get("spec") or {}
    preview_check = check_delivered_against_preview(prod, fin, rnd)
    handoff = write_handoff(prod, fin)
    prod.result = {
        "video": "final/video.mp4" if (fin / "video.mp4").exists() else None,
        "shots": {n: f"final/shots/{n}.mp4" for n in dailies.videos},
        "contact_sheet": "final/contact_sheet.png" if (fin / "contact_sheet.png").exists() else None,
        "trace": "final/trace.json" if (fin / "trace.json").exists() else None,
        "aux": sorted(f"final/aux/{p.name}" for p in (fin / "aux").glob("*")) if (fin / "aux").exists() else [],
        "from_round": rnd, "dailies": _rel(prod, src),
        "spec_passed": spec.get("passed"), "spec_total": spec.get("total"),
        "visual": (review or {}).get("visual"), "approved": prod.approved,
        "summary": (review or {}).get("summary"), "issues": list((review or {}).get("issues") or [])
        + ([f"delivered frames do not match the round's last preview "
            f"(mean|Δ| {preview_check['preview_check']['worst_mean_abs_diff']}/255 at frame "
            f"{preview_check['preview_check']['worst_frame']}): the shaded render degraded — retry"]
           if preview_check["preview_check"]["status"] == "failed" else []),
        **preview_check, **handoff, **meta,
        **({"unverified": dailies.unverified, "ir": dailies.ir_report} if dailies.ir_report else {}),
    }
    return prod.result


def write_handoff(prod, fin: Path) -> dict:
    """final/cast.json (machine-readable cast: id, name, picture, appearance, color) and final/downstream_prompt.txt
    (draft prompt for the video model that takes the white-model reel as motion reference)."""
    from .storyboard import cast_records, downstream_prompt

    sb = prod.read(prod.storyboard)
    if not sb:
        return {}
    try:
        cast = cast_records(sb, prod.source)
        _write_json(fin / "cast.json", cast)
        trace = fin / "trace.json"
        (fin / "downstream_prompt.txt").write_text(downstream_prompt(
            sb, prod.source, cast, trace=trace if trace.exists() else None, brief=prod.prompt))
    except Exception as e:  # noqa: BLE001 — a parsing gap must not block delivery
        return {"handoff_error": f"{type(e).__name__}: {e}"}
    return {"cast": cast, "downstream_prompt": "final/downstream_prompt.txt"}


def apply_retention(prod, delivered: Optional[Path]) -> dict:
    """Frames / .blend retention after delivery (pvg.toml [output].keep_frames / keep_blend)."""
    keep_frames, keep_blend = policy("keep_frames", "none"), policy("keep_blend", "final")
    freed = 0
    delivered = Path(delivered).resolve() if delivered else None
    for d in sorted((prod.root / "04_dailies").glob("r*")):
        is_final = delivered is not None and d.resolve() == delivered
        for fd in sorted(p for p in (d / "shots").glob("*") if p.is_dir()):
            if is_final and keep_frames in ("final", "all"):
                dst = prod.final_dir / "frames" / fd.name
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copytree(fd, dst, dirs_exist_ok=True)
            if keep_frames != "all":
                freed += sum(f.stat().st_size for f in fd.rglob("*") if f.is_file())
                shutil.rmtree(fd)
        blend = d / "scene.blend"
        if blend.exists():
            if is_final and keep_blend in ("final", "all"):
                with open(blend, "rb") as fi, gzip.open(prod.final_dir / "scene.blend", "wb", compresslevel=1) as fo:
                    shutil.copyfileobj(fi, fo, 1 << 22)     # Blender opens gzip-compressed .blend directly
            if keep_blend != "all":
                freed += blend.stat().st_size
                blend.unlink()
    return {"keep_frames": keep_frames, "keep_blend": keep_blend, "freed_mb": round(freed / 1e6, 1)}


# ----------------------------------------------------------------------------- LLM transcripts
def _slug(s: str) -> str:
    return re.sub(r"[^\w.-]+", "_", s).strip("_")


def copy_llm_logs(prod, backends: Iterable) -> None:
    """Copy the transcript of every model call logged with a ``session_id`` to logs/llm/<tag>.jsonl
    and write logs/llm/usage.json."""
    if not config.setting("output", "copy_llm_log", True):
        return
    out = prod.logs_dir / "llm"
    out.mkdir(parents=True, exist_ok=True)
    backends = [b for b in backends if b is not None]
    seen: Dict[str, dict] = {}
    for h in prod.history:
        sid = h.get("session_id")
        if not sid:
            continue
        tag = _slug(h.get("llm_tag") or f"{h['who']}_{h['what']}_r{h['round']}")
        if sid in seen:
            seen[sid]["tags"].append(tag)
            continue
        seen[sid] = {"tag": tag, "tags": [tag], "role": h["who"], "session_id": sid,
                     "seconds": h.get("seconds"), "matched": h.get("session_matched")}
    usage = []
    for sid, e in seen.items():
        path, stats = None, {}
        for b in backends:
            path = b.transcript(sid)
            if path:
                stats = b.transcript_stats(path)
                break
        if path:
            shutil.copy(path, out / f"{e['tag']}.jsonl")
        usage.append({**e, "file": f"logs/llm/{e['tag']}.jsonl" if path else None, **stats})
    _write_json(out / "usage.json", usage)


# ----------------------------------------------------------------------------- run.log
class _Tee:
    def __init__(self, stream, fh):
        self.stream, self.fh = stream, fh

    def write(self, s):
        self.stream.write(s)
        try:
            self.fh.write(s)
            self.fh.flush()
        except ValueError:
            pass
        return len(s)

    def flush(self):
        self.stream.flush()

    def __getattr__(self, k):
        return getattr(self.stream, k)


@contextmanager
def tee_run_log(root: Path):
    """Mirror this process' stdout / stderr into <root>/logs/run.log."""
    (Path(root) / "logs").mkdir(parents=True, exist_ok=True)
    fh = open(Path(root) / "logs" / "run.log", "a", buffering=1)
    fh.write(f"\n===== {_now_iso()} {' '.join(sys.argv)}\n")
    old = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = _Tee(old[0], fh), _Tee(old[1], fh)
    try:
        yield
    finally:
        sys.stdout, sys.stderr = old
        fh.close()
