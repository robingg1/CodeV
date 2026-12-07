"""Convert pre-layout ``productions/<run>/`` folders to the output layout (pvgharness/output.py).

Old layout: state.json, refs/, storyboard.md, spec_test.py, shot_code/, dailies/r<N>/ (S.mp4, reel.mp4,
review/S.png, blender.log, shots/S/*.png, scene.blend, trace.json), reviews/r<N>.json, final/ (report.json
names the delivered dailies), .dryrun/, pvg.db; sibling logs productions/<name>.log / batch logs.

Only the latest storyboard / spec and the final code were kept by the old layout, so older versions are
not recoverable; transcripts are matched to history entries by time (no session ids were recorded).
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import List, Optional, Tuple

from . import output as out
from .agents.artist import Dailies
from .agents.workspace import Production
from .runtime import media

ROLE_PREFIX = {"director": ("BRIEF:",), "coder": ("ROUND",),
               "verifier": ("Read storyboard.md", "Update spec_test.py", "STORYBOARD:")}


def _copy(src: Path, dst: Path) -> None:
    if src.is_dir():
        shutil.copytree(src, dst, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
    elif src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src, dst)


def _dailies(src: Path, dst: Path, keep_media: bool) -> Optional[Dailies]:
    """Old dailies/r<N>/ → new 04_dailies/r<N>/ (frames and .blend only if keep_media)."""
    dst.mkdir(parents=True, exist_ok=True)
    for f in ("trace.json", "status.json"):
        _copy(src / f, dst / f)
    _copy(src / "blender.log", dst / "render.log")
    old = json.loads((src / "dailies.json").read_text()) if (src / "dailies.json").exists() else {}
    d = Dailies(ok=bool(old.get("ok", (src / "trace.json").exists())), out_dir=str(dst),
                error=old.get("error", ""), elapsed=old.get("elapsed", 0.0), sheet_frames=old.get("sheet_frames", {}))
    if (src / "trace.json").exists():
        d.trace = str(dst / "trace.json")
    (dst / "shots").mkdir(exist_ok=True)
    for name in (old.get("videos") or {}) or [p.stem for p in src.glob("*.mp4") if p.stem != "reel"]:
        if (src / f"{name}.mp4").exists():
            _copy(src / f"{name}.mp4", dst / "shots" / f"{name}.mp4")
            d.videos[name] = str(dst / "shots" / f"{name}.mp4")
        if (src / "review" / f"{name}.png").exists():
            _copy(src / "review" / f"{name}.png", dst / "review_sheets" / f"{name}.png")
            d.sheets[name] = str(dst / "review_sheets" / f"{name}.png")
        if keep_media and (src / "shots" / name).is_dir():
            _copy(src / "shots" / name, dst / "shots" / name)
    if (src / "reel.mp4").exists():
        _copy(src / "reel.mp4", dst / "video.mp4")
        d.reel = str(dst / "video.mp4")
    if d.sheets:
        media.stack_images(list(d.sheets.values()), dst / "contact_sheet.png")
    if keep_media:
        _copy(src / "scene.blend", dst / "scene.blend")
    (dst / "dailies.json").write_text(json.dumps(d.__dict__, indent=2))
    return d


def _match_transcripts(prod: Production, index: list) -> int:
    """Attach session ids to history entries whose start / end match a transcript's first user message
    and last event (±tolerance) and whose role prefix fits."""
    n = 0
    for h in prod.history:
        if h.get("session_id") or "seconds" not in h or "ts" not in h or h["who"] not in ROLE_PREFIX:
            continue
        if h["who"] == "verifier" and h["what"] == "review" and h["seconds"] < 2:
            continue                          # numeric-only re-check, no model call
        start, end = h["ts"] - h["seconds"], h["ts"]
        best, score = None, 1e9
        for f, first, users, last in index:
            if not first.lstrip().startswith(ROLE_PREFIX[h["who"]]):
                continue
            if h["who"] == "director" and prod.prompt.strip()[:30] not in first:
                continue
            ds = min(abs(u - start) for u in users)
            de = abs((last or 0) - end)
            if ds < 10 and de < 30 and ds + de < score:
                best, score = f, ds + de
        if best is not None:
            h["session_id"], h["session_matched"] = best.stem, "by time"
            h.setdefault("llm_tag", f"{h['who']}_{h['what'].replace(' ', '_')}_r{h['round']}")
            n += 1
    return n


def migrate(src: Path, dst: Path, transcripts: Optional[list] = None,
            extra_logs: Optional[List[Path]] = None) -> Path:
    src, dst = Path(src).resolve(), Path(dst).resolve()
    d = json.loads((src / "state.json").read_text())
    if dst.exists() and any(dst.iterdir()):
        raise FileExistsError(f"{dst} exists and is not empty")
    known = set(Production.__dataclass_fields__)
    kw = {k: v for k, v in d.items() if k in known and k not in ("root", "prompt", "images")}
    prod = Production(root=dst, prompt=d["prompt"], **kw)
    for sub in (prod.inputs_dir / "images", prod.storyboard_dir, prod.spec_dir, prod.code_dir, prod.root / "04_dailies",
                prod.reviews_dir, prod.logs_dir / "llm", prod.state_dir):
        sub.mkdir(parents=True, exist_ok=True)

    # inputs
    (prod.inputs_dir / "prompt.txt").write_text(prod.prompt + "\n")
    imgs = list(d.get("images") or []) + [d[k] for k in ("ref_image", "set_image") if d.get(k)]
    for i, img in enumerate(imgs, 1):
        p = Path(img)
        p = p if p.exists() else src / "refs" / p.name
        if p.exists():
            dst_img = prod.inputs_dir / "images" / f"image{i}{p.suffix.lower()}"
            shutil.copy(p, dst_img)
            prod.images.append(dst_img.relative_to(dst).as_posix())
    old_cfg = {"migrated_from": str(src), "llm": d.get("llm"), "mode": d.get("mode"), "renderer": d.get("renderer"),
               "max_rounds": d.get("max_rounds"), "note": "settings of the original run were not recorded in full"}
    (prod.inputs_dir / "config.json").write_text(json.dumps(old_cfg, indent=2, ensure_ascii=False))

    # storyboard / spec (only the latest version survived)
    if (src / "storyboard.md").exists():
        _copy(src / "storyboard.md", prod.storyboard)
        out.save_version(prod.storyboard, prod.storyboard_dir, max(prod.storyboard_version, 1), ".md",
                         "migrated: earlier storyboard versions were not kept by the old layout", ".notes.md")
    if (src / "spec_test.py").exists():
        _copy(src / "spec_test.py", prod.spec)
        prod.spec_revision = max(1, sum(1 for h in prod.history if h.get("what") == "spec written"))
        out.save_version(prod.spec, prod.spec_dir, prod.spec_revision, ".py",
                         "migrated: earlier spec versions were not kept by the old layout", ".reason.md")

    # delivered round
    report = json.loads((src / "final" / "report.json").read_text()) if (src / "final" / "report.json").exists() else {}
    delivered = Path(report["dailies"]).name if report.get("dailies") else None
    delivered_round = int(delivered[1:]) if delivered and delivered[1:].isdigit() else None

    # code: current + snapshots of the last round and the delivered round
    _copy(src / "shot_code", prod.code_dir)
    if prod.round:
        out.snapshot_code(prod, prod.round)
    if delivered_round and delivered_round != prod.round and (src / "final" / "shot_code").exists():
        _copy(src / "final" / "shot_code", prod.code_root / f"r{delivered_round}")

    # dailies (media only for the delivered round — retention below decides what stays)
    dailies = {}
    for rd in sorted((src / "dailies").glob("r*")):
        dailies[rd.name] = _dailies(rd, prod.root / "04_dailies" / rd.name, keep_media=rd.name == delivered)

    # reviews
    last_review = None
    for rv in sorted((src / "reviews").glob("r*.json"), key=lambda p: int(p.stem[1:]) if p.stem[1:].isdigit() else 0):
        r = json.loads(rv.read_text())
        _copy(rv, prod.reviews_dir / rv.name)
        (prod.reviews_dir / f"{rv.stem}.md").write_text(out.review_markdown(r))
        if delivered and rv.stem == delivered:
            last_review = r
    if last_review is None and report.get("review"):
        last_review = {**report["review"], "spec_text": report.get("spec") or ""}

    # logs
    with open(prod.logs_dir / "events.jsonl", "w") as fh:
        for h in prod.history:
            fh.write(json.dumps(h, ensure_ascii=False) + "\n")
    _copy(src / ".dryrun", prod.dryrun_dir)
    logs = [p for p in (extra_logs or []) if p.exists()]
    if logs:
        with open(prod.logs_dir / "run.log", "w") as fh:
            for p in logs:
                fh.write(f"===== {p.name}\n{p.read_text(errors='replace')}\n")
    _copy(src / "pvg.db", prod.state_dir / "pvg.db")

    # status / runs
    finished = [h for h in prod.history if h.get("what") == "run finished"]
    prod.runs = [{"kind": "legacy", "started": None, "seconds": h.get("seconds"), "status": None} for h in finished]
    prod.status = ("approved" if prod.approved else "not_approved") if report else "failed"
    prod.created = prod.created or time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime((src / "state.json").stat().st_mtime))

    # final + retention
    if delivered and dailies.get(delivered) and dailies[delivered].reel:
        out.finalize(prod, dailies[delivered], last_review)
        out.apply_retention(prod, prod.root / "04_dailies" / delivered)

    # transcripts
    if transcripts is None:
        from .llm.codebuddy import transcript_index

        transcripts = transcript_index()
    _match_transcripts(prod, transcripts)
    from .llm.codebuddy import CodeBuddyBackend

    prod.save()
    (prod.logs_dir / "timing.json").write_text(json.dumps(out.timing_report(prod), indent=2, ensure_ascii=False))
    out.copy_llm_logs(prod, [CodeBuddyBackend()])
    out.write_readme(prod)
    with open(prod.root / "README.md", "a") as fh:
        fh.write(f"\n---\n迁移自 `{src}`（{time.strftime('%Y-%m-%d %H:%M')}）。旧目录结构只保存了最新的分镜 / spec 和"
                 "最后一轮代码，更早的版本无法恢复；模型会话记录按时间匹配（logs/llm/usage.json 中 matched = by time）。\n")
    return dst


def _logs_for(name: str, root: Path) -> List[Path]:
    """Sibling log files of a run in the old productions/ folder."""
    cands = []
    for p in sorted(root.glob("*.log")):
        if p.stem == name:
            cands.append(p)
        elif p.stat().st_size < 5_000_000 and name in p.read_text(errors="replace"):
            cands.append(p)
    return cands


def migrate_all(src_root: Path, dst_root: Path) -> List[Tuple[Path, Path, str]]:
    """Every <src_root>/<run>/state.json → <dst_root>/<run>; render-only folders (no state.json) →
    <dst_root>/_renders/<name> (videos, trace, sheets); loose files → <dst_root>/_legacy/."""
    from .llm.codebuddy import transcript_index

    src_root, dst_root = Path(src_root).resolve(), Path(dst_root).resolve()
    index = transcript_index()
    res = []
    for d in sorted(p for p in src_root.iterdir() if p.is_dir()):
        if (d / "state.json").exists():
            dst = dst_root / d.name
            try:
                migrate(d, dst, transcripts=index, extra_logs=_logs_for(d.name, src_root))
                res.append((d, dst, ""))
            except Exception as e:  # noqa: BLE001
                res.append((d, dst, f"{type(e).__name__}: {e}"))
        elif (d / "dailies").is_dir():
            dst = dst_root / "_renders" / d.name
            for rd in [d / "dailies"]:
                _dailies(rd, dst, keep_media=False)
            res.append((d, dst, ""))
    legacy = dst_root / "_legacy"
    for f in sorted(p for p in src_root.iterdir() if p.is_file()):
        _copy(f, legacy / f.name)
    if legacy.exists():
        res.append((src_root, legacy, ""))
    return res
