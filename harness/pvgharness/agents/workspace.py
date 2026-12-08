"""Production = one output folder (shared workspace of the crew) and path-scoped file tools."""

from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import shutil
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

MAX_READ = 200_000
READ_SOFT_CAP = 120_000           # files larger than this return a slice hint instead of blowing 200k tool-result limits
EDIT_FALLBACK = 3                 # [assist].edit_only: failed edits before one full write of the seed is allowed
_SAVE_LOCK = threading.Lock()      # spec writing runs in a background thread next to the Coder


@dataclass
class Production:
    """One generation = one output folder; the folder IS the working directory (see output.py):

        README.md  manifest.json
        final/  inputs/  01_storyboard/  02_spec/  03_code/  04_dailies/  05_reviews/  logs/  .state/

    ``images``: reference images (paths relative to the root, e.g. "inputs/images/image1.png") in the
    order the brief refers to them ("image 1", "第一张图片" …).
    """

    root: Path
    prompt: str
    images: List[str] = field(default_factory=list)
    mode: str = "preview"
    renderer: str = "threejs"                              # render backend name (pvgharness.render)
    duration_sec: float = 0.0      # target clip length (jsonl jobs); 0 = free. Enforced by a built-in spec test
    source: Dict[str, object] = field(default_factory=dict)   # job provenance (inputs/source.json)
    entry: str = ""                # scene-code entry chosen for this production (main.js | make_spec.py; "" = backend default)
    max_rounds: int = 4
    round: int = 0
    free_rounds: int = 0           # Coder rounds that only repaired a render failure (not counted against max_rounds)
    approved: bool = False
    status: str = "created"        # created | running | approved | not_approved | failed
    issues: List[dict] = field(default_factory=list)       # open issues from the latest review
    feedback: List[str] = field(default_factory=list)      # user notes not yet handled by the director
    storyboard_version: int = 0
    spec_version: int = 0          # storyboard version the current spec was derived from
    spec_revision: int = 0         # number of times spec_test.py was written (02_spec/v<N>.py)
    history: List[dict] = field(default_factory=list)
    llm: Dict[str, str] = field(default_factory=dict)       # role -> backend spec used
    sessions: Dict[str, dict] = field(default_factory=dict)  # role -> backend session state (resume ids…)
    disputed: Dict[str, str] = field(default_factory=dict)   # spec tests the Coder reported as wrong
    deadline: float = 0.0          # epoch seconds; 0 = no time budget (set by the workflow per run)
    reserve: float = 75.0          # seconds kept free at the end of a round for render + review
    created: str = ""
    runs: List[dict] = field(default_factory=list)          # one entry per shoot / resume / reshoot
    result: Dict[str, object] = field(default_factory=dict)  # filled at delivery (manifest "result")

    ir_enabled: Optional[bool] = None
    ir_allow_unverified: Optional[bool] = None
    ir_version: int = 0                # Planner sessions written (01_ir/v<N>.json)
    ir_storyboard_version: int = 0     # storyboard version the current plan was derived from
    ir_plan_input: Optional[str] = None   # production.plan_input_digest of that plan (a World-State-only revision keeps it)
    ir_conflicts: int = 0              # Planner -> Director round trips (bounded)
    director_self_checks: int = 0      # Director self-check passes on the board facts ([director].self_check)
    plan_issues: List[dict] = field(default_factory=list)   # Coder -> Planner reports, consumed by the next replan
    ref_grounder_enabled: Optional[bool] = None   # reference-intent grounder ([ref_grounder] / PVG_REF_GROUNDER)
    motion_router_enabled: Optional[bool] = None
    hy_motion_enabled: Optional[bool] = None       # HY-Motion pose prior ([hy_motion] / PVG_HY_MOTION / --hy-motion)
    camera_owner: Optional[str] = None             # "plan" | "coder" ([ir].camera_owner / PVG_IR_CAMERA_OWNER)
    planner_mode: Optional[str] = None             # "full" | "lite" ([ir].planner / PVG_IR_PLANNER)
    motion_prior_v2: Optional[bool] = None         # [motion_prior_v2] / PVG_MOTION_PRIOR_V2 / --motion-prior-v2
    white_model_look: Optional[dict] = None        # [coder].white_model_tint = auto: the judged look per storyboard
    world_state_reported: int = 0     # storyboard version whose invalid ## World State was sent to the Director

    # ------------------------------------------------------------------ layout
    @property
    def inputs_dir(self) -> Path:
        return self.root / "inputs"

    @property
    def storyboard_dir(self) -> Path:
        return self.root / "01_storyboard"

    @property
    def storyboard(self) -> Path:
        return self.storyboard_dir / "storyboard.md"

    @property
    def ir_dir(self) -> Path:
        return self.root / "01_ir"

    @property
    def ir_path(self) -> Path:
        return self.ir_dir / "control_ir.json"

    @property
    def spec_dir(self) -> Path:
        return self.root / "02_spec"

    @property
    def spec(self) -> Path:
        return self.spec_dir / "spec_test.py"

    @property
    def code_root(self) -> Path:
        return self.root / "03_code"

    @property
    def code_dir(self) -> Path:
        return self.code_root / "current"

    def dailies(self, rnd: Optional[int] = None) -> Path:
        return self.root / "04_dailies" / f"r{self.round if rnd is None else rnd}"

    @property
    def reviews_dir(self) -> Path:
        return self.root / "05_reviews"

    @property
    def logs_dir(self) -> Path:
        return self.root / "logs"

    @property
    def dryrun_dir(self) -> Path:
        return self.logs_dir / "dryrun"

    @property
    def state_dir(self) -> Path:
        return self.root / ".state"

    @property
    def final_dir(self) -> Path:
        return self.root / "final"

    @property
    def image_paths(self) -> List[str]:
        return [str(self.root / i) for i in self.images]

    def image_paths_small(self, max_side: int = 1024) -> List[str]:
        """Reference images shrunk to ``max_side`` (cached in inputs/images/_<max_side>/) — for roles that get
        them on every round (Coder, review) where full-size pictures would dominate the context."""
        from PIL import Image

        out = []
        for rel in self.images:
            src = self.root / rel
            dst = src.parent / f"_{max_side}" / (src.stem + ".jpg")
            if not dst.exists() or dst.stat().st_mtime < src.stat().st_mtime:
                dst.parent.mkdir(parents=True, exist_ok=True)
                im = Image.open(src).convert("RGB")
                im.thumbnail((max_side, max_side))
                im.save(dst, "JPEG", quality=88)
            out.append(str(dst))
        return out

    def agent_view(self, reference: bool = False) -> Dict[str, Path]:
        """Short virtual paths the crew's file tools use → real locations in the layout. reference=True (the Coder,
        Grounder agent on): + read-only reference/{grounding,intent_coverage,coder_guidance}.json (always mapped: a
        file the Planner writes later is readable without rebuilding the view; a missing one reads as an error)."""
        view = {"storyboard.md": self.storyboard, "spec_test.py": self.spec, "shot_code": self.code_dir,
                "inputs": self.inputs_dir}
        if self.ir_enabled:
            view["control_ir.json"] = self.ir_path
        if reference and self.ref_grounder_enabled:
            for name, real in (("grounding.json", self.root / "00_intent" / "grounding.json"),
                               ("intent_coverage.json", self.ir_dir / "intent_coverage.json"),
                               ("coder_guidance.json", self.ir_dir / "coder_guidance.json")):
                view[f"reference/{name}"] = real
        return view

    # ------------------------------------------------------------------ lifecycle
    def builtin_tests(self) -> list:
        """Harness tests added to every spec run (Coder dry_run and dailies review) — the ones a Coder's
        spec_test.py cannot be trusted to include: the job's target duration and caption cut points, the
        storyboard's per-shot lens numbers (focal ±1 mm, f-stop / shutter / WB recorded), and, from the
        bench GT / storyboard, **body-vs-body interpenetration (M01), the pairwise standing order (C1-2)
        and the 180° axis side (C)** — plus the body-level artefacts the trace alone can see:
        **ground penetration (M02), a root height jump (M03), joint hyperextension (M04), the solved
        contacts' IK residual, the bench's declared contacts happening on time, and the bench's segment
        boundaries (cut_frames)**.

        All of them were written in ``checks/`` (or computed by the bake and written into trace.json) but
        never called from the main flow, so a clip could ship with 200/240 interpenetrating frames, a
        subject standing on the wrong side of another, a camera moved across the action line, a body under
        the floor, a limb bending backwards or a grasp that never closed — and the report still said all
        green.

        The standing order is *not* an API problem: a hand-written spec can assert it (rally's
        ``test_continuity_shot1_order`` passes on "screen x order A4 < A2 < A1 < A3"). The failure was
        that the constraint only held when the Director happened to write it — plaza did not, and shipped
        a subject 0.34 m on the wrong side. Taking it from ``bench.gt.layout`` makes it automatic."""
        from ..checks.duration import cut_frames_test, cuts_test, duration_test
        from ..checks.interaction import contact_event_test, contact_residual_test, interpenetration_test
        from ..checks.lens import lens_tests
        from ..checks.motion import (ground_penetration_test, hyperextension_test, root_height_test)
        from .. import config
        from ..sources import bench_gt, prompt_source
        from ..storyboard import action_axis, bench_name_map, cast, shot_cameras, shot_lens

        out = [duration_test(self.duration_sec)] if self.duration_sec else []
        # caption_shots are parsed from the ground-truth caption. With prompt_source=user the brief never
        # carries that caption, so the Director's shot boundaries come from user_prompt + pictures and cannot
        # match it (measured 2-13 frames off, the test allows 1): the check can never pass and only blocks the
        # IR release gate. bench.gt.cut_frames below still holds the boundaries when the bench states them.
        cuts = [c.get("t0") for c in (self.source or {}).get("caption_shots") or []]
        if prompt_source() != "user" and len(cuts) > 1 and all(isinstance(t, (int, float)) for t in cuts):
            out.append(cuts_test(cuts))
        sb = self.read(self.storyboard) if self.storyboard.exists() else ""
        if sb:
            out += lens_tests(shot_lens(sb))
        if sb and self.camera_by_coder:
            from ..checks.shot_contract import shot_contract_tests

            out += shot_contract_tests(sb)      # the camera is the Coder's: hold it to the Shot list's declaration
        gt = bench_gt(self.source or {})
        # bench subject ids -> the storyboard's cast ids when they differ (the bench does not always
        # use the entity ids); rally writes the bench's own four names (pang / wu / ma / liu), resolved
        # from bench.gt.frame_order_left_to_right against the cast order the board declared. Whatever is
        # left is reported as unmatched, never silently skipped.
        cmap = {c["id"]: c["id"] for c in cast(sb)}
        names = {str(c["name"]): c["id"] for c in cast(sb) if c.get("name")}
        shot1 = next((c for c in shot_cameras(sb) if c.get("pos") and c.get("look_at")), None)
        derived = bench_name_map(gt, cast(sb), shot1)
        # the trace-only body artefacts: no GT needed, a trace with no actors reports 0 bodies
        out += [ground_penetration_test(), root_height_test(), hyperextension_test()]
        from ..checks.held_prop import held_prop_test

        # [checks].held_prop (PVG_CHECK_HELD_PROP): off = do not run it. "a prop that moves while it sits in a
        # palm must be carried by it" — true, but at planning level the check reports a held prop as not held
        # whenever the hand IK and the prop path disagree by a few cm, and the Coder cannot see why, so it only
        # burned review rounds (9/17 reviews in paper_benchmark_v1_user).
        if config.setting("checks", "held_prop", True, "PVG_CHECK_HELD_PROP"):
            out.append(held_prop_test())             # body first: a prop moving in a palm is carried by it
        out.append(interpenetration_test(gt.get("contact_events") or ()))
        out.append(contact_residual_test())          # the verdict the contacts bake already computed
        if gt.get("contact_events"):
            out.append(contact_event_test(gt["contact_events"], name_map={**derived, **cmap, **names}))
        if gt.get("cut_frames"):
            out.append(cut_frames_test(gt["cut_frames"]))
        if gt.get("layout"):
            from ..checks.continuity import layout_order_tests

            out.append(layout_order_tests(gt["layout"], name_map={**derived, **cmap, **names}))
        from ..checks.world_state import world_state_tests
        from ..worldstate import load as load_world_state, load_seed, role as ws_role

        seed = load_seed(self.code_dir) if ws_role() == "advice" else None
        out += world_state_tests(load_world_state(self.code_dir), seed)   # the declaration the render actually used
        if sb:
            from ..checks.continuity import axis_side_test

            axes = action_axis(sb)
            cams = {c["shot"]: c for c in shot_cameras(sb)}
            for k, ax in enumerate(axes):
                out.append(axis_side_test(ax["shots"], ax["axis"], declared=cams,
                                          note=ax["note"] + (f" (axis {k + 1}/{len(axes)})" if len(axes) > 1 else "")))
        # a bound motion prior (HY pose asset + its knobs): pose deviation, tempo/phase, amplitude, hinge
        # reversal and multi-actor staging, every one measured on the ACTUAL trace (unobservable != pass)
        from ..checks.motion_prior import tests as prior_tests

        out += prior_tests(self.root)
        return out

    @property
    def camera_by_coder(self) -> bool:
        """[ir].camera_owner = "coder" for this run (stored on first start, so a resume keeps it)."""
        from .. import config

        return (self.camera_owner or config.camera_owner()) == "coder"

    @property
    def planner_lite(self) -> bool:
        """[ir].planner = "lite" for this run (IR on; stored on first start, so a resume keeps it)."""
        from .. import config

        return bool(self.ir_enabled) and (self.planner_mode or config.planner_mode()) == "lite"

    @property
    def stage_path(self) -> Path:
        """The Director's stage (pvg-stage/1) of the current storyboard ([ir].planner = lite)."""
        return self.storyboard_dir / "stage.json"

    @classmethod
    def create(cls, prompt: str, root: Path, images: Sequence[str] = (), **kw) -> "Production":
        root = Path(root).expanduser().resolve()
        if root.exists() and any(root.iterdir()):
            raise FileExistsError(f"{root} exists and is not empty — choose another --output or use --resume")
        prod = cls(root=root, prompt=prompt, created=time.strftime("%Y-%m-%dT%H:%M:%S%z"), **kw)
        for d in (prod.inputs_dir / "images", prod.storyboard_dir, prod.spec_dir, prod.code_dir,
                  prod.root / "04_dailies", prod.reviews_dir, prod.logs_dir / "llm", prod.state_dir):
            d.mkdir(parents=True, exist_ok=True)
        (prod.inputs_dir / "prompt.txt").write_text(prompt + "\n")
        if prod.source:
            (prod.inputs_dir / "source.json").write_text(json.dumps(prod.source, indent=1, ensure_ascii=False))
        for i, img in enumerate(images, 1):
            src = Path(img).expanduser().resolve()
            dst = prod.inputs_dir / "images" / f"image{i}{src.suffix.lower()}"
            shutil.copy(src, dst)
            prod.images.append(dst.relative_to(root).as_posix())
        prod.save()
        return prod

    @classmethod
    def load(cls, root: Path) -> "Production":
        root = Path(root).expanduser().resolve()
        f = root / ".state" / "state.json"
        if not f.exists():
            raise FileNotFoundError(f"{root} is not a pvg output folder (no .state/state.json)")
        d = json.loads(f.read_text())
        known = set(cls.__dataclass_fields__)
        d = {k: v for k, v in d.items() if k in known}
        d["root"] = root                       # the folder may have been moved
        return cls(**d)

    def save(self) -> None:
        from ..output import write_manifest

        with _SAVE_LOCK:
            d = asdict(self)
            if not self.motion_router_enabled:
                d.pop("motion_router_enabled")  # disabled runs retain their pre-router state serialization
            if not self.hy_motion_enabled:
                d.pop("hy_motion_enabled")
            if self.camera_owner != "coder":
                d.pop("camera_owner")          # plan-owned runs keep their pre-switch state serialization
            if self.planner_mode != "lite":
                d.pop("planner_mode")          # full-planner runs keep their pre-switch state serialization
            if not self.motion_prior_v2:
                d.pop("motion_prior_v2")       # v1 runs keep their pre-switch state serialization
            if not self.director_self_checks:
                d.pop("director_self_checks")
            if self.white_model_look is None:
                d.pop("white_model_look")          # runs without the look judge keep their state serialization  # runs without a self-check keep their state serialization
            if self.ir_plan_input is None:
                d.pop("ir_plan_input")         # runs planned before the digest keep their state serialization
            d["root"] = str(self.root)
            self.state_dir.mkdir(parents=True, exist_ok=True)
            tmp = self.state_dir / "state.json.tmp"
            tmp.write_text(json.dumps(d, indent=2, ensure_ascii=False))
            tmp.replace(self.state_dir / "state.json")
            write_manifest(self)

    def log(self, who: str, what: str, started: Optional[float] = None, **extra) -> None:
        """Append to history (+ logs/events.jsonl). ``started`` (time.time() at the start of the action)
        records its duration."""
        now = time.time()
        e = {"t": time.strftime("%H:%M:%S"), "ts": round(now, 1), "round": self.round, "who": who, "what": what}
        if started is not None:
            e["seconds"] = round(now - started, 1)
        e = {**e, **{k: v for k, v in extra.items() if v is not None}}
        with _SAVE_LOCK:
            self.logs_dir.mkdir(parents=True, exist_ok=True)
            with open(self.logs_dir / "events.jsonl", "a") as fh:
                fh.write(json.dumps(e, ensure_ascii=False) + "\n")
        self.history.append(e)
        self.save()

    def time_left(self) -> float:
        return float("inf") if not self.deadline else self.deadline - time.time()

    def budget_for(self, keep: float = 0.0, floor: float = 20.0) -> Optional[float]:
        """Timeout for the next model call so that ``keep`` seconds remain afterwards (None = no budget)."""
        if not self.deadline:
            return None
        return max(self.time_left() - keep, floor)

    def session(self, key: str) -> dict:
        """Mutable per-role conversation state handed to the LLM backend (persisted on save)."""
        return self.sessions.setdefault(key, {})

    @property
    def counted_rounds(self) -> int:
        return self.round - self.free_rounds

    def issues_for(self, owner: str) -> List[dict]:
        return [i for i in self.issues if i.get("owner") == owner]

    def read(self, p: Path) -> str:
        return p.read_text() if p.exists() else ""


def _atomic_write(p: Path, text: str) -> None:
    """Readers in other threads (dry_run importing spec_test.py) never see a half-written file.
    The temp name is unique per writer, so concurrent writers never share (and steal) a temp file."""
    tmp = p.with_name(f".{p.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_text(text)
        tmp.replace(p)
    finally:
        tmp.unlink(missing_ok=True)


# One lock per real file path, shared by all WorkspaceTools instances. The tools run in worker
# threads (the codebuddy backend dispatches each MCP call via asyncio.to_thread, concurrently
# for parallel tool calls in one turn; agno may use a thread pool), so threading locks are right.
_PATH_LOCKS: Dict[Path, threading.Lock] = {}
_PATH_LOCKS_GUARD = threading.Lock()


def _path_lock(p: Path) -> threading.Lock:
    with _PATH_LOCKS_GUARD:
        return _PATH_LOCKS.setdefault(p, threading.Lock())


class WorkspaceTools:
    """File access scoped to one production folder; writes restricted to glob patterns.
    ``tools()`` returns plain callables, usable by any LLM backend."""

    def __init__(self, root: Path, writable: Sequence[str], view: Optional[Dict[str, Path]] = None,
                 read_cache: bool = False):
        """view: virtual path -> real path (Production.agent_view()). With a view the tools only see
        those entries, under their short names; without one, paths are relative to ``root``."""
        self.root = Path(root).resolve()
        self.writable = list(writable)
        self.view = {k: Path(v).resolve() for k, v in (view or {}).items()}
        # [assist].edit_only: a host-seeded scene entry is EDITED, not rewritten (a rewrite costs a whole
        # generation and throws away the seed: optics, prior, prop help). After a few failed edits the Coder
        # has proved it cannot match the text, and one full write is allowed.
        self.seeded: set = set()          # virtual paths of the host seed entries
        self.seeded_marker = ""
        self.failed_edits: Dict[str, int] = {}
        self.write_fallback: set = set()
        self.read_cache_enabled = bool(read_cache)
        self._read_cache: Dict[str, tuple] = {}  # norm -> (mtime_ns, size, sha1, n_lines)

    def tools(self) -> list:
        return [self.list_files, self.read_file, self.write_file, self.edit_file, self.edit_batch]

    def reset_read_cache(self) -> None:
        self._read_cache.clear()

    def _soft_cap(self) -> int:
        raw = os.environ.get("PVG_READ_SOFT_CAP", "").strip()
        if raw.isdigit():
            return int(raw)
        return READ_SOFT_CAP

    def read_raw(self, path: str) -> str:
        """Unfiltered read for host-side helpers (does not trigger read_cache or soft_cap)."""
        try:
            return self._resolve(path).read_text()
        except Exception as e:  # noqa: BLE001
            return f"ERROR: {e}"

    def mark_read(self, path: str) -> None:
        """Record a file already shown to the agent (e.g. inlined in the prompt) in the session read cache."""
        if not self.read_cache_enabled:
            return
        try:
            p = self._resolve(path)
            st = p.stat()
            data = p.read_text()
            self._read_cache[self._norm(path)] = (
                st.st_mtime_ns, st.st_size, hashlib.sha1(data.encode()).hexdigest(), data.count("\n") + 1)
        except Exception:  # noqa: BLE001
            pass

    def _invalidate_read(self, path: str) -> None:
        self._read_cache.pop(self._norm(path), None)

    @staticmethod
    def _norm(path: str) -> str:
        parts = [x for x in str(path).replace("\\", "/").split("/") if x not in ("", ".")]
        if ".." in parts:
            raise PermissionError(f"{path}: '..' is not allowed")
        return "/".join(parts)

    def _resolve(self, path: str) -> Path:
        if self.view:
            v = self._norm(path)
            for key, real in self.view.items():
                if v == key or v.startswith(key + "/"):
                    return real / v[len(key):].lstrip("/") if v != key else real
            raise PermissionError(f"{path} is not available; paths: {', '.join(self.view)}")
        p = (self.root / path).resolve()
        if p != self.root and self.root not in p.parents:
            raise PermissionError(f"{path} is outside the production folder")
        return p

    def _virtual(self, real: Path) -> str:
        for key, base in self.view.items():
            if real == base:
                return key
            if base in real.parents:
                return f"{key}/{real.relative_to(base).as_posix()}"
        return real.relative_to(self.root).as_posix()

    def _check_write(self, path: str) -> Path:
        p = self._resolve(path)
        rel = self._norm(path) if self.view else p.relative_to(self.root).as_posix()
        if not any(fnmatch.fnmatch(rel, pat) for pat in self.writable):
            raise PermissionError(f"you may only write {self.writable}, not {rel}")
        return p

    def list_files(self, subdir: str = ".") -> str:
        """List files (recursively) under a directory of the production folder.

        Args:
            subdir: directory, e.g. "shot_code"; "." lists everything you can access.
        """
        try:
            if self.view and self._norm(subdir) == "":
                bases = list(self.view.values())
            else:
                bases = [self._resolve(subdir)]
            files = []
            for base in bases:
                items = [base] if base.is_file() else sorted(base.rglob("*")) if base.exists() else []
                files += [self._virtual(p) for p in items
                          if p.is_file() and "__pycache__" not in p.parts and not p.name.startswith(".")
                          and p.suffix not in (".mp4", ".blend")]
            return "\n".join(files[:300]) or "(empty)"
        except Exception as e:  # noqa: BLE001
            return f"ERROR: {e}"

    def read_file(self, path: str, offset: int = 0, limit: int = 0) -> str:
        """Read a text file (or a 1-based line slice of it) from the production folder.

        Args:
            path: e.g. "storyboard.md", "spec_test.py" or "shot_code/make_spec.py".
            offset: optional 1-based starting line number (0 = from the beginning).
            limit: optional max number of lines to return (0 = all lines within cap).
        """
        try:
            p = self._resolve(path)
            if not p.is_file():
                avail = self.list_files(".")
                hint = "\nAvailable files:\n" + "\n".join(avail.splitlines()[:30]) if avail and not avail.startswith("ERROR:") else ""
                return f"ERROR: {path} does not exist yet.{hint}"
            st = p.stat()
            norm = self._norm(path)
            sliced = bool(offset and offset > 0) or bool(limit and limit > 0)
            if self.read_cache_enabled and not sliced:
                prev = self._read_cache.get(norm)
                if prev is not None and prev[0] == st.st_mtime_ns and prev[1] == st.st_size:
                    return (f"{path}: unchanged since your last read ({prev[1]} bytes, {prev[3]} lines). "
                            "Pass offset/limit if you need to inspect a specific line range.")
            data = p.read_text()
            if sliced:
                lines = data.splitlines()
                total = len(lines)
                start = max(1, int(offset or 1))
                end = min(total, start + int(limit) - 1) if limit and limit > 0 else total
                chunk = "\n".join(lines[start - 1:end])
                if len(chunk) > MAX_READ:
                    chunk = chunk[:MAX_READ] + "\n…(truncated)"
                return f"[{path} lines {start}-{end} of {total}]\n{chunk}"
            cap = self._soft_cap()
            if cap > 0 and len(data) > cap:
                n_lines = data.count("\n") + 1
                preview = data[:1200]
                return (f"{path}: {len(data):,} chars ({n_lines} lines) — too large for one full read "
                        f"(cap {cap:,} chars). Read a slice with read_file(path, offset=<1-based line>, limit=<lines>).\n"
                        f"--- first 1200 chars ---\n{preview}\n…")
            if self.read_cache_enabled:
                self._read_cache[norm] = (
                    st.st_mtime_ns, st.st_size, hashlib.sha1(data.encode()).hexdigest(), data.count("\n") + 1)
            return data if len(data) <= MAX_READ else data[:MAX_READ] + "\n…(truncated)"
        except Exception as e:  # noqa: BLE001
            return f"ERROR: {e}"

    def write_file(self, path: str, content: str) -> str:
        """Create or overwrite a text file (only within your writable area).

        Args:
            path: e.g. "shot_code/main.py".
            content: full file content.
        """
        try:
            p = self._check_write(path)
            hold = self._seeded_hold(path, p)
            if hold:
                return hold
            with _path_lock(p):
                p.parent.mkdir(parents=True, exist_ok=True)
                _atomic_write(p, content)
            self._invalidate_read(path)
            return f"wrote {path} ({len(content)} chars)"
        except Exception as e:  # noqa: BLE001
            return f"ERROR: {e}"

    def _seeded_hold(self, path: str, p: Path) -> str:
        """[assist].edit_only: refuse to overwrite the host seed (until its edits have failed EDIT_FALLBACK times)."""
        from .. import assist

        norm = self._norm(path)
        if not assist.enabled("edit_only") or norm in self.write_fallback:
            return ""
        if norm not in self.seeded and not (self.seeded_marker and p.is_file()
                                            and self.seeded_marker in p.read_text()[:4000]):
            return ""
        n = self.failed_edits.get(norm, 0)
        if n >= EDIT_FALLBACK:
            self.write_fallback.add(norm)
            return ""
        return (f"REFUSED: {path} is the host-seeded scene entry — edit it, do not rewrite it. It already has the "
                f"plan's per-frame roots, the camera keys/lens, the priors and the prop helpers wired; a full "
                f"rewrite throws those away and costs a whole generation. Use edit_file with the exact text you "
                f"want to change (read_file first if you are unsure). ({n}/{EDIT_FALLBACK} failed edits before a "
                f"rewrite is allowed.)")

    def edit_file(self, path: str, old: str, new: str) -> str:
        """Replace one exact occurrence of `old` with `new` in a file (within your writable area).

        Args:
            path: e.g. "shot_code/main.py".
            old: exact text to replace (must occur exactly once).
            new: replacement text.
        """
        try:
            p = self._check_write(path)
            if not old:
                return "ERROR: `old` is empty; give the exact text to replace (use write_file to create a file)"
            with _path_lock(p):            # read-modify-write must not interleave with parallel edits
                if not p.is_file():
                    return f"ERROR: {path} does not exist; create it with write_file first"
                s = p.read_text()
                n = s.count(old)
                if n == 0:
                    self.failed_edits[self._norm(path)] = self.failed_edits.get(self._norm(path), 0) + 1
                    return (f"ERROR: `old` text not found in {path} (nothing was changed). The file may differ "
                            "from what you remember (an earlier edit may have changed it): read_file it again and "
                            "copy the exact text, including whitespace and indentation.")
                if n > 1:
                    return (f"ERROR: `old` occurs {n} times in {path} (nothing was changed); it must occur exactly "
                            "once — include more surrounding lines to make it unique.")
                _atomic_write(p, s.replace(old, new, 1))
            self._invalidate_read(path)
            return f"edited {path}"
        except Exception as e:  # noqa: BLE001
            return f"ERROR: {e}"

    def edit_batch(self, path: str, edits: list) -> str:
        """Apply several exact `old -> new` edits to ONE file in a single call (atomic: if any edit fails,
        nothing is written and the failing index is reported). Prefer this over repeated edit_file calls when
        patching multiple places in the same file.

        Args:
            path: e.g. "shot_code/make_spec.py".
            edits: list of {"old": "...", "new": "..."} dicts, applied sequentially.
        """
        try:
            p = self._check_write(path)
            if isinstance(edits, str):
                try:
                    edits = json.loads(edits)
                except ValueError as e:
                    return f"ERROR: edits is not valid JSON ({e})"
            if not isinstance(edits, list) or not edits:
                return "ERROR: edits must be a non-empty list of {'old': ..., 'new': ...}"
            with _path_lock(p):
                if not p.is_file():
                    return f"ERROR: {path} does not exist; create it with write_file first"
                s = p.read_text()
                for idx, item in enumerate(edits):
                    if not isinstance(item, dict) or "old" not in item or "new" not in item:
                        return f"ERROR: edit[{idx}] must be a dict with 'old' and 'new' (nothing was changed)"
                    old, new = str(item["old"]), str(item["new"])
                    if not old:
                        return f"ERROR: edit[{idx}] has empty `old` (nothing was changed)"
                    n = s.count(old)
                    if n == 0:
                        self.failed_edits[self._norm(path)] = self.failed_edits.get(self._norm(path), 0) + 1
                        return (f"ERROR: edit[{idx}] `old` text not found in {path} (nothing was changed). "
                                "Re-read the relevant lines and check exact whitespace/indentation.")
                    if n > 1:
                        return (f"ERROR: edit[{idx}] `old` occurs {n} times in {path} (nothing was changed); "
                                "include more surrounding lines to make it unique.")
                    s = s.replace(old, new, 1)
                _atomic_write(p, s)
            self._invalidate_read(path)
            return f"edited {path} ({len(edits)} edits applied)"
        except Exception as e:  # noqa: BLE001
            return f"ERROR: {e}"
