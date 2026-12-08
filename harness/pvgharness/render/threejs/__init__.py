"""three.js backend (the main proxy source). Two kinds of scene code, executed in headless Chromium
via Playwright (node runner.mjs):

* ``shot_code/main.js`` — ES module using the JS pvgkit (same API/semantics as the Blender kit) and
  raw three.js; the page builds, bakes and probes the scene (trace.json) and renders.
* ``shot_code/make_spec.py`` (or ``scene.json``) — the CWM proxy DSL v2, same contract as the cwm
  backend. The host runs make_spec.py and ``proxy_scene.world.bake`` in CWM's Python (dsl.py / dsl_bake.py),
  writes trace.json with the cwm backend's mapping, and the page replays the baked per-object world
  matrices on bmesh-exact geometry (dsl.js) — no Cycles, same world state.

Channels (``[render.threejs].channels``): ``shaded`` (PNG frames) and ``labels`` (instance + log-depth
label pass → CWM-format aux/: semantic/depth/instance mp4s, proxy_336x192.npz, labels.json; see
render/proxy_post.py). ``auto`` = shaded+labels for both entries.
WebGL: GPU (ANGLE/EGL) or SwiftShader, ``[render.threejs].gl = auto | gpu | swiftshader``."""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import List, Optional

from ... import config
from ..base import RenderBackend, RunResult, register_render_backend, scrubbed_env

HERE = Path(__file__).resolve().parent
RUNNER = HERE / "runner.mjs"
BROWSERS = Path(os.environ.get("PLAYWRIGHT_BROWSERS_PATH", Path.home() / ".cache/ms-playwright"))
DSL_ENTRIES = ("make_spec.py", "scene.json")


def _node() -> Optional[str]:
    return os.environ.get("PVG_NODE") or shutil.which("node")


def scene_kind(code_dir: Path, prefer: str = "main.js") -> str:
    """'js' (main.js) or 'dsl' (make_spec.py / scene.json). Both present -> ``prefer``."""
    code_dir = Path(code_dir)
    js, dsl = (code_dir / "main.js").exists(), any((code_dir / f).exists() for f in DSL_ENTRIES)
    if js and dsl:
        return "js" if prefer == "main.js" else "dsl"
    return "dsl" if dsl else "js"


def channels_for(kind: str) -> List[str]:
    raw = str(config.setting("render.threejs", "channels", "auto", "PVG_THREEJS_CHANNELS")).strip()
    if raw in ("", "auto"):
        # both entries carry the label pass: aux/ (d1 conditions) + the review's subject-visibility check
        return ["shaded", "labels", "orient"] if kind == "dsl" else ["shaded", "labels"]
    ch = [c.strip() for c in raw.replace("+", ",").split(",") if c.strip()]
    bad = set(ch) - {"shaded", "labels", "orient", "scoc"}
    if bad:
        raise ValueError(f"[render.threejs].channels: unknown {sorted(bad)} (use shaded, labels, orient, scoc)")
    if ({"orient", "scoc"} & set(ch)) and "labels" not in ch:   # both are post-processed from the label pass
        ch.append("labels")
    return ch or ["shaded"]


def page_opts() -> dict:
    """Renderer options passed to the page (shadow fit, depth convention, orient chirality).

    `orient_chirality` is the strength of the orient channel's ±Y handedness bias (left warm / right cool);
    0 turns it off (ablation: the orient channel then carries the axis colours only).
    `orient_chirality_mode`: "orthogonal" (default) pushes the bias along the axis colour's orthogonal
    complement (Gram-Schmidt), so no axis colour loses the bias to gamut clipping on the peak channel;
    "opponent" is the raw ±(R,−B) push — stronger on the ±X / ±Y faces (61/255 vs 31/255 on red and blue)
    but it clips one half there. Kept as a switch so the two can be A/B'd without touching the shader."""
    o = {"shadow_distance": float(config.setting("render.threejs", "shadow_distance", 60.0)),
         "shadow_map": int(config.setting("render.threejs", "shadow_map", 4096)),
         "depth_mode": str(config.setting("render.threejs", "depth_mode", "planar")),
         "orient_chirality": float(config.setting("render.threejs", "orient_chirality", 0.12)),
         "orient_chirality_mode": str(config.setting("render.threejs", "orient_chirality_mode", "orthogonal"))}
    return o


def lights_override() -> dict:
    """[render.threejs.lights] table: background, sun_strength, sun_euler, sun_color, ground_bounce,
    tonemap (none|agx), shadows — overrides the CWM render_proxy look (DSL scenes)."""
    d = config.file_config().get("render", {}).get("threejs", {}).get("lights", {})
    env = os.environ.get("PVG_THREEJS_LIGHTS")
    if env:
        d = {**d, **json.loads(env)}
    return dict(d)


def dsl_api_doc() -> str:
    """Curated CWM-DSL authoring reference for the Coder (dsl_api.md + the tested template). The CWM repo's own
    CONTRACT/PROXY_V2_SPEC (~22 KB, mostly Blender route B / refcheck) is NOT injected any more."""
    tpl = (HERE / "dsl_template" / "make_spec.py").read_text()
    return (HERE / "dsl_api.md").read_text().replace("{TEMPLATE}", tpl.strip())


@register_render_backend("threejs")
class ThreeJSBackend(RenderBackend):
    ENTRIES = ("main.js", "make_spec.py")
    entry_override: Optional[str] = None     # set per production (the Director's choice under entry = "auto")

    @staticmethod
    def entry_policy() -> str:
        """[render.threejs].entry: "auto" (the Director picks per scene, see director.md) | main.js | make_spec.py."""
        e = str(config.setting("render.threejs", "entry", "auto", "PVG_THREEJS_ENTRY")).strip()
        return e if e in ("auto", "main.js", "make_spec.py") else "auto"

    @property
    def entry_file(self) -> str:   # what a Coder writes: main.js (JS pvgkit) or make_spec.py (CWM DSL)
        if self.entry_override in self.ENTRIES:
            return self.entry_override
        e = self.entry_policy()
        return e if e in self.ENTRIES else "make_spec.py"      # auto without a decision: the richer vocabulary

    @property
    def language(self) -> str:
        if self.entry_file == "make_spec.py":
            return "python (CWM route-A proxy DSL v2, replayed in three.js)"
        return "javascript (ES module, three.js r186)"

    def run(self, code_dir: Path, out_dir: Path, mode: str = "preview", render: bool = True,
            timeout: Optional[int] = None) -> RunResult:
        code_dir, out_dir = Path(code_dir).resolve(), Path(out_dir).resolve()
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True)
        timeout = timeout or config.RENDER_TIMEOUT
        kind = scene_kind(code_dir, self.entry_file)
        if kind == "dsl":
            from . import dsl

            return dsl.run_dsl(self, code_dir, out_dir, mode=mode, render=render, timeout=timeout)
        channels = channels_for("js")
        t0 = time.time()
        rc, so, se = self.node(code_dir, out_dir, mode, render, timeout, channels)
        res = self._result(out_dir, rc, so, se, t0)
        if res.ok:
            err = self._world_state_js(code_dir, out_dir, res, render and "shaded" in channels, aux=True)
            if err:
                return err
        if res.ok and render and "labels" in channels:
            from . import dsl

            try:
                dsl.post_js_labels(out_dir, res, channels)
            except Exception as e:      # noqa: BLE001  — never leave status.json saying ok with empty aux/
                import traceback

                res.ok = False
                res.status.update(ok=False, stage="post", error=f"{type(e).__name__}: {e}"[:2000],
                                  traceback=traceback.format_exc()[-4000:])
                (out_dir / "status.json").write_text(json.dumps(res.status, indent=2))
        return res

    @staticmethod
    def _js_frames(out_dir: Path) -> list:
        """[(global frame, png)] of a main.js render in reel order (trace shots in list order)."""
        tr = json.loads((out_dir / "trace.json").read_text())
        out = []
        for sh in tr["shots"]:
            for f in range(sh["frames"][0], sh["frames"][1] + 1):
                png = out_dir / "shots" / sh["name"] / f"{f:04d}.png"
                if png.exists():
                    out.append((f, png))
        return out

    def _world_state_js(self, code_dir: Path, out_dir: Path, res: RunResult, hud_on: bool, aux: bool):
        """main.js: annotate trace.json with the world state and burn in the HUD. Returns a failed RunResult or None."""
        from ... import worldstate as wsm
        from .. import hud, minimap

        ws = wsm.load(code_dir)
        if not ws:
            return None
        try:
            errs = wsm.validate(ws)
            if errs:
                raise ValueError("world_state.json is invalid: " + "; ".join(errs))
            wsm.annotate_trace(out_dir / "trace.json", ws)
            if hud_on and ws.get("hud"):
                t = time.time()
                hud.apply(out_dir, self._js_frames(out_dir), ws, aux=aux)
                res.status.setdefault("timing", {})["hud"] = round(time.time() - t, 3)
            if hud_on and ws.get("minimap"):
                t = time.time()
                minimap.apply(out_dir, self._js_frames(out_dir), ws, aux=aux)
                res.status.setdefault("timing", {})["minimap"] = round(time.time() - t, 3)
            res.status["world_state"] = {"source": ws.get("source")}
            (out_dir / "status.json").write_text(json.dumps(res.status, indent=2))
        except Exception as e:  # noqa: BLE001
            import traceback

            res.ok = False
            res.status.update(ok=False, stage="world_state", error=f"{type(e).__name__}: {e}"[:2000],
                              traceback=traceback.format_exc()[-4000:])
            (out_dir / "status.json").write_text(json.dumps(res.status, indent=2))
            return res
        return None

    # ------------------------------------------------------------------ shared with dsl.py
    def node(self, code_dir: Path, out_dir: Path, mode: str, render: bool, timeout: float,
             channels: List[str], dsl_dir: Optional[Path] = None, extra: Optional[List[str]] = None):
        gl = str(config.setting("render.threejs", "gl", "auto", "PVG_THREEJS_GL"))
        workers = int(config.setting("render.threejs", "workers", 1, "PVG_THREEJS_WORKERS"))
        cmd = [_node() or "node", str(RUNNER), "--code", str(code_dir), "--out", str(out_dir), "--mode", mode,
               "--gl", gl, "--workers", str(workers), "--channels", ",".join(channels),
               "--opts", json.dumps(page_opts())] + ([] if render else ["--dry"])
        if dsl_dir is not None:
            cmd += ["--dsl", str(dsl_dir)]
        cmd += extra or []
        env = scrubbed_env()
        env["PLAYWRIGHT_BROWSERS_PATH"] = str(BROWSERS)
        env["LD_LIBRARY_PATH"] = config.EXTRA_LD + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
        try:
            p = subprocess.run(cmd, cwd=out_dir, env=env, capture_output=True, text=True, timeout=timeout)
            return p.returncode, p.stdout, p.stderr
        except subprocess.TimeoutExpired as e:
            return -9, (e.stdout or b"").decode() if isinstance(e.stdout, bytes) else (e.stdout or ""), \
                f"TIMEOUT after {timeout}s"

    @staticmethod
    def _result(out_dir: Path, rc: int, so: str, se: str, t0: float) -> RunResult:
        st = out_dir / "status.json"
        status = json.loads(st.read_text()) if st.exists() else {}
        if not status:
            status = {"ok": False, "stage": "launch", "error": se.strip().splitlines()[-1] if se.strip() else "runner failed",
                      "traceback": se[-4000:] or so[-4000:]}
        gl = str(status.get("gl") or "")
        if gl.lower().startswith("swiftshader"):
            logging.getLogger("pvg.render.threejs").warning(
                "threejs rendered with SwiftShader (CPU software WebGL): %s (out=%s)", gl, out_dir.name)
        return RunResult(ok=rc == 0 and status.get("ok", False), returncode=rc, out_dir=out_dir, status=status,
                         stdout_tail="\n".join(so.splitlines()[-40:]), stderr_tail="\n".join(se.splitlines()[-60:]),
                         elapsed=time.time() - t0)

    # ------------------------------------------------------------------ Coder preview
    supports_preview = True

    def preview(self, code_dir: Path, out_dir: Path, frames, timeout: Optional[int] = None):
        """Render only ``frames`` (shaded + label pass) of the scene in code_dir -> (RunResult, [PreviewFrame]).
        main.js: build + probe + those frames; DSL: make_spec + bake + those frames (no aux post)."""
        from ..base import PreviewFrame
        from .. import proxy_post

        code_dir, out_dir = Path(code_dir).resolve(), Path(out_dir).resolve()
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True)
        timeout = timeout or 300
        frames = sorted({int(f) for f in frames})
        kind = scene_kind(code_dir, self.entry_file)
        if kind == "dsl":
            from . import dsl

            r = dsl.run_dsl(self, code_dir, out_dir, mode="preview", render=True, timeout=timeout, frames=frames,
                            channels=["shaded", "labels"])
        else:
            t0 = time.time()
            rc, so, se = self.node(code_dir, out_dir, "preview", True, timeout, ["shaded", "labels"],
                                   extra=["--frames", ",".join(map(str, frames))])
            r = self._result(out_dir, rc, so, se, t0)
            if r.ok:
                r = self._world_state_js(code_dir, out_dir, r, True, aux=False) or r
        if not r.ok:
            return r, []
        trace = json.loads((out_dir / "trace.json").read_text())
        idx = json.loads((out_dir / "labels" / "index.json").read_text())
        w, h = idx["resolution"]
        if kind == "dsl":
            meta = json.loads((out_dir / "dsl" / "meta.json").read_text())
            instances = {k: int(v) for k, v in meta["instances"].items()}
            sem = {int(k): int(v) for k, v in meta["instance_to_semantic"].items()}
        else:
            inst = idx.get("instances") or {}
            instances = {v["name"]: int(k) for k, v in inst.items()}
            sem = {int(k): proxy_post.PVG_TO_CWM.get(v.get("semantic"), 6) for k, v in inst.items()}
        by_cam = {s["camera"]: s for s in trace["shots"]}
        out = []
        for key, cam, f, png in idx["frames"]:
            s = by_cam.get(cam) if cam else next((x for x in trace["shots"]
                                                  if x["frames"][0] <= f <= x["frames"][1]), None)
            lbl = out_dir / "labels" / f"{key}.lbl"
            inst_a = dep = None
            if lbl.exists():
                inst_a, dep = proxy_post.read_label(lbl, w, h)
            p = out_dir / png
            out.append(PreviewFrame(frame=int(f), shot=s["name"] if s else "?", shaded=p if p.exists() else None,
                                    instance=inst_a, depth=dep, instances=instances, semantic_of=sem))
        return r, out

    def trace_naming(self) -> str:
        if self.entry_file == "make_spec.py":
            return ("TRACE NAMES (CWM DSL entry): shot k of the scene's `shots` list is named `shot<k>` "
                    "(k = its integer `shot` field: shot1, shot2, …) and its camera is `cam_shot<k>`; actors and "
                    "props are the entity ids. Use exactly these names for shots / cameras in the storyboard "
                    "and in spec_test.py.")
        return ("TRACE NAMES (main.js entry): shots, cameras, actors and props keep the names the scene code "
                "gives them (pk.shot('S1', C1, …), pk.camera('C1'), pk.actor('A')).")

    def api_doc(self) -> str:
        doc = (HERE / "api.md").read_text()
        js, _, dsl = doc.partition("<!-- DSL -->")      # main.js reference | make_spec.py notes
        if self.entry_file != "make_spec.py":
            return js
        return dsl_api_doc()

    def available(self) -> bool:
        return bool(_node()) and (HERE / "node_modules" / "three").exists() and \
            (HERE / "node_modules" / "playwright").exists() and BROWSERS.exists()
