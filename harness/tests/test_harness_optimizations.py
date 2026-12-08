"""Unit tests for the harness speed & quality optimizations (CodeV-Harness)."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import numpy as np


def test_s1_spec_precheck_runs_in_spec_background_thread(tmp_path, monkeypatch):
    from pvgharness import production
    from pvgharness.agents.workspace import Production

    monkeypatch.setenv("PVG_ASSIST_PRECHECK", "1")
    prod = Production.create("walk 3 m", tmp_path / "run")
    prod.storyboard.write_text("# Storyboard\n")
    prod.storyboard_version = 1
    prod.ir_path.parent.mkdir(parents=True, exist_ok=True)
    prod.ir_path.write_text("{}")

    events = []
    gate = threading.Event()

    class FakeVerifier:
        def write_spec(self, reason=""):
            events.append(("write_spec", reason))
            gate.wait(2.0)
            prod.spec.write_text("def test_scene_ok(tr):\n    return 1\n")
            prod.spec_version = prod.storyboard_version

    P = object.__new__(production.PVGProduction)
    P.prod = prod
    P.grounder_on = False
    P.deliver_only = False
    P.spec_parallel = True
    P._spec_thread = None
    P._spec_error = None
    P._spec_includes_precheck = False
    P.verifier = FakeVerifier()
    P.renderer = None

    import pvgharness.ir.precheck as pc

    monkeypatch.setattr(pc, "run", lambda p, r: events.append(("precheck", p.spec.exists())) or {
        "stage": "done", "ok": True, "spec": {"passed": 1, "total": 1}, "plan_conflicts": [], "coder_owned": []})

    out1 = P._spec(None)
    assert "parallel" in out1.content
    assert P._spec_includes_precheck is True

    t0 = time.monotonic()
    out2 = P._spec_precheck(None)
    assert time.monotonic() - t0 < 0.5
    assert "parallel" in out2.content
    assert P._spec_thread is not None and P._spec_thread.is_alive()

    gate.set()
    P._join_spec()
    assert [e[0] for e in events] == ["write_spec", "precheck"]
    assert events[1][1] is True


def test_s3_bake_cache_roundtrip_and_invalidation(tmp_path):
    from pvgharness.render.threejs import dsl

    code = tmp_path / "code"
    code.mkdir()
    (code / "make_spec.py").write_text("x = 1\n")
    out1, out2 = tmp_path / "out1", tmp_path / "out2"
    out1.mkdir()
    out2.mkdir()
    (out1 / "trace.json").write_text(json.dumps({"shots": [{"name": "s1"}], "meta": {}}))
    (out1 / "scene.json").write_text("{}")
    (out1 / "dsl").mkdir()
    (out1 / "dsl" / "meta.json").write_text('{"nframes": 10}')

    key1 = dsl._bake_cache_key(code, Path("/usr/bin/python3"), {})
    dsl._store_bake_cache(key1, out1, {"shots": [{"name": "s1"}], "warnings": []})

    hit = dsl._restore_bake_cache(key1, out2, need_dsl=True)
    assert hit is not None and hit["shots"] == [{"name": "s1"}]
    assert (out2 / "trace.json").is_file() and (out2 / "dsl" / "meta.json").is_file()

    (code / "make_spec.py").write_text("x = 2\n")
    key2 = dsl._bake_cache_key(code, Path("/usr/bin/python3"), {})
    assert key2 != key1
    assert dsl._restore_bake_cache(key2, tmp_path / "out3", need_dsl=True) is None


def test_s4_workspace_read_slice_softcap_cache_and_edit_batch(tmp_path):
    from pvgharness.agents.workspace import WorkspaceTools

    (tmp_path / "shot_code").mkdir()
    f = tmp_path / "shot_code" / "make_spec.py"
    f.write_text("line1 = 1\nline2 = 2\nline3 = 3\nline4 = 4\n")
    big = tmp_path / "shot_code" / "big.json"
    big.write_text("x" * 130_000)

    ws = WorkspaceTools(tmp_path, writable=["shot_code/*"], read_cache=True)
    assert any(t.__name__ == "edit_batch" for t in ws.tools())

    big_out = ws.read_file("shot_code/big.json")
    assert "too large for one full read" in big_out and "offset=" in big_out

    miss = ws.read_file("shot_code/nope.py")
    assert miss.startswith("ERROR:") and "Available files:" in miss and "make_spec.py" in miss

    first = ws.read_file("shot_code/make_spec.py")
    assert "line1 = 1" in first
    second = ws.read_file("shot_code/make_spec.py")
    assert "unchanged since your last read" in second

    sl = ws.read_file("shot_code/make_spec.py", offset=2, limit=2)
    assert "[shot_code/make_spec.py lines 2-3 of 4]" in sl and "line2 = 2\nline3 = 3" in sl

    bad = ws.edit_batch("shot_code/make_spec.py", [
        {"old": "line1 = 1", "new": "line1 = 10"},
        {"old": "does_not_exist", "new": "nope"},
    ])
    assert bad.startswith("ERROR: edit[1]")
    assert f.read_text().startswith("line1 = 1\n")

    ok = ws.edit_batch("shot_code/make_spec.py", [
        {"old": "line1 = 1", "new": "line1 = 10"},
        {"old": "line3 = 3", "new": "line3 = 30"},
    ])
    assert ok == "edited shot_code/make_spec.py (2 edits applied)"
    reread = ws.read_file("shot_code/make_spec.py")
    assert "line1 = 10" in reread and "line3 = 30" in reread


def test_s6_agent_gate_defaults_director_under_v2(monkeypatch):
    from pvgharness.intent.request import agent_gate

    monkeypatch.delenv("PVG_GROUNDER_AGENT_GATE", raising=False)
    monkeypatch.setenv("PVG_MOTION_PRIOR_V2", "0")
    assert agent_gate() == "always"
    monkeypatch.setenv("PVG_MOTION_PRIOR_V2", "1")
    assert agent_gate() == "director"


def test_q1_visual_approval_overrides_grounding_bookkeeping_holds_in_v2(tmp_path, monkeypatch):
    from pvgharness import production
    from pvgharness.agents.workspace import Production
    import pvgharness.intent.ground as gmod

    monkeypatch.setenv("PVG_MOTION_PRIOR_V2", "1")
    monkeypatch.delenv("PVG_GROUNDER_HOLD_MODE", raising=False)
    prod = Production.create("test", tmp_path / "run")
    prod.ref_grounder_enabled = True
    prod.approved = True

    P = object.__new__(production.PVGProduction)
    P.prod = prod
    P.dailies = None
    P.grounder_on = True
    P.last_review = {"approved": True, "visual_approved": True, "visual": "fresh"}
    P.hold_reasons = []
    P.overridden_holds = []

    monkeypatch.setattr(gmod, "hold_reasons", lambda p, ir_report=None: [
        "grounding_open:K1", "intent_coverage:I_shots:unplannable", "grounding_gate:gi_I_seq:fail"
    ])
    P._hold_open_items()
    assert prod.approved is True
    assert P.hold_reasons == []
    assert len(P.overridden_holds) == 3

    P.last_review = {"approved": False, "visual_approved": False, "visual": "fresh"}
    prod.approved = False
    P._hold_open_items()
    assert prod.approved is False
    assert len(P.hold_reasons) == 3


def test_q2_fix_leg_repairs_twisted_hip_and_negative_knee():
    from proxy_scene import rig
    from pvgharness.render.scene_dsl.pvgdsl import elbow

    pose_twisted = {
        "r_hip": [-129.1, 51.8, 35.5],
        "r_knee": [0.0, 161.2, 0.0],
        "l_hip": [9.8, -114.6, 0.0],
        "l_knee": [0.0, 129.8, 0.0],
    }
    J0 = rig.fk(1.75, [0, 0, 0], -41.5, pose_twisted, plant=True)
    f0 = elbow.knee_flexion(J0, "r")
    assert f0 is not None and f0 < -10.0

    fixed, ang = elbow.fix_leg(1.75, [0, 0, 0], -41.5, pose_twisted, "r", plant=True)
    assert ang is not None
    J1 = rig.fk(1.75, [0, 0, 0], -41.5, fixed, plant=True)
    f1 = elbow.knee_flexion(J1, "r")
    assert f1 is None or f1 >= -10.0
    err = float(np.linalg.norm(np.asarray(J1["r_ankle"][0]) - np.asarray(J0["r_ankle"][0])))
    assert err <= elbow.MAX_WRIST_ERR + 1e-3

    pose_neg = {"l_hip": [0.0, -20.0, 0.0], "l_knee": [0.0, -45.0, 0.0]}
    fixed2, ang2 = elbow.fix_leg(1.75, [0, 0, 0], 0.0, pose_neg, "l", plant=True)
    assert ang2 is not None
    f2 = elbow.knee_flexion(rig.fk(1.75, [0, 0, 0], 0.0, fixed2, plant=True), "l")
    assert f2 is None or f2 >= -10.0

    scene = {"entities": [{"id": "A1", "category": "person", "height": 1.75,
                           "track": [{"t": 0.0, "pos": [0, 0, 0], "yaw": 0.0, "pose": dict(pose_neg)}]}]}
    rep = elbow.repair_scene(scene)
    assert "A1" in rep and "l_knee" in rep["A1"]["0.0000"]


def test_q3_ir_enabled_prefers_l0_clean_best_take(tmp_path):
    from pvgharness.agents.artist import Dailies
    from pvgharness.agents.workspace import Production
    from pvgharness.production import PVGProduction

    prod = Production.create("x", tmp_path / "run")
    prod.ir_enabled = True
    prod.spec.write_text("def test_scene_ok(tr):\n    return 1\n")

    def mk_take(rnd):
        d = prod.root / "04_dailies" / f"r{rnd}"
        d.mkdir(parents=True)
        (d / "video.mp4").write_bytes(b"mp4")
        (d / "trace.json").write_text(json.dumps({"meta": {"fps": 24}, "actors": {}, "cameras": {}, "shots": []}))
        return Dailies(ok=True, out_dir=str(d), trace=str(d / "trace.json"), reel=str(d / "video.mp4"))

    d1, d2 = mk_take(1), mk_take(2)
    r1 = {"approved": False, "visual_approved": False, "spec": {"passed": 2, "total": 3, "l0_passed": True},
          "spec_text": "r1", "issues": []}
    r2 = {"approved": False, "visual_approved": False, "spec": {"passed": 2, "total": 3, "l0_passed": False},
          "spec_text": "r2", "issues": []}

    P = object.__new__(PVGProduction)
    P.prod, P._spec_thread, P._spec_error = prod, None, None
    P.paused = None
    P.hold_reasons = []
    P.overridden_holds = []
    P.dailies, P.last_review = d2, r2
    P.takes = [(PVGProduction.take_score(r1), d1, r1), (PVGProduction.take_score(r2), d2, r2)]
    P.rescore = lambda d, rv: (PVGProduction.take_score(rv), rv)
    P._deliver(None)
    assert prod.result["from_round"] == 1


def test_coder_flash_default_off_and_aliases(monkeypatch):
    from pvgharness import assist, config

    config.file_config.cache_clear()
    for k in ("PVG_ASSIST", "PVG_ASSIST_CODER_FLASH", "PVG_ASSIST_CODER_SPEED", "PVG_ASSIST_SMALL_STEPS"):
        monkeypatch.delenv(k, raising=False)
    assert assist.enabled("coder-flash") is False
    assert assist.enabled("small_steps") is False
    monkeypatch.setenv("PVG_ASSIST_CODER_FLASH", "1")
    assert assist.enabled("coder-flash") is True
    assert assist.enabled("coder_flash") is True
    assert assist.enabled("small_steps") is True


def test_body_followup_enforces_step_budget_timeout_and_per_run_cap(tmp_path, monkeypatch):
    from pvgharness.agents import body_inspector, coder as coder_mod
    from pvgharness.agents.workspace import Production

    prod = Production.create("kick", tmp_path / "run")
    prod.round = 1
    calls = []

    class FakeLLM:
        def run_agent(self, system, task, tools, session=None, max_steps=60, timeout=None, images=None):
            calls.append({"max_steps": max_steps, "timeout": timeout, "budget": c.budget,
                          "preview_budget": c.preview_budget, "task": task})
            return "patched"

    class FakeRenderer:
        entry_file = "make_spec.py"
        language = "python"
        supports_preview = True

        def api_doc(self):
            return ""

    monkeypatch.setattr(body_inspector, "applies", lambda p: True)
    c = coder_mod.Coder(FakeLLM(), prod, FakeRenderer())
    c.dry_runs = 2
    c.previews = 1
    c.budget = 12
    c._inspect = lambda tag: {"ok": False, "text": "FIX BEFORE RENDER", "image": "m.png",
                              "findings": [{"actor": "A1", "t": 1.0, "problem": "bad", "fix": "fix", "severity": "fix"}]}

    out1 = c._body_followup({}, [], timeout=1800)
    assert out1 == "patched" and len(calls) == 1
    assert calls[0]["max_steps"] == 15
    assert calls[0]["timeout"] == 300.0
    assert calls[0]["budget"] == 4
    assert calls[0]["preview_budget"] == 1
    assert c.budget == 12 and c.preview_budget == 4

    prod.round = 2
    out2 = c._body_followup({}, [], timeout=1800)
    assert out2 == "" and len(calls) == 1
