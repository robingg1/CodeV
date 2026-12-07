"""Opt-in compilation, actual-trace gate and labeled unverified raster override."""
from __future__ import annotations

import json
import time
import uuid
from pathlib import Path

from ..checks import Trace
from ..checks.base import take_relaxations
from ..checks.runner import _fmt
from ..render.base import RunResult
from .compiler import compile_ir, contract_check, plan_check
from .model import ControlIR, digest


class FrozenSourceChanged(ValueError):
    pass


def _write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False))


def _builtin_report(prod, trace):
    # Execute the trusted builtin list independently: a same-named user spec cannot suppress it.
    results = []
    for test in prod.builtin_tests():
        try:
            detail = test(trace)
            status = "pass"
        except AssertionError as exc:
            status, detail = "fail", str(exc)
        except Exception as exc:
            status, detail = "error", f"{type(exc).__name__}: {exc}"
        results.append({"name": test.__name__, "status": status, "detail": _fmt(detail),
                        "relaxations": take_relaxations()})
    return {"results": results, "passed": sum(r["status"] == "pass" for r in results),
            "failed": sum(r["status"] == "fail" for r in results),
            "errors": sum(r["status"] == "error" for r in results),
            "total": len(results), "all_passed": all(r["status"] == "pass" for r in results)}


def _code_files(code_dir: Path) -> dict:
    return {f.relative_to(code_dir).as_posix(): f.read_text(errors="replace") for f in sorted(code_dir.rglob("*"))
            if f.is_file() and "__pycache__" not in f.parts and not f.name.startswith(".")}


def prepare_ir(renderer, code_dir, out_dir, *, prod=None, allow_unverified=False, timeout=None, ir_path=None):
    """Return (probe result, frozen source folder, report); never rasterize here.

    ir_path=None (IR-only mode): the IR is code_dir/control_ir.json and its lowering IS the scene code.
    ir_path given (production mode, v2): the IR is the plan, code_dir is the Coder's scene code; the gate
    probes and freezes the Coder's code and checks its actual trace against the plan.
    """
    started = time.time()
    code_dir, out_dir = Path(code_dir).resolve(), Path(out_dir).resolve()
    transaction = out_dir.parent / f".{out_dir.name}.ir-{uuid.uuid4().hex[:12]}"
    transaction.mkdir(parents=True)
    compiled = transaction / "compiled"
    report = {"enabled": True, "override_requested": bool(allow_unverified), "override_used": False,
              "unverified": False, "approved": False, "release_gate": False,
              "source": "coder_code" if ir_path else "ir_lowering",
              "ir_path": str(Path(ir_path).resolve() if ir_path else code_dir / "control_ir.json"),
              "transaction": str(transaction), "timing": {}}

    def failed(stage, error):
        report.update(stage=stage, error=error)
        report["timing"]["total_s"] = time.time() - started
        _write(transaction / "ir_report.json", report)
        return RunResult(False, 1, transaction, {"stage": stage, "error": error, "ir": report},
                         elapsed=time.time() - started), compiled, report

    try:
        ir = ControlIR.load(report["ir_path"])
        report["plan_report"] = plan_check(ir)
        t = time.time()
        # [checks].plan_gate = advise: a failing plan row is evidence, decided after the probe (below). compile_ir
        # used to raise HARD_CONFLICT on it first, so the advise path was never reached and every non-last
        # round of a plan with one failing hard row rendered nothing (d9 r1 in four batches, 2026-10-31..11-01).
        # Only a plan that does not resolve (IR_L0_PREFIXES) still stops the compile.
        compile_unverified = allow_unverified
        if not allow_unverified and not report["plan_report"]["release_gate"]:
            from ..checks.authority import ir_l0_failures, plan_gate_advises

            compile_unverified = plan_gate_advises() and not ir_l0_failures({"plan_report": report["plan_report"]})
        manifest = compile_ir(ir, compiled, allow_unverified=compile_unverified)
        report["timing"]["compile_s"] = time.time() - t
        report["manifest"] = {k: v for k, v in manifest.items() if k != "lowered_files"}
        if ir_path:
            # Freeze the Coder's code: the hash covers every source file the renderer will execute.
            files = _code_files(code_dir)
            report["manifest"].update(files=list(files), compiled_hash=digest(files), frozen_dir=str(code_dir))
            source = code_dir
        else:
            report["manifest"]["frozen_dir"] = str(compiled)
            source = compiled
        if hasattr(renderer, "entry_override"):
            renderer.entry_override = ir.entry
        probe = renderer.run(source, transaction / "probe", mode="final", render=False, timeout=timeout)
        report["timing"]["probe_s"] = probe.elapsed
        if not probe.ok:
            return failed("ir_probe", probe.error_report)
        # The frozen reference is the probe's bytes as written, captured BEFORE any check runs: checks may
        # cache derived fields on the Trace dict (e.g. static bboxes), which a re-build never contains.
        raw_trace = json.loads((transaction / "probe" / "trace.json").read_text())
        tr = Trace(transaction / "probe" / "trace.json")
        t = time.time()
        report["contract_report"] = contract_check(ir, tr, manifest["aliases"])
        if prod is None:
            from ..agents.workspace import Production
            prod = Production(root=transaction, prompt="", duration_sec=ir.world_duration)
        report["builtin_report"] = _builtin_report(prod, tr)
        report["timing"]["check_s"] = time.time() - t
        # Raster is blocked only by what the plan owns (static plan check + contract on the actual trace),
        # and so is release_gate: builtin failures are already issues of their own (auto-issues in the review,
        # owner coder or verifier), and letting them also trip the IR gate added a second, unactionable
        # "IR pre-raster gate not verified" issue to every round — 7/9 cases of paper_benchmark_v1_user, all of
        # them already carrying the failing test itself. They still keep the take unapproved (production.rescore).
        plan_ok = bool(manifest["plan_report"]["release_gate"] and report["contract_report"]["release_gate"])
        from ..checks.authority import ir_l0_failures, plan_gate_advises

        if not plan_ok and not allow_unverified and plan_gate_advises() and not ir_l0_failures(
                {"plan_report": manifest["plan_report"], "contract_report": report["contract_report"]}):
            allow_unverified = True     # [checks].plan_gate = "advise": plan geometry is evidence, the take renders
            report["plan_gate"] = "advise"
        report.update(release_gate=bool(plan_ok), raster_gate=plan_ok,
                      override_used=bool(not plan_ok and allow_unverified),
                      unverified=bool(not plan_ok and allow_unverified))
        builtin_ok = bool(report["builtin_report"]["all_passed"])
        report["manifest"]["pre_raster_gate"] = ("passed" if builtin_ok else "builtin_failed" if plan_ok
                                                 else "unverified" if allow_unverified else "blocked")
        _write((compiled if compiled.exists() else transaction) / "ir_manifest.json", report["manifest"])
        # Preserve the actual evaluated trace outside the renderer's replaceable output directory.
        _write(transaction / "expected_trace.json", raw_trace)
        report["trace_hash"] = digest(raw_trace)
        report["timing"]["total_s"] = time.time() - started
        _write(transaction / "ir_report.json", report)
        report["builtin_failures"] = [f"{r['name']}: {r['status']} {r['detail']}"
                                      for r in report["builtin_report"]["results"] if r["status"] != "pass"]
        _write(transaction / "ir_report.json", report)
        if not plan_ok and not allow_unverified:
            failures = [f"{r['id']}: {r['verdict']} {r.get('message', '')}"
                        for r in report["contract_report"]["constraint_results"] if r["verdict"] != "pass"]
            if not manifest["plan_report"]["release_gate"]:
                failures.insert(0, "static plan check blocked")
            return failed("ir_gate", "Pre-raster gate blocked: " + "; ".join(failures + report["builtin_failures"]))
        probe.status["ir"] = report
        return probe, source, report
    except (ValueError, KeyError, OSError) as exc:
        return failed("ir_compile", f"{type(exc).__name__}: {exc}")


def render_ir(renderer, code_dir, out_dir, *, prod=None, mode="final", allow_unverified=False, timeout=None,
              ir_path=None):
    probe, compiled, report = prepare_ir(renderer, code_dir, out_dir, prod=prod, ir_path=ir_path,
                                         allow_unverified=allow_unverified, timeout=timeout)
    if not probe.ok:
        return probe
    if not hasattr(renderer, "node"):
        return RunResult(False, 1, Path(out_dir), {"stage": "ir_backend", "ir": report,
                         "error": "IR raster gate currently supports the threejs backend only"})
    node = renderer.node
    expected = str(Path(report["transaction"]) / "expected_trace.json")

    def guarded_node(*args, **kwargs):
        files = _code_files(compiled) if ir_path else \
            {name: (compiled / name).read_text() for name in report["manifest"]["files"]}
        if digest(files) != report["manifest"]["compiled_hash"]:
            raise FrozenSourceChanged("compiled source changed after pre-raster gate")
        kwargs["extra"] = list(kwargs.get("extra") or []) + ["--expected-trace", expected]
        return node(*args, **kwargs)

    renderer.node = guarded_node
    try:
        result = renderer.run(compiled, Path(out_dir), mode=mode, render=True, timeout=timeout)
    except FrozenSourceChanged as exc:
        # Blocked before any frame: a take never crashes the production, it fails the gate.
        report.update(release_gate=False, stage="ir_freeze", error=str(exc))
        _write(Path(report["transaction"]) / "ir_report.json", report)
        return RunResult(False, 1, Path(out_dir), {"stage": "ir_freeze", "error": str(exc), "ir": report},
                         elapsed=report["timing"]["total_s"])
    finally:
        renderer.node = node
    report["timing"]["raster_s"] = result.elapsed
    report["timing"]["total_s"] += result.elapsed
    result.elapsed = report["timing"]["total_s"]
    result.status["ir"] = report
    trace_path = Path(out_dir) / "trace.json"
    # Re-check the actually delivered trace: probe gate + frozen guard are not the same artifact
    # as what lands in the delivery folder, and a green plan_report never releases a take.
    unverified_ok = allow_unverified or report.get("plan_gate") == "advise"     # plan geometry: delivered, unverified
    if trace_path.exists():
        ir = ControlIR.load(report["ir_path"])
        report["post_raster_report"] = contract_check(ir, Trace(trace_path), report["manifest"]["aliases"])
        if not report["post_raster_report"]["release_gate"]:
            failures = [f"{r['id']}: {r['verdict']} {r.get('message', '')}"
                        for r in report["post_raster_report"]["constraint_results"] if r["verdict"] != "pass"]
            report["post_raster_failures"] = failures
            report.update(release_gate=False, unverified=bool(unverified_ok), override_used=bool(unverified_ok))
            message = "Post-raster IR gate blocked on the delivered trace: " + "; ".join(failures)
            if unverified_ok:
                # Delivered, but explicitly unverified: it never counts as a passing take.
                report["post_raster_error"] = message
            else:
                result.ok, result.returncode = False, 1
                result.status.update(stage="ir_post_raster", error=message)
    if trace_path.exists():
        trace = json.loads(trace_path.read_text())
        trace["meta"]["ir"] = {"revision": report["manifest"]["ir_revision"],
                               "compiled_hash": report["manifest"]["compiled_hash"],
                               "release_gate": report["release_gate"], "unverified": report["unverified"],
                               "override_used": report["override_used"]}
        _write(trace_path, trace)
    _write(Path(out_dir) / "ir_report.json", report)
    _write(Path(out_dir) / "status.json", result.status)
    return result
