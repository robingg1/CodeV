"""Tolerance primitives shared by every check.

A check that **widens** a threshold must go through :func:`relax` instead of silently passing the new
number: the harness records (old, new, reason) and prints it in the spec report, so "this passed with a
loosened tolerance" is visible in the dailies review instead of hiding inside a rewritten spec_test.py
(see :mod:`pvgharness.checks.runner`)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List


class CheckFailed(AssertionError):
    def __init__(self, msg: str, measured=None, expected=None, tol=None):
        super().__init__(msg)
        self.measured, self.expected, self.tol = measured, expected, tol


def expect(what: str, measured: float, expected: float, tol: float) -> float:
    """Raise CheckFailed unless |measured - expected| <= tol. Returns measured."""
    measured = float(measured)
    if not abs(measured - expected) <= tol:
        raise CheckFailed(f"{what}: measured {measured:.4g}, expected {expected:.4g} ± {tol:.3g} "
                          f"(error {measured - expected:+.4g})", measured, expected, tol)
    return measured


def expect_range(what: str, measured: float, lo: float, hi: float) -> float:
    measured = float(measured)
    if not lo <= measured <= hi:
        raise CheckFailed(f"{what}: measured {measured:.4g}, expected in [{lo:.4g}, {hi:.4g}]", measured, (lo, hi))
    return measured


def fail_if(cond: bool, msg: str) -> None:
    if cond:
        raise CheckFailed(msg)


# ---------------------------------------------------------------------------- threshold relaxation
@dataclass
class Relaxation:
    """One widened threshold: ``what`` went from ``old`` to ``new`` for ``reason``, in test ``test``."""

    what: str
    old: Any
    new: Any
    reason: str
    test: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return {"what": self.what, "old": self.old, "new": self.new, "reason": self.reason, "test": self.test}

    def __str__(self) -> str:
        loc = f" ({self.test})" if self.test else ""
        return f"{self.what}: {self.old} → {self.new}{loc} — {self.reason}"


RELAXED: List[Relaxation] = []


def relax(what: str, old: Any, new: Any, reason: str, test: str = "") -> Any:
    """Record a widened threshold and return the new value.

    Never write the widened number into a check without this: an unreported relaxation is how a hard
    failure (21.5 m/s against an 8 m/s limit) turns into a silent pass in the next round."""
    RELAXED.append(Relaxation(str(what), old, new, str(reason), str(test)))
    return new


def take_relaxations() -> List[Dict[str, Any]]:
    """Drain the registry (the runner calls this per test, so each record is attributed to its test)."""
    out = [r.as_dict() for r in RELAXED]
    RELAXED.clear()
    return out


def expect_relaxed(what: str, measured: float, expected: float, tol: float, tol_relaxed: float,
                   reason: str) -> float:
    """``expect`` with a widened tolerance: records the relaxation and judges with ``tol_relaxed``."""
    if abs(float(measured) - float(expected)) <= float(tol):
        return float(measured)
    relax(what, tol, tol_relaxed, reason)
    return expect(what, measured, expected, tol_relaxed)
