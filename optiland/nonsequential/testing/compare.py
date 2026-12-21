"""Statistical comparators for NSQ results and gradients.

The pass rules are fixed constants. A failing comparison is never fixed by
loosening them.

Kramer Harrison, 2026
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.stats import chi2

if TYPE_CHECKING:
    from optiland.nonsequential.tracer import SimulationResult

#: |z| above this counts as an exceedance.
Z_EXCEED = 4.0
#: Base allowed exceedance fraction (added to 3 binomial standard errors).
EXCEED_FRACTION = 1e-3
#: Minimum pooled chi-square p-value.
CHI2_P_MIN = 1e-4
#: Maximum energy-ledger closure error (relative, float64 host totals).
LEDGER_TOL = 1e-9
#: Two bin values this close (relative) with zero variance count as equal.
_EQUAL_RTOL = 1e-12


@dataclass(frozen=True)
class DetectorComparison:
    """Per-detector comparison numbers.

    Attributes:
        name: Detector name.
        n_lit: Bins with flux > 0 in either result.
        n_exceed: Lit bins with ``|z| > 4``.
        chi2: ``sum(z**2)`` over lit bins.
        max_abs_z: Largest ``|z|`` over lit bins (0 if none).
        n_zero_variance_mismatch: Lit bins with zero combined variance whose
            values differ (each is a failure).
    """

    name: str
    n_lit: int
    n_exceed: int
    chi2: float
    max_abs_z: float
    n_zero_variance_mismatch: int


@dataclass(frozen=True)
class GradientComparison:
    """One gradient parameter's analytic-vs-finite-difference comparison.

    Attributes:
        name: ``"<scene>.<param>"`` or the parameter name.
        analytic: Mean analytic gradient over the batches.
        analytic_se: Its standard error.
        finite_difference: Mean CRN finite-difference gradient.
        finite_difference_se: Its standard error.
        z: ``(analytic - fd) / sqrt(se_a**2 + se_fd**2)``.
    """

    name: str
    analytic: float
    analytic_se: float
    finite_difference: float
    finite_difference_se: float
    z: float


@dataclass(frozen=True)
class ComparisonReport:
    """Outcome of :func:`compare_results` or :func:`compare_gradients`.

    Attributes:
        passed: True only if every rule below holds.
        n_lit: Pooled lit bins (or compared parameters for gradients).
        n_exceed: Pooled count with ``|z| > 4``.
        exceed_fraction: ``n_exceed / n_lit``.
        exceed_limit: ``1e-3 + 3 * sqrt(1e-3 * (1 - 1e-3) / n_lit)``.
        chi2: Pooled ``sum(z**2)``.
        chi2_p: ``chi2.sf(chi2, n_lit)``.
        ledger_errors: ``flux_conservation_error`` of each compared result.
        detectors: Per-detector numbers (forward comparisons).
        parameters: Per-parameter numbers (gradient comparisons).
        failures: Human-readable reasons, empty when ``passed``.
    """

    passed: bool
    n_lit: int
    n_exceed: int
    exceed_fraction: float
    exceed_limit: float
    chi2: float
    chi2_p: float
    ledger_errors: tuple[float, ...]
    detectors: tuple[DetectorComparison, ...] = ()
    parameters: tuple[GradientComparison, ...] = ()
    failures: tuple[str, ...] = ()


def _exceed_limit(n: int) -> float:
    if n <= 0:
        return EXCEED_FRACTION
    return EXCEED_FRACTION + 3.0 * float(
        np.sqrt(EXCEED_FRACTION * (1.0 - EXCEED_FRACTION) / n)
    )


def _zscores(
    a: np.ndarray, var_a: np.ndarray, b: np.ndarray, var_b: np.ndarray
) -> tuple[np.ndarray, int]:
    """z over lit bins; returns ``(z, n_zero_variance_mismatch)``."""
    lit = (a > 0.0) | (b > 0.0)
    a, b = a[lit], b[lit]
    var = var_a[lit] + var_b[lit]
    diff = a - b
    z = np.zeros_like(diff)
    pos = var > 0.0
    z[pos] = diff[pos] / np.sqrt(var[pos])
    equal = np.abs(diff) <= _EQUAL_RTOL * np.maximum(np.abs(a), np.abs(b))
    bad = ~pos & ~equal
    z[bad] = np.inf
    return z, int(bad.sum())


def _finish(
    z_all: np.ndarray,
    ledger: tuple[float, ...],
    detectors: tuple[DetectorComparison, ...],
    parameters: tuple[GradientComparison, ...],
    failures: list[str],
) -> ComparisonReport:
    n = int(z_all.size)
    n_exceed = int((np.abs(z_all) > Z_EXCEED).sum())
    frac = n_exceed / n if n else 0.0
    limit = _exceed_limit(n)
    chi_sq = float(np.sum(z_all**2))
    p = float(chi2.sf(chi_sq, n)) if n else 1.0
    if frac > limit:
        failures.append(f"fraction |z|>{Z_EXCEED:g} is {frac:.3g} > {limit:.3g}")
    if p < CHI2_P_MIN:
        failures.append(f"pooled chi-square p={p:.3g} < {CHI2_P_MIN:g}")
    for i, err in enumerate(ledger):
        if not err <= LEDGER_TOL:
            failures.append(f"ledger error of result {i} is {err:.3g} > {LEDGER_TOL:g}")
    return ComparisonReport(
        passed=not failures,
        n_lit=n,
        n_exceed=n_exceed,
        exceed_fraction=frac,
        exceed_limit=limit,
        chi2=chi_sq,
        chi2_p=p,
        ledger_errors=ledger,
        detectors=detectors,
        parameters=parameters,
        failures=tuple(failures),
    )


def compare_results(ref: SimulationResult, test: SimulationResult) -> ComparisonReport:
    """Compare two traces of the same scene bin by bin.

    For every detector present in both results with variance data, the lit
    bins (flux > 0 in either result) give
    ``z = (a - b) / sqrt(var_a + var_b)``. A bin with zero combined variance
    and equal values has ``z = 0``; unequal values fail the comparison.

    The comparison passes only if all of these hold:

    * the pooled fraction of lit bins with ``|z| > 4`` is at most
      ``1e-3 + 3 * sqrt(1e-3 * (1 - 1e-3) / n_lit)``;
    * the pooled chi-square ``sum(z**2)`` with ``n_lit`` degrees of freedom
      has p-value ``>= 1e-4``;
    * each result's ``flux_conservation_error`` is ``<= 1e-9``.

    These thresholds are module constants and must not be loosened.

    Args:
        ref: Reference result.
        test: Result under test.

    Returns:
        The :class:`ComparisonReport`.
    """
    zs: list[np.ndarray] = []
    details: list[DetectorComparison] = []
    failures: list[str] = []
    for name, rd in ref.detectors.items():
        td = test.detectors.get(name)
        if td is None:
            failures.append(f"detector {name!r} missing from the test result")
            continue
        if rd.variance is None or td.variance is None:
            continue
        z, n_bad = _zscores(
            np.asarray(rd.flux, dtype=np.float64).ravel(),
            np.asarray(rd.variance).ravel(),
            np.asarray(td.flux, dtype=np.float64).ravel(),
            np.asarray(td.variance).ravel(),
        )
        zs.append(z)
        details.append(
            DetectorComparison(
                name=name,
                n_lit=int(z.size),
                n_exceed=int((np.abs(z) > Z_EXCEED).sum()),
                chi2=float(np.sum(z**2)),
                max_abs_z=float(np.max(np.abs(z))) if z.size else 0.0,
                n_zero_variance_mismatch=n_bad,
            )
        )
        if n_bad:
            failures.append(f"detector {name!r}: {n_bad} zero-variance mismatches")
    z_all = np.concatenate(zs) if zs else np.zeros(0)
    ledger = (
        float(ref.flux_conservation_error),
        float(test.flux_conservation_error),
    )
    return _finish(z_all, ledger, tuple(details), (), failures)


def gradient_report(
    comparisons: list[GradientComparison], ledger: tuple[float, ...]
) -> ComparisonReport:
    """Apply the pass rules to per-parameter gradient z-scores.

    Args:
        comparisons: One entry per parameter.
        ledger: Ledger errors of the traces behind the gradients.

    Returns:
        The :class:`ComparisonReport` (``parameters`` filled in).
    """
    z = np.array([c.z for c in comparisons], dtype=np.float64)
    return _finish(z, ledger, (), tuple(comparisons), [])
