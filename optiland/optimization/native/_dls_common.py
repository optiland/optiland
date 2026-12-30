"""Shared constants and helpers of the native damped-least-squares solver.

Private to :mod:`optiland.optimization.native.least_squares`, which re-exports
every name defined here. The native DLS works on NumPy arrays by design (inputs
are converted with ``be.to_numpy``), so these modules import NumPy directly.

Kramer Harrison, 2026
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

import optiland.backend as be
from optiland.optimization.failure import failing_rows

if TYPE_CHECKING:
    from optiland.optimization.evaluators.base import Evaluator

#: Accepted values of ``jacobian_update``.
JACOBIAN_UPDATES: tuple[str, ...] = ("auto", "exact", "broyden")

# Broyden gate of "auto": gain ratio and consecutive-update limit.
BROYDEN_MIN_RHO = 0.75
BROYDEN_MAX_CONSECUTIVE = 2

# Gain ratio above which a small merit decrease counts as converged (SciPy).
FTOL_MIN_RHO = 0.25

# Gain ratio below which a trial that raised the violation gets a correction.
CORRECTION_MAX_RHO = 0.75

# Restoration: steps per attempt, attempts per run, and backtracking fractions.
MAX_RESTORATION_STEPS = 8
MAX_RESTORATIONS = 3
RESTORATION_FRACTIONS = (1.0, 0.5, 0.25, 0.125)

STATUS_MESSAGES = {
    -5: "The hard constraints could not be satisfied.",
    -3: "The trust region collapsed: no step reduces the merit.",
    -4: "Stopped by a stopping criterion.",
    -2: "Stopped by the callback.",
    0: "The maximum number of residual evaluations is exceeded.",
    1: "`gtol` termination condition is satisfied.",
    2: "`ftol` termination condition is satisfied.",
    3: "`xtol` termination condition is satisfied.",
    4: "Both `ftol` and `xtol` termination conditions are satisfied.",
}


def _np(value: Any) -> np.ndarray:
    """Return ``value`` as a float NumPy array on any backend."""
    return np.asarray(be.to_numpy(value), dtype=float)


def _use_broyden(mode: str, rho: float, consecutive: int) -> bool:
    """Whether the next Jacobian is a rank-one update (the gate of ``mode``)."""
    return mode == "broyden" or (
        mode == "auto"
        and rho >= BROYDEN_MIN_RHO
        and consecutive < BROYDEN_MAX_CONSECUTIVE
    )


def _scaled_gradient(J: np.ndarray, r: np.ndarray, g: np.ndarray) -> float:
    """MINPACK ``gtol`` measure: the largest cosine between ``r`` and a column."""
    rnorm = float(np.linalg.norm(r))
    if rnorm == 0.0:
        return 0.0
    norms = np.linalg.norm(J, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        cos = np.where(norms > 0, np.abs(g) / (norms * rnorm), 0.0)
    return float(np.max(cos)) if cos.size else 0.0


class _Counter:
    """Residual/Jacobian calls with evaluation counts.

    Uses the evaluator's own ``nfev``/``njev`` when it keeps them (finite
    differences count every column); otherwise counts one evaluation per
    residual call and ``n`` per Jacobian, matching forward differences.
    Constraint rows share those evaluations and are not counted again.
    """

    def __init__(self, evaluator: Evaluator) -> None:
        self.evaluator = evaluator
        self._own = hasattr(evaluator, "nfev") and hasattr(evaluator, "njev")
        self._start = (evaluator.nfev, evaluator.njev) if self._own else (0, 0)
        self._nfev = 0
        self._njev = 0
        self._failed_start = getattr(evaluator, "n_failed", None)
        self._n_failed = 0
        self.n_constraints = int(getattr(evaluator, "n_constraints", 0))
        self._problem = getattr(evaluator, "problem", None)
        spans = getattr(self._problem, "block_spans", list)()
        self._spans = spans
        self._block_rows = (
            np.concatenate([np.arange(a, b) for a, b, _ in spans])
            if spans
            else np.zeros(0, dtype=int)
        )
        self.dropped = 0

    def _only_block_rows(self, rows: np.ndarray) -> bool:
        return rows.size > 0 and bool(np.isin(rows, self._block_rows).all())

    def failed_rows(
        self, r: np.ndarray, s: np.ndarray, previous: np.ndarray | None
    ) -> np.ndarray | None:
        """Block rows that failed in every rejected trial so far.

        Args:
            r: Residuals of the rejected trial.
            s: Constraint rows of the rejected trial.
            previous: The result for the earlier trials, None at the first.

        Returns:
            The rows. Empty once a trial rules them out: a finite trial, or a
            failure that reaches other rows, which dropping cannot cure.
        """
        rows = failing_rows(np.concatenate([r, s]))
        if not self._only_block_rows(rows):
            return np.zeros(0, dtype=int)
        return rows if previous is None else np.intersect1d(previous, rows)

    def drop_rows(self, rows: np.ndarray) -> int:
        """Drop ``rows`` if all are block rows; return how many were dropped."""
        if not self._only_block_rows(rows):
            return 0
        dropped = self._problem.drop_block_rows(rows)
        self.dropped += dropped
        return dropped

    def drop_summary(self) -> str:
        """One message with the counts of dropped rows, block by block."""
        counts = ", ".join(
            f"{block.dropped_rows.size} of {b - a} rows of {type(block).__name__}"
            for a, b, block in self._spans
            if block.dropped_rows.size
        )
        return f"Rays failed; dropped from the merit for this run: {counts}."

    def constraint_rows(self) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """Equality mask, tolerances and labels of the constraint rows."""
        if not self.n_constraints:
            return np.zeros(0, dtype=bool), np.zeros(0), []
        return self.evaluator.constraint_rows()

    def constraints(self, x: np.ndarray) -> np.ndarray:
        if not self.n_constraints:
            return np.zeros(0)
        return _np(self.evaluator.constraints(x)).reshape(-1)

    def constraint_jacobian(self, x: np.ndarray) -> np.ndarray:
        n = int(self.evaluator.n_vars)
        if not self.n_constraints:
            return np.zeros((0, n))
        A = _np(self.evaluator.constraint_jacobian(x)).reshape(self.n_constraints, n)
        return np.where(np.isfinite(A), A, 0.0)

    @property
    def nfev(self) -> int:
        if self._own:
            return self.evaluator.nfev - self._start[0]
        return self._nfev

    @property
    def njev(self) -> int:
        if self._own:
            return self.evaluator.njev - self._start[1]
        return self._njev

    @property
    def n_failed(self) -> int:
        """Failed evaluations of the run.

        For an evaluator without ``n_failed``, only residual calls with a
        non-finite row are counted, not constraint rows or Jacobian columns.
        """
        if self._failed_start is None:
            return self._n_failed
        return self.evaluator.n_failed - self._failed_start

    def residuals(self, x: np.ndarray) -> np.ndarray:
        self._nfev += 1
        r = _np(self.evaluator.residuals(x)).reshape(-1)
        if not np.isfinite(r).all():
            self._n_failed += 1
        return r

    def jacobian(self, x: np.ndarray, r: np.ndarray) -> np.ndarray:
        self._njev += 1
        self._nfev += int(self.evaluator.n_vars)
        n = int(self.evaluator.n_vars)
        J = _np(self.evaluator.jacobian(x, r0=r)).reshape(r.size, n)
        # Entries an evaluator could not difference carry no information.
        return np.where(np.isfinite(J), J, 0.0)
