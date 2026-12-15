"""Trial steps of the native DLS solver.

Private helpers of :mod:`optiland.optimization.native.least_squares`. They read
the run state (:class:`~optiland.optimization.native._dls_run._DLSRun`) and
never change it: the caller decides what an accepted or rejected trial does.

Kramer Harrison, 2026
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from optiland.optimization.native._dls_common import (
    CORRECTION_MAX_RHO,
    _Counter,
)

if TYPE_CHECKING:
    from optiland.optimization.native._dls_run import _DLSRun


@dataclass
class _Trial:
    """One trial point of the inner damping loop.

    Attributes:
        x: Trial point.
        dx: Step from the current point to ``x``.
        r: Residuals at ``x``.
        s: Constraint rows at ``x``.
        F: Merit ``r @ r`` at ``x`` (``inf`` if not finite).
        phi: Merit of the current point (penalty merit with constraints).
        phi_t: Merit of the trial point.
        rho: Gain ratio of the step.
        predicted: Model-predicted merit reduction.
        dr: Residual change of an accepted step.
        ds: Constraint-row change of an accepted step.
    """

    x: np.ndarray
    dx: np.ndarray
    r: np.ndarray
    s: np.ndarray
    F: float
    phi: float
    phi_t: float
    rho: float
    predicted: float
    dr: np.ndarray | None = None
    ds: np.ndarray | None = None

    @property
    def accepted(self) -> bool:
        """Whether the trial lowers the merit."""
        return bool(self.phi_t < self.phi)


def _evaluate(counter: _Counter, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Residuals, constraint rows and merit at ``x``.

    Args:
        counter: Evaluation counter wrapping the evaluator.
        x: Point to evaluate.

    Returns:
        ``(r, s, F)``; ``F`` is ``inf`` if any row is not finite.
    """
    r = counter.residuals(x)
    s = counter.constraints(x)
    finite = np.all(np.isfinite(r)) and np.all(np.isfinite(s))
    return r, s, float(r @ r) if finite else np.inf


def _gain_ratio(phi: float, phi_t: float, F_t: float, predicted: float) -> float:
    """Actual over predicted merit reduction of a trial.

    Args:
        phi: Merit of the current point.
        phi_t: Merit of the trial point.
        F_t: Residual merit of the trial point.
        predicted: Model-predicted merit reduction.

    Returns:
        The gain ratio; ``-inf`` for a non-finite trial or a failed model.
    """
    if not np.isfinite(F_t):
        return -np.inf
    if predicted > 0:
        return (phi - phi_t) / predicted
    return 1.0 if phi_t < phi else -np.inf


def propose_trial(run: _DLSRun) -> _Trial | None:
    """Solve the damped step and evaluate it, with a second-order correction.

    Args:
        run: The run state.

    Returns:
        The trial, or None if the bounds or round-off block every move.
    """
    ctl = run.controller
    dx = ctl.solve(run.J, run.r)
    # The rows already hold every bound: this clip only trims round-off.
    x_t = np.clip(run.x + dx, run.cfg.lower, run.cfg.upper)
    dx = x_t - run.x
    if not np.any(dx):
        return None
    predicted = ctl.model_reduction(dx, run.J, run.r)
    r_t, s_t, F_t = _evaluate(run.counter, x_t)
    phi = ctl.merit(run.F, run.s)
    phi_t = ctl.merit(F_t, s_t)
    rho = _gain_ratio(phi, phi_t, F_t, predicted)
    trial = _Trial(x_t, dx, r_t, s_t, F_t, phi, phi_t, rho, predicted)
    if np.isfinite(F_t) and rho < CORRECTION_MAX_RHO:
        _apply_correction(run, trial)
    return trial


def _apply_correction(run: _DLSRun, trial: _Trial) -> None:
    """Replace ``trial`` by its second-order correction when that is better.

    Args:
        run: The run state.
        trial: The trial to correct, updated in place.
    """
    ctl = run.controller
    dx_c = ctl.second_order_step(trial.dx, trial.s)
    if dx_c is None:
        return
    x_c = np.clip(run.x + dx_c, run.cfg.lower, run.cfg.upper)
    r_c, s_c, F_c = _evaluate(run.counter, x_c)
    phi = ctl.merit(run.F, run.s)  # the correction may raise sigma
    phi_t = ctl.merit(trial.F, trial.s)
    phi_c = ctl.merit(F_c, s_c)
    if phi_c < phi_t:
        trial.x, trial.dx = x_c, x_c - run.x
        trial.r, trial.s, trial.F = r_c, s_c, F_c
        phi_t = phi_c
    trial.phi, trial.phi_t = phi, phi_t
    trial.predicted = ctl.model_reduction(trial.dx, run.J, run.r)
    if trial.predicted > 0:
        trial.rho = (phi - phi_t) / trial.predicted
    else:
        trial.rho = -np.inf
