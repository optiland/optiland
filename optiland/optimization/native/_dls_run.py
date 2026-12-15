"""Iteration state and phases of the native DLS solver.

Private to :mod:`optiland.optimization.native.least_squares`. One
:class:`_DLSRun` holds everything that travels through the outer iterations
(point, residuals, Jacobian, counters) and runs one phase per method: the
stationarity test, the inner damping loop, the accepted step with its
observers and stopping tests, and the Jacobian update. Recovery lives in
:mod:`~optiland.optimization.native._dls_recovery`.

Kramer Harrison, 2026
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from optiland.optimization.native._dls_common import (
    FTOL_MIN_RHO,
    _Counter,
    _scaled_gradient,
    _use_broyden,
)
from optiland.optimization.native._dls_recovery import recover, settle_converged
from optiland.optimization.native._dls_trial import _Trial, propose_trial
from optiland.optimization.state import OptimizationState

if TYPE_CHECKING:
    from optiland.optimization.control.kkt import KKTController
    from optiland.optimization.control.levenberg import LevenbergController
    from optiland.optimization.observers.base import Observer
    from optiland.optimization.stopping.base import StoppingCriterion


@dataclass(frozen=True)
class _Settings:
    """Fixed inputs of a run.

    Attributes:
        lower: Lower bounds.
        upper: Upper bounds.
        max_nfev: Residual-evaluation budget.
        ftol: Relative merit-decrease tolerance.
        xtol: Relative step tolerance.
        gtol: Scaled-gradient tolerance.
        jacobian_update: ``"exact"``, ``"auto"`` or ``"broyden"``.
        observers: Observers notified of the run.
        criterion: Extra stopping criterion, if any.
    """

    lower: np.ndarray
    upper: np.ndarray
    max_nfev: int
    ftol: float
    xtol: float
    gtol: float
    jacobian_update: str
    observers: list[Observer]
    criterion: StoppingCriterion | None


class _DLSRun:
    """State and phases of one native DLS run.

    Args:
        counter: Evaluation counter wrapping the evaluator.
        controller: Step controller (Levenberg or KKT).
        cfg: Fixed inputs of the run.
        start: Validated starting ``(x, r, s)``.
    """

    def __init__(
        self,
        counter: _Counter,
        controller: KKTController | LevenbergController,
        cfg: _Settings,
        start: tuple[np.ndarray, np.ndarray, np.ndarray],
    ) -> None:
        self.counter = counter
        self.controller = controller
        self.cfg = cfg
        self.x, self.r, self.s = start
        self.nit = 0
        self.status: int | None = None
        self.restorations = 0
        self.stop_reason: str | None = None
        self.failed: np.ndarray | None = None
        self._relinearize()
        self.controller.init_radius(self.x)
        self.state = OptimizationState(
            x=self.x.copy(),
            value=self.F,
            residuals=self.r.copy(),
            gradient=self.g.copy(),
            jacobian=self.J,
            n_evals=counter.nfev,
            grad_norm=float(np.linalg.norm(self.g)),
        )
        for observer in cfg.observers:
            observer.on_start(self.state)
        if cfg.criterion is not None:
            cfg.criterion.reset(self.state)

    # -- Jacobian bookkeeping ------------------------------------------------

    def _build(self, J: np.ndarray) -> np.ndarray:
        """Rescale and linearize at the current point.

        Args:
            J: Jacobian to rescale against.

        Returns:
            The gradient ``J^T r``.
        """
        self.controller.rescale(J)
        self.controller.linearize(self.x, J, self.r, self.s, self.A)
        return J.T @ self.r

    def _refresh_jacobian(self) -> None:
        """Recompute ``J`` and the constraint Jacobian at the current point.

        Sets ``J``, ``A``, ``g`` and marks ``J`` as exact.
        """
        self.J = self.counter.jacobian(self.x, self.r)
        self.A = self.counter.constraint_jacobian(self.x)
        self.fresh, self.consecutive_broyden = True, 0
        self.g = self._build(self.J)

    def _relinearize(self) -> None:
        """Refresh the merit and the Jacobian after the point was replaced.

        Sets ``F`` and calls :meth:`_refresh_jacobian`.
        """
        self.F = float(self.r @ self.r)
        self._refresh_jacobian()

    def resume(self) -> None:
        """Continue the run from the current point after a recovery."""
        self._relinearize()
        self.controller.init_radius(self.x)
        self.status = None

    # -- Outer loop ------------------------------------------------------------

    def run(self) -> None:
        """Iterate until a status is set."""
        while self.status is None:
            if self._is_stationary():
                self.status = 1
                break
            trial = self._damping_loop()
            if trial is None:
                if recover(self):
                    continue
                break
            self._take_step(trial)
            if self.status is None:
                self._advance(trial)

    def _is_stationary(self) -> bool:
        """Only an exact Jacobian may certify a stationary point.

        Returns:
            True if the gradient test of ``gtol`` is met.
        """
        if not self.controller.feasible(self.s):
            return False
        if self.F == 0.0:
            return True
        if not self.fresh:
            return False
        stationarity = self.controller.stationarity(self.g)
        return _scaled_gradient(self.J, self.r, stationarity) <= self.cfg.gtol

    def _damping_loop(self) -> _Trial | None:
        """Inner damping loop: no Jacobian work except a stale-J refresh.

        Returns:
            The accepted trial, or None with ``status`` set.
        """
        self.failed = None
        while True:
            if self.counter.nfev >= self.cfg.max_nfev:
                self.status = 0
                return None
            trial = propose_trial(self)
            if trial is None:
                self.status = 3  # the bounds or round-off block every move
                return None
            if self._settle(trial):
                continue
            self.controller.update(trial.rho, trial.dx)
            if trial.accepted:
                return trial
            if self.controller.collapsed(self.x):
                self.status = -3
                return None

    def _settle(self, trial: _Trial) -> bool:
        """Record a trial's outcome.

        Args:
            trial: The evaluated trial.

        Returns:
            True to retry with a fresh ``J``.
        """
        if trial.accepted:
            if trial.predicted <= 0:
                trial.rho = 1.0
            return False
        self.failed = self.counter.failed_rows(trial.r, trial.s, self.failed)
        if self.fresh:
            return False
        # A stale Broyden J may be the reason: refresh before shrinking.
        self._refresh_jacobian()
        return True

    # -- Accepted step -----------------------------------------------------------

    def _take_step(self, trial: _Trial) -> None:
        """Move to the accepted trial, notify observers and test convergence.

        Args:
            trial: The accepted trial.
        """
        cfg = self.cfg
        self.nit += 1
        dF = trial.phi - trial.phi_t
        # SciPy ftol semantics: a small decrease counts only on a good model fit
        small_f = dF < cfg.ftol * trial.phi and trial.rho > FTOL_MIN_RHO
        small_x = np.linalg.norm(trial.dx) <= cfg.xtol * (
            cfg.xtol + np.linalg.norm(self.x)
        )
        trial.dr = trial.r - self.r
        trial.ds = trial.s - self.s
        step_norm = float(np.linalg.norm(trial.dx))
        self.x, self.r, self.s, self.F = trial.x, trial.r, trial.s, trial.F
        if not self._notify_step(step_norm):
            return
        if small_f or small_x:
            settle_converged(self, small_f, small_x)
        if self.status is None and self.counter.nfev >= cfg.max_nfev:
            self.status = 0

    def _notify_step(self, step_norm: float) -> bool:
        """Run the observers and the stopping criterion.

        Args:
            step_norm: Norm of the accepted step.

        Returns:
            False if an observer or the criterion stopped the run.
        """
        state = self.state
        state.x, state.value, state.residuals = self.x.copy(), self.F, self.r.copy()
        state.iteration, state.n_evals = self.nit, self.counter.nfev
        state.step_norm = step_norm
        try:
            for observer in self.cfg.observers:
                observer.on_step(state)
        except StopIteration:
            self.status = -2
            return False
        if self.cfg.criterion is not None:
            stopped, self.stop_reason = self.cfg.criterion.should_stop(state)
            if stopped:
                self.status = -4
                return False
        return True

    def _advance(self, trial: _Trial) -> None:
        """Update ``J`` after an accepted step that did not end the run.

        Args:
            trial: The accepted trial (its ``dr``/``ds`` are set).
        """
        if _use_broyden(self.cfg.jacobian_update, trial.rho, self.consecutive_broyden):
            dx = trial.dx
            self.J = self.J + np.outer(trial.dr - self.J @ dx, dx) / float(dx @ dx)
            self.A = self.A + np.outer(trial.ds - self.A @ dx, dx) / float(dx @ dx)
            self.fresh = False
            self.consecutive_broyden += 1
            self.g = self._build(self.J)
        else:
            self._refresh_jacobian()
        self.state.gradient, self.state.jacobian = self.g.copy(), self.J
        self.state.grad_norm = float(np.linalg.norm(self.g))
