"""Iterated local search optimizer.

Repeatedly kicks the variables of the best design found so far to a nearby
point, runs a local solve from there with :func:`~optiland.optimization.minimize`,
and keeps the result only if it lowers the merit.

Experimental: built on the optimization facade, subject to change.
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Any

import numpy as np

import optiland.backend as be
from optiland.optimization.api import minimize
from optiland.optimization.failure import ConfigurationError
from optiland.optimization.state import OptimizationResult

if TYPE_CHECKING:
    from optiland.optimization.observers.base import Observer
    from optiland.optimization.observers.cancel import CancelToken
    from optiland.optimization.problem import OptimizationProblem


class IteratedLocalSearch:
    """Iterated local search (perturb and re-optimize). *Experimental.*

    Each round moves every variable of the best design by a uniform random
    kick, runs a local solve from the kicked design and accepts the result
    only if it lowers the merit; otherwise the best design is restored. The
    starting design counts as the first best, so the optic never ends worse
    than it started.

    Kicks are drawn in scaled variable space. A variable with finite bounds
    moves by up to ``kick_strength`` times the width of its bounds and is
    clipped to them; a variable without bounds moves by up to
    ``kick_strength``. A kick whose residuals are not finite is redrawn, up to
    ``max_redraws`` times, and then skipped.

    Args:
        problem: The optimization problem to solve. Its variables must be
            continuous.
    """

    def __init__(self, problem: OptimizationProblem) -> None:
        self.problem = problem

    def optimize(
        self,
        n_kicks: int = 20,
        kick_strength: float = 0.1,
        seed: int | None = None,
        method: str = "dls",
        options: dict[str, Any] | None = None,
        maxiter: int | None = None,
        tol: float = 1e-3,
        observers: list[Observer] | None = None,
        cancel_token: CancelToken | None = None,
        max_redraws: int = 10,
    ) -> OptimizationResult:
        """Run the iterated local search.

        The optic is mutated in place and ends in the best design found.

        Args:
            n_kicks: Number of kicks after the first local solve.
            kick_strength: Largest kick, relative to each variable's scaled
                bound width (or in scaled units for an unbounded variable).
            seed: Seed of the random kicks. The same seed gives the same run.
                Each kick draws from its own stream, spawned from the seed
                with ``numpy.random.SeedSequence.spawn``, so kick ``i`` depends
                only on the seed and ``i``.
            method: Local method of every solve, any method
                :func:`~optiland.optimization.minimize` accepts.
            options: Method-specific options passed to every local solve.
            maxiter: Iteration budget of every local solve.
            tol: Convergence tolerance of every local solve.
            observers: Observers passed to every local solve.
            cancel_token: Stops the search cleanly once set. It is checked
                between kicks and passed to every local solve.
            max_redraws: Redraws allowed for a kick with non-finite residuals.

        Returns:
            An :class:`~optiland.optimization.OptimizationResult` with the
            best ``x`` and ``fun``, plus ``merit_history`` (the merit each
            local solve reached, starting with the solve from the starting
            design; NaN for a skipped kick), ``n_accepted`` (kicks that
            lowered the merit) and ``local_method`` (the resolved method of
            the local solves).

        Raises:
            ConfigurationError: For invalid arguments, a problem without
                variables, a variable that is not continuous, or a starting
                design with non-finite residuals.
        """
        self._validate(n_kicks, kick_strength, max_redraws)

        options = dict(options or {})
        kick_seeds = np.random.SeedSequence(seed).spawn(n_kicks)
        lower, upper = self._bounds()
        finite = np.isfinite(lower) & np.isfinite(upper)
        scale = np.where(finite, upper - lower, 1.0) * kick_strength

        solve = partial(
            minimize,
            self.problem,
            method,
            maxiter=maxiter,
            tol=tol,
            observers=observers,
            cancel_token=cancel_token,
            **options,
        )

        run = _Run(self._read_x(), self._merit())

        result = solve()
        run.count(result)
        if result.fun < run.best_fun:
            run.best_x, run.best_fun = self._read_x(), float(result.fun)
            run.best_violation = result.get("max_constraint_violation", np.inf)
        else:
            self._write_x(run.best_x)

        for kick_seed in kick_seeds:
            if cancel_token is not None and cancel_token.cancelled:
                break
            rng = np.random.default_rng(kick_seed)
            if not self._kick(rng, run.best_x, scale, lower, upper, max_redraws):
                run.merit_history.append(float("nan"))
                self._write_x(run.best_x)
                continue
            result = solve()
            run.count(result)
            self._accept(run, result)

        if cancel_token is not None and cancel_token.cancelled:
            stop_reason = "cancelled"
        else:
            stop_reason = f"completed {n_kicks} kicks"
        return OptimizationResult(
            x=run.best_x,
            fun=run.best_fun,
            success=True,
            message=stop_reason,
            stop_reason=stop_reason,
            nfev=run.nfev,
            nit=len(run.merit_history) - 1,
            n_evals=run.n_evals,
            merit_history=run.merit_history,
            n_accepted=run.n_accepted,
            local_method=result.get("method", method),
            method="ils",
        )

    def _validate(self, n_kicks: int, kick_strength: float, max_redraws: int) -> None:
        """Check the search arguments and the problem's variables.

        Raises:
            ConfigurationError: For an invalid argument, a problem without
                variables, or a variable that is not continuous.
        """
        if n_kicks < 0:
            raise ConfigurationError(f"n_kicks must be >= 0, got {n_kicks}.")
        if not kick_strength > 0:
            raise ConfigurationError(
                f"kick_strength must be positive, got {kick_strength}."
            )
        if max_redraws < 0:
            raise ConfigurationError(f"max_redraws must be >= 0, got {max_redraws}.")
        variables = self.problem.variables
        if not variables:
            raise ConfigurationError("The problem has no variables.")
        if any(isinstance(var.value, str) for var in variables):
            raise ConfigurationError(
                "Iterated local search needs continuous variables."
            )

    def _accept(self, run: _Run, result: OptimizationResult) -> None:
        """Keep a kick's result if it lowers the merit, else restore the best."""
        violation = result.get("max_constraint_violation", np.inf)
        if result.fun < run.best_fun and not violation > run.best_violation:
            run.best_x, run.best_fun = self._read_x(), float(result.fun)
            run.best_violation = violation
            run.n_accepted += 1
        else:
            self._write_x(run.best_x)

    def _kick(
        self,
        rng: np.random.Generator,
        x: np.ndarray,
        scale: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
        max_redraws: int,
    ) -> bool:
        """Write a kicked copy of ``x``; False if no kick had finite residuals."""
        for _ in range(max_redraws + 1):
            kicked = np.clip(x + rng.uniform(-scale, scale), lower, upper)
            self._write_x(kicked)
            if np.isfinite(self._merit()):
                return True
        return False

    def _bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """Scaled lower and upper bounds of the variables (``±inf`` if unset)."""
        variables = self.problem.variables
        lower = np.full(len(variables), -np.inf)
        upper = np.full(len(variables), np.inf)
        for i, var in enumerate(variables):
            lo, hi = var.bounds
            if lo is not None:
                lower[i] = float(be.to_numpy(lo))
            if hi is not None:
                upper[i] = float(be.to_numpy(hi))
        return lower, upper

    def _read_x(self) -> np.ndarray:
        """Return the current scaled variable values."""
        return np.array(
            [float(be.to_numpy(var.value)) for var in self.problem.variables]
        )

    def _write_x(self, x: np.ndarray) -> None:
        """Write ``x`` into the variables and update the optics."""
        for var, value in zip(self.problem.variables, x, strict=True):
            var.update(float(value))
        self.problem.update_optics()

    def _merit(self) -> float:
        """Return the current merit, ``sum(r ** 2)``."""
        return float(be.to_numpy(self.problem.sum_squared()))


class _Run:
    """Best design and counters of one iterated local search.

    Args:
        best_x: Scaled variable values of the starting design.
        best_fun: Merit of the starting design.

    Attributes:
        best_x: Scaled variable values of the best design so far.
        best_fun: Its merit.
        best_violation: Its largest constraint violation (``inf`` if unknown).
        n_evals: Evaluations of all local solves.
        nfev: Function evaluations of all local solves.
        merit_history: Merit each local solve reached (NaN if skipped).
        n_accepted: Kicks that lowered the merit.
    """

    def __init__(self, best_x: np.ndarray, best_fun: float) -> None:
        self.best_x = best_x
        self.best_fun = best_fun
        self.best_violation = np.inf
        self.n_evals = 0
        self.nfev = 0
        self.merit_history: list[float] = []
        self.n_accepted = 0

    def count(self, result: OptimizationResult) -> None:
        """Add a local solve's evaluation counts and merit to the totals."""
        self.n_evals += int(result.get("n_evals", 0))
        self.nfev += int(result.get("nfev", 0))
        self.merit_history.append(float(result.fun))
