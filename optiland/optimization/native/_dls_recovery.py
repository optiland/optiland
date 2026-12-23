"""Recovery phases of the native DLS solver.

Private helpers of :mod:`optiland.optimization.native.least_squares`: what the
run does when the damped step collapses or is blocked, and when it converges
with violated rows. They act on the run state
(:class:`~optiland.optimization.native._dls_run._DLSRun`).

Kramer Harrison, 2026
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from optiland.optimization.constraint.constraint import row_violations
from optiland.optimization.native._dls_common import (
    MAX_RESTORATION_STEPS,
    MAX_RESTORATIONS,
    RESTORATION_FRACTIONS,
)

if TYPE_CHECKING:
    from optiland.optimization.native._dls_run import _DLSRun


def recover(run: _DLSRun) -> bool:
    """Try to continue after a stop status.

    Args:
        run: The run state; ``status`` is set.

    Returns:
        True if the run resumes (``status`` is then None).
    """
    return _revalidate(run) or _restore_infeasible(run)


def _revalidate(run: _DLSRun) -> bool:
    """A ray that fails in every trial must not end the run: re-validate.

    Args:
        run: The run state; ``status`` is set.

    Returns:
        True if rows were dropped and the run resumed.
    """
    counter = run.counter
    if not (
        run.status == -3
        and run.failed is not None
        and counter.nfev < run.cfg.max_nfev
        and counter.drop_rows(run.failed)
    ):
        return False
    run.r = counter.residuals(run.x)
    run.s = counter.constraints(run.x)
    run.resume()
    return True


def _restore_infeasible(run: _DLSRun) -> bool:
    """A blocked or collapsed step does not end an infeasible run yet.

    Args:
        run: The run state; ``status`` is set.

    Returns:
        True if restoration succeeded and the run resumed.
    """
    stuck = run.status in (3, -3) and not run.controller.feasible(run.s)
    if not (
        stuck
        and run.restorations < MAX_RESTORATIONS
        and run.counter.nfev < run.cfg.max_nfev
    ):
        return False
    run.restorations += 1
    restored = restore_feasibility(run)
    if restored is None:
        return False
    run.x, run.r, run.s = restored
    run.resume()
    return True


def settle_converged(run: _DLSRun, small_f: bool, small_x: bool) -> None:
    """Converged but for the rows: restore them instead of stepping on.

    Sets ``run.status`` unless the rows stay violated.

    Args:
        run: The run state, at the accepted point.
        small_f: Whether the merit decrease met ``ftol``.
        small_x: Whether the step met ``xtol``.
    """
    infeasible = not run.controller.feasible(run.s)
    if infeasible and run.restorations < MAX_RESTORATIONS:
        run.restorations += 1
        restored = restore_feasibility(run)
        if restored is not None:
            run.x, run.r, run.s = restored
            run.F = float(run.r @ run.r)
            infeasible = False
    if not infeasible:
        run.status = 4 if (small_f and small_x) else (2 if small_f else 3)


def restore_feasibility(
    run: _DLSRun,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Damped feasibility restoration: lower the violation, ignoring the merit.

    Each step is a backtracked correction of the violated rows.

    Args:
        run: The run state.

    Returns:
        The feasible ``(x, r, s)``, or None if the rows could not be met.
    """
    counter, ctl = run.counter, run.controller
    x, r, s = run.x, run.r, run.s
    for _ in range(MAX_RESTORATION_STEPS):
        if counter.nfev >= run.cfg.max_nfev:
            return None
        J = counter.jacobian(x, r)
        ctl.linearize(x, J, r, s, counter.constraint_jacobian(x))
        moved = _backtrack(run, x, ctl.restoration_step(), s)
        if moved is None:
            return None
        x, r, s = moved
        if ctl.feasible(s):
            return x, r, s
    return None


def _backtrack(
    run: _DLSRun, x: np.ndarray, dx: np.ndarray, s: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """First fraction of ``dx`` that lowers the violation.

    Args:
        run: The run state.
        x: Current restoration point.
        dx: Full restoration step.
        s: Constraint rows at ``x``.

    Returns:
        The new ``(x, r, s)``, or None if no fraction lowers the violation.
    """
    equality = run.controller.equality

    def violation(values: np.ndarray) -> float:
        return float(np.sum(row_violations(equality, values)))

    for fraction in RESTORATION_FRACTIONS:
        x_t = np.clip(x + fraction * dx, run.cfg.lower, run.cfg.upper)
        r_t = run.counter.residuals(x_t)
        s_t = run.counter.constraints(x_t)
        finite = np.all(np.isfinite(r_t)) and np.all(np.isfinite(s_t))
        if finite and violation(s_t) < violation(s):
            return x_t, r_t, s_t
    return None
