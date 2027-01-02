"""Native Damped Least Squares

The native Levenberg-Marquardt (DLS) core. Private for now:
it is reached through ``LeastSquares.optimize(method_choice="dls")``.

Per outer iteration ``k``:

1. ``r = residuals(x)`` and ``J = jacobian(x, r0=r)``, or a Broyden update.
2. Column scaling ``D`` (monotone): Moré (``x_scale="jac"``) or fixed
   relative weights ``1 / x_scale``.
3. ``g = J^T r`` and one SVD of ``J D^-1`` per outer iteration. ``J^T J``
   is never formed: it squares the condition number.
4. Inner damping loop with no Jacobian work: the damped step
   ``(J^T J + lambda D^2) dx = -g`` from the SVD, with ``lambda`` set by a
   trust radius (MINPACK / SciPy ``trf`` rules, see
   :class:`~optiland.optimization.control.levenberg.LevenbergController`),
   trial ``r_t = residuals(x + dx)``. A trial is accepted when it lowers the
   merit; a non-finite trial is rejected and shrinks the radius.
5. Bounds and hard constraints: with either present,
   :class:`~optiland.optimization.control.kkt.KKTController` takes over the
   step. A bound is a linear inequality row, so the active set holds it and a
   trial point stays inside the box. Trials are then accepted on the exact
   penalty merit, and a run that ends infeasible reports ``success=False``
   after damped restoration, with a per-row report.
6. Gated Broyden (``jacobian_update``): ``"exact"`` recomputes ``J`` after
   every accepted step. ``"broyden"`` applies the rank-one update
   ``J += ((dr - J dx) dx^T) / (dx^T dx)`` after every accepted step.
   ``"auto"`` updates only after a very successful step (``rho >= 0.75``) and
   at most twice in a row. In both Broyden modes, a rejected trial while ``J``
   is not exact recomputes ``J`` at ``x`` before the radius shrinks.
7. Stopping: relative merit decrease below ``ftol`` over an accepted step
   (SciPy ``ftol`` semantics), scaled gradient below ``gtol``, step below
   ``xtol``, the residual-evaluation budget ``max_nfev`` (Jacobian columns
   included), or a collapsed trust region (``success=False``).
   On top of these, a user ``stop`` criterion and ``cancel_token`` are
   checked after every accepted step (experimental).
8. Observers (experimental) get ``on_start``, ``on_step`` after every
   accepted step and ``on_end``. The state's gradient and Jacobian are those
   of the last Jacobian evaluation: at ``on_step`` they lag ``x`` by one
   accepted step, because the run may end before the next Jacobian is paid for.
9. Ray-set re-validation: the ray set is fixed within an outer
   iteration, and any non-finite row rejects a trial. Between iterations, rows
   of residual blocks that failed at the current point are dropped for the rest
   of the run, with one summarizing warning: at the start, and when the trust
   region collapses because the same block rows failed in every trial. Plain
   operands are never dropped, and a block whose rows all fail at the start
   still raises ``ConfigurationError``.

Kramer Harrison, 2026
"""

from __future__ import annotations

import functools
import warnings
from typing import TYPE_CHECKING, Any

import numpy as np

from optiland.optimization.control.kkt import KKTController
from optiland.optimization.control.levenberg import LevenbergController
from optiland.optimization.failure import (
    ConfigurationError,
    check_initial_variables,
    describe_rows,
    failing_rows,
)
from optiland.optimization.native._dls_common import (
    BROYDEN_MAX_CONSECUTIVE,
    BROYDEN_MIN_RHO,
    CORRECTION_MAX_RHO,
    FTOL_MIN_RHO,
    JACOBIAN_UPDATES,
    MAX_RESTORATION_STEPS,
    MAX_RESTORATIONS,
    RESTORATION_FRACTIONS,
    STATUS_MESSAGES,
    _Counter,
    _np,
    _scaled_gradient,
)
from optiland.optimization.native._dls_run import _DLSRun, _Settings
from optiland.optimization.observers.callback import CallbackObserver
from optiland.optimization.observers.cancel import with_cancel
from optiland.optimization.observers.history import find_history
from optiland.optimization.state import OptimizationResult

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import ArrayLike

    from optiland.optimization.evaluators.base import Evaluator
    from optiland.optimization.observers.base import Observer
    from optiland.optimization.observers.cancel import CancelToken
    from optiland.optimization.stopping.base import StoppingCriterion

__all__ = [
    "BROYDEN_MAX_CONSECUTIVE",
    "BROYDEN_MIN_RHO",
    "CORRECTION_MAX_RHO",
    "FTOL_MIN_RHO",
    "JACOBIAN_UPDATES",
    "MAX_RESTORATIONS",
    "MAX_RESTORATION_STEPS",
    "RESTORATION_FRACTIONS",
    "STATUS_MESSAGES",
    "_Counter",
    "_np",
    "_scaled_gradient",
    "dls",
]


def _restores_ray_set(run: Callable) -> Callable:
    """Bring back rows dropped by re-validation when the run ends, however."""

    @functools.wraps(run)
    def wrapper(evaluator: Evaluator, *args: Any, **kwargs: Any) -> OptimizationResult:
        try:
            return run(evaluator, *args, **kwargs)
        finally:
            restore = getattr(
                getattr(evaluator, "problem", None), "restore_block_rows", None
            )
            if restore is not None:
                restore()

    return wrapper


@_restores_ray_set
def dls(
    evaluator: Evaluator,
    x0: ArrayLike | None = None,
    *,
    bounds: tuple[ArrayLike, ArrayLike] | None = None,
    max_nfev: int | None = None,
    ftol: float = 1e-8,
    xtol: float = 1e-8,
    gtol: float = 1e-8,
    jacobian_update: str = "exact",
    x_scale: ArrayLike | float | str = 1.0,
    callback: Callable | None = None,
    stop: StoppingCriterion | None = None,
    observers: list[Observer] | None = None,
    cancel_token: CancelToken | None = None,
) -> OptimizationResult:
    """Minimize ``sum(r(x) ** 2)`` by damped least squares.

    Args:
        evaluator: Supplies ``residuals``, ``jacobian(x, r0)``, ``write_x``
            and ``n_vars``; its ``nfev`` counter (if any) drives ``max_nfev``.
            One with ``n_constraints > 0`` also supplies the hard-constraint
            rows (see
            :class:`~optiland.optimization.evaluators.SupportsConstraints`).
        x0: Starting point. Defaults to ``evaluator.read_x()``.
        bounds: ``(lower, upper)`` arrays; ``±inf`` for no bound. Defaults to
            ``evaluator.bounds()`` when available, else unbounded.
        max_nfev: Maximum residual evaluations, Jacobian columns included.
            Defaults to ``100 * n``.
        ftol: Stop when an accepted step lowers the merit by less than
            ``ftol * F``.
        xtol: Stop when ``||dx|| <= xtol * (xtol + ||x||)``.
        gtol: Stop when ``max_j |g_j| / (||J_:j|| ||r||) <= gtol``.
        jacobian_update: ``"exact"`` (default), ``"auto"`` (gated Broyden)
            or ``"broyden"``.
        x_scale: Characteristic variable scale, as in SciPy. A scalar or
            array (default 1.0, SciPy ``trf``'s default) fixes the scaling
            ``D = 1 / x_scale``; ``"jac"`` uses the Moré scaling from the
            Jacobian's column norms.
        callback: Called after every accepted step, as ``callback(x)`` or,
            when its only parameter is ``intermediate_result``, with an
            ``OptimizeResult``. Raising ``StopIteration`` stops the run.
            Equivalent to attaching a
            :class:`~optiland.optimization.observers.callback.CallbackObserver`.
        stop: Extra stopping criterion, checked after every accepted step on
            top of ``ftol``/``xtol``/``gtol``/``max_nfev`` (experimental).
        observers: Observers notified of the run (experimental).
        cancel_token: Stops the run cleanly at the next accepted step once
            cancelled (experimental).

    Returns:
        An :class:`~optiland.optimization.state.OptimizationResult` (a
        ``scipy.optimize.OptimizeResult``) with ``x``, ``fun`` (residuals),
        ``cost`` (``0.5 * sum(r ** 2)``, SciPy's convention), ``jac``,
        ``grad``, ``optimality``, ``nfev``, ``njev``, ``nit``, ``status``,
        ``message``, ``success``, ``stop_reason``, ``n_evals``, ``n_failed``,
        ``history`` (None without a ``HistoryObserver``), ``multipliers``,
        ``active_set``, ``max_constraint_violation`` and ``constraint_report``.
        The evaluator's optic is left at ``x``. A run that ends with a violated hard
        constraint has ``success=False``. Rows dropped by ray-set re-validation
        count 0 in ``fun`` and ``cost``, and come back after the run.

    Raises:
        ConfigurationError: If ``jacobian_update`` is unknown, or the
            starting point has non-finite residuals.
    """
    if jacobian_update not in JACOBIAN_UPDATES:
        raise ConfigurationError(
            f"Unknown jacobian_update {jacobian_update!r}; expected one of "
            f"{list(JACOBIAN_UPDATES)}."
        )
    n = int(evaluator.n_vars)
    x = _np(evaluator.read_x() if x0 is None else x0).reshape(-1).copy()
    if bounds is None and hasattr(evaluator, "bounds"):
        bounds = evaluator.bounds()
    lower, upper = (
        (np.full(n, -np.inf), np.full(n, np.inf))
        if bounds is None
        else (_np(bounds[0]).reshape(-1), _np(bounds[1]).reshape(-1))
    )
    if max_nfev is None:
        max_nfev = 100 * max(n, 1)
    observer_list = list(observers or [])
    if callback is not None:
        observer_list.append(CallbackObserver(callback))
    criterion = with_cancel(stop, cancel_token)

    counter = _Counter(evaluator)
    scaling = _scaling_options(x_scale, n)
    if counter.n_constraints or np.any(np.isfinite(lower) | np.isfinite(upper)):
        controller = KKTController(*counter.constraint_rows(), lower, upper, **scaling)
    else:
        controller = LevenbergController(**scaling)

    # The run starts on the bounds, so only a start still infinite there fails
    check_initial_variables(getattr(evaluator, "problem", None), x, (lower, upper))
    start = _starting_point(evaluator, counter, np.clip(x, lower, upper))
    cfg = _Settings(
        lower=lower,
        upper=upper,
        max_nfev=max_nfev,
        ftol=ftol,
        xtol=xtol,
        gtol=gtol,
        jacobian_update=jacobian_update,
        observers=observer_list,
        criterion=criterion,
    )
    run = _DLSRun(counter, controller, cfg, start)
    run.run()

    evaluator.write_x(run.x)
    if counter.dropped:
        warnings.warn(counter.drop_summary(), stacklevel=3)
    result = _assemble_result(run)
    for observer in observer_list:
        observer.on_end(run.state, result)
    return result


def _scaling_options(x_scale: ArrayLike | float | str, n: int) -> dict[str, Any]:
    """Controller keywords for ``x_scale``; empty for the Moré scaling.

    Args:
        x_scale: The ``x_scale`` argument of :func:`dls`.
        n: Number of variables.

    Returns:
        Keywords for the controller: ``scaling`` and ``weights`` for a fixed
        scale, empty for ``"jac"``.

    Raises:
        ConfigurationError: If ``x_scale`` is an unknown string, or not
            positive and finite.
    """
    if isinstance(x_scale, str):
        if x_scale != "jac":
            raise ConfigurationError(
                f"Unknown x_scale {x_scale!r}; use 'jac' or numbers."
            )
        return {}
    scale = np.broadcast_to(np.asarray(x_scale, dtype=float), (n,))
    if not np.all(np.isfinite(scale) & (scale > 0)):
        raise ConfigurationError("x_scale must be positive and finite.")
    return {"scaling": "fixed", "weights": 1.0 / scale}


def _starting_point(
    evaluator: Evaluator, counter: _Counter, x: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Residuals and constraint rows at ``x``, after dropping dead block rows.

    Args:
        evaluator: The evaluator, for naming failing rows.
        counter: Evaluation counter wrapping the evaluator.
        x: Starting point, already clipped to the bounds.

    Returns:
        ``(x, r, s)``.

    Raises:
        ConfigurationError: If the residuals are non-finite at ``x``.
    """
    r = counter.residuals(x)
    s = counter.constraints(x)
    rows = failing_rows(np.concatenate([r, s]))
    if counter.drop_rows(rows):
        r = counter.residuals(x)
        s = counter.constraints(x)
        rows = failing_rows(np.concatenate([r, s]))
    if rows.size:
        problem = getattr(evaluator, "problem", None)
        names = describe_rows(problem, rows) if problem is not None else str(list(rows))
        raise ConfigurationError(
            "Cannot optimize from an untraceable design: the starting point "
            f"has non-finite residuals for operand(s) {names}."
        )
    return x, r, s


def _status_message(run: _DLSRun, diagnostics: dict[str, Any]) -> str:
    """Final message of a run, with the worst row or the stopping reason.

    Args:
        run: The finished run.
        diagnostics: Controller diagnostics, with the constraint report.

    Returns:
        The status message.
    """
    message = STATUS_MESSAGES[run.status]
    if run.status == -5:
        worst = max(diagnostics["constraint_report"], key=lambda row: row["violation"])
        return (
            f"{message[:-1]}: largest violation {worst['violation']:.3e} "
            f"at {worst['label']}."
        )
    if run.status == -4 and run.stop_reason:
        return f"{message[:-1]}: {run.stop_reason}."
    return message


def _assemble_result(run: _DLSRun) -> OptimizationResult:
    """Final state update and result of a finished run.

    Args:
        run: The finished run.

    Returns:
        The optimization result.
    """
    x, r, F, J = run.x, run.r, run.F, run.J
    counter, cfg = run.counter, run.cfg
    g = J.T @ r
    if run.status > 0 and not run.controller.feasible(run.s):
        run.status = -5
    diagnostics = run.controller.diagnostics(run.s)
    message = _status_message(run, diagnostics)
    state = run.state
    state.x, state.value, state.residuals = x.copy(), F, r.copy()
    state.gradient, state.jacobian = g, J
    state.grad_norm = float(np.linalg.norm(g))
    state.n_evals, state.stop_reason = counter.nfev, message
    return OptimizationResult(
        x=x,
        fun=r,
        cost=0.5 * F,
        jac=J,
        grad=g,
        optimality=float(np.max(np.abs(g))) if g.size else 0.0,
        active_mask=np.where(x <= cfg.lower, -1, np.where(x >= cfg.upper, 1, 0)),
        nfev=counter.nfev,
        njev=counter.njev,
        nit=run.nit,
        status=run.status,
        message=message,
        success=run.status > 0,
        stop_reason=message,
        n_evals=counter.nfev,
        n_failed=counter.n_failed,
        history=find_history(cfg.observers),
        **diagnostics,
    )
