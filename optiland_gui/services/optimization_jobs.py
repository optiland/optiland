"""Process-only optimization over a detached candidate and plain definitions."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from optiland.optimization import OptimizationProblem  # noqa: F401 (re-exported)
from optiland.optimization.observers import CancelToken  # noqa: F401 (re-exported)

from ._optimization_inputs import (  # noqa: F401 (re-exported)
    add_operands,
    build_problem,
    operand_arguments,
    resolve_wavelength,
    variable_arguments,
)
from ._optimization_run import (  # noqa: F401 (re-exported)
    PROGRESS_INTERVAL,
    EventCancelToken,
    OptimizeRun,
    StepObserver,
)
from .job_records import OpticSnapshot, check_cancelled  # noqa: F401 (re-exported)

if TYPE_CHECKING:
    from collections.abc import Callable
    from threading import Event

    from optiland.optimization import OptimizationProblem
    from optiland.optimization.observers import CancelToken, Observer
    from optiland.optimization.state import OptimizationResult

    from .job_records import OpticSnapshot


class DampedLeastSquares:
    """Optiland's native damped least squares for the GUI. *Experimental.*

    Runs ``minimize(problem, "dls")``, which takes step observers and a cancel
    token; the legacy optimizer classes take neither.

    Args:
        problem: The problem to solve. Its optic holds the best accepted
            design on return.
    """

    def __init__(self, problem: OptimizationProblem) -> None:
        self.problem = problem

    def optimize(
        self,
        maxiter: int = 1000,
        tol: float = 1e-3,
        scheme: str = "forward",
        observers: list[Observer] | None = None,
        cancel_token: CancelToken | None = None,
    ) -> OptimizationResult:
        """Run the native solver.

        Args:
            maxiter: Maximum residual evaluations, Jacobian columns included.
            tol: Relative merit decrease below which the run converges.
            scheme: Finite-difference scheme, ``"forward"`` or ``"central"``.
            observers: Notified after every accepted step.
            cancel_token: Stops the run at the next accepted step once set.

        Returns:
            The solver result.
        """
        from optiland.optimization import minimize

        return minimize(
            self.problem,
            "dls",
            maxiter=maxiter,
            tol=tol,
            observers=observers,
            cancel_token=cancel_token,
            scheme=scheme,
        )


def optimize(
    snapshot: OpticSnapshot,
    parameters: dict,
    progress: Callable[..., None],
    cancelled: Event,
) -> dict:
    """Build, run and validate one candidate; never access the live document."""
    return OptimizeRun(parameters, progress, cancelled, time.monotonic()).execute(
        snapshot
    )
