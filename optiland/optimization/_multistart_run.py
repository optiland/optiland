"""Internals of :mod:`optiland.optimization.multistart`.

The records of a run, the option checks and the serial and parallel solves.
``MultiStartOptions``, ``MultiStartRun`` and ``ProblemBuilder`` are public
through ``multistart``.
"""

from __future__ import annotations

import copy
import pickle
import sys
from collections.abc import Callable, Mapping
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

import optiland.backend as be
from optiland.optimization._kicks import problem_merit
from optiland.optimization.api import _resolve_method, _validate_options, minimize
from optiland.optimization.evaluators.aim import resolve_aim_policy
from optiland.optimization.evaluators.finite_difference import DEFAULT_REL_STEP
from optiland.optimization.failure import (
    ConfigurationError,
    OptimizationFailure,
    normalize_failure_mode,
)
from optiland.optimization.managed import TORCH_METHODS
from optiland.optimization.managed.scipy_least_squares import LEAST_SQUARES_METHODS
from optiland.optimization.native.least_squares import JACOBIAN_UPDATES
from optiland.optimization.problem import OptimizationProblem

if TYPE_CHECKING:
    from optiland.optic.optic import Optic
    from optiland.optimization.observers.cancel import CancelToken

ProblemBuilder = Callable[["Optic"], OptimizationProblem]

_MAX_WORKERS = 8
_POLL_SECONDS = 0.1

# What a bad start can raise. Anything else is a programming error and is raised.
_RUN_FAILURES = (
    ConfigurationError,
    OptimizationFailure,
    ValueError,
    ArithmeticError,
    np.linalg.LinAlgError,
)


@dataclass(frozen=True)
class MultiStartOptions:
    """How :func:`multi_start` solves each start. *Experimental.*

    Attributes:
        method: Local method, any method
            :func:`~optiland.optimization.minimize` accepts.
        maxiter: Iteration budget of each run, as in ``minimize``.
        tol: Convergence tolerance of each run.
        workers: Number of processes, 1 to 8. More than 1 needs the NumPy
            backend and a picklable problem builder that a new process can
            import: not one defined in a notebook or interactive session, and
            a script must call ``multi_start`` under
            ``if __name__ == "__main__"``.
        method_options: Method-specific options of ``minimize``, such as
            ``{"scheme": "central"}`` for ``"dls"``.
    """

    method: str = "auto"
    maxiter: int | None = None
    tol: float = 1e-3
    workers: int = 1
    method_options: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MultiStartRun:
    """The outcome of one start. *Experimental.*

    Attributes:
        index: Position of the start in ``starts``.
        optic: The optimized copy of the start; None if the run failed.
        merit: Final merit ``sum(r ** 2)``; NaN if the run failed.
        initial_merit: Merit of the start; NaN if no problem could be built or
            evaluated.
        success: Whether the local solve converged and met its hard
            constraints.
        stop_reason: Why the run ended. A failed run names the exception and
            its message.
        n_evals: Residual evaluations of the local solve.
    """

    index: int
    optic: Optic | None
    merit: float
    initial_merit: float
    success: bool
    stop_reason: str
    n_evals: int


@dataclass(frozen=True)
class Outcome:
    """A run with what ranking and ``apply`` need beyond its public fields."""

    run: MultiStartRun
    values: tuple[Any, ...] = ()
    kinds: tuple[str, ...] = ()
    violation: float = 0.0

    def rank_key(self) -> tuple[bool, float, float, int]:
        """Feasible runs by merit, then infeasible by violation, then failed."""
        failed = self.run.optic is None
        merit = 0.0 if failed else self.run.merit
        return failed, self.violation, merit, self.run.index


def check_options(options: MultiStartOptions) -> None:
    """Raise for options that every run would reject, before any run."""
    # An empty problem resolves "auto" to "dls", which takes the options of
    # every method "auto" can pick.
    method = _resolve_method(options.method, OptimizationProblem(batching=False))
    given = dict(options.method_options)
    _validate_options(method, given)

    if "on_failure" in given:
        normalize_failure_mode(given["on_failure"])
    if "aim_policy" in given:
        resolve_aim_policy(given["aim_policy"])
    for name, allowed in (
        ("scheme", DEFAULT_REL_STEP),
        ("jacobian_update", JACOBIAN_UPDATES),
        ("method_choice", LEAST_SQUARES_METHODS),
    ):
        if name in given and given[name] not in allowed:
            raise ConfigurationError(
                f"Unknown {name} {given[name]!r}; expected one of {list(allowed)}."
            )

    if options.maxiter is not None and options.maxiter < 1:
        raise ConfigurationError(f"maxiter must be positive, got {options.maxiter}.")
    if not options.tol > 0:
        raise ConfigurationError(f"tol must be positive, got {options.tol}.")
    workers = options.workers
    if not isinstance(workers, int) or not 1 <= workers <= _MAX_WORKERS:
        raise ConfigurationError(
            f"workers must be an integer from 1 to {_MAX_WORKERS}, got {workers}."
        )
    if method in TORCH_METHODS and be.get_backend() != "torch":
        raise ConfigurationError(f"Method {method!r} requires the torch backend.")
    if workers > 1 and be.get_backend() != "numpy":
        raise ConfigurationError("workers > 1 needs the NumPy backend.")


def check_picklable(build_problem: ProblemBuilder) -> None:
    """Raise if a worker process cannot be given the builder.

    Args:
        build_problem: The problem builder.

    Raises:
        ConfigurationError: If it cannot be pickled, or refers to a
            ``__main__`` that has no file to import, as in a notebook or
            ``python -c``.
    """
    try:
        payload = pickle.dumps(build_problem)
    except (pickle.PicklingError, AttributeError, TypeError) as error:
        raise ConfigurationError(
            "workers > 1 needs a picklable build_problem, such as a function "
            f"defined at module level: {error}"
        ) from error
    main = sys.modules.get("__main__")
    if b"__main__" in payload and not hasattr(main, "__file__"):
        raise ConfigurationError(
            "workers > 1 cannot use a build_problem defined in an interactive "
            "session or notebook, because worker processes cannot import it. "
            "Move it into a module, or use workers=1."
        )


def solve(job: tuple, cancel_token: CancelToken | None = None) -> Outcome:
    """Solve one start on a copy of it.

    Args:
        job: ``(index, start, build_problem, options)``.
        cancel_token: Passed to the local solve.
    """
    index, start, build_problem, options = job
    initial = float("nan")
    try:
        optic = copy.deepcopy(start)
        problem = build_problem(optic)
        initial = problem_merit(problem)
        result = minimize(
            problem,
            options.method,
            maxiter=options.maxiter,
            tol=options.tol,
            cancel_token=cancel_token,
            **options.method_options,
        )
        merit = float(result.fun)
        if not np.isfinite(merit):
            raise OptimizationFailure(f"The run ended with a merit of {merit}.")
    except _RUN_FAILURES as error:
        reason = f"{type(error).__name__}: {error}"
        nan = float("nan")
        return Outcome(
            MultiStartRun(index, None, nan, initial, False, reason, n_evals=0)
        )

    success, reason = bool(result.success), str(result.stop_reason)
    violation = 0.0
    if any(not row["feasible"] for row in result.get("constraint_report", ())):
        violation = float(result["max_constraint_violation"])
        success = False
        reason = f"{reason}; constraints violated (largest {violation:.3g})"
    run = MultiStartRun(
        index,
        optic,
        merit,
        initial,
        success,
        reason,
        n_evals=int(result.get("n_evals", 0)),
    )
    values = tuple(
        var.value if isinstance(var.value, str) else float(be.to_numpy(var.value))
        for var in problem.variables
    )
    kinds = tuple(var.type for var in problem.variables)
    return Outcome(run, values, kinds, violation)


def run_parallel(
    jobs: list[tuple],
    workers: int,
    finish: Callable[[Outcome], None],
    cancelled: Callable[[], bool],
) -> None:
    """Solve the jobs in worker processes.

    Only as many jobs are submitted as there are workers, so that a cancelled
    run has nothing waiting in the pool's queue.
    """
    queue = iter(jobs)
    executor = ProcessPoolExecutor(max_workers=min(workers, len(jobs)))
    running = set()
    try:
        while True:
            while len(running) < workers and not cancelled():
                job = next(queue, None)
                if job is None:
                    break
                running.add(executor.submit(solve, job))
            if not running:
                break
            done, running = wait(
                running, timeout=_POLL_SECONDS, return_when=FIRST_COMPLETED
            )
            for future in done:
                finish(future.result())
    except BrokenProcessPool:
        executor.shutdown(wait=False, cancel_futures=True)
        raise ConfigurationError(
            "A worker process died. Likely causes: build_problem or a start "
            "cannot be imported in a new process, the calling script lacks an "
            'if __name__ == "__main__" guard, or memory ran out. Use workers=1 '
            "to see the underlying error."
        ) from None
    except BaseException:
        # do not wait for the runs that are already solving
        executor.shutdown(wait=False, cancel_futures=True)
        raise
    executor.shutdown()
