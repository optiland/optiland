"""One optimization run inside the calculation process.

Holds the progress, cancellation and preview plumbing of
:func:`optiland_gui.services.optimization_jobs.optimize`, which is the public
entry point; the observer and cancel token are re-exported there.
"""

from __future__ import annotations

import importlib
import inspect
import logging
import math
import time
from typing import TYPE_CHECKING, Any

import optiland.backend as be
from optiland.optimization.observers import CancelToken

from ._configuration_problem import build_joint_run
from ._optimization_inputs import build_problem
from .job_records import OpticSnapshot, check_cancelled

if TYPE_CHECKING:
    from collections.abc import Callable
    from threading import Event

    from optiland.optimization import OptimizationProblem
    from optiland.optimization.state import OptimizationResult, OptimizationState

    from ._configuration_problem import JointRun

logger = logging.getLogger(__name__)

#: Minimum seconds between progress messages, so at most 10 per second.
PROGRESS_INTERVAL = 0.1


class EventCancelToken(CancelToken):
    """A :class:`CancelToken` that reads the job's own cancellation event.

    The calculation process signals cancellation through one event per job.
    This token exposes that event to the native solvers, which then stop
    cleanly at the next accepted step.

    Args:
        event: The job's cancellation event.
    """

    def __init__(self, event: Event) -> None:
        super().__init__()
        self._job_event = event

    def cancel(self) -> None:
        """Request cancellation of the job."""
        self._job_event.set()

    def reset(self) -> None:
        """Clear the job's cancellation request."""
        self._job_event.clear()

    @property
    def cancelled(self) -> bool:
        """True once the job has been cancelled."""
        return self._job_event.is_set()


class StepObserver:
    """Forward each accepted step as ``(iteration, evaluations, merit, x)``.

    ``merit`` is the RSS, ``sqrt(sum(r ** 2))``, as in the job's other
    reports; ``x`` is the scaled variable vector.

    Args:
        publish: Receives one call per accepted step.
    """

    def __init__(self, publish: Callable[[int, int, float, list[float]], None]) -> None:
        self._publish = publish

    def on_start(self, state: OptimizationState) -> None:
        """Do nothing; the job reports the starting design itself."""

    def on_step(self, state: OptimizationState) -> None:
        """Publish the accepted step."""
        self._publish(
            int(state.iteration),
            int(state.n_evals),
            math.sqrt(max(float(state.value), 0.0)),
            [float(value) for value in be.to_numpy(state.x).ravel()],
        )

    def on_end(self, state: OptimizationState, result: OptimizationResult) -> None:
        """Do nothing; the job reports the final design itself."""


def _import_optimizer(path: str) -> type:
    """Import an optimizer class from a ``"module:Qual.Name"`` path.

    Args:
        path: Module and qualified class name, separated by a colon.

    Returns:
        The optimizer class.
    """
    module, name = path.split(":", 1)
    optimizer_type = importlib.import_module(module)
    for component in name.split("."):
        optimizer_type = getattr(optimizer_type, component)
    return optimizer_type


def _rename_scipy_kwargs(optimizer_name: str, kwargs: dict) -> None:
    """Translate the shared ``maxiter``/``disp`` names for SciPy global solvers.

    Args:
        optimizer_name: Class name of the optimizer.
        kwargs: The ``optimize`` keyword arguments, changed in place.
    """
    if optimizer_name == "SHGO":
        if "maxiter" in kwargs:
            kwargs["iters"] = kwargs.pop("maxiter")
        if "disp" in kwargs:
            kwargs["options"] = {
                **kwargs.get("options", {}),
                "disp": kwargs.pop("disp"),
            }
    elif optimizer_name == "BasinHopping" and "maxiter" in kwargs:
        kwargs["niter"] = kwargs.pop("maxiter")


def _merit_of(value: Any, residuals: bool, squared: bool) -> float:
    """Convert one evaluation result to the RSS merit.

    Args:
        value: What the wrapped objective returned.
        residuals: ``value`` is a residual vector.
        squared: ``value`` is a sum of squares.
    """
    if residuals:
        return float(be.to_numpy(be.linalg.norm(be.array(value))))
    return math.sqrt(max(float(value), 0.0)) if squared else float(value)


def _bound_violations(
    problem: OptimizationProblem, definitions: list[dict]
) -> list[str]:
    """Return the indices of variables that ended outside their bounds.

    Several exposed SciPy methods ignore bounds, so a success flag alone cannot
    authorize committing a prescription outside the user's constraints.

    Args:
        problem: The solved problem.
        definitions: The variable definitions, in problem order.

    Raises:
        ValueError: If a variable ended with a non-finite value.
    """
    violations = []
    for index, (variable, definition) in enumerate(
        zip(problem.variables, definitions, strict=True)
    ):
        value = float(variable.variable.get_value())
        if not math.isfinite(value):
            raise ValueError(f"Variable {index} has a non-finite final value.")
        lower, upper = definition.get("min_val"), definition.get("max_val")
        tolerance = 1e-9 * max(1.0, abs(value))
        below = lower is not None and value < lower - tolerance
        above = upper is not None and value > upper + tolerance
        if below or above:
            violations.append(str(index))
    return violations


class OptimizeRun:
    """Build, run and validate one candidate; never touches the live document.

    Args:
        parameters: ``variables``, ``operands``, ``operand_metadata``,
            ``optimizer``, ``optimizer_kwargs`` and optionally ``preview`` and
            ``configurations``, see :func:`build_joint_run`.
        progress: Worker progress reporter.
        cancelled: The job's cancellation event.
        started: ``time.monotonic()`` at the start of the job.
    """

    def __init__(
        self,
        parameters: dict,
        progress: Callable[..., None],
        cancelled: Event,
        started: float,
    ) -> None:
        self._parameters = parameters
        self._progress = progress
        self._cancelled = cancelled
        self._started = started
        self._optic = None
        self._problem = None
        self._definitions: list[dict] = []
        self._joint: JointRun | None = None
        self._original_update = None
        self._counters = {"evaluations": 0, "callbacks": 0}
        self._last_report = -math.inf
        self._last_preview = -math.inf
        self._latest_merit = 0.0
        self._best_merit = 0.0

    def execute(self, snapshot: OpticSnapshot) -> dict:
        """Run the optimization on a restored copy of ``snapshot``.

        Args:
            snapshot: The detached starting design.

        Returns:
            The candidate snapshot, merits, convergence flag and counters. A
            run over configurations adds ``configurations``, the solved table,
            and ``configuration_merits``, the initial and final merit by id.
        """
        parameters = self._parameters
        check_cancelled(self._cancelled)
        self._progress("Preparing optimization")
        self._prepare(snapshot)
        self._original_update = self._problem.update_optics
        self.update()
        initial_merit = float(self._problem.rss())
        if self._joint is not None:
            self._joint.begin()
        optimizer_type = _import_optimizer(parameters["optimizer"])
        optimizer = optimizer_type(self._problem)
        self._latest_merit = initial_merit
        self._best_merit = initial_merit
        kwargs = self._solver_kwargs(optimizer, optimizer_type)
        check_cancelled(self._cancelled)
        self.report(force=True, accepted=True)
        result = optimizer.optimize(**kwargs)
        check_cancelled(self._cancelled)
        self.update()
        return self._outcome(result, initial_merit)

    def _prepare(self, snapshot: OpticSnapshot) -> None:
        """Build the problem, joint if the lens has configurations."""
        parameters = self._parameters
        if "configurations" in parameters:
            self._joint = build_joint_run(snapshot, parameters)
            self._optic = self._joint.optic
            self._problem = self._joint.problem
            self._definitions = self._joint.definitions
            return
        self._optic = snapshot.restore()
        self._definitions = parameters["variables"]
        self._problem = build_problem(
            self._optic,
            self._definitions,
            parameters["operands"],
            parameters["operand_metadata"],
        )

    def update(self) -> None:
        """Update the optic, with cancellation checks on both sides."""
        check_cancelled(self._cancelled)
        self._original_update()
        check_cancelled(self._cancelled)

    def report(
        self, force: bool = False, x: list[float] | None = None, accepted: bool = False
    ) -> None:
        """Report progress; ``accepted`` marks a design worth previewing.

        Trial points of line searches and finite differences are never drawn:
        only the starting design and accepted iterates are.

        Args:
            force: Report even inside the throttle interval.
            x: The scaled variable vector; read from the problem if None.
            accepted: Whether the design is an accepted iterate.
        """
        now = time.monotonic()
        preview = self._parameters.get("preview", {})
        # The layout refresh is time based; the first report carries the
        # starting design so the monitor can draw it as a reference.
        interval = 1.0 / max(float(preview.get("frequency", 3)), 0.1)
        preview_due = (
            bool(preview.get("enabled"))
            and accepted
            and now - self._last_preview >= interval
        )
        # An accepted step due for a preview frame is never dropped by the
        # progress throttle.
        if (
            not force
            and not preview_due
            and now - self._last_report < PROGRESS_INTERVAL
        ):
            return
        self._last_report = now
        if x is None:
            x = [
                float(be.to_numpy(variable.value))
                for variable in self._problem.variables
            ]
        # Only the scaled vector crosses to the GUI, which applies it to its
        # own copy of the optic.
        details = {
            **self._counters,
            "iteration": self._counters["callbacks"],
            "merit": self._latest_merit,
            "elapsed": now - self._started,
            "x": x,
        }
        if preview_due:
            self._attach_preview(details, preview)
        if self._joint is not None and accepted:
            self._joint.report(details, now)
        self._progress("Optimizing", details=details)

    def _attach_preview(self, details: dict, preview: dict) -> None:
        """Add the live layout of the current design to a progress message.

        Args:
            details: The progress details, changed in place.
            preview: The preview options.
        """
        from .layout_tasks import prepare_2d

        try:
            # The viewer's own ray settings, so the preview shows the ray
            # set the layout shows.
            details["preview"] = prepare_2d(
                OpticSnapshot.capture(self._optic),
                {
                    "num_rays": int(preview.get("num_rays", 3)),
                    "distribution": str(preview.get("distribution", "line_y")),
                },
                self._check_preview_progress,
                self._cancelled,
            )
        except Exception as exc:
            logger.debug("No preview of the trial.", exc_info=True)
            check_cancelled(self._cancelled)
            details["preview_error"] = str(exc)
        self._last_preview = time.monotonic()

    def _check_preview_progress(self, *args: Any, **kwargs: Any) -> None:
        """Let the layout task observe cancellation."""
        check_cancelled(self._cancelled)

    def _wrap_objective(
        self, function: Callable, residuals: bool = False, squared: bool = False
    ) -> Callable:
        """Wrap an evaluation boundary with cancellation and progress.

        Args:
            function: The objective to wrap.
            residuals: It returns a residual vector.
            squared: It returns a sum of squares.

        Returns:
            The wrapped callable.
        """

        def evaluate(*args: Any, **kwargs: Any) -> Any:
            check_cancelled(self._cancelled)
            value = function(*args, **kwargs)
            check_cancelled(self._cancelled)
            self._counters["evaluations"] += 1
            self._latest_merit = _merit_of(value, residuals, squared)
            # Without an accepted-step hook, a new best point stands in for one.
            improved = self._latest_merit < self._best_merit
            if improved:
                self._best_merit = self._latest_merit
            self.report(accepted=improved)
            return value

        return evaluate

    def callback(self, *args: Any, **kwargs: Any) -> None:
        """Count a SciPy iteration and adopt the solver's own iterate.

        The iterate is not marked as accepted: ``_wrap_objective`` already
        did that when it was evaluated, and the latest merit here belongs to
        a later trial, such as a finite-difference step.
        """
        check_cancelled(self._cancelled)
        self._counters["callbacks"] += 1
        if args:
            try:
                x = [float(v) for v in be.to_numpy(be.array(args[0])).ravel()]
            except (TypeError, ValueError):
                x = []
            if len(x) == len(self._problem.variables):
                # The solver's own iterate, not the last trial it evaluated.
                for variable, value in zip(self._problem.variables, x, strict=True):
                    variable.update(value)
        self.report()

    def step(
        self, iteration: int, evaluations: int, merit: float, x: list[float]
    ) -> None:
        """Report one accepted step of a native solver."""
        self._counters["callbacks"] = iteration
        self._counters["evaluations"] = evaluations
        self._latest_merit = merit
        for variable, value in zip(self._problem.variables, x, strict=True):
            variable.update(value)
        self.report(x=x, accepted=True)

    def _solver_kwargs(self, optimizer: Any, optimizer_type: type) -> dict:
        """Build the ``optimize`` arguments and hook up cancellation.

        Args:
            optimizer: The optimizer instance.
            optimizer_type: Its class.

        Returns:
            The keyword arguments for ``optimizer.optimize``.
        """
        kwargs = dict(self._parameters["optimizer_kwargs"])
        signature = inspect.signature(optimizer.optimize)
        if "observers" in signature.parameters:
            # Native solvers report accepted steps and stop cleanly through the
            # token. A raise inside their evaluator would only reject one trial.
            kwargs["observers"] = [StepObserver(self.step)]
            kwargs["cancel_token"] = EventCancelToken(self._cancelled)
        else:
            self._problem.update_optics = self.update
            self._wrap_evaluation(optimizer, optimizer_type)
        _rename_scipy_kwargs(optimizer_type.__name__, kwargs)
        if "workers" in signature.parameters:
            # The shared executor already isolates this owned problem. Nested
            # pools would copy its state and escape the coordinator's
            # cancellation policy.
            kwargs["workers"] = 1
        if "callback" in signature.parameters:
            kwargs["callback"] = self.callback
        if "plot" in signature.parameters:
            kwargs["plot"] = False
        return kwargs

    def _wrap_evaluation(self, optimizer: Any, optimizer_type: type) -> None:
        """Wrap the outer evaluation boundary of a legacy optimizer.

        Least-squares catches exceptions from individual operands, so
        cancellation inside ``op.fun`` alone would be swallowed.

        Args:
            optimizer: The optimizer instance, changed in place.
            optimizer_type: Its class.
        """
        if hasattr(optimizer, "_compute_residuals_vector"):
            optimizer._compute_residuals_vector = self._wrap_objective(
                optimizer._compute_residuals_vector, residuals=True
            )
        elif optimizer_type.__name__ == "OrthogonalDescent":
            self._problem.rss = self._wrap_objective(self._problem.rss)
        else:
            optimizer._fun = self._wrap_objective(optimizer._fun, squared=True)

    def _outcome(self, result: Any, initial_merit: float) -> dict:
        """Validate the final design and assemble the job result.

        Args:
            result: What the optimizer returned; may be ``None``-like.
            initial_merit: RSS of the starting design.

        Returns:
            The job result dict.

        Raises:
            ValueError: If the final merit or a variable is not finite.
        """
        final_merit = float(self._problem.rss())
        if not math.isfinite(final_merit):
            hint = "" if self._joint is None else self._joint.failure_hint()
            raise ValueError(f"Optimization produced a non-finite final merit.{hint}")
        # Some public algorithms return no convergence result. Preserve their
        # finite candidate for explicit review instead of inventing a
        # convergence outcome.
        converged = bool(getattr(result, "success", False))
        message = str(
            getattr(result, "message", "Algorithm returned no convergence status.")
        )
        violations = _bound_violations(self._problem, self._definitions)
        if violations:
            converged = False
            message = (
                "Candidate violates configured bounds for variable(s) "
                + ", ".join(violations)
                + ". "
                + message
            )
        return {
            "candidate": OpticSnapshot.capture(self._optic),
            "initial_merit": initial_merit,
            "final_merit": final_merit,
            "converged": converged,
            "message": message,
            "iterations": getattr(result, "nit", None),
            "evaluations": int(getattr(result, "nfev", self._counters["evaluations"])),
            "elapsed": time.monotonic() - self._started,
            **({} if self._joint is None else self._joint.results()),
        }
