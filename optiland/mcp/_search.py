"""Running the searches of the MCP server, optimize and explore.

Both stop at a time limit and return the best result so far. A result always
says in plain words whether the lens meets the spec and what is missing.

Kramer Harrison, 2026
"""

from __future__ import annotations

import contextlib
import copy
import time
import warnings
from typing import TYPE_CHECKING, Any

import optiland.backend as be
from optiland.design import ExploreOptions, Status, explore, metric_registry
from optiland.diagnostics import check_system
from optiland.optimization import CancelToken, MultiStartOptions, multi_start
from optiland.samples.objectives import CookeTriplet

if TYPE_CHECKING:
    from collections.abc import Iterator

    from optiland.design import Exploration, LensSpec, RequirementResult, SpecReport
    from optiland.optic import Optic
    from optiland.optimization import MultiStartRun, OptimizationProblem

# Long enough for one optimize call with MTF requirements, and short enough
# that a client does not have to wait for many minutes.
SECONDS = 180.0
EVALUATIONS_PER_SOLVE = 400

_CANCELLED = "The search was cancelled. No lens was kept."


class SearchToken(CancelToken):
    """Stops a search when the client cancels it or its time is up."""

    def __init__(self, client: CancelToken, seconds: float | None = None) -> None:
        """Start the clock.

        Args:
            client: The token the client cancels.
            seconds: Time allowed; the limit of the server if None.
        """
        super().__init__()
        self._client = client
        self._end = time.monotonic() + (SECONDS if seconds is None else seconds)

    @property
    def out_of_time(self) -> bool:
        """Whether the time is up."""
        return time.monotonic() >= self._end

    @property
    def cancelled(self) -> bool:
        """Whether the search must stop, for either reason."""
        return self._client.cancelled or self.out_of_time

    def raise_if_cancelled(self) -> None:
        """Raise ValueError if the client cancelled; nobody reads the result."""
        if self._client.cancelled:
            raise ValueError(_CANCELLED)


def optimize_lens(
    lens: Optic, spec: LensSpec, max_evaluations: int, token: SearchToken
) -> tuple[Optic, dict[str, Any]]:
    """Optimize a copy of a lens towards a spec.

    Args:
        lens: The lens; it is not changed.
        spec: The requirements.
        max_evaluations: Budget of residual evaluations.
        token: Stops the search.

    Returns:
        The best lens found, which is an unchanged copy if nothing was better,
        and the rest of the tool result.

    Raises:
        ValueError: If the lens cannot be optimized, a single step would take
            too long, or the client cancelled.
    """
    token.raise_if_cancelled()
    _check_can_optimize(lens)
    with _notes() as notes:
        run = _run(lens, spec, max_evaluations, token)
        improved = run.optic is not None and run.merit < run.initial_merit
        better = run.optic if improved else copy.deepcopy(lens)
        report = spec.evaluate(better)
    token.raise_if_cancelled()  # judging can take long

    sentences = [_verdict(report)]
    if not improved:
        sentences.append("The search found no better lens; this is a copy of the old.")
    stopped_by = None
    if not run.success and run.n_evals >= max_evaluations:
        stopped_by = "evaluations"
        sentences.append(
            f"The limit of {max_evaluations} evaluations ended the search before "
            "it converged."
        )
    elif not run.success and token.out_of_time:
        stopped_by = "time"
        sentences.append(_out_of_time("before the search converged"))
    return better, {
        "passed": report.passed,
        "merit_before": run.initial_merit,
        "merit_after": run.merit if improved else run.initial_merit,
        "evaluations": run.n_evals,
        "stopped_by": stopped_by,
        "message": " ".join(sentences),
        "notes": notes,
        "report": report.to_dict(),
    }


def _run(
    lens: Optic, spec: LensSpec, max_evaluations: int, token: SearchToken
) -> MultiStartRun:
    """Solve the problem of the spec on a copy of the lens.

    Raises:
        ValueError: As :func:`optimize_lens`.
    """
    try:
        problem = spec.problem(copy.deepcopy(lens))
    except (ValueError, ArithmeticError) as error:
        raise ValueError(f"The lens cannot be optimized: {error}") from error
    _check_step_time(problem)
    options = MultiStartOptions(maxiter=max_evaluations)
    runs = multi_start([lens], spec.problem, options, cancel_token=token)
    token.raise_if_cancelled()
    if not runs:
        raise ValueError(_out_of_time("before the search could start"))
    if runs.best.optic is None:
        raise ValueError(f"The lens cannot be optimized: {runs.best.stop_reason}")
    return runs.best


def explore_spec(
    spec: LensSpec, n: int, seed: int | None, token: SearchToken
) -> tuple[Exploration, dict[str, Any]]:
    """Generate, optimize and rank lenses for a spec.

    Args:
        spec: The requirements.
        n: Number of lenses to generate.
        seed: Seed of the generator.
        token: Stops the search.

    Returns:
        The ranked candidates, and the rest of the tool result.

    Raises:
        ValueError: If there is no candidate, protolens is missing, a single
            step would take too long, or the client cancelled.
    """
    token.raise_if_cancelled()
    with _notes() as notes:
        # The lenses do not exist yet. One of the usual size shows whether the
        # requirements are affordable, before minutes go into generating.
        _check_step_time(spec.problem(CookeTriplet()))
        options = ExploreOptions(n=n, seed=seed, maxiter=EVALUATIONS_PER_SOLVE)
        try:
            found = explore(spec, options, cancel_token=token)
        except ImportError as error:
            raise ValueError(
                f"{str(error).rstrip('.')}. Then restart this server. The other tools "
                "work without it."
            ) from error
        except RuntimeError as error:  # includes StartingPointError
            raise ValueError(f"explore found no lens: {error}") from error
    token.raise_if_cancelled()
    if not found:
        raise ValueError(_out_of_time("before there was any lens"))

    if found.passed:
        count = sum(candidate.report.passed for candidate in found)
        sentences = [f"{count} of {len(found)} candidates meet the spec."]
    else:
        sentences = [
            "No candidate meets the spec, which is common for a demanding one. "
            f"For the best candidate: {_verdict(found.best.report)}"
        ]
    if found.cancelled:
        sentences.append(
            _out_of_time("so some candidates may not be fully optimized")
            + " Ask for fewer lenses, or call optimize on the best handle."
        )
    return found, {
        "passed": found.passed,
        "stopped_by": "time" if found.cancelled else None,
        "message": " ".join(sentences),
        "notes": notes,
    }


@contextlib.contextmanager
def _notes() -> Iterator[list[str]]:
    """Collect the warnings meant for the user, each once.

    The list is filled when the block ends.
    """
    notes: list[str] = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        yield notes
    texts = [str(w.message) for w in caught if issubclass(w.category, UserWarning)]
    notes.extend(dict.fromkeys(texts))


def _check_can_optimize(lens: Optic) -> None:
    """Refuse a lens that is incomplete or has a negative gap.

    The problem of a spec keeps every gap at 0 or more, which would fold a
    mirror system up before the first step.

    Raises:
        ValueError: If the lens cannot be optimized.
    """
    if not check_system(lens).ok:
        raise ValueError(
            "This lens cannot be optimized until it is complete. Call "
            "check_lens for what is missing and how to fix it."
        )
    gaps = range(1, lens.surfaces.num_surfaces - 1)
    if any(be.any(lens.surfaces.get_thickness(gap) < 0) for gap in gaps):
        raise ValueError(
            "optimize works on lenses only. This system has a negative thickness, "
            "as after a mirror."
        )


def _check_step_time(problem: OptimizationProblem) -> None:
    """Refuse a problem whose single steps would outlast the time limit.

    A search looks at its token only between steps, and a step evaluates every
    operand once per variable. Many MTF requirements can make that an hour.

    Args:
        problem: The problem; its operands are evaluated once, or until it is
            clear that they take too long.

    Raises:
        ValueError: If a step would take too long.
    """
    evaluations = len(problem.variables) + 1
    start = time.monotonic()
    for number, operand in enumerate(problem.operands):
        try:
            operand.fun()
        except (ValueError, ArithmeticError):
            return  # the lens cannot be traced; the search explains that
        if number == 0:
            start = time.monotonic()  # the first one also loads glass data
        elif (time.monotonic() - start) * evaluations > SECONDS:
            raise ValueError(
                "Optimizing for this spec is too slow: one step would take longer "
                f"than the time limit of {SECONDS:g} s. Give fewer requirements, "
                "most of all on MTF, or use the option wavelength='primary'."
            )


def _out_of_time(consequence: str) -> str:
    return f"The time limit of {SECONDS:g} s was reached, {consequence}."


def _verdict(report: SpecReport) -> str:
    """Say whether the lens meets the spec, and what is missing."""
    if report.passed:
        return "The lens meets the spec."
    failed = [r for r in report if r.status is not Status.PASS]
    text = f"The lens does not meet the spec: {'; '.join(map(_shortfall, failed))}."
    if {"fno", "hfov_deg"} & {r.requirement.metric for r in failed}:
        text += (
            " The F-number follows from the focal length and the aperture; no tool "
            "changes the aperture and fields of a lens."
        )
    return text


def _shortfall(result: RequirementResult) -> str:
    """Name a requirement that is not met, with its value and limit."""
    requirement = result.requirement
    name = metric_registry.get(requirement.metric).label
    text = f"{name} ({requirement.metric})"
    if "frequency" in requirement.options:
        text += f" at {requirement.options['frequency']:g} cycles/mm"
    if result.value is None:
        return f"{text} could not be measured ({result.message})"
    limits = [
        f"{words} {limit:.6g}"
        for words, limit in (
            ("at least", requirement.min),
            ("at most", requirement.max),
        )
        if limit is not None
    ]
    unit = f" {result.unit}" if result.unit else ""
    return f"{text} is {result.value:.6g}{unit}, needs {' and '.join(limits)}{unit}"
