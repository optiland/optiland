"""Multi-start optimization.

Solves the same kind of problem from many starting lenses with
:func:`~optiland.optimization.minimize` and ranks what each one reached.

Experimental: built on the optimization facade, subject to change.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from optiland.optimization._kicks import draw_kick, kick_box, read_values
from optiland.optimization._multistart_run import (
    MultiStartOptions,
    MultiStartRun,
    Outcome,
    ProblemBuilder,
    check_options,
    check_picklable,
    run_parallel,
    solve,
)
from optiland.optimization.failure import ConfigurationError
from optiland.rays.ray_aiming._warnings import silent_aiming

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from optiland.optic.optic import Optic
    from optiland.optimization.observers.cancel import CancelToken
    from optiland.optimization.problem import OptimizationProblem

_MAX_REDRAWS = 10


class MultiStartResult(Sequence):
    """The runs of :func:`multi_start`, best first. *Experimental.*

    Runs that meet their hard constraints come first, ordered by merit. Runs
    that violate a constraint follow, ordered by their largest violation,
    however low their merit is. Failed runs come last.

    Merits are comparable only if the problem builder gives every start the
    same operands.

    Args:
        outcomes: The finished runs, in any order. Built by ``multi_start``.
    """

    def __init__(self, outcomes: Sequence[Outcome]) -> None:
        """Rank the finished runs."""
        self._outcomes = sorted(outcomes, key=Outcome.rank_key)

    def __getitem__(self, index: int | slice) -> MultiStartRun | list[MultiStartRun]:
        """Return the run at a zero-based position, or a list for a slice."""
        if isinstance(index, slice):
            return [outcome.run for outcome in self._outcomes[index]]
        return self._outcomes[index].run

    def __len__(self) -> int:
        """Return the number of finished runs."""
        return len(self._outcomes)

    @property
    def best(self) -> MultiStartRun:
        """The first run of the ranking. It failed only if every run did.

        Raises:
            IndexError: If the result holds no runs (cancelled before any).
        """
        if not self._outcomes:
            raise IndexError("The result holds no runs; it was cancelled.")
        return self[0]

    def summary(self) -> pd.DataFrame:
        """Return one row per run, best first.

        Returns:
            A table indexed by ``rank`` (from 1) with the columns ``start``,
            ``merit``, ``initial_merit``, ``success``, ``n_evals`` and
            ``stop_reason``.
        """
        columns = ["merit", "initial_merit", "success", "n_evals", "stop_reason"]
        rows = [
            {"start": run.index, **{name: getattr(run, name) for name in columns}}
            for run in self
        ]
        index = pd.RangeIndex(1, len(rows) + 1, name="rank")
        return pd.DataFrame(rows, columns=["start", *columns], index=index)

    def apply(self, problem: OptimizationProblem, rank: int = 1) -> None:
        """Write the variable values of one run into the caller's own optic.

        Only the variables are written, followed by an update of the optics
        (pickups and solves). Build ``problem`` with the same builder, so that
        its variables match those of the run.

        Args:
            problem: A problem on the optic to change.
            rank: Which run, 1 being the best.

        Raises:
            ValueError: If there is no run of that rank, the run failed, or the
                variables of ``problem`` differ in number or type from those of
                the run. The optic is then unchanged.
        """
        if not 1 <= rank <= len(self):
            raise ValueError(f"rank must be between 1 and {len(self)}, got {rank}.")
        outcome = self._outcomes[rank - 1]
        if outcome.run.optic is None:
            raise ValueError(
                f"The run of rank {rank} failed: {outcome.run.stop_reason}"
            )
        kinds = tuple(var.type for var in problem.variables)
        if kinds != outcome.kinds:
            raise ValueError(
                f"The problem's variables {list(kinds)} do not match the "
                f"variables of the run {list(outcome.kinds)}."
            )
        for var, value in zip(problem.variables, outcome.values, strict=True):
            var.update(value)
        problem.update_optics()

    def view(
        self, figsize: tuple[float, float] = (7, 4), *, show: bool = True
    ) -> tuple[Figure, Axes]:
        """Plot the initial and final merit of every run against its rank.

        Failed runs have no point.

        Args:
            figsize: Figure size in inches.
            show: Whether to call ``plt.show()``.

        Returns:
            The figure and its axes.
        """
        ranks = np.arange(1, len(self) + 1)
        initial = np.array([run.initial_merit for run in self], dtype=float)
        final = np.array([run.merit for run in self], dtype=float)

        fig, ax = plt.subplots(figsize=figsize)
        ax.plot(ranks, initial, "o", mfc="none", color="0.5", label="start")
        ax.plot(ranks, final, "o", color="C0", label="optimized")
        if np.any(final > 0):
            ax.set_yscale("log")
        ax.set_xticks(ranks)
        ax.set_xlabel("Rank")
        ax.set_ylabel("Merit")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        if show:
            plt.show()
        return fig, ax


@silent_aiming
def multi_start(
    starts: Sequence[Optic],
    build_problem: ProblemBuilder,
    options: MultiStartOptions | None = None,
    *,
    callback: Callable[[int, int, MultiStartRun], None] | None = None,
    cancel_token: CancelToken | None = None,
) -> MultiStartResult:
    """Optimize many starting lenses and rank the results. *Experimental.*

    Each run copies its start, builds a problem for the copy and solves it with
    :func:`~optiland.optimization.minimize`. The caller's optics never change.

    A run that raises ``ConfigurationError``, ``OptimizationFailure``,
    ``ValueError``, ``ArithmeticError`` or ``numpy.linalg.LinAlgError`` is
    recorded as failed, and the other starts still run.

    Args:
        starts: Starting lenses.
        build_problem: Returns the optimization problem for one lens: operands
            and variables that refer to the lens it is given. It should give
            every start the same operands, else merits are not comparable.
        options: How to solve each start; the defaults if None.
        callback: Called as ``callback(index, total, run)`` in the calling
            process when a start finishes, with ``index`` its position in
            ``starts``. With ``workers > 1`` the order is that of completion.
        cancel_token: Stops cleanly once set: queued starts are not run and the
            finished runs are returned. With one worker it also stops the
            running solve, which is returned as it stands; worker processes
            finish the solves they have started.

    Returns:
        A :class:`MultiStartResult`, best run first.

    Raises:
        ConfigurationError: For no starts, an unknown method or option, an
            invalid option value, or a builder that cannot be pickled with
            ``workers > 1``. Nothing has run then.
    """
    options = options or MultiStartOptions()
    starts = list(starts)
    if not starts:
        raise ConfigurationError("starts is empty.")
    check_options(options)

    total = len(starts)
    outcomes: list[Outcome] = []

    def finish(outcome: Outcome) -> None:
        outcomes.append(outcome)
        if callback is not None:
            callback(outcome.run.index, total, outcome.run)

    def cancelled() -> bool:
        return cancel_token is not None and cancel_token.cancelled

    if options.workers > 1:
        check_picklable(build_problem)
        jobs = [(i, start, build_problem, options) for i, start in enumerate(starts)]
        run_parallel(jobs, options.workers, finish, cancelled)
    else:
        for index, start in enumerate(starts):
            if cancelled():
                break
            job = (index, start, build_problem, options)
            finish(solve(job, cancel_token))
    return MultiStartResult(outcomes)


def perturbed_starts(
    optic: Optic,
    build_problem: ProblemBuilder,
    n: int,
    *,
    spread: float = 0.1,
    seed: int | None = None,
) -> list[Optic]:
    """Return ``n`` starting lenses scattered around one lens. *Experimental.*

    The first is an unperturbed copy. Each other copy has every variable of its
    problem moved by the kick of
    :class:`~optiland.optimization.IteratedLocalSearch`: a uniform step of up
    to ``spread`` times the width of the variable's scaled bounds, clipped to
    them, or up to ``spread`` in scaled units without bounds. A kick with a
    non-finite merit is redrawn up to 10 times.

    Args:
        optic: The lens to start from. It is not changed.
        build_problem: Returns the optimization problem for one lens, whose
            variables are the ones to move. They must be continuous.
        n: Number of starts, at least 1.
        spread: Largest step, relative to each variable's scaled bound width.
        seed: Seed of the kicks. Start ``i`` depends only on the seed and ``i``.

    Returns:
        The starting lenses.

    Raises:
        ConfigurationError: For ``n < 1``, a ``spread`` that is not positive, a
            problem without continuous variables, or a start for which no kick
            had a finite merit (lower ``spread``).
    """
    if n < 1:
        raise ConfigurationError(f"n must be >= 1, got {n}.")
    if not 0 < spread < np.inf:
        raise ConfigurationError(f"spread must be positive and finite, got {spread}.")

    starts = [copy.deepcopy(optic)]
    for i, kick_seed in enumerate(np.random.SeedSequence(seed).spawn(n - 1), 1):
        lens = copy.deepcopy(optic)
        problem = build_problem(lens)
        _check_variables(problem)
        rng = np.random.default_rng(kick_seed)
        box = kick_box(problem, spread)
        if not draw_kick(problem, rng, read_values(problem), box, _MAX_REDRAWS):
            raise ConfigurationError(
                f"No kick for start {i} had a finite merit in "
                f"{_MAX_REDRAWS + 1} draws; lower spread (now {spread})."
            )
        starts.append(lens)
    return starts


def _check_variables(problem: OptimizationProblem) -> None:
    """Raise unless the problem has variables that can be kicked."""
    if not problem.variables:
        raise ConfigurationError("The problem has no variables.")
    if any(isinstance(var.value, str) for var in problem.variables):
        raise ConfigurationError("Perturbed starts need continuous variables.")


__all__ = [
    "MultiStartOptions",
    "MultiStartResult",
    "MultiStartRun",
    "ProblemBuilder",
    "multi_start",
    "perturbed_starts",
]
