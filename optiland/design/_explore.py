"""Search for a lens that meets a spec: :func:`explore`.

All names here are *Experimental*.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, overload

import pandas as pd

from optiland.design._report import Status
from optiland.design._results import StartingPointError
from optiland.design._spec_problem import (
    BaseBuilder,
    SpecBuilder,
    describe,
    warn_without_operand,
    without_operand,
)
from optiland.design._starting_points import starting_points
from optiland.diagnostics import check_system
from optiland.optimization import (
    IteratedLocalSearch,
    MultiStartOptions,
    multi_start,
)
from optiland.optimization._multistart_run import check_options
from optiland.optimization.failure import OptimizationFailure

if TYPE_CHECKING:
    from optiland.design._report import SpecReport
    from optiland.design._spec import LensSpec
    from optiland.optic import Optic
    from optiland.optimization import CancelToken
    from optiland.optimization.multistart import ProblemBuilder

# The fields of the lens set this value, not its design. Its limit sits a
# millionth below the field asked for, so it would be the smallest margin of
# every lens that passes, and candidates would be ranked by rounding errors.
_SET_BY_FIELDS = "hfov_deg"

# What a lens that cannot be traced raises. Anything else is a bug.
_SOLVE_FAILURES = (OptimizationFailure, ValueError, ArithmeticError)


@dataclass(frozen=True)
class ExploreOptions:
    """How :func:`explore` searches. *Experimental*.

    Attributes:
        n: Number of lenses to generate. Not used with ``starts``.
        n_elements: Element count, or an inclusive ``(min, max)`` range, of
            the generated lenses.
        catalogs: Glass catalogs of the generated lenses.
        effort: Effort of :func:`starting_points`: ``"auto"``, ``"fast"`` or
            ``"standard"``.
        seed: Seed of the generator and of the kicks.
        device: Torch device of the generator.
        maxiter: Residual evaluations of each local solve. Each candidate has
            two solves, and each kick one more.
        kicks: Rounds of iterated local search on the best candidate; 0 for
            none.
        workers: Processes for the local solves, 1 to 8. More than 1 needs the
            NumPy backend, and a script must then call ``explore`` under
            ``if __name__ == "__main__"``.
    """

    n: int = 8
    n_elements: int | tuple[int, int] | None = None
    catalogs: Sequence[str] | None = None
    effort: str = "auto"
    seed: int | None = None
    device: str | None = None
    maxiter: int = 400
    kicks: int = 0
    workers: int = 1


@dataclass(frozen=True)
class ExploreProgress:
    """How far :func:`explore` is. *Experimental*.

    Attributes:
        stage: ``"generate"``, ``"optimize"``, ``"refine"`` or ``"evaluate"``.
        done: Finished steps of this stage. The first call of a stage has 0.
        total: Steps of this stage.
    """

    stage: str
    done: int
    total: int


@dataclass(frozen=True)
class Candidate:
    """One lens that :func:`explore` found. *Experimental*.

    Attributes:
        rank: 1 for the best candidate.
        optic: The lens.
        report: The verdict on exactly this lens.
        source: ``"protolens"`` for a generated lens, ``"start"`` for one that
            the caller gave.
    """

    rank: int
    optic: Optic
    report: SpecReport
    source: str


class Exploration(Sequence):
    """The candidates of :func:`explore`, best first. *Experimental*.

    Attributes:
        spec: The spec that was explored.
        cancelled: Whether the run was cancelled, so that some candidates may
            be missing or not fully optimized.
    """

    def __init__(
        self,
        spec: LensSpec,
        candidates: Sequence[Candidate],
        cancelled: bool = False,
    ) -> None:
        """Initialize the result.

        Args:
            spec: The spec that was explored.
            candidates: The candidates, best first.
            cancelled: Whether the run was cancelled.
        """
        self.spec = spec
        self.cancelled = cancelled
        self._candidates = list(candidates)

    def __len__(self) -> int:
        """Number of candidates."""
        return len(self._candidates)

    @overload
    def __getitem__(self, index: int) -> Candidate: ...
    @overload
    def __getitem__(self, index: slice) -> list[Candidate]: ...
    def __getitem__(self, index):
        """Candidate by position, 0 being the best."""
        return self._candidates[index]

    @property
    def passed(self) -> bool:
        """Whether the best candidate meets the spec."""
        return bool(self._candidates) and self.best.report.passed

    @property
    def best(self) -> Candidate:
        """The first candidate of the ranking.

        Raises:
            IndexError: If the run was cancelled before it had any candidate.
        """
        if not self._candidates:
            raise IndexError("There are no candidates; the run was cancelled.")
        return self._candidates[0]

    def summary(self) -> pd.DataFrame:
        """Tabulate the candidates, best first.

        Returns:
            One row per candidate, indexed by ``rank``: its ``source``,
            whether it ``passed``, the number of ``errors``, the
            ``violation`` (sum of the relative violations), and the measured
            value of each requirement in the unit of its metric, under its
            name in plain words.
        """
        rows = []
        for candidate in self:
            errors, violation, _ = _rank_key(candidate.report)
            values: dict[str, float | None] = {}
            for number, result in enumerate(candidate.report, start=1):
                name = describe(result.requirement)
                # Two requirements can share a name, such as two samplings.
                values[f"{name} ({number})" if name in values else name] = result.value
            rows.append(
                {
                    "source": candidate.source,
                    "passed": candidate.report.passed,
                    "errors": errors,
                    "violation": violation,
                    **values,
                }
            )
        index = pd.RangeIndex(1, len(rows) + 1, name="rank")
        return pd.DataFrame(rows, index=index)

    def __repr__(self) -> str:
        """Short description."""
        count = sum(c.report.passed for c in self)
        state = ", cancelled" if self.cancelled else ""
        return f"Exploration({len(self)} candidates, {count} meet the spec{state})"


def _rank_key(report: SpecReport) -> tuple[int, float, float]:
    """Sort key of a verdict: errors, total violation, then margin to spare."""
    margins = [
        (r.requirement.metric, r.relative_margin)
        for r in report
        if r.relative_margin is not None
    ]
    errors = sum(r.status is Status.ERROR for r in report)
    violation = sum(max(0.0, -margin) for _, margin in margins)
    smallest = min((m for name, m in margins if name != _SET_BY_FIELDS), default=0.0)
    return errors, violation, -smallest


@dataclass
class _Track:
    """The versions of one candidate, from its start to its last solve."""

    source: str
    versions: list[Optic]
    reports: list[SpecReport] = field(default_factory=list)

    def judge(self, spec: LensSpec) -> None:
        """Evaluate the versions that have no report yet."""
        for optic in self.versions[len(self.reports) :]:
            self.reports.append(spec.evaluate(optic))

    def best(self) -> tuple[Optic, SpecReport]:
        """The best version; the earlier one of two that are equally good."""
        pairs = zip(self.versions, self.reports, strict=True)
        return min(pairs, key=lambda pair: _rank_key(pair[1]))

    def key(self) -> tuple[int, float, float]:
        """Sort key of the best version."""
        return _rank_key(self.best()[1])


class _Search:
    """One run of :func:`explore`."""

    def __init__(
        self,
        spec: LensSpec,
        options: ExploreOptions,
        callback: Callable[[ExploreProgress], None] | None,
        cancel_token: CancelToken | None,
    ) -> None:
        self.spec = spec
        self.options = options
        self.callback = callback
        self.cancel_token = cancel_token
        self.solver = MultiStartOptions(
            maxiter=options.maxiter, workers=options.workers
        )
        # Generating takes a minute or more, so reject bad options before it.
        check_options(self.solver)
        if options.kicks < 0:
            raise ValueError(f"kicks must not be negative, got {options.kicks}.")
        self.tracks: list[_Track] = []

    @property
    def cancelled(self) -> bool:
        return self.cancel_token is not None and self.cancel_token.cancelled

    def report(self, stage: str, done: int, total: int) -> None:
        if self.callback is not None:
            self.callback(ExploreProgress(stage, done, total))

    def generate(self, starts: Sequence[Optic] | None) -> None:
        """Fill the tracks with copies of the starts or with generated lenses."""
        if starts is not None:
            optics, source = [copy.deepcopy(s) for s in starts], "start"
        elif self.cancelled:
            return
        else:
            spec, options = self.spec, self.options
            self.report("generate", 0, 1)
            points = starting_points(
                spec.fno,
                spec.hfov,
                spec.efl,
                n=options.n,
                n_elements=options.n_elements,
                max_ttl=spec.max_ttl,
                min_bfd=spec.min_bfd,
                catalogs=options.catalogs,
                effort=options.effort,
                seed=options.seed,
                device=options.device,
            )
            optics, source = [p.optic for p in points], "protolens"
            self.report("generate", 1, 1)
        if not optics:
            raise StartingPointError("There is no lens to start from.")
        self.tracks = [_Track(source, [optic]) for optic in optics]

    def solvable(self) -> list[_Track]:
        """The tracks whose lens has no setup error."""
        return [t for t in self.tracks if check_system(t.versions[0]).ok]

    def warn(self) -> None:
        """Warn once per requirement that is not optimized for some lens."""
        names: dict[str, None] = {}
        for track in self.solvable():
            try:
                names |= dict.fromkeys(without_operand(self.spec, track.versions[0]))
            except (ValueError, ArithmeticError):
                continue  # this start cannot be traced; its solve records that
        warn_without_operand(list(names), stacklevel=4)

    def solve(
        self, stage: str, tracks: list[_Track], build: ProblemBuilder, extra: int = 0
    ) -> list[_Track]:
        """Optimize the last version of each track and append the result.

        Args:
            stage: Name for the progress reports.
            tracks: The candidates to optimize.
            build: Problem builder.
            extra: Steps that follow in the same stage.

        Returns:
            The tracks that got a new version, in the order given.
        """
        if not tracks or self.cancelled:
            return []
        done = 0
        total = len(tracks) + extra
        self.report(stage, done, total)

        def count(*_: object) -> None:
            nonlocal done
            done += 1
            self.report(stage, done, total)

        runs = multi_start(
            [t.versions[-1] for t in tracks],
            build,
            self.solver,
            callback=count,
            cancel_token=self.cancel_token,
        )
        optics = {run.index: run.optic for run in runs if run.optic is not None}
        for index, optic in optics.items():
            tracks[index].versions.append(optic)
        return [tracks[index] for index in sorted(optics)]

    def kick(self, step: int) -> None:
        """Search around the best candidate.

        Args:
            step: Number of this step, the last one of ``refine``.
        """
        solvable = self.solvable()
        if not self.options.kicks or not solvable or self.cancelled:
            return
        for track in solvable:
            track.judge(self.spec)
        best = min(solvable, key=_Track.key)
        optic = copy.deepcopy(best.best()[0])
        try:
            IteratedLocalSearch(SpecBuilder(self.spec)(optic)).optimize(
                n_kicks=self.options.kicks,
                seed=self.options.seed,
                maxiter=self.options.maxiter,
                cancel_token=self.cancel_token,
            )
        except _SOLVE_FAILURES:
            pass  # the candidate keeps the versions it has
        else:
            best.versions.append(optic)
        self.report("refine", step, step)

    def evaluate(self) -> list[Candidate]:
        """Judge every version and rank the best one of each track."""
        total = len(self.tracks)
        self.report("evaluate", 0, total)
        for done, track in enumerate(self.tracks, start=1):
            track.judge(self.spec)
            self.report("evaluate", done, total)
        return [
            Candidate(rank, *track.best(), track.source)
            for rank, track in enumerate(sorted(self.tracks, key=_Track.key), start=1)
        ]


def explore(
    spec: LensSpec,
    options: ExploreOptions | None = None,
    *,
    starts: Sequence[Optic] | None = None,
    callback: Callable[[ExploreProgress], None] | None = None,
    cancel_token: CancelToken | None = None,
) -> Exploration:
    """Search for a lens that meets a spec. *Experimental*.

    1. Generate lenses with :func:`starting_points`, or take ``starts``.
    2. Optimize each one for focal length, RMS spot and lengths.
    3. Refine each one with :meth:`LensSpec.problem`, then try ``kicks``
       random steps from the best one.
    4. Evaluate the start and each optimized version, and keep the best, so
       that optimizing never makes a candidate worse.
    5. Rank the candidates: fewest requirements that could not be measured,
       then the smallest sum of relative violations, then the largest of the
       smallest relative margins. The field of view does not count for that
       margin, because the fields of the lens set it.

    Often no candidate meets a demanding spec. That is a normal result with
    ``passed=False``; the ranking and the reports show what is missing.

    Args:
        spec: What the lens must achieve.
        options: How to search; the defaults if None.
        starts: Lenses to start from, with their own aperture, fields and
            wavelengths. They are not changed. The optional ``protolens``
            package is then not needed.
        callback: Called with an :class:`ExploreProgress` in the calling
            process.
        cancel_token: Stops the search once set. The candidates found so far
            are still evaluated, which takes a few seconds. Generating lenses
            and, with several workers, the solves that have started run to
            their end.

    Returns:
        The ranked candidates.

    Raises:
        StartingPointError: If there is no lens to start from.
        ValueError: If an option is invalid.
        ImportError: If ``starts`` is None and protolens is missing.

    Warns:
        UserWarning: Once per requirement that has no optimization operand.
    """
    search = _Search(spec, options or ExploreOptions(), callback, cancel_token)
    search.generate(starts)
    if not search.cancelled:
        search.warn()
    solvable = search.solvable()
    optimized = search.solve("optimize", solvable, BaseBuilder(spec))
    kicks = 1 if search.options.kicks else 0
    search.solve("refine", optimized, SpecBuilder(spec), extra=kicks)
    search.kick(len(optimized) + 1)
    return Exploration(spec, search.evaluate(), search.cancelled)
