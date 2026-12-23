"""Yield of a toleranced lens against a spec: :func:`as_built`.

All names here are *Experimental*.
"""

from __future__ import annotations

import copy
import html
import math
import warnings
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from tabulate import tabulate

import optiland.backend as be
from optiland.design._metrics import (
    _ray_problem,
    metric_registry,
    shared_calculations,
)
from optiland.design._report import _LOW_PRECISION, _margin
from optiland.design._spec_problem import (
    describe,
    metric_label,
    operand_weight,
    refresh_semi_apertures,
    requirement_operands,
    with_headroom,
)
from optiland.optimization.operand import Operand
from optiland.optimization.operand.operand import operand_registry
from optiland.paraxial_path import ParaxialDomainWarning
from optiland.tolerancing.core import Tolerancing
from optiland.tolerancing.monte_carlo import MonteCarlo

if TYPE_CHECKING:
    from collections.abc import Iterator

    from optiland.design._operands import OperandSpec
    from optiland.design._spec import LensSpec, Requirement
    from optiland.optic import Optic

_PERCENTILES = (10, 50, 90)
_HEADINGS = (
    "Requirement",
    "Limit",
    "Yield",
    "10th percentile",
    "Median",
    "90th percentile",
    "Trials not measured",
)

# What a lens that cannot be traced raises. Anything else is a bug.
_NOT_MEASURED = (ValueError, ArithmeticError)


@dataclass(frozen=True, repr=False)
class AsBuiltReport:
    """The yield of a toleranced lens against a spec. *Experimental*.

    Attributes:
        yield_fraction: Fraction of the trials that meet every tested
            requirement, 0 to 1.
        yield_interval: 95 % Wilson interval of ``yield_fraction``. It covers
            the random error of the number of trials, nothing else.
        per_requirement: One row per tested requirement: its ``metric``, its
            name in plain words (``requirement``), its limits and unit, its
            own ``yield``, the percentiles ``p10``, ``p50`` and ``p90`` of the
            worst value of each trial, and ``not_measured``, the number of
            trials without a value. Such a trial fails and is left out of the
            percentiles.
        not_tested: Metrics of the requirements that no operand stands in for.
            The yield says nothing about them.
        num_trials: Number of trials.
        precision: Floating-point width of the calculation, 32 or 64 bits.
    """

    yield_fraction: float
    yield_interval: tuple[float, float]
    per_requirement: pd.DataFrame
    not_tested: tuple[str, ...]
    num_trials: int
    precision: int = 64

    def __str__(self) -> str:
        """The yield, what it leaves out, and a table."""
        return "\n".join([*self._sentences(), self._table("outline")])

    def _repr_html_(self) -> str:
        """The same for a notebook."""
        text = "".join(f"<p>{html.escape(line)}</p>" for line in self._sentences())
        return text + self._table("html")

    def _sentences(self) -> list[str]:
        low, high = self.yield_interval
        names = ", ".join(metric_label(name) for name in self.not_tested)
        sentences = [
            f"As-built yield: {self.yield_fraction:.1%} of {self.num_trials} trials "
            f"(95 % interval {low:.1%} to {high:.1%})",
            f"Not tested: {names or 'none'}",
        ]
        return sentences + [_LOW_PRECISION] * (self.precision < 64)

    def _table(self, style: str) -> str:
        rows = [_text_row(row) for row in self.per_requirement.to_dict("records")]
        return str(
            tabulate(rows, headers=_HEADINGS, tablefmt=style, disable_numparse=True)
        )

    def __repr__(self) -> str:
        """The same text, so that a console also shows what is not tested."""
        return str(self)


def _text_row(row: dict[str, Any]) -> list[str]:
    """Format one row of ``AsBuiltReport.per_requirement`` for people."""
    unit = f" {row['unit']}" if row["unit"] else ""
    low, high = (None if pd.isna(row[k]) else f"{row[k]:.5g}" for k in ("min", "max"))
    if low is None:
        limit = f"at most {high}"
    elif high is None:
        limit = f"at least {low}"
    else:
        limit = f"{low} to {high}"
    values = [
        "-" if pd.isna(row[f"p{q}"]) else f"{row[f'p{q}']:.4g}{unit}"
        for q in _PERCENTILES
    ]
    return [
        row["requirement"],
        limit + unit,
        f"{row['yield']:.1%}",
        *values,
        str(row["not_measured"]),
    ]


@dataclass
class _MetricOperand(Operand):
    """Records one value of a requirement, in the unit of its metric.

    Attributes:
        requirement: The requirement.
        spec: The operand that measures it.
    """

    requirement: Requirement | None = None
    spec: OperandSpec | None = None

    @property
    def value(self) -> float:
        """The value for the present state of the lens; NaN if meaningless."""
        optic = self.input_data["optic"]
        spec = self.spec
        data = spec.input_data
        if spec.full_pupil and _ray_problem(
            optic, (data["Hx"], data["Hy"]), data["wavelength"]
        ):
            return math.nan
        result = operand_registry.get(spec.operand_type)(optic, **data)
        return spec.metric_value(float(np.ravel(be.to_numpy(result))[0]))


@contextmanager
def _paraxial_values_wanted() -> Iterator[None]:
    """Silence the warning that paraxial values ignore tilts and decenters.

    The docstring of :func:`as_built` says so; a warning per trial does not help.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ParaxialDomainWarning)
        yield


class _Trials(Tolerancing):
    """The user's tolerances and compensators with operands of their own.

    It shares the lens, the perturbations and the compensator variables with
    the user's object, whose operands and compensator problem stay untouched.
    """

    def __init__(
        self,
        tolerancing: Tolerancing,
        operands: list[_MetricOperand],
        compensated: list[Operand],
    ) -> None:
        super().__init__(tolerancing.optic, tolerancing.method, tolerancing.tol)
        self.perturbations = tolerancing.perturbations
        self.quick_focus = tolerancing.quick_focus
        self.compensator = copy.copy(tolerancing.compensator)
        if self.compensator.batching_enabled:
            self.compensator.enable_batching()  # the copy needs its own plan
        self.operands = operands
        self._compensated = compensated
        self._lost = False

    def compensate(self) -> dict[str, float]:
        """Apply the compensators; errors propagate."""
        recorded = self.operands
        self.operands = self._compensated
        try:
            with _paraxial_values_wanted():
                return super().apply_compensators()
        finally:
            self.operands = recorded

    def apply_compensators(self) -> dict[str, float]:
        """Apply the compensators; a lens they cannot trace fails the trial."""
        self._lost = False
        try:
            return self.compensate()
        except _NOT_MEASURED:
            self._lost = True
            return {}

    def evaluate(self) -> list[float]:
        """The value of each operand, NaN if it cannot be computed."""
        if self._lost:
            return [math.nan] * len(self.operands)
        # The lens does not change here, so its operands can share a ray check.
        with _paraxial_values_wanted(), shared_calculations():
            return [_value(operand) for operand in self.operands]


def _value(operand: _MetricOperand) -> float:
    try:
        return operand.value
    except _NOT_MEASURED:
        return math.nan


def _recorders(requirement: Requirement, optic: Optic) -> list[_MetricOperand]:
    return [
        _MetricOperand(
            spec.operand_type,
            min_val=requirement.min,
            max_val=requirement.max,
            weight=0.0,
            input_data={"optic": optic, **spec.input_data},
            requirement=requirement,
            spec=spec,
        )
        for spec in requirement_operands(requirement, optic)
    ]


def _bounded_operands(
    requirement: Requirement, tested: list[Requirement], optic: Optic
) -> list[Operand]:
    """The operands of a requirement for an optimizer that compensates."""
    operands = []
    aimed = with_headroom(requirement, tested)
    for spec in requirement_operands(requirement, optic):
        min_val, max_val = spec.bounds(aimed.min, aimed.max)
        operands.append(
            Operand(
                spec.operand_type,
                min_val=min_val,
                max_val=max_val,
                weight=operand_weight(requirement, spec),
                input_data={"optic": optic, **spec.input_data},
            )
        )
    return operands


def _worst_values(requirement: Requirement, values: np.ndarray) -> np.ndarray:
    """The value with the smallest margin in each trial (row), NaN if any is."""
    if values.shape[1] == 0:
        return np.full(len(values), math.nan)
    margins = np.array([[_margin(requirement, v)[0] for v in row] for row in values])
    # argmin returns the first NaN, so a missing value is not skipped.
    return values[np.arange(len(values)), np.argmin(margins, axis=1)]


def _row(requirement: Requirement, values: np.ndarray, passed: float) -> dict[str, Any]:
    worst = _worst_values(requirement, values)
    measured = worst[np.isfinite(worst)]
    if measured.size:
        percentiles = np.percentile(measured, _PERCENTILES)
    else:
        percentiles = np.full(len(_PERCENTILES), math.nan)
    return {
        "metric": requirement.metric,
        "requirement": describe(requirement),
        "min": requirement.min,
        "max": requirement.max,
        "unit": metric_registry.get(requirement.metric).unit,
        "yield": passed,
        **{f"p{q}": p for q, p in zip(_PERCENTILES, percentiles, strict=True)},
        "not_measured": int(worst.size - measured.size),
    }


def _conditions(
    study: MonteCarlo, columns: list[int], requirement: Requirement
) -> dict[int | str, tuple[str, float]]:
    """Conditions for ``MonteCarlo.yield_fraction``.

    A column takes one condition per key. The index carries the lower limit
    and the name of the same column the upper one.
    """
    conditions: dict[int | str, tuple[str, float]] = {}
    for column in columns:
        if requirement.min is not None:
            conditions[column] = (">=", requirement.min)
        if requirement.max is not None:
            conditions[study.operand_names[column]] = ("<=", requirement.max)
    return conditions


def _summarize(
    study: MonteCarlo, tested: list[Requirement], not_tested: tuple[str, ...]
) -> AsBuiltReport:
    recorded = study.tolerancing.operands
    results = study.get_results()
    conditions: dict[int | str, tuple[str, float]] = {}
    rows = []
    for requirement in tested:
        columns = [i for i, o in enumerate(recorded) if o.requirement is requirement]
        own = _conditions(study, columns, requirement)
        conditions |= own
        names = [study.operand_names[i] for i in columns]
        values = results[names].to_numpy(dtype=float)
        rows.append(_row(requirement, values, study.yield_fraction(own)))
    fraction = study.yield_fraction(conditions)
    trials = len(results)
    interval = binomtest(round(fraction * trials), trials).proportion_ci(
        method="wilson"
    )
    return AsBuiltReport(
        fraction,
        (float(interval.low), float(interval.high)),
        pd.DataFrame(rows),
        not_tested,
        trials,
        int(be.get_precision()),
    )


def _prepare(spec: LensSpec, tolerancing: Tolerancing) -> tuple[_Trials, list, tuple]:
    """The trials, the tested requirements and the names of the others."""
    optic = tolerancing.optic
    # A copy of each, so that identity tells two equal requirements apart.
    requirements = [copy.copy(r) for r in spec.all_requirements()]
    groups = [(r, _recorders(r, optic)) for r in requirements]
    tested = [r for r, operands in groups if operands]
    not_tested = tuple(r.metric for r, operands in groups if not operands)

    compensated = list(tolerancing.operands)
    if not compensated and tolerancing.compensator.has_variables:
        compensated = [o for r in tested for o in _bounded_operands(r, tested, optic)]
    recorded = [o for _, operands in groups for o in operands]
    return _Trials(tolerancing, recorded, compensated), tested, not_tested


def as_built(
    spec: LensSpec,
    tolerancing: Tolerancing,
    num_trials: int = 200,
    *,
    seed: int | None = None,
    workers: int = 1,
) -> AsBuiltReport:
    """Estimate which fraction of built lenses meets a spec. *Experimental*.

    Runs a :class:`~optiland.tolerancing.MonteCarlo` with the tolerances and
    compensators of ``tolerancing``. A trial passes if every value is within
    its limits. A trial in which a value cannot be computed fails.

    ``MonteCarlo`` compares operands, not :meth:`LensSpec.evaluate`, so a trial
    can differ slightly from the verdict on the same lens. These operands
    stand in for the metrics:

    ============================ ==============================================
    Metric                       Operand
    ============================ ==============================================
    ``efl_mm``                   ``f2``, paraxial: ignores tilts and decenters
    ``ttl_mm``                   ``total_track``
    ``bfd_mm``                   ``center_thickness`` of the last gap
    ``rms_spot_um``              ``rms_spot_size``, which counts rays that an
                                 aperture clips
    ``rms_wfe_waves``            ``rms_wavefront``
    ``mtf``                      ``mtf`` with ``method="sampled"``, not
                                 reliable for a vignetted pupil
    ``max_distortion_pct``       ``distortion``, only at the fields of the lens
                                 along y
    ``min_center_thickness_mm``  ``center_thickness`` of each glass gap
    ``min_edge_thickness_mm``    ``edge_thickness`` of each glass gap, at the
                                 nominal semi-apertures
    ============================ ==============================================

    No operand stands in for ``fno``, ``hfov_deg``,
    ``min_relative_illumination`` and ``lateral_color_um``, nor for distortion
    with an object at a finite distance. They are listed in ``not_tested``.

    Values are taken after compensation. An optimizer compensator works on the
    operands of ``tolerancing``, as it does without this function. If there are
    none, it works on the requirements, which is slow with ``mtf``.
    ``"quick_focus"`` is much faster, but it takes the best focus of each ray
    about the optical axis, for one field. With field curvature, or with
    tolerances on tilt or decenter, it can miss the best compromise by far, and
    the yield is then too low.

    Args:
        spec: The requirements.
        tolerancing: The lens with its tolerances and compensators. Its
            operands are used only for compensation. They are not changed, and
            the lens is back in its nominal state afterwards, also after an
            exception.
        num_trials: Number of trials.
        seed: Seed of the tolerances, as in ``MonteCarlo.run``.
        workers: Number of processes, as in ``MonteCarlo.run``. More than 1
            needs the NumPy backend.

    Returns:
        The yield, with the requirements it does not cover.

    Raises:
        ValueError: If ``num_trials`` or ``workers`` is less than 1, there are
            no tolerances, the nominal lens cannot be traced, or a compensator
            does not work on the nominal lens.
    """
    if num_trials < 1:
        raise ValueError(f"num_trials must be at least 1, got {num_trials}.")
    optic = tolerancing.optic
    apertures = [
        (s, s.semi_aperture, s.semi_aperture_is_derived) for s in optic.surfaces
    ]
    try:
        tolerancing.reset()
        refresh_semi_apertures(optic)
        trials, tested, not_tested = _prepare(spec, tolerancing)
        study = MonteCarlo(trials)
        # A compensator that is set up wrongly must not look like a zero yield.
        trials.compensate()
        study.run(num_trials, seed, workers)
    finally:
        tolerancing.reset()
        for surface, value, derived in apertures:
            if derived:
                surface.set_derived_semi_aperture(value)
            else:
                surface.set_semi_aperture(value)
    return _summarize(study, tested, not_tested)
