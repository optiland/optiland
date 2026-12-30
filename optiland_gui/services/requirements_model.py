"""Rows, edits and verdict of a lens spec, without any widget.

The panel shows a :class:`~optiland.design.LensSpec` as one list of rows, but a
spec keeps its limits in two places: as arguments (focal length, F-number,
field, track length, back focus) and as a list of requirements. This module maps
between the two.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from optiland.design import LensSpec, metric_registry
from optiland_gui.services.requirements_text import (
    inline,
    lens_problem,
    margin_text,
    number,
    quantity,
    unit_symbol,
)

if TYPE_CHECKING:
    from optiland.design import Metric, Requirement

#: Goals that every spec has: row key and the metric that judges it.
GOALS = {"efl": "efl_mm", "fno": "fno", "hfov": "hfov_deg"}
#: Limits that a spec takes as an argument: metric, row key, side of the limit.
_ARGUMENTS = {"ttl_mm": ("max_ttl", "max"), "bfd_mm": ("min_bfd", "min")}


@dataclass(frozen=True)
class SpecRow:
    """One line of the panel.

    Attributes:
        key: ``"efl"``, ``"fno"``, ``"hfov"``, ``"max_ttl"``, ``"min_bfd"``, or
            the position in ``LensSpec.requirements``.
        requirement: The limits that the evaluation uses.
        goal: Target and relative tolerance, for focal length and F-number.
    """

    key: str
    requirement: Requirement
    goal: tuple[float, float] | None = None

    @property
    def metric(self) -> Metric:
        """The metric that is judged."""
        return metric_registry.get(self.requirement.metric)

    @property
    def removable(self) -> bool:
        """False for the three goals that every spec has."""
        return self.key not in GOALS

    @property
    def title(self) -> str:
        """Name of the metric with the option that defines it."""
        frequency = self.requirement.options.get("frequency")
        if frequency is None:
            return self.metric.label
        return f"{self.metric.label} at {frequency:.4g} cycles/mm"

    @property
    def limit(self) -> str:
        """The limit in words, such as ``"at most 8 µm"``."""
        unit = unit_symbol(self.metric.unit)
        if self.goal is not None:
            target, tolerance = self.goal
            return f"{quantity(target, unit)} ± {100 * tolerance:.3g}%"
        low, high = self.requirement.min, self.requirement.max
        if low is None:
            return f"at most {quantity(high, unit)}"
        if high is None:
            return f"at least {quantity(low, unit)}"
        return f"{number(low)} to {quantity(high, unit)}"

    def detail(self, primary: float | None) -> str:
        """Say which wavelength is judged, or ``""`` if the metric has no choice.

        Args:
            primary: Primary wavelength of the lens in µm, if known.
        """
        options = {**self.metric.options, **self.requirement.options}
        choice = options.get("wavelength")
        if choice is None:
            return ""
        if choice == "all":
            return "Every wavelength"
        suffix = "" if primary is None else f", {quantity(primary, 'µm')}"
        return f"Primary wavelength{suffix}"


@dataclass(frozen=True)
class Verdict:
    """Headline of a report: status, sentence, and what decides it."""

    status: str
    title: str
    detail: str = ""


def spec_rows(spec: LensSpec) -> list[SpecRow]:
    """Return the rows of a spec, in the order of its evaluation."""
    keys = list(GOALS)
    keys += [
        key for key, _side in _ARGUMENTS.values() if getattr(spec, key) is not None
    ]
    goals = {"efl": (spec.efl, spec.efl_tol), "fno": (spec.fno, spec.fno_tol)}
    keys += [str(index) for index in range(len(spec.requirements))]
    return [
        SpecRow(key, requirement, goals.get(key))
        for key, requirement in zip(keys, spec.all_requirements(), strict=True)
    ]


def put_goal(
    spec: LensSpec, key: str, value: float, tolerance: float | None = None
) -> LensSpec:
    """Return a copy with another focal length, F-number or field.

    Args:
        spec: The spec to start from.
        key: ``"efl"``, ``"fno"`` or ``"hfov"``.
        value: The new target.
        tolerance: Relative tolerance, for focal length and F-number.
    """
    changes = {key: value}
    if tolerance is not None:
        changes[f"{key}_tol"] = tolerance
    return replace(spec, requirements=list(spec.requirements), **changes)


def put_requirement(
    spec: LensSpec, key: str | None, requirement: Requirement
) -> LensSpec:
    """Return a copy with one requirement added or replaced.

    Args:
        spec: The spec to start from.
        key: Row to replace, or None to add.
        requirement: The new limits.
    """
    others = list(spec.requirements)
    if key is not None and key.isdigit():
        others[int(key)] = requirement
        return replace(spec, requirements=others)
    changes: dict[str, Any] = {} if key is None else {key: None}
    argument, side = _ARGUMENTS.get(requirement.metric, ("", ""))
    one_sided = argument and requirement == type(requirement)(
        requirement.metric, **{side: getattr(requirement, side) or 0.0}
    )
    taken = any(other.metric == requirement.metric for other in others)
    if one_sided and not taken:
        changes[argument] = getattr(requirement, side)
    else:
        others.append(requirement)
    return replace(spec, requirements=others, **changes)


def remove_row(spec: LensSpec, key: str) -> LensSpec:
    """Return a copy without the row; the three goals cannot be removed."""
    others = list(spec.requirements)
    if key.isdigit():
        del others[int(key)]
        return replace(spec, requirements=others)
    return replace(spec, requirements=others, **{key: None})


def addable_metrics(spec: LensSpec) -> list[Metric]:
    """Return the metrics that a new requirement may use."""
    taken = set(GOALS.values())
    taken |= {
        metric
        for metric, (key, _side) in _ARGUMENTS.items()
        if getattr(spec, key) is not None
    }
    return [metric for metric in metric_registry if metric.name not in taken]


def round_goals(goals: dict[str, float | None]) -> dict[str, float | None]:
    """Round measured goals to what a person would type.

    The field is rounded down, so that the lens it was read from still meets it.
    """
    rounded = {
        key: None if goals[key] is None else float(f"{goals[key]:.4g}")
        for key in ("efl", "fno")
    }
    field = goals["hfov"]
    if field is not None:
        field = math.floor(field * (1 + 1e-6) * 100) / 100
    return {**rounded, "hfov": field}


def find_result(report: dict[str, Any] | None, row: SpecRow) -> dict[str, Any] | None:
    """Return the result for a row, or None if the report does not cover it."""
    wanted = row.requirement
    for entry in (report or {}).get("results", ()):
        if (entry["metric"], entry["min"], entry["max"], entry["options"]) == (
            wanted.metric,
            wanted.min,
            wanted.max,
            dict(wanted.options),
        ):
            return entry
    return None


def verdict(report: dict[str, Any], rows: list[SpecRow]) -> Verdict:
    """Sum up a report in a sentence and name the row that decides it.

    Args:
        report: ``SpecReport.to_dict()``.
        rows: The rows of the same spec.
    """
    problem = lens_problem(report)
    if problem:
        return Verdict("error", "The lens cannot be checked yet", problem)
    pairs = [(row, find_result(report, row)) for row in rows]
    judged = [(row, entry) for row, entry in pairs if entry is not None]
    failed = [pair for pair in judged if pair[1]["status"] == "fail"]
    broken = [row for row, entry in judged if entry["status"] == "error"]
    if failed:
        row, entry = min(failed, key=lambda pair: pair[1]["relative_margin"])
        detail = f"Largest miss: {row.title}, {inline(margin_text(entry))}."
        return Verdict("fail", "The lens does not meet its requirements", detail)
    if broken:
        title = "Not every requirement could be checked"
        return Verdict("error", title, f"No result for {broken[0].title}.")
    # The field is a setting of the lens: it sits on its limit by design.
    row, entry = min(
        (pair for pair in judged if pair[0].key != "hfov"),
        key=lambda pair: pair[1]["relative_margin"],
    )
    detail = f"Tightest: {row.title}, {inline(margin_text(entry))}."
    return Verdict("pass", "The lens meets its requirements", detail)
