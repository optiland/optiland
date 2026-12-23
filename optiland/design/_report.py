"""The verdict of a lens against a spec: :class:`SpecReport`.

All names here are *Experimental*.
"""

from __future__ import annotations

import copy
import html
import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from importlib import metadata
from typing import TYPE_CHECKING, Any, overload

import pandas as pd
from tabulate import tabulate

import optiland.backend as be
from optiland.design._metrics import Sample, metric_registry, shared_calculations
from optiland.diagnostics import check_system

if TYPE_CHECKING:
    from optiland.design._spec import LensSpec, Requirement
    from optiland.diagnostics import DiagnosticReport
    from optiland.optic import Optic

_LOW_PRECISION = (
    "Computed in float32. Wavefront error, MTF and distortion can be wrong for a "
    'lens with long paths; call be.set_precision("float64") and rebuild the lens '
    "for a verdict you can rely on."
)
_HEADINGS = ("Requirement", "Limit", "Value", "Margin", "Worst at", "Status")
_ALIGNMENT = ("left", "right", "right", "right", "left", "left")


class Status(Enum):
    """Verdict on one requirement. *Experimental*."""

    PASS = "pass"
    FAIL = "fail"
    ERROR = "error"


# Red and amber as in DiagnosticReport; all three read on light and dark pages.
_COLORS = {Status.PASS: "#2e8b57", Status.FAIL: "#c0392b", Status.ERROR: "#b7791f"}


@dataclass(frozen=True)
class RequirementResult:
    """The verdict on one requirement. *Experimental*.

    Attributes:
        requirement: What was asked.
        unit: Unit of the metric, ``""`` if dimensionless.
        status: PASS, FAIL, or ERROR if it could not be measured.
        value: The worst sample, or None for ERROR.
        margin: Distance to the nearest limit in the unit of the metric,
            negative if violated. None for ERROR.
        relative_margin: ``margin`` over the absolute value of that limit (1
            if the limit is 0), or over half the width of a two-sided range.
        worst: The sample behind ``value``, or the one that failed.
        message: Why, for ERROR.
    """

    requirement: Requirement
    unit: str
    status: Status
    value: float | None
    margin: float | None
    relative_margin: float | None
    worst: Sample | None
    message: str = ""


class SpecReport(Sequence):
    """One :class:`RequirementResult` per requirement. *Experimental*.

    Attributes:
        spec: A copy of the spec that was evaluated.
        diagnostics: Findings of :func:`optiland.diagnostics.check_system`.
        fields: Normalized field coordinates of the lens.
        wavelengths: Wavelengths of the lens in um.
        primary_wavelength: Primary wavelength in um, or None if the lens
            failed its diagnostics.
        precision: Floating-point width the lens was evaluated in, 32 or 64
            bits. The text form warns about 32, the default of Torch.
    """

    def __init__(
        self,
        spec: LensSpec,
        results: Sequence[RequirementResult],
        diagnostics: DiagnosticReport,
        optic: Optic,
    ) -> None:
        """Initialize a report.

        Args:
            spec: The spec that was evaluated.
            results: One result per requirement, in the order of the spec.
            diagnostics: Findings on the lens.
            optic: The lens; only its fields and wavelengths are read.
        """
        # The spec can still grow; the report is about what was judged.
        self.spec = copy.deepcopy(spec)
        self.diagnostics = diagnostics
        self._results = list(results)
        self.fields: list[tuple[float, float]] = []
        self.wavelengths: list[float] = []
        self.primary_wavelength: float | None = None
        self.precision = int(be.get_precision())
        if diagnostics.ok:
            self.fields = [
                (float(x), float(y)) for x, y in optic.fields.get_field_coords()
            ]
            self.wavelengths = [float(w) for w in optic.wavelengths.get_wavelengths()]
            self.primary_wavelength = float(optic.primary_wavelength)

    def __len__(self) -> int:
        """Number of requirements."""
        return len(self._results)

    @overload
    def __getitem__(self, index: int) -> RequirementResult: ...
    @overload
    def __getitem__(self, index: slice) -> list[RequirementResult]: ...
    def __getitem__(self, index):
        """Result by position in :meth:`LensSpec.all_requirements`."""
        return self._results[index]

    @property
    def passed(self) -> bool:
        """Whether every requirement passes and the diagnostics have no error."""
        return self.diagnostics.ok and all(r.status is Status.PASS for r in self)

    @property
    def worst(self) -> RequirementResult:
        """The first ERROR, else the result with the smallest relative margin.

        The field of view counts only if it does not pass. A lens evaluated at
        the requested field has no margin there, which says nothing about it.
        """
        candidates = [
            r
            for r in self
            if r.status is not Status.PASS or r.requirement.metric != "hfov_deg"
        ]
        return min(
            candidates,
            key=lambda r: (r.status is not Status.ERROR, r.relative_margin or 0.0),
        )

    def summary(self) -> pd.DataFrame:
        """Tabulate the report, one row per requirement.

        Returns:
            DataFrame with the metric, its limits and unit, the worst value,
            both margins, the status, where the worst value is (``Hx``,
            ``Hy``, ``wavelength`` in um, ``detail``) and any error message.
        """
        rows = []
        for r in self:
            worst = r.worst or Sample(math.nan)
            hx, hy = worst.field or (None, None)
            rows.append(
                {
                    "metric": r.requirement.metric,
                    "min": r.requirement.min,
                    "max": r.requirement.max,
                    "value": r.value,
                    "margin": r.margin,
                    "relative_margin": r.relative_margin,
                    "unit": r.unit,
                    "status": r.status.value,
                    "Hx": hx,
                    "Hy": hy,
                    "wavelength": worst.wavelength,
                    "detail": worst.detail,
                    "message": r.message,
                }
            )
        return pd.DataFrame(rows)

    def to_dict(self) -> dict[str, Any]:
        """The report as JSON-serializable data.

        Returns:
            A dictionary with the verdict, the spec, the precision, the lens fields
            (normalized) and wavelengths (um), the diagnostics and one entry
            per requirement. NaN and infinite numbers are None.
        """
        return {
            "passed": self.passed,
            "optiland_version": _version(),
            "precision": self.precision,
            "spec": self.spec.to_dict(),
            "fields": [list(f) for f in self.fields],
            "wavelengths": list(self.wavelengths),
            "primary_wavelength": self.primary_wavelength,
            "diagnostics": [
                {
                    "severity": d.severity.value,
                    "code": d.code,
                    "message": d.message,
                    "fix": d.fix,
                    "where": d.where,
                }
                for d in self.diagnostics
            ],
            "results": [_result_dict(r) for r in self],
        }

    def __str__(self) -> str:
        """Framed text table.

        The frame is ASCII, so that a console or log with a legacy encoding
        can print it.
        """
        table = tabulate(
            [self._row(r) for r in self],
            headers=_HEADINGS,
            tablefmt="outline",
            colalign=_ALIGNMENT,
            disable_numparse=True,
        )
        return "\n".join([self._title(), table, *self._notes()])

    def _repr_html_(self) -> str:
        head = "".join(
            f'<th style="text-align:{align};">{html.escape(name)}</th>'
            for name, align in zip(_HEADINGS, _ALIGNMENT, strict=True)
        )
        body = "".join(self._html_row(r) for r in self)
        notes = "".join(f"<p>{html.escape(_pretty(n))}</p>" for n in self._notes())
        return (
            f"<p><strong>{html.escape(self._title())}</strong></p>"
            f"<table><thead><tr>{head}</tr></thead>"
            f"<tbody>{body}</tbody></table>{notes}"
        )

    def _html_row(self, result: RequirementResult) -> str:
        styles = [f"text-align:{align};" for align in _ALIGNMENT]
        styles[-1] += f"color:{_COLORS[result.status]};font-weight:bold;"
        cells = "".join(
            f'<td style="{style}">{html.escape(_pretty(text))}</td>'
            for style, text in zip(styles, self._row(result), strict=True)
        )
        return f"<tr>{cells}</tr>"

    def _title(self) -> str:
        counts = ", ".join(
            f"{number} {status.value}"
            for status in Status
            if (number := sum(r.status is status for r in self))
        )
        verdict = "meets" if self.passed else "does not meet"
        return f"The lens {verdict} the spec ({counts})"

    def _notes(self) -> list[str]:
        notes = [
            f"{_label(r, self.primary_wavelength)}: {r.message}"
            for r in self
            if r.status is Status.ERROR
        ]
        if self.precision < 64:
            notes.append(_LOW_PRECISION)
        if self.diagnostics.errors:
            notes += [str(d) for d in self.diagnostics.errors]
        if self.fields:
            fields = ", ".join(f"({x:.3g}, {y:.3g})" for x, y in self.fields)
            waves = ", ".join(f"{w:.4g}" for w in self.wavelengths)
            notes.append(
                f"Evaluated at fields (Hx, Hy) {fields} and wavelengths {waves} um."
            )
        return notes

    def _row(self, result: RequirementResult) -> tuple[str, ...]:
        requirement = result.requirement
        low, high = requirement.min, requirement.max
        if low is None:
            limit = f"at most {high:.5g}"
        elif high is None:
            limit = f"at least {low:.5g}"
        else:
            limit = f"{low:.5g} to {high:.5g}"
        unit = f" {result.unit}" if result.unit else ""
        return (
            _label(result, self.primary_wavelength),
            limit + unit,
            "-" if result.value is None else f"{result.value:.4g}{unit}",
            "-" if result.margin is None else _margin_text(result) + unit,
            _location(result.worst),
            result.status.value.upper(),
        )


def _label(result: RequirementResult, primary: float | None) -> str:
    """The metric in plain words. MTF also names its frequency and wavelength."""
    metric, options = result.requirement.metric, result.requirement.options
    parts = [metric_registry.get(metric).label]
    if "frequency" in options:
        parts[0] += f" at {options['frequency']:g} cycles/mm"
    if options.get("wavelength") == "all":
        parts.append("all wavelengths")
    elif metric == "mtf":
        wave = "primary wavelength" if primary is None else f"{primary:.4g} um"
        parts.append(wave)
    return ", ".join(parts)


def _margin_text(result: RequirementResult) -> str:
    """The margin, or 0 for a pass that is on the limit but for rounding."""
    margin, relative = result.margin, result.relative_margin
    if margin is None or relative is None:
        return "-"
    return "0" if 0 <= relative < 1e-5 else f"{margin:+.3g}"


def _pretty(text: str) -> str:
    """Symbols for HTML; the plain text stays ASCII."""
    return text.replace(" um", " \u00b5m")


def _location(sample: Sample | None) -> str:
    if sample is None:
        return "-"
    parts = []
    if sample.field is not None:
        parts.append("field ({:.3g}, {:.3g})".format(*sample.field))
    if sample.wavelength is not None:
        parts.append(f"{sample.wavelength:.4g} um")
    # A NaN sample carries the reason as its detail; the notes print that.
    if sample.detail is not None and math.isfinite(sample.value):
        parts.append(sample.detail)
    return ", ".join(parts) or "-"


def _version() -> str:
    try:
        return metadata.version("optiland")
    except metadata.PackageNotFoundError:
        return "unknown"


def _json_number(value: float | None) -> float | None:
    return value if value is not None and math.isfinite(value) else None


def _result_dict(result: RequirementResult) -> dict[str, Any]:
    requirement, worst = result.requirement, result.worst
    return {
        "metric": requirement.metric,
        "label": metric_registry.get(requirement.metric).label,
        "min": requirement.min,
        "max": requirement.max,
        "options": dict(requirement.options),
        "unit": result.unit,
        "status": result.status.value,
        "value": _json_number(result.value),
        "margin": _json_number(result.margin),
        "relative_margin": _json_number(result.relative_margin),
        "worst": None
        if worst is None
        else {
            "value": _json_number(worst.value),
            "field": None if worst.field is None else list(worst.field),
            "wavelength": worst.wavelength,
            "detail": worst.detail,
        },
        "message": result.message,
    }


def _margin(requirement: Requirement, value: float) -> tuple[float, float]:
    """Signed distance of ``value`` to the limits, and the same over its scale."""
    low, high = requirement.min, requirement.max
    candidates = []
    if low is not None:
        candidates.append((value - low, low))
    if high is not None:
        candidates.append((high - value, high))
    margin, limit = min(candidates)
    half_width = (high - low) / 2 if low is not None and high is not None else 0.0
    return margin, margin / (half_width or abs(limit) or 1.0)


def _error(
    requirement: Requirement, message: str, worst: Sample | None = None
) -> RequirementResult:
    unit = metric_registry.get(requirement.metric).unit
    return RequirementResult(
        requirement, unit, Status.ERROR, None, None, None, worst, message
    )


def _judge(requirement: Requirement, optic: Optic) -> RequirementResult:
    metric = metric_registry.get(requirement.metric)
    try:
        samples = metric.measure(optic, **requirement.options)
    except (ValueError, ArithmeticError) as error:
        return _error(requirement, f"{type(error).__name__}: {error}")
    if not samples:
        return _error(requirement, "The lens has nothing to measure for this metric.")
    for sample in samples:
        if not math.isfinite(sample.value):
            reason = sample.detail or "non-finite value"
            where = _location(sample)
            return _error(requirement, f"{reason} ({where})", sample)
    worst = min(samples, key=lambda s: _margin(requirement, s.value)[0])
    margin, relative = _margin(requirement, worst.value)
    status = Status.PASS if margin >= 0 else Status.FAIL
    return RequirementResult(
        requirement, metric.unit, status, worst.value, margin, relative, worst
    )


def evaluate_spec(spec: LensSpec, optic: Optic) -> SpecReport:
    """Implement :meth:`optiland.design.LensSpec.evaluate`.

    Args:
        spec: The requirements.
        optic: The lens; it is not changed.

    Returns:
        The report.
    """
    requirements = spec.all_requirements()
    # Tracing and semi-aperture updates change an optic, so work on a copy.
    work = copy.deepcopy(optic)
    diagnostics = check_system(work)
    if not diagnostics.ok:
        reason = "The lens fails its diagnostics: " + " ".join(
            str(d) for d in diagnostics.errors
        )
        results = [_error(r, reason) for r in requirements]
    else:
        with shared_calculations():
            results = [_judge(r, work) for r in requirements]
    return SpecReport(spec, results, diagnostics, work)
