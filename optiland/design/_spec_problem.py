"""From a :class:`~optiland.design.LensSpec` to an optimization problem."""

from __future__ import annotations

import copy
import warnings
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from optiland.design._metrics import metric_registry
from optiland.design._problem import build_problem
from optiland.design._report import _margin

if TYPE_CHECKING:
    from collections.abc import Iterable

    from optiland.design._operands import OperandSpec
    from optiland.design._spec import LensSpec, Requirement
    from optiland.optic import Optic
    from optiland.optimization import OptimizationProblem

_CENTER = "min_center_thickness_mm"
_EDGE = "min_edge_thickness_mm"

# How far inside its limits a requirement is aimed, relative to their scale. A
# bound is soft: aimed at the limit itself, the solution settles just outside.
_HEADROOM = 0.05
# The same for the lengths, which an optimizer meets much more closely.
_LENGTH_HEADROOM = 0.001
_LENGTHS = ("ttl_mm", "bfd_mm")


def describe(requirement: Requirement) -> str:
    """Name a requirement in plain words.

    Args:
        requirement: The requirement.

    Returns:
        For example ``"MTF at 50 cycles/mm, all wavelengths"``.
    """
    options = requirement.options
    text = metric_label(requirement.metric)
    if "frequency" in options:
        text += f" at {options['frequency']:g} cycles/mm"
    if options.get("wavelength") == "all":
        text += ", all wavelengths"
    return text


def metric_label(name: str) -> str:
    """The plain-word name of a metric.

    Args:
        name: Key of the metric.

    Returns:
        Its label.
    """
    return metric_registry.get(name).label


def requirement_operands(requirement: Requirement, optic: Optic) -> list[OperandSpec]:
    """The operands that stand in for a requirement on this lens.

    Args:
        requirement: The requirement.
        optic: The lens.

    Returns:
        The operands, or an empty list if nothing stands in for it.

    Raises:
        ValueError: If a ray that an operand needs fails to trace.
    """
    build = metric_registry.get(requirement.metric).operands
    if build is None:
        return []
    specs = build(optic, **requirement.options)
    if any(s.reference is not None for s in specs) and (
        requirement.max is None or requirement.max < 0 or (requirement.min or 0) > 0
    ):
        # A distance is never negative, and a lower limit on it leaves two
        # separate ranges. One bounded operand cannot express either.
        return []
    return specs


def operand_weight(requirement: Requirement, spec: OperandSpec) -> float:
    """Weight that turns the violation of an operand into a relative one.

    Args:
        requirement: The requirement.
        spec: One of its operands.

    Returns:
        The weight, per operand unit.
    """
    if requirement.min is not None:
        beyond = requirement.min - 1.0
    else:
        beyond = requirement.max + 1.0
    # The relative margin one unit beyond the limit is minus one over the scale.
    return -_margin(requirement, beyond)[1] / spec.factor


def with_headroom(
    requirement: Requirement, others: Iterable[Requirement]
) -> Requirement:
    """Move the limits of a requirement inward, for an optimizer to aim at.

    Args:
        requirement: The requirement.
        others: All requirements of the spec. A limit that another one sets on
            the same value counts as the other end of the range, so that two
            limits never move past each other.

    Returns:
        A requirement with tighter limits. Weights belong to the stated one.
    """
    same = [
        r
        for r in (requirement, *others)
        if (r.metric, r.options) == (requirement.metric, requirement.options)
    ]
    lowest = max((r.min for r in same if r.min is not None), default=None)
    highest = min((r.max for r in same if r.max is not None), default=None)
    share = _LENGTH_HEADROOM if requirement.metric in _LENGTHS else _HEADROOM

    def step(limit: float) -> float:
        scale = abs(limit)
        if lowest is not None and highest is not None:
            scale = max(highest - lowest, 0.0) / 2
        elif requirement.metric == "mtf":
            scale = min(scale, 1 - scale)  # an MTF cannot exceed 1
        return share * scale

    low, high = requirement.min, requirement.max
    return replace(
        requirement,
        min=None if low is None else low + step(low),
        max=None if high is None else high - step(high),
    )


def refresh_semi_apertures(optic: Optic) -> None:
    """Derive the semi-apertures that edge thickness needs, as its metric does.

    Only derived or missing semi-apertures change. ``update_paraxial`` runs on
    a copy, because it can also change the normalization of a surface shape.

    Args:
        optic: The lens to update.
    """
    work = copy.deepcopy(optic)
    work.updater.update_paraxial()
    for surface, fresh in zip(optic.surfaces, work.surfaces, strict=True):
        if surface.semi_aperture is None or surface.semi_aperture_is_derived:
            surface.set_derived_semi_aperture(fresh.semi_aperture)


def _lowest(spec: LensSpec, metric: str) -> float | None:
    aimed = [with_headroom(r, spec.requirements) for r in spec.requirements]
    limits = [r.min for r in aimed if r.metric == metric and r.min is not None]
    return max(limits, default=None)


def base_problem(spec: LensSpec, optic: Optic) -> OptimizationProblem:
    """The problem of ``build_problem`` with the lengths of the spec.

    Args:
        spec: The requirements.
        optic: The lens to optimize.

    Returns:
        Focal length, RMS spot and length operands on all radii and gaps.
    """
    max_ttl, min_bfd = spec.max_ttl, spec.min_bfd
    return build_problem(
        optic,
        spec.efl,
        None if max_ttl is None else max_ttl * (1 - _LENGTH_HEADROOM),
        None if min_bfd is None else min_bfd + _LENGTH_HEADROOM * abs(min_bfd),
        min_center_thickness=_lowest(spec, _CENTER),
        min_edge_thickness=_lowest(spec, _EDGE),
    )


def spec_problem(spec: LensSpec, optic: Optic) -> OptimizationProblem:
    """Implement :meth:`optiland.design.LensSpec.problem`, without warnings.

    Args:
        spec: The requirements.
        optic: The lens to optimize.

    Returns:
        The problem.
    """
    if any(r.metric == _EDGE for r in spec.requirements):
        refresh_semi_apertures(optic)
    problem = base_problem(spec, optic)
    for stated in spec.requirements:
        requirement = with_headroom(stated, spec.requirements)
        low = requirement.min
        if requirement.metric in (_CENTER, _EDGE):
            low = None  # already a bound of the base problem
        if low is None and requirement.max is None:
            continue
        for operand in requirement_operands(stated, optic):
            weight = operand_weight(stated, operand)
            min_val, max_val = operand.bounds(low, requirement.max)
            problem.add_operand(
                operand.operand_type,
                min_val=min_val,
                max_val=max_val,
                weight=weight,
                input_data={"optic": optic, **operand.input_data},
            )
    return problem


def without_operand(spec: LensSpec, optic: Optic) -> list[str]:
    """Describe the user's requirements that nothing stands in for.

    Args:
        spec: The requirements.
        optic: The lens.

    Returns:
        One description per requirement.
    """
    return [
        describe(r) for r in spec.requirements if not requirement_operands(r, optic)
    ]


def warn_without_operand(names: list[str], stacklevel: int = 3) -> None:
    """Issue one ``UserWarning`` per requirement that is only judged.

    Args:
        names: Descriptions of the requirements.
        stacklevel: As in ``warnings.warn``.
    """
    for name in names:
        warnings.warn(
            f"{name} has no optimization operand for this lens. It is judged, "
            "but not optimized.",
            UserWarning,
            stacklevel=stacklevel,
        )


@dataclass(frozen=True)
class BaseBuilder:
    """Picklable problem builder that calls :func:`base_problem`."""

    spec: LensSpec

    def __call__(self, optic: Optic) -> OptimizationProblem:
        """Build the problem for one lens."""
        return base_problem(self.spec, optic)


@dataclass(frozen=True)
class SpecBuilder:
    """Picklable problem builder that calls :func:`spec_problem`."""

    spec: LensSpec

    def __call__(self, optic: Optic) -> OptimizationProblem:
        """Build the problem for one lens."""
        return spec_problem(self.spec, optic)
