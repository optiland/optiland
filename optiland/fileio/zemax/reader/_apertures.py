"""Zemax aperture construction

Builds the Optiland physical aperture for a Zemax surface aperture type.

Kramer Harrison, 2024
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from optiland.physical_apertures import (
    BaseAperture,
    DifferenceAperture,
    EllipticalAperture,
    OffsetRadialAperture,
    RadialAperture,
    RectangularAperture,
    SpiderAperture,
    UnionAperture,
)

if TYPE_CHECKING:
    from collections.abc import Callable

Offset = tuple[float, float]


def make_circular_aperture(
    r_min: float, r_max: float, offset: Offset
) -> RadialAperture:
    """Build a circular or annular aperture, decentered if offset is nonzero.

    Args:
        r_min: Inner radius.
        r_max: Outer radius.
        offset: The (x, y) aperture decenter.

    Returns:
        A ``RadialAperture``, or an ``OffsetRadialAperture`` if decentered.
    """
    offset_x, offset_y = offset
    if offset_x == 0.0 and offset_y == 0.0:
        return RadialAperture(r_min=r_min, r_max=r_max)
    return OffsetRadialAperture(
        r_min=r_min,
        r_max=r_max,
        offset_x=offset_x,
        offset_y=offset_y,
    )


def _circular(first: float, second: float, offset: Offset) -> BaseAperture:
    """Build the passing disk or annulus of a CLAP or FLAP line."""
    return make_circular_aperture(first, second, offset)


def _obscuration(first: float, second: float, offset: Offset) -> BaseAperture:
    """Build an OBSC aperture: everything except the blocked annulus.

    Outside the obscuration: an annulus with no outer edge. Inside it, when
    r_min > 0: a disk of radius r_min.
    """
    r_min, r_max = first, second
    outside = make_circular_aperture(r_max, math.inf, offset)
    if r_min <= 0.0:
        return outside
    return UnionAperture(make_circular_aperture(0.0, r_min, offset), outside)


def _spider(first: float, second: float, offset: Offset) -> BaseAperture:
    """Build a SPID aperture from the arm width and the number of arms."""
    return SpiderAperture(first, round(second), offset[0], offset[1])


def _rectangle(first: float, second: float, offset: Offset) -> RectangularAperture:
    """Build the rectangle with the given half-widths around the offset."""
    offset_x, offset_y = offset
    return RectangularAperture(
        x_min=offset_x - first,
        x_max=offset_x + first,
        y_min=offset_y - second,
        y_max=offset_y + second,
    )


def _ellipse(first: float, second: float, offset: Offset) -> EllipticalAperture:
    """Build the ellipse with the given semi-axes around the offset."""
    return EllipticalAperture(first, second, offset[0], offset[1])


def _inverted(
    shape_builder: Callable[[float, float, Offset], BaseAperture],
) -> Callable[[float, float, Offset], BaseAperture]:
    """Make a builder for the complement of the shape a builder creates.

    Everything outside the shape passes, with no outer limit.

    Args:
        shape_builder: Builder of the blocked shape.

    Returns:
        A builder with the same signature that returns the complement.
    """

    def build(first: float, second: float, offset: Offset) -> BaseAperture:
        shape = shape_builder(first, second, offset)
        return DifferenceAperture(RadialAperture(r_min=0.0, r_max=math.inf), shape)

    return build


_BUILDERS: dict[str, Callable[[float, float, Offset], BaseAperture]] = {
    "circular": _circular,
    "obscuration": _obscuration,
    "spider": _spider,
    "rectangular": _rectangle,
    "rectangular_obscuration": _inverted(_rectangle),
    "elliptical": _ellipse,
    "elliptical_obscuration": _inverted(_ellipse),
}


def build_aperture(
    kind: str, first: float, second: float, offset: Offset
) -> BaseAperture:
    """Build the aperture for a Zemax aperture type.

    Args:
        kind: The aperture kind, e.g. ``"circular"`` or ``"spider"``.
        first: First aperture value on the Zemax line.
        second: Second aperture value on the Zemax line.
        offset: The (x, y) aperture decenter from an OBDC line.

    Returns:
        The physical aperture.
    """
    return _BUILDERS[kind](first, second, offset)
