"""The curved form of a flat geometry."""

from __future__ import annotations

from typing import TYPE_CHECKING

from optiland.geometries.plane_grating import PlaneGrating
from optiland.geometries.standard import StandardGeometry
from optiland.geometries.standard_grating import StandardGratingGeometry

if TYPE_CHECKING:
    from optiland.geometries.base import BaseGeometry


def curved(geometry: BaseGeometry, radius: float) -> BaseGeometry:
    """Give the sphere that replaces a geometry without a radius of its own.

    Args:
        geometry: The geometry to replace. A flat grating keeps its grating.
        radius: The radius of curvature.

    Returns:
        The new geometry, in the same coordinate system.
    """
    if isinstance(geometry, PlaneGrating):
        return StandardGratingGeometry(
            geometry.cs,
            radius,
            geometry.grating_order,
            geometry.grating_period,
            geometry.groove_orientation_angle,
        )
    return StandardGeometry(geometry.cs, radius=radius, conic=0)
