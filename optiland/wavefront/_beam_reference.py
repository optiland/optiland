"""Checks that the chief-ray reference sphere is large enough for the beam.

The sphere passes through the exit pupil. With the exit pupil at or near the image it
is smaller than the beam, and a ray that misses it has no optical path to it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import optiland.backend as be

from ._strategy_options import warn_caller
from .reference_geometry import (
    PlanarReference,
    ReferenceGeometry,
    SphericalReference,
    TelecentricSphericalReference,
    _closest_approach,
)

if TYPE_CHECKING:
    from optiland._types import BEArrayT
    from optiland.rays.real_rays import RealRays


def missed_by(sphere: SphericalReference, rays: RealRays) -> BEArrayT:
    """Return a mask of the rays whose line does not meet the sphere.

    Args:
        sphere: The reference sphere. Every ray misses one of zero radius: it is a
            point, with no surface to measure a wavefront against.
        rays: The rays at the image surface. A ray that failed to trace (NaN) does
            not count as a miss.

    Returns:
        The mask, one entry per ray.
    """
    _, q = _closest_approach(rays, sphere.center)
    return (q > sphere.radius**2) | ((sphere.radius == 0) & be.isfinite(q))


def reference_for_beam(
    geometry: ReferenceGeometry,
    chief_ray: RealRays,
    rays: RealRays,
    intensity: BEArrayT,
    field: tuple[float, float],
) -> ReferenceGeometry:
    """Use a plane, with a warning, where the beam misses the reference sphere.

    Args:
        geometry: The reference from the chief ray.
        chief_ray: The traced chief ray at the image surface.
        rays: The traced rays at the image surface.
        intensity: The intensity of the rays. Vignetted rays are not considered.
        field: The field coordinates, for the warning.

    Returns:
        The given reference if every ray meets it. Otherwise the plane through the
        chief-ray image point, normal to the chief ray.
    """
    # The radius of the telecentric reference only places the pupil samples. The
    # sphere it stands for is infinite, so no ray misses it.
    if not isinstance(geometry, SphericalReference) or isinstance(
        geometry, TelecentricSphericalReference
    ):
        return geometry
    if not be.any(missed_by(geometry, rays) & (intensity > 0)):
        return geometry

    radius = float(be.to_numpy(geometry.radius))
    warn_caller(
        f"The reference sphere at field {tuple(field)} is too small for the beam: the "
        f"exit pupil is {radius:.3g} mm from the image point, and some rays miss the "
        "sphere. The wavefront is measured against a plane instead, as with "
        "afocal=True."
    )
    normal = (chief_ray.L, chief_ray.M, chief_ray.N)
    return PlanarReference(geometry.center, tuple(c.reshape(()) for c in normal))
