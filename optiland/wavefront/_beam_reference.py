"""Fits the chief-ray reference sphere to the beam: its side and its size.

The sphere passes through the exit pupil, which lies before or beyond the image. With
the exit pupil at or near the image it is smaller than the beam, and a ray that misses
it has no optical path to it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import optiland.backend as be
from optiland._suggest import warn_caller

from .reference_geometry import (
    PlanarReference,
    ReferenceGeometry,
    SphericalReference,
    TelecentricSphericalReference,
    _BeyondImageSphericalReference,
    _closest_approach,
)
from .wavefront_data import (
    WavefrontData,
    _BeyondImageWavefrontData,
    _TelecentricWavefrontData,
)

if TYPE_CHECKING:
    from optiland._types import BEArrayT
    from optiland.rays.real_rays import RealRays


def on_pupil_side(
    geometry: ReferenceGeometry, exit_pupil_point: tuple, direction: tuple
) -> ReferenceGeometry:
    """Let the rays cross the reference sphere on the side of the exit pupil.

    Args:
        geometry: The reference from the chief ray. A plane, and the sphere of an
            exit pupil at infinity, have no side.
        exit_pupil_point: Exit pupil point ``(x, y, z)`` in global coordinates.
        direction: Direction cosines ``(L, M, N)`` at the image, of the chief ray or
            of all rays of the beam. Failed rays (NaN) do not count.

    Returns:
        The given geometry, or its counterpart for an exit pupil beyond the image.
    """
    if type(geometry) is not SphericalReference:
        return geometry
    terms = zip(exit_pupil_point, geometry.center, direction, strict=True)
    if bool(be.nansum(sum((p - c) * d for p, c, d in terms)) > 0):
        return _BeyondImageSphericalReference(geometry.center, geometry.radius)
    return geometry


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


def chief_ray_data_type(
    geometry: ReferenceGeometry, rays: RealRays, valid_mask: BEArrayT
) -> tuple[type[WavefrontData], dict[str, BEArrayT]]:
    """Choose the wavefront data type for a chief-ray reference.

    Args:
        geometry: The reference the OPD was measured against.
        rays: The rays at the image.
        valid_mask: Rays that reached the reference.

    Returns:
        The data class, and the extra fields it takes: for an exit pupil at
        infinity, the unit ray directions at the image, zero where invalid.
    """
    if isinstance(geometry, _BeyondImageSphericalReference):
        return _BeyondImageWavefrontData, {}
    if not isinstance(geometry, TelecentricSphericalReference):
        return WavefrontData, {}
    dirs = tuple(be.where(valid_mask, getattr(rays, c), 0.0) for c in "LMN")
    norm = be.sqrt(sum(d**2 for d in dirs))
    safe = be.where(norm > 0, norm, 1.0)
    names = ("pupil_L", "pupil_M", "pupil_N")
    return _TelecentricWavefrontData, {
        name: d / safe for name, d in zip(names, dirs, strict=True)
    }
