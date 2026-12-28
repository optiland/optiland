"""The request of one ``RobustRayAimer.aim_rays`` call, and the stop it aims at.

Kramer Harrison, 2026
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import optiland.backend as be
from optiland.rays.ray_aiming.initialization import get_stop_radius_strategy
from optiland.rays.ray_aiming.parameterization import LaunchParameterization

if TYPE_CHECKING:
    from optiland.optic import Optic


@dataclass(frozen=True)
class AimingStop:
    """What all solves of one call share: the stop and how rays are launched.

    Attributes:
        stop_idx: Index of the stop surface.
        is_inf: Whether the object is at infinity.
        radius: Stop radius that the normalized pupil coordinates scale with.
        param: Launch parameterization. All solves share the entry frame, so
            it is built once per call.
    """

    stop_idx: int
    is_inf: bool
    radius: float
    param: LaunchParameterization

    @classmethod
    def for_optic(cls, optic: Optic) -> AimingStop:
        """The aperture stop of a system in its present state."""
        is_inf = getattr(optic.object_surface, "is_infinite", False)
        return cls(
            stop_idx=optic.surfaces.stop_index,
            is_inf=is_inf,
            radius=get_stop_radius_strategy(optic, "robust").calculate_stop_radius(),
            param=LaunchParameterization.for_optic(optic, bool(is_inf)),
        )


def _one_per_ray(values: Any, n: int) -> Any:
    """``values`` as a 1-D array; a single value is repeated ``n`` times."""
    values = be.as_array_1d(values)
    return values * be.ones(n) if len(values) == 1 and n > 1 else values


@dataclass(frozen=True)
class AimingCall:
    """The request of one :meth:`RobustRayAimer.aim_rays` call.

    Attributes:
        Hx, Hy: Normalized field coordinates, one per ray.
        Px, Py: Normalized pupil coordinates, one per ray.
        wavelengths: Wavelengths in microns, one per ray.
    """

    Hx: Any
    Hy: Any
    Px: Any
    Py: Any
    wavelengths: Any

    @classmethod
    def from_request(
        cls, fields: tuple, wavelengths: Any, pupil_coords: tuple
    ) -> AimingCall:
        """Bring the arguments of ``aim_rays`` to one entry per ray."""
        Px, Py = pupil_coords
        Px, Py = be.as_array_1d(Px), be.as_array_1d(Py)
        n = len(Px)
        Hx, Hy = fields
        Hx, Hy = _one_per_ray(Hx, n), _one_per_ray(Hy, n)
        if hasattr(wavelengths, "__len__"):
            wavelengths = _one_per_ray(wavelengths, n)
        else:
            wavelengths = be.ones(n) * float(wavelengths)
        return cls(Hx, Hy, Px, Py, wavelengths)
