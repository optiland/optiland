"""The bookkeeping of one ``RobustRayAimer.aim_rays`` call.

The robust aimer solves the rays field by field. This module splits a request
into fields, collects the results and puts them back in the order of the
request. It solves nothing itself.

Kramer Harrison, 2026
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import optiland.backend as be
from optiland.rays.ray_aiming.initialization import get_stop_radius_strategy
from optiland.rays.ray_aiming.parameterization import LaunchParameterization

if TYPE_CHECKING:
    from optiland.optic import Optic
    from optiland.rays.ray_aiming.robust import RobustFieldReport


@dataclass(frozen=True)
class FieldGroup:
    """The requested rays of one field and wavelength.

    Attributes:
        Hx, Hy: Normalized field coordinates.
        wavelength: Wavelength in microns.
        rays: Indices of the rays in the request.
    """

    Hx: float
    Hy: float
    wavelength: float
    rays: list[int]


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


@dataclass
class AimingCall:
    """One :meth:`RobustRayAimer.aim_rays` call: the request and its results.

    Attributes:
        Hx, Hy: Normalized field coordinates, one per ray.
        Px, Py: Normalized pupil coordinates, one per ray.
        wavelengths: Wavelengths in microns, one per ray.
        guess_failed: Whether a guess of the caller was tried and failed.
        field_reports: Reports of the fields that were tried so far.
        num_converged: Number of rays that converged so far.
        order: Request indices of the solved rays, in the order of the solves.
        launches: Launch state of each solved field.
    """

    Hx: Any
    Hy: Any
    Px: Any
    Py: Any
    wavelengths: Any
    guess_failed: bool
    field_reports: list[RobustFieldReport] = field(default_factory=list)
    num_converged: int = 0
    order: list[int] = field(default_factory=list)
    launches: list[tuple] = field(default_factory=list)

    @classmethod
    def from_request(
        cls, fields: tuple, wavelengths: Any, pupil_coords: tuple, guess_failed: bool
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
        return cls(Hx, Hy, Px, Py, wavelengths, guess_failed)

    def by_field(self) -> list[FieldGroup]:
        """Group the rays that share a pupil map, smallest field first.

        With this order a large field can warm-start from the smaller fields
        that are already solved.
        """
        hx, hy, wl = (
            be.to_numpy(v).reshape(-1).tolist()
            for v in (self.Hx, self.Hy, self.wavelengths)
        )
        groups: dict[tuple[float, float, float], list[int]] = {}
        for i in range(len(self.Px)):
            groups.setdefault((hx[i], hy[i], wl[i]), []).append(i)
        ordered = sorted(groups, key=lambda k: k[0] ** 2 + k[1] ** 2)
        return [FieldGroup(*key, rays=groups[key]) for key in ordered]

    def add(self, group: FieldGroup, launch: tuple) -> None:
        """Store the solved launch state of one field."""
        self.order.extend(group.rays)
        self.launches.append(launch)

    def launch(self) -> tuple:
        """Launch state of all rays, in the order of the request."""
        position = [0] * len(self.order)
        for solved, requested in enumerate(self.order):
            position[requested] = solved
        return tuple(
            be.concatenate([launch[i] for launch in self.launches])[position]
            for i in range(6)
        )
