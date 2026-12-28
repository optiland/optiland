"""Counts the rays that fail to trace and warns about them.

A ray fails by total internal reflection or by missing a surface. Its image
coordinates are not finite. Its intensity stays positive, or is NaN after a
material that absorbs.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from warnings import warn

import optiland.backend as be
from optiland.rays.ray_aiming._warnings import aiming_warnings_silenced, field_text

if TYPE_CHECKING:
    from optiland._types import BEArray


class RayLossLog:
    """Lost rays of each trace, in order of field and then wavelength."""

    def __init__(self) -> None:
        self._counts: list[tuple[int, int]] = []  # (launched, lost)

    def traced_rays(
        self, x: BEArray, y: BEArray, z: BEArray, intensity: BEArray
    ) -> BEArray:
        """Finds the rays with finite image coordinates and counts the others.

        Args:
            x: Image x-coordinate of each ray.
            y: Image y-coordinate of each ray.
            z: Image z-coordinate of each ray.
            intensity: Image intensity of each ray.

        Returns:
            A boolean mask, True for rays with finite coordinates.
        """
        finite = be.isfinite(x) & be.isfinite(y) & be.isfinite(z)
        # A blocked ray is ordinary vignetting, so it does not count as lost
        lost = be.sum((intensity != 0) & ~finite)
        self._counts.append((be.size(x), int(lost)))
        return finite

    def lost_per_trace(self, num_wavelengths: int) -> list[list[int]]:
        """Number of lost rays, ordered [field][wavelength].

        Args:
            num_wavelengths: Number of wavelengths traced for each field.

        Returns:
            A nested list of ray counts.
        """
        lost = [count for _, count in self._counts]
        return [
            lost[start : start + num_wavelengths]
            for start in range(0, len(lost), num_wavelengths)
        ]

    def warn(
        self,
        analysis: str,
        fields: list[tuple[float, float]],
        num_wavelengths: int,
    ) -> None:
        """Warns if any ray was lost, unless in an optimization or tolerancing run.

        Args:
            analysis: Name of the analysis, to start the message.
            fields: The (Hx, Hy) coordinates of the fields.
            num_wavelengths: Number of wavelengths traced for each field.
        """
        per_field = [sum(row) for row in self.lost_per_trace(num_wavelengths)]
        lost = sum(per_field)
        if not lost or aiming_warnings_silenced():
            return

        launched = [count for count, _ in self._counts]
        worst = max(range(len(per_field)), key=per_field.__getitem__)
        start = worst * num_wavelengths
        worst_launched = sum(launched[start : start + num_wavelengths])
        warn(
            f"{analysis}: {lost} of {sum(launched)} rays failed (total internal "
            "reflection or missed surface). The worst field is "
            f"{field_text(*fields[worst])} with {per_field[worst]} of "
            f"{worst_launched} rays lost. Results use the remaining rays.",
            UserWarning,
            stacklevel=4,
        )
