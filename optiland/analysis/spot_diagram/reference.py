"""Spot Diagram Reference Strategies

This module provides configurable reference point strategies for centering
spot diagram data. The center of calculation can be either the chief ray
intersection or the geometric centroid of the traced rays.

Kramer Harrison, 2025
"""

from __future__ import annotations

import abc
from enum import StrEnum
from typing import TYPE_CHECKING
from warnings import warn

import optiland.backend as be
from optiland.rays.ray_aiming._warnings import aiming_warnings_silenced, field_text

if TYPE_CHECKING:
    from optiland._types import BEArray
    from optiland.optic import Optic

    from .core import SpotData


def weighted_mean(values: BEArray, weight: BEArray | None) -> BEArray:
    """Mean of per-ray values, weighted if weights are given.

    Args:
        values: One value per ray.
        weight: One non-negative weight per ray, or None for equal weights.

    Returns:
        The (weighted) mean of ``values``, or NaN if there are none.
    """
    if be.size(values) == 0:
        return be.array(float("nan"))
    if weight is None:
        return be.mean(values)
    return be.sum(weight * values) / be.sum(weight)


class SpotReferenceType(StrEnum):
    """Defines the available reference point types for spot centering."""

    CHIEF_RAY = "chief_ray"
    CENTROID = "centroid"


class SpotReferenceStrategy(abc.ABC):
    """Abstract base class for spot diagram reference strategies."""

    @abc.abstractmethod
    def get_centers(
        self,
        data: list[list[SpotData]],
        ref_wavelength_index: int,
        optic: Optic,
        fields: list[tuple[float, float]],
        wavelength: float,
        coordinates: str,
    ) -> list[tuple[BEArray, BEArray]]:
        """Computes the (x, y) center for each field.

        Args:
            data: Nested list of spot data, ordered [field][wavelength].
            ref_wavelength_index: Index of the reference wavelength.
            optic: The optical system being analyzed.
            fields: List of (Hx, Hy) field coordinates.
            wavelength: Reference wavelength value in micrometers.
            coordinates: Coordinate system ('global' or 'local').

        Returns:
            A list of (x, y) center tuples, one per field.
        """


class CentroidReference(SpotReferenceStrategy):
    """Centers spots using the geometric centroid of rays at the reference
    wavelength."""

    def get_centers(
        self,
        data: list[list[SpotData]],
        ref_wavelength_index: int,
        optic: Optic,
        fields: list[tuple[float, float]],
        wavelength: float,
        coordinates: str,
    ) -> list[tuple[BEArray, BEArray]]:
        """Computes centroids from the mean of ray intersections, weighted by
        the pupil apodization if there is one."""
        spots = [field_data[ref_wavelength_index] for field_data in data]
        return [
            (
                weighted_mean(spot.x, spot.weight),
                weighted_mean(spot.y, spot.weight),
            )
            for spot in spots
        ]


class ChiefRayReference(SpotReferenceStrategy):
    """Centers spots using the chief ray intersection at the reference
    wavelength.

    A field whose chief ray fails to trace is centered on its centroid.
    """

    def __init__(self) -> None:
        # Fields already warned about, as the centers are computed repeatedly
        self._warned: set[int] = set()

    def get_centers(
        self,
        data: list[list[SpotData]],
        ref_wavelength_index: int,
        optic: Optic,
        fields: list[tuple[float, float]],
        wavelength: float,
        coordinates: str,
    ) -> list[tuple[BEArray, BEArray]]:
        """Computes centers from chief ray (Px=0, Py=0) intersections."""
        from optiland.coordinate_system import transform

        centers = []
        for index, (H_x, H_y) in enumerate(fields):
            ray = optic.trace_generic(Hx=H_x, Hy=H_y, Px=0, Py=0, wavelength=wavelength)
            if coordinates == "local":
                x, y, _ = transform(
                    ray.x, ray.y, ray.z, optic.image_surface, is_global=True
                )
            else:
                x, y = ray.x, ray.y
            x, y = x.ravel()[0], y.ravel()[0]
            if not (be.isfinite(x) and be.isfinite(y)):
                spot = data[index][ref_wavelength_index]
                x = weighted_mean(spot.x, spot.weight)
                y = weighted_mean(spot.y, spot.weight)
                self._warn_failed_chief_ray(index, (H_x, H_y), be.size(spot.x))
            centers.append((x, y))
        return centers

    def _warn_failed_chief_ray(
        self, index: int, field: tuple[float, float], num_rays: int
    ) -> None:
        """Warns once per field that its centroid replaces the chief ray.

        Args:
            index: Index of the field.
            field: The (Hx, Hy) field coordinates.
            num_rays: Number of rays in the centroid. With none there is no
                replacement to report.
        """
        if not num_rays or index in self._warned or aiming_warnings_silenced():
            return
        self._warned.add(index)
        warn(
            f"The chief ray of field {field_text(*field)} failed to trace. The "
            "centroid of its rays is the reference instead.",
            UserWarning,
            stacklevel=4,
        )


def create_reference_strategy(
    reference: str | SpotReferenceType,
) -> SpotReferenceStrategy:
    """Factory function to create a reference strategy from a type string.

    Args:
        reference: The reference type, either a SpotReferenceType enum value
            or a string ('chief_ray' or 'centroid').

    Returns:
        The corresponding SpotReferenceStrategy instance.

    Raises:
        ValueError: If the reference type is not recognized.
    """
    ref = SpotReferenceType(reference)
    strategies = {
        SpotReferenceType.CHIEF_RAY: ChiefRayReference,
        SpotReferenceType.CENTROID: CentroidReference,
    }
    return strategies[ref]()
