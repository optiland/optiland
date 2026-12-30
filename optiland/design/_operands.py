"""Optimization operands that stand in for the metrics of a lens.

A metric is judged with ``measure``, which is not differentiable and can be
slow. An operand measures the same quantity, or one close to it, cheaply enough
for an optimizer or a Monte Carlo run.

All names here are *Experimental*.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

import optiland.backend as be
from optiland.design._problem import _is_glass_gap
from optiland.optimization.operand.operand import operand_registry

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from optiland.optic import Optic

# Rays across the pupil of the sampled MTF. 32 rays are off by up to 0.010 from
# the FFT MTF on a Cooke triplet at 50 cycles/mm, 64 rays by 0.0015.
_MTF_RAYS = 64


@dataclass(frozen=True)
class OperandSpec:
    """An operand that stands in for one value of a metric. *Experimental*.

    Attributes:
        operand_type: Name in ``optiland.optimization.operand_registry``.
        input_data: Arguments of the operand, without ``optic``.
        factor: Operand units per unit of the metric, > 0. For example 0.001
            for a metric in um and an operand in mm.
        reference: If given, the metric is the absolute distance of the
            operand from this value, in operand units.
        full_pupil: Whether the value is meaningless if a ray of the pupil
            fails to trace. An operand may leave such a ray out.
    """

    operand_type: str
    input_data: Mapping[str, Any]
    factor: float = 1.0
    reference: float | None = None
    full_pupil: bool = False

    def bounds(
        self, low: float | None, high: float | None
    ) -> tuple[float | None, float | None]:
        """Convert limits on the metric to limits on the operand.

        Args:
            low: Lowest allowed value of the metric, in its unit.
            high: Highest allowed value of the metric, in its unit. Needed if
                there is a ``reference``; ``low`` is then ignored.

        Returns:
            The lowest and the highest allowed value of the operand.
        """
        if self.reference is not None:
            half_width = high * self.factor
            return self.reference - half_width, self.reference + half_width
        return (
            None if low is None else low * self.factor,
            None if high is None else high * self.factor,
        )

    def metric_value(self, value: float) -> float:
        """Convert an operand value to the metric.

        Args:
            value: Value of the operand.

        Returns:
            The value in the unit of the metric.
        """
        if self.reference is not None:
            value = abs(value - self.reference)
        return value / self.factor


def _wavelengths(optic: Optic, choice: str) -> list[float]:
    if choice == "all":
        return [float(w) for w in optic.wavelengths.get_wavelengths()]
    return [float(optic.primary_wavelength)]


def _fields(optic: Optic) -> list[tuple[float, float]]:
    return [(float(x), float(y)) for x, y in optic.fields.get_field_coords()]


def _image_points(optic: Optic, choice: str) -> list[dict[str, float]]:
    """Field and wavelength arguments of every image point to look at."""
    return [
        {"Hx": x, "Hy": y, "wavelength": wavelength}
        for wavelength in _wavelengths(optic, choice)
        for x, y in _fields(optic)
    ]


def whole_lens(operand_type: str) -> Callable[..., list[OperandSpec]]:
    """Return a builder for an operand that needs nothing but the lens."""

    def build(optic: Optic) -> list[OperandSpec]:  # noqa: ARG001
        return [OperandSpec(operand_type, {})]

    return build


def glass_gaps(operand_type: str) -> Callable[..., list[OperandSpec]]:
    """Return a builder for one operand per glass gap."""

    def build(optic: Optic) -> list[OperandSpec]:
        return [
            OperandSpec(operand_type, {"surface_number": s})
            for s in range(1, optic.surfaces.num_surfaces - 1)
            if _is_glass_gap(optic, s)
        ]

    return build


def back_focus(optic: Optic) -> list[OperandSpec]:
    """The last gap before the image."""
    last_gap = optic.surfaces.num_surfaces - 2
    return [OperandSpec("center_thickness", {"surface_number": last_gap})]


def rms_spot(
    optic: Optic, wavelength: str = "primary", num_rings: int = 6
) -> list[OperandSpec]:
    """RMS spot radius (mm) at every field."""
    fixed = {
        "surface_number": -1,
        "num_rays": num_rings,
        "distribution": "hexapolar",
    }
    return [
        OperandSpec("rms_spot_size", point | fixed, factor=1e-3, full_pupil=True)
        for point in _image_points(optic, wavelength)
    ]


def rms_wavefront(
    optic: Optic, wavelength: str = "primary", num_rays: int = 6
) -> list[OperandSpec]:
    """RMS wavefront error (waves) at every field."""
    return [
        OperandSpec("rms_wavefront", point | {"num_rays": num_rays}, full_pupil=True)
        for point in _image_points(optic, wavelength)
    ]


def mtf(
    optic: Optic,
    frequency: float,
    wavelength: str = "primary",
    num_rays: int = 128,  # noqa: ARG001 - samples the FFT, not this operand
) -> list[OperandSpec]:
    """Sampled MTF at every field, tangential and sagittal."""
    fixed = {"frequency": frequency, "method": "sampled", "num_rays": _MTF_RAYS}
    return [
        OperandSpec("mtf", point | fixed | {"azimuth": azimuth}, full_pupil=True)
        for point in _image_points(optic, wavelength)
        for azimuth in ("tangential", "sagittal")
    ]


def distortion(
    optic: Optic,
    wavelength: str = "primary",
    num_points: int = 32,  # noqa: ARG001 - the fields of the lens are used
) -> list[OperandSpec]:
    """Signed distortion (percent) at every field along y, off axis.

    Returns:
        The operands; none for an object at a finite distance.

    Raises:
        ValueError: If a chief ray fails to trace.
    """
    heights = [y for x, y in _fields(optic) if x == 0 and y != 0]
    if not heights or not optic.object_surface.is_infinite:
        return []
    operand = operand_registry.get("distortion")
    specs = []
    for wave in _wavelengths(optic, wavelength):
        for y in heights:
            data = {"Hx": 0.0, "Hy": y, "wavelength": wave}
            if not np.isfinite(_values(operand(optic, **data))[0]):
                raise ValueError(f"The chief ray at field (0, {y:g}) fails to trace.")
            specs.append(OperandSpec("distortion", data, reference=0.0))
    return specs


def _values(values: Any) -> np.ndarray:
    return np.asarray(be.to_numpy(values), dtype=float).ravel()
