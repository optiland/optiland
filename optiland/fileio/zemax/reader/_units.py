"""Zemax lens units

Converts the lengths read from a .zmx file from the file's lens units to
millimetres, Optiland's unit of length. Wavelengths are in microns in both.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any

from optiland.fileio.zemax.surfaces import parameter_length_power

if TYPE_CHECKING:
    from optiland.fileio.zemax.model import ZemaxDataModel

# Millimetres per lens unit, by the first token of the UNIT line.
_MM_PER_UNIT: dict[str, float] = {
    "MM": 1.0,
    "CM": 10.0,
    "IN": 25.4,
    "INCH": 25.4,
    "M": 1000.0,
    "METER": 1000.0,
}

_HEIGHT_FIELDS = ("object_height", "paraxial_image_height", "real_image_height")
_LENGTH_KEYS = ("radius", "thickness", "semi_diameter")
_TILT_DECENTER_KEYS = ("tilt_decenter_before", "tilt_decenter_after")


def mm_per_lens_unit(unit: str) -> float:
    """Find the length of a lens unit in millimetres.

    Args:
        unit: The first token of the ``UNIT`` line, e.g. ``"IN"``.

    Returns:
        The factor that converts lengths in the file to millimetres. An unknown
        unit warns and counts as millimetres.
    """
    factor = _MM_PER_UNIT.get(unit.upper())
    if factor is None:
        warnings.warn(
            f"The lens unit '{unit}' is unknown; lengths are read as millimetres.",
            stacklevel=4,
        )
        return 1.0
    return factor


def scale_lengths(model: ZemaxDataModel, factor: float) -> None:
    """Multiply every length of a parsed file by a factor, in place.

    Angles, conics, f-numbers, numerical apertures, weights and vignetting
    factors do not depend on the lens unit and are left alone.

    Args:
        model: The parsed file.
        factor: Millimetres per lens unit.
    """
    if factor == 1.0:
        return
    if "EPD" in model.aperture:
        model.aperture["EPD"] *= factor
    if model.fields["type"] in _HEIGHT_FIELDS:
        for axis in ("x", "y"):
            model.fields[axis] = [v * factor for v in model.fields[axis]]
    for surf in model.surfaces.values():
        _scale_surface(surf, factor)


def _scale_surface(surf: dict[str, Any], factor: float) -> None:
    """Scale the lengths of one parsed surface, in place."""
    for key, value in surf.items():
        if key in _LENGTH_KEYS or key.startswith("param_"):
            surf[key] = value * _value_factor(surf["type"], key, factor)
    for key in _TILT_DECENTER_KEYS:
        if key in surf:
            surf[key]["param_0"] *= factor
            surf[key]["param_1"] *= factor
    if surf.get("aperture") is not None:
        surf["aperture"].scale(factor)
    for pickup in surf.get("pickups", []):
        pickup.offset *= _value_factor(surf["type"], pickup.key, factor)


def _value_factor(surface_type: str, key: str, factor: float) -> float:
    """The factor of a surface value: a length to some power, or no length."""
    if key in _LENGTH_KEYS:
        return factor
    if not key.startswith("param_"):
        return 1.0
    number = int(key.removeprefix("param_")) + 1
    return factor ** parameter_length_power(surface_type, number)
