"""CODE V lens units

Converts the lengths read from a .seq file from the file's lens units to
millimetres, Optiland's unit of length.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from optiland.fileio.codev.model import CodeVDataModel

# Millimetres per lens unit, by the argument of the DIM command.
_MM_PER_UNIT: dict[str, float] = {
    "M": 1.0,
    "MM": 1.0,
    "C": 10.0,
    "CM": 10.0,
    "I": 25.4,
    "IN": 25.4,
}

_HEIGHT_FIELDS = ("object_height", "paraxial_image_height")
_LENGTH_KEYS = ("radius", "thickness", "mfl", "xde", "yde", "zde")


def mm_per_lens_unit(unit: str) -> float:
    """Find the length of a lens unit in millimetres.

    Args:
        unit: The argument of the ``DIM`` command, e.g. ``"I"``.

    Returns:
        The factor that converts lengths in the file to millimetres. An unknown
        unit warns and counts as millimetres.
    """
    factor = _MM_PER_UNIT.get(unit.upper())
    if factor is None:
        warnings.warn(
            f"The lens unit 'DIM {unit}' is unknown; lengths are read as millimetres.",
            stacklevel=4,
        )
        return 1.0
    return factor


def scale_lengths(model: CodeVDataModel, factor: float) -> None:
    """Multiply every length of a parsed file by a factor, in place.

    Angles, conics, f-numbers, numerical apertures and weights do not depend on
    the lens unit and are left alone. Wavelengths are in nanometres in the file
    whatever the lens unit.

    Args:
        model: The parsed file.
        factor: Millimetres per lens unit.
    """
    if factor == 1.0:
        return
    if "EPD" in model.aperture:
        model.aperture["EPD"] *= factor
    if model.fields.get("type") in _HEIGHT_FIELDS:
        for axis in ("x", "y"):
            model.fields[axis] = [v * factor for v in model.fields[axis]]
    for surf in model.surfaces.values():
        _scale_surface(surf, factor)


def _scale_surface(surf: dict[str, Any], factor: float) -> None:
    """Scale the lengths of one parsed surface, in place."""
    for key in _LENGTH_KEYS:
        if key in surf:
            surf[key] *= factor
    # The coefficients multiply r^4, r^6, ... and give a length.
    surf["coefficients"] = [
        value * factor ** (-3 - 2 * i) for i, value in enumerate(surf["coefficients"])
    ]
    if surf["aperture"] is not None:
        surf["aperture"].scale(factor)
