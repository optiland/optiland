"""Display units of tolerance limits.

Limits are stored in core units. These helpers convert them to and from the
shop units a column can display.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable


@dataclass(frozen=True)
class Unit:
    """A display unit of one column family.

    Attributes:
        key: Identifier stored in ``ToleranceSetup.display_units``.
        label: Text shown in the UI.
        factor: Core units per display unit, for fixed conversions.
        of_nominal: True if the unit is a percentage of the row's nominal.
    """

    key: str
    label: str
    factor: float = 1.0
    of_nominal: bool = False


#: Tolerance type to column family.
FAMILIES: dict[str, str] = {
    "surface_tilt": "tilt",
    "element_tilt": "tilt",
    "element_roll": "tilt",
    "surface_decenter": "decenter",
    "element_decenter": "decenter",
    "thickness": "thickness",
    "radius": "radius",
    "fringes": "fringes",
    "irregularity": "fringes",
    "index": "index",
    "abbe": "abbe",
    "conic": "conic",
}

#: Column family to its display units, default first.
UNITS: dict[str, tuple[Unit, ...]] = {
    "tilt": (
        Unit("arcmin", "arcmin", 1.0 / 60.0),
        Unit("arcsec", "arcsec", 1.0 / 3600.0),
        Unit("deg", "deg"),
        Unit("mrad", "mrad", math.degrees(1e-3)),
    ),
    "decenter": (Unit("mm", "mm"), Unit("um", "µm", 1e-3)),
    "thickness": (Unit("mm", "mm"), Unit("um", "µm", 1e-3)),
    "radius": (Unit("mm", "mm"), Unit("pct", "% of R", of_nominal=True)),
    "fringes": (Unit("fringes", "fringes"),),
    "index": (Unit("dnd", "Δn_d"), Unit("e4", "×10⁻⁴", 1e-4)),
    "abbe": (Unit("dvd", "Δν_d"), Unit("pct", "% of ν_d", of_nominal=True)),
    "conic": (Unit("dk", "Δk"),),
}


def family_of(tolerance_type: str) -> str | None:
    """Return the column family of a tolerance type, or None if unknown."""
    return FAMILIES.get(tolerance_type)


def unit_for(family: str, key: str | None = None) -> Unit:
    """Return a family's unit, falling back to its default.

    Args:
        family: Column family.
        key: Unit key, or None for the default.

    Returns:
        The unit.

    Raises:
        KeyError: If the family is unknown.
    """
    units = UNITS[family]
    return next((unit for unit in units if unit.key == key), units[0])


def is_available(unit: Unit, context: float | None) -> bool:
    """Return whether a unit can be used for a row with this nominal.

    Args:
        unit: The unit.
        context: The row's nominal value; needed for percentage units.
    """
    if not unit.of_nominal:
        return True
    return context is not None and math.isfinite(context) and context != 0


def _factor(unit: Unit, context: float | None) -> float:
    if not unit.of_nominal:
        return unit.factor
    if not is_available(unit, context):
        raise ValueError(f"{unit.label} needs a finite, non-zero nominal value.")
    return abs(context) / 100.0


def _convert(
    value: float,
    family: str,
    key: str | None,
    context: float | None,
    operation: Callable[[float, float], float],
) -> float:
    return operation(value, _factor(unit_for(family, key), context))


def to_display(
    value: float, family: str, key: str | None = None, context: float | None = None
) -> float:
    """Convert a core value to a display unit.

    Args:
        value: Value in core units.
        family: Column family.
        key: Unit key, or None for the default.
        context: The row's nominal, for percentage units.

    Returns:
        The displayed value.

    Raises:
        ValueError: If a percentage unit has no usable nominal.
    """
    return _convert(value, family, key, context, lambda v, f: v / f)


def to_core(
    value: float, family: str, key: str | None = None, context: float | None = None
) -> float:
    """Convert a displayed value to core units.

    Args:
        value: Value in the display unit.
        family: Column family.
        key: Unit key, or None for the default.
        context: The row's nominal, for percentage units.

    Returns:
        The value in core units.

    Raises:
        ValueError: If a percentage unit has no usable nominal.
    """
    return _convert(value, family, key, context, lambda v, f: v * f)
