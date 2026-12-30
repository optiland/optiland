"""Checking and applying the surface edits of the MCP server.

Kramer Harrison, 2026
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import optiland.backend as be
from optiland.geometries import (
    BiconicGeometry,
    Plane,
    StandardGeometry,
    StandardGratingGeometry,
)
from optiland.materials import IdealMaterial

if TYPE_CHECKING:
    from collections.abc import Mapping

    from optiland.optic import Optic

_EDITABLE = ("radius", "thickness", "conic", "material")
_INFINITIES = {"Infinity": math.inf, "-Infinity": -math.inf, "NaN": math.nan}


def _number(name: str, value: Any) -> float:
    """``value`` as a float, reading the spellings used for infinity.

    Raises:
        ValueError: If it is not a number, or is a raw NaN or infinity.
    """
    if isinstance(value, str) and value in _INFINITIES:
        number = _INFINITIES[value]
    elif isinstance(value, int | float) and not isinstance(value, bool):
        try:
            number = float(value)
        except OverflowError:
            raise ValueError(f"'{name}' is too large.") from None
        if math.isinf(number):
            raise ValueError(f'Spell an infinite {name} as the string "Infinity".')
    else:
        raise ValueError(f"'{name}' must be a number, got {value!r}.")
    if math.isnan(number):
        raise ValueError(f"'{name}' must be finite, got NaN.")
    return number


def checked_changes(
    lens: Optic, surface: int, changes: Mapping[str, Any]
) -> dict[str, Any]:
    """The changes, with numbers as floats, if the surface can take them.

    Raises:
        ValueError: If the surface does not exist or a change makes no sense.
    """
    _check_target(lens, surface, changes)
    values: dict[str, Any] = {}
    if "radius" in changes:
        radius = _number("radius", changes["radius"])
        if radius == 0:
            raise ValueError('A radius cannot be 0; use "Infinity" for flat.')
        values["radius"] = math.inf if math.isinf(radius) else radius
    if "conic" in changes:
        values["conic"] = _number("conic", changes["conic"])
        if math.isinf(values["conic"]):
            raise ValueError("'conic' must be finite.")
    if {"radius", "conic"} & set(values):
        _check_shape(lens, surface, values)
    if "thickness" in changes:
        values["thickness"] = _thickness(surface, changes["thickness"])
    if "material" in changes:
        _check_refracting(lens, surface)
        values["material"] = changes["material"]
    return values


def _check_target(lens: Optic, surface: int, changes: Mapping[str, Any]) -> None:
    """Refuse a surface that does not exist or cannot take these changes."""
    image = len(lens.surfaces) - 1
    if type(surface) is not int:  # a bool is an int too
        raise ValueError(f"'surface' must be an integer, got {surface!r}.")
    if not 0 <= surface <= image:
        raise ValueError(
            f"Surface {surface} does not exist; this lens has surfaces 0 (object) "
            f"to {image} (image)."
        )
    if not changes or set(changes) - set(_EDITABLE):
        raise ValueError(
            f"'changes' takes one or more of {', '.join(_EDITABLE)}; "
            f"got {', '.join(map(str, changes)) or 'nothing'}."
        )
    if surface == 0 and set(changes) - {"thickness"}:
        raise ValueError("Only the thickness of the object surface can be changed.")
    if surface == image and set(changes) & {"thickness", "material"}:
        raise ValueError(
            "The image surface has no thickness or material behind it to change. "
            f"To move the image, set the thickness of surface {image - 1}."
        )


def _thickness(surface: int, value: Any) -> float:
    thickness = _number("thickness", value)
    if math.isinf(thickness) and (surface != 0 or thickness < 0):
        raise ValueError(
            "'thickness' must be finite; only the object surface may be at "
            '"Infinity".'
        )
    return thickness


def _check_shape(lens: Optic, surface: int, values: Mapping[str, Any]) -> None:
    geometry = lens.surfaces[surface].geometry
    if type(geometry) is Plane:
        if "conic" in values and not math.isfinite(values.get("radius", math.inf)):
            raise ValueError(
                f"Surface {surface} is flat, so a conic has no effect. Give a "
                "finite radius in the same call."
            )
    elif isinstance(geometry, BiconicGeometry) or not isinstance(
        geometry, StandardGeometry | StandardGratingGeometry
    ):
        raise ValueError(
            f"Surface {surface} is a {type(geometry).__name__}; its radius and "
            "conic cannot be edited with this tool."
        )


def _check_refracting(lens: Optic, surface: int) -> None:
    if any(
        lens.surfaces[i].interaction_model.is_reflective for i in (surface, surface + 1)
    ):
        raise ValueError(
            f"The medium after surface {surface} belongs to a mirror; this tool "
            "does not change materials at a mirror."
        )


def apply_changes(lens: Optic, surface: int, values: Mapping[str, Any]) -> None:
    setters = {
        "radius": lens.updater.set_radius,
        "conic": lens.updater.set_conic,
        "material": lens.updater.set_material,
        "thickness": lens.updater.set_thickness,
    }
    for name, set_value in setters.items():
        if name in values:
            set_value(values[name], surface)


def _scalar(value: Any) -> float:
    return float(be.to_numpy(value).ravel()[0])


def surface_row(lens: Optic, index: int) -> dict[str, Any]:
    """One surface in the units and spellings that edit_surface takes."""
    surface = lens.surfaces[index]
    geometry = surface.geometry
    last = index == len(lens.surfaces) - 1
    radius = getattr(geometry, "radius", None)
    material = surface.material_post
    if surface.interaction_model.is_reflective:
        name: Any = "mirror"
    elif isinstance(material, IdealMaterial):
        n, k = _scalar(material.index), _scalar(material.absorp)
        name = "air" if (n, k) == (1.0, 0.0) else {"index": n}
    else:
        name = getattr(material, "name", type(material).__name__)
    return {
        "surface": index,
        "type": type(geometry).__name__,
        "radius": None if radius is None else _scalar(radius),
        "thickness": None if last else _scalar(lens.surfaces.get_thickness(index)),
        "conic": _scalar(getattr(geometry, "k", 0.0)),
        "material": name,
    }


def check_kept(row: Mapping[str, Any], values: Mapping[str, Any]) -> None:
    """Refuse an edit that a pickup or solve has just undone."""
    tolerance = {64: 1e-9}.get(be.get_precision(), 1e-5)
    for name in {"radius", "thickness", "conic"} & set(values):
        if not math.isclose(
            row[name], values[name], rel_tol=tolerance, abs_tol=tolerance
        ):
            raise ValueError(
                f"The {name} of surface {row['surface']} is set by a pickup or "
                "solve, which would undo this edit. Change the value it follows "
                "instead."
            )
