"""The radius and conic columns of the lens table, for every surface type."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import optiland.backend as be
from optiland.surfaces.factories.geometry_configs import descriptor_for_type

if TYPE_CHECKING:
    from optiland.surfaces.factories.geometry_descriptors import ScalarParameter

#: Attributes that are written through the optic's updater, by updater method.
_UPDATER_METHODS = {"radius": "set_radius", "k": "set_conic"}


def shape_column(surface: Any, role: str) -> tuple[Any, ScalarParameter | None]:
    """Find what the radius or conic column of the lens table shows.

    Args:
        surface: The surface of one table row.
        role: ``"radius"`` or ``"conic"``.

    Returns:
        The object that stores the value, and the parameter. The parameter is
        ``None`` if the surface type has no such value.
    """
    described = descriptor_for_type(surface.surface_type or "")
    owner = surface.interaction_model if described.by_interaction else surface.geometry
    vertex = described.vertex or descriptor_for_type("standard").vertex
    return owner, next((p for p in vertex if p.role == role), None)


def write_shape_role(optic: Any, row: int, role: str, value: float) -> None:
    """Write the radius or conic of a surface; do nothing if its type has none.

    Args:
        optic: The optic to change.
        row: Surface index.
        role: ``"radius"`` or ``"conic"``.
        value: The new value.
    """
    owner, parameter = shape_column(optic.surfaces.surfaces[row], role)
    if parameter is None:
        return
    attribute = parameter.attribute
    if parameter.write is not None:
        parameter.write(owner, value)
    elif attribute not in _UPDATER_METHODS:
        setattr(owner, attribute, be.array(value))
    elif role == "radius" or hasattr(owner, attribute):  # a plane has no conic
        getattr(optic.updater, _UPDATER_METHODS[attribute])(value, row)
