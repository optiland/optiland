"""Turns a lens with one configuration into a zoom, as one undo step.

Every position starts as a copy of the lens. The chosen gaps become rows with
free cells, and each position gets the same focal length goal, to be edited.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

from optiland_gui.services.tolerance_tables import is_air

from .model import Cell, Configuration, Freedom, ParameterKey, ParameterRow
from .parameters import find_parameter, usable_parameter
from .variables import freedom_of, with_freedom

if TYPE_CHECKING:
    from collections.abc import Iterable

    from optiland.optic import Optic

    from .service import ConfigurationService

_GOAL_TYPE = "f2"


@dataclass(frozen=True)
class Gap:
    """An air gap of a lens.

    Attributes:
        surface: The surface whose thickness it is.
        value: The thickness.
        reason: Why it cannot differ per position, ``""`` if it can.
    """

    surface: int
    value: float
    reason: str


def _key(surface: int) -> ParameterKey:
    return ParameterKey("surface", "thickness", surface)


def air_gaps(optic: Optic) -> list[Gap]:
    """List the finite gaps of a lens that are filled with air."""
    gaps = []
    for surface in range(optic.surfaces.num_surfaces - 1):
        parameter = find_parameter(optic, _key(surface))
        material = optic.surfaces[surface].material_post
        if parameter is None or not is_air(material, optic.primary_wavelength):
            continue
        value = parameter.read(optic)
        if math.isfinite(value):
            gaps.append(Gap(surface, value, parameter.blocked_by(optic) or ""))
    return gaps


def set_up_zoom(
    service: ConfigurationService,
    optic: Optic,
    optimization,
    positions: int,
    surfaces: Iterable[int],
) -> bool:
    """Create the positions, rows, variables and goal of a zoom.

    A focal length goal that the lens already has is kept as it is.

    Args:
        service: Holds the table, which must have one configuration.
        optic: The open lens, which does not change.
        optimization: The optimization service with variables and goals.
        positions: Number of configurations, at least two.
        surfaces: The surfaces whose gaps move.

    Returns:
        Whether the zoom was set up.
    """
    table = service.configurations
    reason = service.blocker
    if not table.is_single:
        reason = "The lens has several configurations already."
    if reason:
        return service.refuse("Zoom not set up", reason)
    for number in range(2, positions + 1):
        table = table.add(Configuration.new(f"Configuration {number}"), {})
    variables = optimization.get_variables()
    for surface in surfaces:
        parameter, reason = usable_parameter(optic, _key(surface))
        if parameter is None:
            return service.refuse("Zoom not set up", reason)
        definition = parameter.variable()
        freedom = freedom_of(variables, definition) or Freedom()
        row = ParameterRow(parameter.key, parameter.label)
        table = table.add_row(row, Cell(parameter.read(optic), freedom))
        variables = with_freedom(variables, definition, freedom)
    operands = optimization.get_operands()
    if all(goal["type"] != _GOAL_TYPE for goal in operands):
        efl = float(optic.paraxial.f2())
        if math.isfinite(efl):
            operands.append(
                {
                    "type": _GOAL_TYPE,
                    "category": "Paraxial",
                    "target": efl,
                    "min_val": None,
                    "max_val": None,
                    "weight": 1.0,
                    "input_data_str": "{}",
                }
            )
    service.edit("Set up zoom", table, variables=variables, operands=operands)
    return True
