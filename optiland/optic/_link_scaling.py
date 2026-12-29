"""Scaling of the lengths that the links of an optic store."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import optiland.backend as be
from optiland.fields.field_types import AngleField
from optiland.solves.thickness import (
    ChiefRayHeightThicknessSolve,
    ThicknessSolve,
)

if TYPE_CHECKING:
    from optiland.optic import Optic


def scale_link_lengths(optic: Optic, scale_factor: float) -> None:
    """Scale the lengths stored by the pickups and solves of an optic.

    Without this, the next ``update()`` would restore unscaled lengths. Values
    are rebound, never changed in place, as the caller may share an offset or
    height array.

    Args:
        optic: The optic that is being scaled.
        scale_factor: The factor by which the optic is scaled.
    """
    unknown_unit = []
    for pickup in optic.pickups.pickups:
        # The other lens is not scaled, so what the link should mean then is
        # ambiguous. It is left as it is.
        if pickup.source_optic is not optic:
            continue
        if pickup.attr_type in ("radius", "thickness"):
            pickup.offset = pickup.offset * scale_factor
        elif pickup.attr_type != "conic" and be.any(be.asarray(pickup.offset) != 0):
            unknown_unit.append(
                f"{pickup.attr_type!r} from surface {pickup.source_surface_idx} "
                f"to surface {pickup.target_surface_idx}"
            )

    # Field values are not scaled, so the chief ray heights scale with the lens
    # only when the fields are angles.
    angle_fields = isinstance(optic.fields.field_definition, AngleField)
    for solve in optic.solves.solves:
        if isinstance(solve, ChiefRayHeightThicknessSolve) and not angle_fields:
            continue
        if isinstance(solve, ThicknessSolve):
            solve.height = solve.height * scale_factor

    if unknown_unit:
        # stacklevel 3 points at the caller of scale_system
        warnings.warn(
            "scale_system did not scale the offset of these pickups, because "
            f"its unit is unknown: {'; '.join(unknown_unit)}. Scale the offset "
            "yourself if it is a length.",
            stacklevel=3,
        )
