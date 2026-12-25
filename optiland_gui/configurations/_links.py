"""Which values of a lens its pickups and solves set."""

from __future__ import annotations

from typing import TYPE_CHECKING

from optiland.solves.curvature import CurvatureSolve
from optiland.solves.quick_focus import QuickFocusSolve
from optiland.solves.thickness import ThicknessSolve

if TYPE_CHECKING:
    from optiland.optic import Optic
    from optiland.solves.base import BaseSolve

#: Name of the value that the last part of a pickup path stands for.
_PATH_NAMES = {
    "radius": "radius",
    "conic": "conic",
    "thickness": "thickness",
    "k": "conic",
    "rx": "tilt_x",
    "ry": "tilt_y",
    "x": "decenter_x",
    "y": "decenter_y",
    "material_post": "index",
    "r_max": "semi_diameter",
}


def linked_reason(optic: Optic, surface: int, name: str) -> str | None:
    """Say which link sets a value, so that a value written to it is lost.

    This is the only place of the package that reads pickups and solves.

    Args:
        optic: The lens.
        surface: Surface number.
        name: ``"radius"``, ``"conic"``, ``"thickness"``, ``"coeff:<index>"``,
            ``"tilt_x"`` and so on.

    Returns:
        The reason, or None if the value is free to change.
    """
    for pickup in optic.pickups.pickups:
        if pickup.target_surface_idx == surface and _sets(pickup.attr_type, name):
            return f"A pickup from surface {pickup.source_surface_idx} sets this value."
    for solve in optic.solves.solves:
        if _solved(optic, solve) == (surface, name):
            return "A solve sets this value."
    return None


def _sets(path: str, name: str) -> bool:
    """Whether a pickup of ``path`` sets the value called ``name``."""
    last = path.rsplit(".", 1)[-1].split("[", 1)[0]
    if name.startswith("coeff:"):
        # Each surface type has another name for its coefficients.
        return last not in _PATH_NAMES
    return _PATH_NAMES.get(last, last) == name


def _solved(optic: Optic, solve: BaseSolve) -> tuple[int, str] | None:
    """Return the surface and name of the value that a solve sets."""
    if isinstance(solve, CurvatureSolve):
        return solve.surface_idx, "radius"
    if isinstance(solve, ThicknessSolve):
        # It moves its surface, which changes the gap in front of it.
        return solve.surface_idx - 1, "thickness"
    if isinstance(solve, QuickFocusSolve):
        return optic.surfaces.num_surfaces - 2, "thickness"
    return None
