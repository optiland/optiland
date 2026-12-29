"""Links between lens table cells: pickups and paraxial solves.

A cell is ``(surface, parameter)`` with a parameter of :data:`PARAMETERS`. A
*link* sets such a cell: a pickup makes it follow the same parameter of another
surface, a solve computes it from a paraxial ray. This module is pure logic (no
Qt). It reads the links of an :class:`~optiland.optic.Optic`, describes them in
plain words and checks whether a new one makes sense.
:mod:`~optiland_gui.services.link_solver` writes and applies them.

A thickness solve moves the surface it names, so it sets the gap *before* that
surface: a solve on surface ``k`` belongs to the thickness cell of row
``k - 1``. Only :class:`SolveKind` and :func:`solve_cell` know this shift.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

import optiland.backend as be
from optiland.pickup import Pickup
from optiland.solves.curvature import (
    ChiefRayAngleCurvatureSolve,
    CurvatureSolve,
    MarginalRayAngleCurvatureSolve,
)
from optiland.solves.quick_focus import QuickFocusSolve
from optiland.solves.thickness import (
    ChiefRayHeightThicknessSolve,
    MarginalRayHeightThicknessSolve,
    ThicknessSolve,
)
from optiland.surfaces.factories.geometry_configs import descriptor_for_type

from .surface_types import ensure_surface_type

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from optiland.optic import Optic
    from optiland.solves.base import BaseSolve

#: Parameters of a surface that the lens table can link.
PARAMETERS = ("radius", "conic", "thickness")

#: Geometry attributes that the core pickups and solves can write. The radius
#: and conic columns of other surface types show a value they cannot reach.
_WRITABLE_ATTRIBUTES = {"radius": {"radius", "R_yz"}, "conic": {"k"}}

#: Generic pickup paths that end at a value of the lens table.
_PATH_PARAMETERS = {"geometry.radius": "radius", "geometry.k": "conic"}
#: Value names of the other generic paths, by the last part of the path.
_VALUE_NAMES = {
    "radius": "radius",
    "conic": "conic",
    "thickness": "thickness",
    "k": "conic",
    "rx": "tilt_x",
    "ry": "tilt_y",
    "rz": "tilt_z",
    "x": "decenter_x",
    "y": "decenter_y",
    "material_post": "index",
    "r_max": "semi_diameter",
}
_SURFACE_PATH = re.compile(r"^(?:surface_group|surfaces)(?:\.surfaces)?\[i\]\.(.+)$")


class LinkError(ValueError):
    """A link that cannot be used; the message is meant for the user.

    Attributes:
        field: The input that causes it: ``"source"``, ``"scale"``,
            ``"offset"``, ``"target"``, or None for the link as a whole.
    """

    def __init__(self, message: str, field: str | None = None) -> None:
        super().__init__(message)
        self.field = field


class LinkConflictError(LinkError):
    """The cell already has an owner that would have to be replaced."""


@dataclass(frozen=True)
class SolveKind:
    """A paraxial solve that the lens table can create.

    Attributes:
        key: Name of the solve in the core solve factory.
        label: Display name, such as ``"Marginal ray height"``.
        parameter: The cell parameter it sets.
        ray: Name of the ray in sentences.
        target: Attribute of the solve that holds the target value.
        unit: Unit of the target value.
        solve_class: The core class.
    """

    key: str
    label: str
    parameter: str
    ray: str
    target: str
    unit: str
    solve_class: type

    def surface(self, row: int) -> int:
        """Return the surface that the solve of a table row names."""
        return row + 1 if self.parameter == "thickness" else row

    def measured(self, optic: Optic, row: int) -> float:
        """Return the present value of the quantity the solve controls."""
        heights, slopes = getattr(optic.paraxial, f"{self.ray}_ray")()
        values = heights if self.target == "height" else slopes
        return as_float(values[self.surface(row)])

    def place(self, row: int) -> str:
        """Say where the target value applies."""
        relation = "at" if self.target == "height" else "after"
        return f"{relation} surface {self.surface(row)}"

    def describe(self, row: int, value: float) -> str:
        """Describe the solve of a table row in a sentence."""
        return (
            f"Solved so that the {self.ray} ray {self.target} {self.place(row)} "
            f"is {format_number(value)} {self.unit}"
        )


SOLVE_KINDS: dict[str, SolveKind] = {
    kind.key: kind
    for kind in (
        SolveKind(
            "marginal_ray_angle",
            "Marginal ray angle",
            "radius",
            "marginal",
            "angle",
            "rad",
            MarginalRayAngleCurvatureSolve,
        ),
        SolveKind(
            "chief_ray_angle",
            "Chief ray angle",
            "radius",
            "chief",
            "angle",
            "rad",
            ChiefRayAngleCurvatureSolve,
        ),
        SolveKind(
            "marginal_ray_height",
            "Marginal ray height",
            "thickness",
            "marginal",
            "height",
            "mm",
            MarginalRayHeightThicknessSolve,
        ),
        SolveKind(
            "chief_ray_height",
            "Chief ray height",
            "thickness",
            "chief",
            "height",
            "mm",
            ChiefRayHeightThicknessSolve,
        ),
    )
}

#: The cell a solve sets, by base class. Solves that the table cannot create
#: still have to show up in it.
_SOLVE_CELLS: tuple[tuple[type, Callable[[Any, Any], tuple[int, str]]], ...] = (
    (ThicknessSolve, lambda optic, solve: (int(solve.surface_idx) - 1, "thickness")),
    (CurvatureSolve, lambda optic, solve: (int(solve.surface_idx), "radius")),
    (QuickFocusSolve, lambda optic, solve: (len(optic.surfaces) - 2, "thickness")),
)


@dataclass(frozen=True)
class FollowSpec:
    """A cell that follows the same parameter of another surface.

    Attributes:
        row: Surface of the cell.
        parameter: One of :data:`PARAMETERS`.
        source: Surface to follow.
        scale: Factor applied to the value of the source.
        offset: Amount added after scaling.
    """

    row: int
    parameter: str
    source: int
    scale: float = 1.0
    offset: float = 0.0


@dataclass(frozen=True)
class SolveSpec:
    """A cell that is computed by a paraxial solve.

    Attributes:
        row: Surface of the cell. For a thickness, the solve itself names the
            next surface.
        kind: Key of :data:`SOLVE_KINDS`.
        target: Target ray height or angle.
    """

    row: int
    kind: str
    target: float = 0.0

    @property
    def parameter(self) -> str:
        """The cell parameter the solve sets."""
        return SOLVE_KINDS[self.kind].parameter


@dataclass(frozen=True)
class Link:
    """A link as the lens table shows it.

    Attributes:
        row: Surface of the linked cell.
        parameter: One of :data:`PARAMETERS`, or the path of a generic pickup
            that sets a value without a column.
        description: What the link does, in plain words.
        source_row: The surface the value comes from or is measured at, if
            there is one in this lens.
        spec: The definition, or None if the table cannot edit this link.
        follows: True for a pickup, False for a solve.
    """

    row: int
    parameter: str
    description: str
    source_row: int | None
    spec: FollowSpec | SolveSpec | None
    follows: bool


def format_number(value: float) -> str:
    """Return a value as short text with a real minus sign."""
    return f"{float(value):.6g}".replace("-", "\u2212")


def as_float(value: Any) -> float:
    """Return a backend scalar or an array with one element as a float."""
    return float(np.asarray(be.to_numpy(value)).reshape(-1)[0])


# ----------------------------------------------------------------------
# Reading links
# ----------------------------------------------------------------------


def absolute_index(optic: Optic, index: int) -> int:
    """Return a surface index counted from the object surface."""
    index = int(index)
    return index + len(optic.surfaces) if index < 0 else index


def pickup_parameter(pickup: Pickup) -> str:
    """Return the cell parameter of a pickup, or its path if it has no column."""
    if pickup.attr_type in PARAMETERS:
        return pickup.attr_type
    match = _SURFACE_PATH.match(pickup.attr_type)
    path = match[1] if match else pickup.attr_type
    return _PATH_PARAMETERS.get(path, path)


def solve_cell(optic: Optic, solve: BaseSolve) -> tuple[int, str]:
    """Return the ``(surface, parameter)`` that a solve sets."""
    for solve_class, cell in _SOLVE_CELLS:
        if isinstance(solve, solve_class):
            return cell(optic, solve)
    # A solve type from a plugin: show it on its surface, away from the columns.
    row = getattr(solve, "surface_idx", None)
    return (len(optic.surfaces) - 1 if row is None else int(row)), type(solve).__name__


def iter_owners(optic: Optic) -> Iterator[tuple[int, str, Pickup | BaseSolve]]:
    """Yield ``(surface, parameter, pickup or solve)`` in the order of application."""
    for pickup in optic.pickups.pickups:
        row = absolute_index(optic, pickup.target_surface_idx)
        yield row, pickup_parameter(pickup), pickup
    for solve in optic.solves.solves:
        yield (*solve_cell(optic, solve), solve)


def _follow_link(optic: Optic, row: int, parameter: str, pickup: Pickup) -> Link:
    """Describe a pickup."""
    source = absolute_index(optic, pickup.source_surface_idx)
    local = pickup.source_optic is optic
    name = parameter if parameter in PARAMETERS else f"\u201c{parameter}\u201d"
    text = f"Follows surface {source} {name}"
    if not local:
        text += " of another lens"
    if pickup.scale != 1:
        text += f" \u00d7 {format_number(pickup.scale)}"
    if pickup.offset != 0:
        sign = "\u2212" if pickup.offset < 0 else "+"
        text += f" {sign} {format_number(abs(pickup.offset))}"
    spec = None
    if local and pickup.attr_type in PARAMETERS:
        spec = FollowSpec(
            row, parameter, source, float(pickup.scale), float(pickup.offset)
        )
    return Link(row, parameter, text, source if local else None, spec, True)


def _solve_link(row: int, parameter: str, solve: BaseSolve) -> Link:
    """Describe a solve."""
    for kind in SOLVE_KINDS.values():
        if type(solve) is kind.solve_class:
            target = float(getattr(solve, kind.target))
            surface = kind.surface(row)
            return Link(
                row,
                parameter,
                kind.describe(row, target),
                surface if surface != row else None,
                SolveSpec(row, kind.key, target),
                False,
            )
    if isinstance(solve, QuickFocusSolve):
        text = "Keeps the image at the smallest on-axis spot (quick focus)"
        return Link(row, parameter, text, row + 1, None, False)
    text = f"Set by a solve that the table cannot edit ({type(solve).__name__})"
    return Link(row, parameter, text, None, None, False)


def find_links(optic: Optic) -> dict[tuple[int, str], Link]:
    """Return every link of a lens by the cell it sets.

    If a file has several links on one cell, the one that is applied last wins,
    as it does in the lens.

    Args:
        optic: The lens.
    """
    links = {}
    for row, parameter, owner in iter_owners(optic):
        links[row, parameter] = (
            _follow_link(optic, row, parameter, owner)
            if isinstance(owner, Pickup)
            else _solve_link(row, parameter, owner)
        )
    return links


def controlling_link(optic: Optic, surface: int, parameter: str) -> Link | None:
    """Return the link of a lens table cell, or None if it has none.

    Args:
        optic: The lens.
        surface: Surface index, which is also the row of the lens table. The
            thickness of surface ``k`` is the gap behind it.
        parameter: ``"radius"``, ``"conic"`` or ``"thickness"``.
    """
    return find_links(optic).get((surface, parameter))


def value_link(optic: Optic, surface: int, name: str) -> Link | None:
    """Return the link that sets a value, or None if edits to the value last.

    Unlike :func:`controlling_link`, this also finds the generic pickups that
    set a value without a column in the lens table.

    Args:
        optic: The lens.
        surface: Surface index, see :func:`controlling_link`.
        name: One of :data:`PARAMETERS`, ``"coeff:<index>"``, ``"tilt_x"``,
            ``"decenter_x"``, ``"index"``, ``"semi_diameter"`` and so on.
    """
    links = find_links(optic).items()
    return next(
        (link for (row, _), link in links if row == surface and _sets(link, name)),
        None,
    )


def _sets(link: Link, name: str) -> bool:
    """Whether a link sets the value ``name`` of its surface."""
    last = link.parameter.rsplit(".", 1)[-1].split("[", 1)[0]
    if link.follows and name.startswith("coeff:"):
        # Each surface type has another name for its coefficients.
        return last not in _VALUE_NAMES
    return _VALUE_NAMES.get(last, last) == name


def is_linked(optic: Optic, surface: int, name: str) -> bool:
    """Whether a pickup or solve sets a value, so that edits to it do not last.

    Args:
        optic: The lens.
        surface: Surface index, see :func:`controlling_link`.
        name: See :func:`value_link`.
    """
    return value_link(optic, surface, name) is not None


# ----------------------------------------------------------------------
# What can be linked
# ----------------------------------------------------------------------


def read_value(optic: Optic, row: int, parameter: str) -> float:
    """Return the present value of a cell."""
    if parameter == "thickness":
        return as_float(optic.surfaces.get_thickness(row))
    geometry = optic.surfaces[row].geometry
    # A plane has no conic constant.
    return as_float(
        geometry.radius if parameter == "radius" else getattr(geometry, "k", 0.0)
    )


def unlinkable_reason(optic: Optic, row: int, parameter: str) -> str | None:
    """Say why a radius or conic cannot take part in a link, or return None.

    Args:
        optic: The lens.
        row: Surface index.
        parameter: One of :data:`PARAMETERS`.
    """
    if not 0 <= row < len(optic.surfaces) - 1 or (
        row == 0 and parameter != "thickness"
    ):
        return f"Surface {row} has no {parameter} to link."
    if parameter == "thickness":
        return None
    surface = optic.surfaces[row]
    ensure_surface_type(surface)
    described = descriptor_for_type(surface.surface_type or "")
    shown = next((p for p in described.vertex if p.role == parameter), None)
    if shown is None or shown.attribute not in _WRITABLE_ATTRIBUTES[parameter]:
        return f"The {parameter} of a {described.label} surface cannot be linked."
    if not hasattr(surface.geometry, shown.attribute):
        return f"Surface {row} is flat, so it has no {parameter}."
    return None


def linkable_sources(optic: Optic, row: int, parameter: str) -> list[int]:
    """Return the surfaces that a cell could follow."""
    return [
        source
        for source in range(len(optic.surfaces) - 1)
        if source != row
        and unlinkable_reason(optic, source, parameter) is None
        and (
            parameter != "thickness"
            or math.isfinite(read_value(optic, source, parameter))
        )
    ]


def _check_cycle(optic: Optic, spec: FollowSpec) -> None:
    """Refuse a pickup that would follow itself through other pickups."""
    follows = {
        (row, parameter): absolute_index(optic, owner.source_surface_idx)
        for row, parameter, owner in iter_owners(optic)
        if isinstance(owner, Pickup) and owner.source_optic is optic
    }
    chain, row = [spec.source], spec.source
    while row != spec.row and (row, spec.parameter) in follows:
        row = follows[row, spec.parameter]
        if row in chain:
            break
        chain.append(row)
    if row == spec.row:
        path = ", which follows ".join(f"surface {index}" for index in chain)
        raise LinkError(f"This would be a circle: {path}.", "source")


def check_spec(optic: Optic, spec: FollowSpec | SolveSpec) -> None:
    """Check everything about a link that needs no calculation.

    Args:
        optic: The lens; it is not changed.
        spec: The wanted link.

    Raises:
        LinkError: If the link makes no sense.
    """
    reason = unlinkable_reason(optic, spec.row, spec.parameter)
    if reason is not None or spec.row == 0:
        raise LinkError(reason or "The object distance cannot be linked.")
    if isinstance(spec, SolveSpec):
        if not math.isfinite(spec.target):
            raise LinkError("Enter a number, such as 1.5.", "target")
        return
    for field in ("scale", "offset"):
        if not math.isfinite(getattr(spec, field)):
            raise LinkError("Enter a number, such as 1.5.", field)
    if spec.source == spec.row:
        raise LinkError("A surface cannot follow itself.", "source")
    reason = unlinkable_reason(optic, spec.source, spec.parameter)
    if reason is not None:
        raise LinkError(reason, "source")
    if spec.parameter == "thickness" and not math.isfinite(
        read_value(optic, spec.source, spec.parameter)
    ):
        raise LinkError(
            f"The thickness of surface {spec.source} is infinite.", "source"
        )
    _check_cycle(optic, spec)
