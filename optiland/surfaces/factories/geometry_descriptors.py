"""What an editor needs to know about a surface type.

Each geometry configuration in ``geometry_configs`` names one
:class:`GeometryDescriptor`. It holds the facts that have no other home: the
display name, the parameters that a user may edit and how to write them, the
layout of the coefficients, and the start values for a change to this type.

This module is plain data. It draws nothing and knows no user interface.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping


@dataclass(frozen=True)
class ScalarParameter:
    """One editable number of a surface type.

    Attributes:
        key: Stable identifier within the surface, e.g. ``"radius_x"``.
        label: Display name.
        attribute: Where the value is stored: an attribute of the geometry, or
            of the interaction model if the type is recognized by that model.
        unit: Display unit, may be empty.
        tooltip: Extra explanation for the user.
        role: The column of a lens table that shows this value, if any.
        write: ``write(owner, value)`` stores a new value and everything that
            depends on it. ``None`` if setting the attribute is enough.
        variable: Optimizer variable type, ``None`` if it cannot be varied.
        variable_kwargs: Arguments of that variable besides the surface number.
        box_label: Name in the surface properties box, ``None`` if not shown.
    """

    key: str
    label: str
    attribute: str
    unit: str = ""
    tooltip: str = ""
    role: Literal["radius", "conic"] | None = None
    write: Callable[[Any, Any], None] | None = None
    variable: str | None = None
    variable_kwargs: Mapping[str, Any] = field(default_factory=dict)
    box_label: str | None = None


@dataclass(frozen=True)
class CoefficientTerms:
    """The coefficients of a surface type.

    Attributes:
        attribute: Attribute of the geometry that holds them.
        layout: How they are stored. ``"list"`` is a Python list, ``"array"``
            a 1D array and ``"grid"`` a 2D array of orders. ``"orders"`` is a
            dictionary keyed by order, ``"q2d"`` one keyed by Forbes Q-2D
            term. ``"fixed"`` is a grid of heights whose size cannot change.
        label: Turns the index of a term into its display name.
        variable: Optimizer variable type, ``None`` if they cannot be varied.
        index_name: Name of the variable argument that takes the index.
        unit: Display unit, may be empty.
        tooltip: Extra explanation for the user.
        box_label: Name in the surface properties box, ``None`` if not shown.
    """

    attribute: str
    layout: Literal["list", "array", "grid", "orders", "q2d", "fixed"]
    label: Callable[..., str]
    variable: str | None = None
    index_name: str = "coeff_index"
    unit: str = ""
    tooltip: str = ""
    box_label: str | None = None


@dataclass(frozen=True)
class GeometryDescriptor:
    """The facts about one surface type.

    Attributes:
        label: Display name of the type.
        geometries: Exact names of the geometry classes that mean this type.
            Empty if the geometry alone does not reveal the type.
        vertex: Radii, conics and other values that come before the
            coefficients.
        terms: The coefficients, if the type has any.
        norms: Normalization lengths, which come after the coefficients.
        seed: Returns the arguments of ``surfaces.add`` for a surface that
            changes to this type. It receives the old surface as an object
            with ``radius``, ``conic``, ``half`` (semi-diameter), ``old`` (the
            old geometry) and ``base`` (radius and conic as a dictionary).
            ``None`` keeps the radius and conic. A type that forces an
            interaction model must also return what that model needs: ``f`` or
            ``phase_profile``.
        normalized: Whether the normalization follows the semi-aperture, so
            that it needs a paraxial update after every change.
        by_interaction: Whether a surface has this type because of its
            interaction model and not because of its geometry.
    """

    label: str
    geometries: tuple[str, ...] = ()
    vertex: tuple[ScalarParameter, ...] = ()
    terms: CoefficientTerms | None = None
    norms: tuple[ScalarParameter, ...] = ()
    seed: Callable[[Any], dict[str, Any]] | None = None
    normalized: bool = False
    by_interaction: bool = False


_ROTATIONAL = (
    ScalarParameter(
        "radius", "Radius", "radius", unit="mm", role="radius", variable="radius"
    ),
    ScalarParameter("conic", "Conic", "k", role="conic", variable="conic"),
)
_GRATING_LINES = (
    ScalarParameter(
        "grating_order",
        "Diffraction order",
        "grating_order",
        tooltip="Integer diffraction order m",
    ),
    ScalarParameter(
        "grating_period",
        "Groove period",
        "grating_period",
        unit="µm",
        tooltip="Distance between grooves",
    ),
    ScalarParameter(
        "groove_orientation_angle",
        "Groove angle",
        "groove_orientation_angle",
        unit="rad",
        tooltip="Groove orientation in the surface plane",
    ),
)
_NORM_RADIUS = ScalarParameter(
    "norm_radius",
    "Normalization radius",
    "norm_radius",
    unit="mm",
    variable="norm_radius",
)


def _default_descriptor(label: str, geometry: Any = None) -> GeometryDescriptor:
    """Describe a type or geometry that has no descriptor of its own."""
    lines = _GRATING_LINES if hasattr(geometry, "grating_period") else ()
    norms = (_NORM_RADIUS,) if hasattr(geometry, "norm_radius") else ()
    return GeometryDescriptor(label, vertex=_ROTATIONAL + lines, norms=norms)
