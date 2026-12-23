"""What an editor needs to know about a surface type.

Each geometry configuration in ``geometry_configs`` names one
:class:`GeometryDescriptor`. It holds the facts that have no other home: the
display name, the parameters that a user may edit and how to write them, the
layout of the coefficients, and the start values for a change to this type.

This module is plain data. It draws nothing and knows no user interface.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal

import optiland.backend as be
from optiland.surfaces.factories._geometry_seeds import (
    _abbe_lens_kwargs,
    _biconic_kwargs,
    _even_asphere_kwargs,
    _forbes_q2d_kwargs,
    _forbes_qbfs_kwargs,
    _grating_kwargs,
    _grid_sag_kwargs,
    _nurbs_kwargs,
    _odd_asphere_kwargs,
    _paraxial_kwargs,
    _polynomial_kwargs,
    _toroidal_kwargs,
    _zernike_kwargs,
)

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


def _set_biconic_radius_x(geometry: Any, value: float) -> None:
    """Write the X radius of a biconic geometry and keep ``radius``/``cx`` in step."""
    geometry.Rx = be.array(float(value))
    geometry.radius = geometry.Rx
    geometry.cx = be.array(
        0.0 if (value == 0 or value == float("inf")) else 1.0 / float(value)
    )


def _set_biconic_radius_y(geometry: Any, value: float) -> None:
    """Write the Y radius of a biconic geometry and keep ``cy`` in step."""
    geometry.Ry = be.array(value)
    geometry.cy = 1.0 / value if value != 0 else 0.0


def _set_abbe_focal_length(model: Any, value: float) -> None:
    """Write the focal length of an Abbe lens, which cannot be infinite."""
    if not 0 < value < float("inf"):
        raise ValueError("Abbe lens focal length must be positive and finite.")
    model.f = be.array(float(value))


def _superscript(power: int) -> str:
    return str(power).translate(str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹"))


def _power_label(step: int) -> Callable[[int], str]:
    """Label the terms of a power series in r whose exponents rise by *step*."""

    def label(k: int) -> str:
        power = step * (k + 1)
        return f"A{power}  r{_superscript(power)}" if power > 1 else "A1  r"

    return label


def _polynomial_label(i: int, j: int) -> str:
    """Label of the ``x^i y^j`` coefficient of a 2D polynomial."""
    x = "" if i == 0 else ("x" if i == 1 else f"x{_superscript(i)}")
    y = "" if j == 0 else ("y" if j == 1 else f"y{_superscript(j)}")
    return f"C[{i},{j}]  {x}{y}" if (x or y) else f"C[{i},{j}]  1"


_STANDARD = GeometryDescriptor("Standard", vertex=_ROTATIONAL)
_PLANE = GeometryDescriptor("Plane", vertex=_ROTATIONAL)
_PARAXIAL = GeometryDescriptor(
    "Paraxial (thin lens)",
    vertex=(
        ScalarParameter(
            "focal_length",
            "Focal length",
            "f",
            unit="mm",
            tooltip="Thin-lens focal length; inf adds no power",
            role="radius",
        ),
    ),
    seed=_paraxial_kwargs,
    by_interaction=True,
)
_ABBE_LENS = GeometryDescriptor(
    "Abbe Lens",
    vertex=(
        ScalarParameter(
            "focal_length",
            "Focal length",
            "f",
            unit="mm",
            tooltip="Focal length of the ideal aplanatic lens",
            role="radius",
            write=_set_abbe_focal_length,
        ),
    ),
    seed=_abbe_lens_kwargs,
    by_interaction=True,
)
_EVEN_ASPHERE = GeometryDescriptor(
    "Even Asphere",
    geometries=("EvenAsphere",),
    vertex=_ROTATIONAL,
    terms=CoefficientTerms(
        "coefficients", "list", _power_label(2), "asphere_coeff", "coeff_number"
    ),
    seed=_even_asphere_kwargs,
)
_ODD_ASPHERE = GeometryDescriptor(
    "Odd Asphere",
    geometries=("OddAsphere",),
    vertex=_ROTATIONAL,
    terms=CoefficientTerms(
        "coefficients", "list", _power_label(1), "asphere_coeff", "coeff_number"
    ),
    seed=_odd_asphere_kwargs,
)
_POLYNOMIAL = GeometryDescriptor(
    "Polynomial",
    geometries=("PolynomialGeometry",),
    vertex=_ROTATIONAL,
    terms=CoefficientTerms(
        "coefficients", "grid", _polynomial_label, "polynomial_coeff"
    ),
    seed=_polynomial_kwargs,
)
_CHEBYSHEV = GeometryDescriptor(
    "Chebyshev",
    geometries=("ChebyshevPolynomialGeometry",),
    vertex=_ROTATIONAL,
    terms=CoefficientTerms(
        "coefficients", "grid", _polynomial_label, "chebyshev_coeff"
    ),
    norms=(
        ScalarParameter("norm_x", "Norm X", "norm_x", unit="mm", box_label="Norm X"),
        ScalarParameter("norm_y", "Norm Y", "norm_y", unit="mm", box_label="Norm Y"),
    ),
    seed=_polynomial_kwargs,
    normalized=True,
)
_ZERNIKE = GeometryDescriptor(
    "Zernike",
    geometries=("ZernikePolynomialGeometry",),
    vertex=_ROTATIONAL,
    terms=CoefficientTerms(
        "coefficients", "array", lambda k: f"Z{k + 1}", "zernike_coeff"
    ),
    norms=(replace(_NORM_RADIUS, box_label="Normalization Radius"),),
    seed=_zernike_kwargs,
    normalized=True,
)
_TOROIDAL = GeometryDescriptor(
    "Toroidal",
    geometries=("ToroidalGeometry",),
    vertex=(
        ScalarParameter(
            "radius",
            "Radius YZ",
            "R_yz",
            unit="mm",
            role="radius",
            write=lambda geometry, value: geometry.set_radius_y(value),
            variable="radius",
            variable_kwargs={"axis": "y"},
        ),
        ScalarParameter(
            "radius_rot",
            "Radius of rotation XZ",
            "R_rot",
            unit="mm",
            write=lambda geometry, value: geometry.set_radius_x(value),
            variable="radius",
            variable_kwargs={"axis": "x"},
            box_label="Radius of Rotation (XZ)",
        ),
        ScalarParameter("conic", "Conic YZ", "k_yz", role="conic"),
    ),
    terms=CoefficientTerms(
        "coeffs_poly_y",
        "array",
        lambda k: f"Y{k + 1}",
        box_label="Coefficients YZ",
    ),
    seed=_toroidal_kwargs,
)
_BICONIC = GeometryDescriptor(
    "Biconic",
    geometries=("BiconicGeometry",),
    vertex=(
        ScalarParameter(
            "radius",
            "Radius Y",
            "Ry",
            unit="mm",
            role="radius",
            write=_set_biconic_radius_y,
        ),
        ScalarParameter("conic", "Conic Y", "ky", role="conic"),
        ScalarParameter(
            "radius_x",
            "Radius X",
            "Rx",
            unit="mm",
            write=_set_biconic_radius_x,
            box_label="Radius X",
        ),
        ScalarParameter("conic_x", "Conic X", "kx", box_label="Conic X"),
    ),
    seed=_biconic_kwargs,
)
_FORBES_QBFS = GeometryDescriptor(
    "Forbes Q (slope-orthogonal)",
    geometries=("ForbesQNormalSlopeGeometry",),
    vertex=_ROTATIONAL,
    terms=CoefficientTerms(
        "radial_terms",
        "orders",
        lambda n: f"Q{n}  Forbes order {n}",
        "forbes_qbfs_coeff",
        "coeff_number",
    ),
    norms=(_NORM_RADIUS,),
    seed=_forbes_qbfs_kwargs,
    normalized=True,
)
_FORBES_Q2D = GeometryDescriptor(
    "Forbes Q-2D (freeform)",
    geometries=("ForbesQ2dGeometry",),
    vertex=_ROTATIONAL,
    terms=CoefficientTerms(
        "freeform_coeffs",
        "q2d",
        lambda kind, m, n: f"{'cos' if kind == 'a' else 'sin'}  m={m}  n={n}",
        "forbes_q2d_coeff",
        "coeff_tuple",
    ),
    norms=(_NORM_RADIUS,),
    seed=_forbes_q2d_kwargs,
    normalized=True,
)
_GRATING = GeometryDescriptor(
    "Grating",
    geometries=("PlaneGrating", "StandardGratingGeometry"),
    vertex=_ROTATIONAL + _GRATING_LINES,
    seed=_grating_kwargs,
)
_GRID_SAG = GeometryDescriptor(
    "Grid sag",
    geometries=("GridSagGeometry",),
    terms=CoefficientTerms(
        "sag_grid",
        "fixed",
        lambda j, i: f"Sag[{j},{i}]",
        unit="mm",
        tooltip="Sag at one grid node (the optimizer cannot vary it)",
    ),
    seed=_grid_sag_kwargs,
)
_NURBS = GeometryDescriptor(
    "NURBS",
    geometries=("NurbsGeometry",),
    vertex=_ROTATIONAL,
    terms=CoefficientTerms(
        "P",
        "fixed",
        lambda j, i: f"Control point z[{j},{i}]",
        "nurbs_control_point",
        unit="mm",
    ),
    seed=_nurbs_kwargs,
)
