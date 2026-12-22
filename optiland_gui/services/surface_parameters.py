"""Surface parameter descriptors and the free/fixed state of each parameter.

This module is pure logic (no Qt). It describes, for one surface of an
:class:`~optiland.optic.Optic`, every value a user may want to read, edit or
free for optimization: radius, conic, thickness, aspheric/polynomial/Zernike
coefficients, normalization radius, refractive index and semi-diameter.

A :class:`ParameterDescriptor` bundles the value accessors with the optimizer
variable (type and keyword arguments) that would free the value. A parameter
is either *fixed* or *free*; a free parameter has one entry in the connector's
optimization variable list, which stays the single source of truth.

All numerics go through :mod:`optiland.backend`, so the descriptors work with
the NumPy and the PyTorch backend.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import optiland.backend as be
from optiland.surfaces.factories._geometry_seeds import (
    _q2d_term_keys as q2d_term_keys,
)

from .surface_types import ensure_surface_type, q2d_order

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

#: Fraction of the bound span within which a value counts as pinned.
PIN_TOLERANCE = 0.02

SECTION_SHAPE = "shape"
SECTION_POSITION = "position"
SECTION_MATERIAL = "material"
SECTION_APERTURE = "aperture"
SECTIONS = (SECTION_SHAPE, SECTION_POSITION, SECTION_MATERIAL, SECTION_APERTURE)

KIND_SCALAR = "scalar"
KIND_COEFFICIENT = "coefficient"

_SUPERSCRIPTS = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")


def _to_float(value: Any) -> float | None:
    """Convert a backend scalar to ``float``; ``None`` if that is impossible."""
    try:
        array = be.to_numpy(value)
        return float(array.reshape(-1)[0]) if array.size == 1 else float(array)
    except Exception:
        try:
            return float(value)
        except Exception:
            return None


def _superscript(power: int) -> str:
    return str(power).translate(_SUPERSCRIPTS)


@dataclass(eq=False)
class ParameterDescriptor:
    """One readable, writable and optionally optimizable surface value.

    Attributes:
        key: Stable identifier within the surface, e.g. ``"radius"`` or
            ``"coeff:2"``.
        label: Human readable name.
        section: One of :data:`SECTIONS`.
        kind: :data:`KIND_SCALAR` or :data:`KIND_COEFFICIENT`.
        surface_index: Index of the surface the parameter belongs to.
        getter: ``getter(optic)`` returns the current value (``None`` when it
            cannot be read).
        setter: ``setter(optic, value)`` writes the value, or ``None`` for a
            value that is not editable here.
        lde_column: Name of the Lens Data Editor column that edits this value
            (``"radius"``, ``"thickness"``, ``"conic"``, ``"material"`` or
            ``"semi_diameter"``); such values are written through the
            editor's own handlers so both views stay identical.
        variable_type: Optimizer variable type that frees this value, or
            ``None`` if the optimizer cannot vary it.
        variable_kwargs: Keyword arguments of that variable, including
            ``surface_number``.
        unit: Display unit, may be empty.
        tooltip: Extra explanation shown to the user.
    """

    key: str
    label: str
    section: str
    kind: str
    surface_index: int
    getter: Callable[[Any], float | None]
    setter: Callable[[Any, float], None] | None = None
    lde_column: str | None = None
    variable_type: str | None = None
    variable_kwargs: Mapping[str, Any] = field(default_factory=dict)
    unit: str = ""
    tooltip: str = ""

    @property
    def can_free(self) -> bool:
        """Whether the optimizer offers a variable for this value."""
        return self.variable_type is not None

    @property
    def editable(self) -> bool:
        """Whether the value can be edited from the Inspector."""
        return self.setter is not None or self.lde_column is not None

    def value(self, optic: Any) -> float | None:
        """Read the current value from *optic*."""
        try:
            return self.getter(optic)
        except Exception:
            return None

    def variable_definition(
        self, min_val: float | None = None, max_val: float | None = None
    ) -> dict:
        """Build the variable dict understood by the optimization service.

        Args:
            min_val: Lower bound, ``None`` for unbounded.
            max_val: Upper bound, ``None`` for unbounded.

        Returns:
            A dict with ``type``, the variable keyword arguments and bounds.

        Raises:
            ValueError: If the value cannot be freed.
        """
        if self.variable_type is None:
            raise ValueError(f"{self.label} cannot be a free parameter.")
        definition = {"type": self.variable_type, **dict(self.variable_kwargs)}
        definition["min_val"] = min_val
        definition["max_val"] = max_val
        return definition

    def matches(self, definition: Mapping[str, Any]) -> bool:
        """Return whether a variable dict refers to this value."""
        if self.variable_type is None or definition.get("type") != self.variable_type:
            return False
        for name, expected in self.variable_kwargs.items():
            if name == "wavelength":
                continue
            if _normalize(definition.get(name)) != _normalize(expected):
                return False
        return True


def _normalize(value: Any) -> Any:
    if isinstance(value, (list, tuple)):
        return tuple(_normalize(v) for v in value)
    if hasattr(value, "tolist"):
        return _normalize(value.tolist())
    return value


# ----------------------------------------------------------------------
# Free / fixed state
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class FreeState:
    """Free-parameter state of one value, ready for painting.

    Attributes:
        index: Position in the connector variable list.
        min_val: Lower bound or ``None``.
        max_val: Upper bound or ``None``.
    """

    index: int
    min_val: float | None
    max_val: float | None

    @property
    def bounded(self) -> bool:
        """Whether both bounds exist, so a range gauge can be drawn."""
        return self.min_val is not None and self.max_val is not None

    @property
    def tooltip(self) -> str:
        """Tooltip text describing the bounds."""
        if self.min_val is None and self.max_val is None:
            return "Variable · unbounded"
        lo = "-∞" if self.min_val is None else f"{self.min_val:g}"
        hi = "∞" if self.max_val is None else f"{self.max_val:g}"
        return f"Variable · bounds [{lo}, {hi}]"


def _bound(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def free_state(
    variables: Sequence[Mapping[str, Any]], descriptor: ParameterDescriptor
) -> FreeState | None:
    """Return the free state of *descriptor*, or ``None`` if it is fixed."""
    for index, definition in enumerate(variables):
        if definition.get("surface_number") == descriptor.surface_index and (
            descriptor.matches(definition)
        ):
            return FreeState(
                index,
                _bound(definition.get("min_val")),
                _bound(definition.get("max_val")),
            )
    return None


def gauge_fraction(
    value: float | None, lo: float | None, hi: float | None
) -> float | None:
    """Position of *value* on the ``[lo, hi]`` track, clamped to ``[0, 1]``.

    Returns:
        The fraction, or ``None`` when the range is unbounded, empty or the
        value is unknown.
    """
    if value is None or lo is None or hi is None or hi <= lo:
        return None
    return min(1.0, max(0.0, (value - lo) / (hi - lo)))


def is_pinned(
    value: float | None,
    lo: float | None,
    hi: float | None,
    tolerance: float = PIN_TOLERANCE,
) -> bool:
    """Whether *value* lies within *tolerance* of a bound.

    With both bounds the tolerance is a fraction of the span; with one bound
    it is a fraction of that bound's magnitude.
    """
    if value is None:
        return False
    if lo is not None and hi is not None:
        if hi <= lo:
            return False
        margin = tolerance * (hi - lo)
        return value - lo <= margin or hi - value <= margin
    for bound in (lo, hi):
        if bound is not None:
            margin = tolerance * max(abs(bound), 1e-12)
            if abs(value - bound) <= margin:
                return True
    return False


# ----------------------------------------------------------------------
# Descriptor construction
# ----------------------------------------------------------------------


def _geometry(optic: Any, row: int) -> Any:
    return optic.surfaces.surfaces[row].geometry


def _coefficients_array(geometry: Any) -> Any:
    return be.to_numpy(be.atleast_1d(geometry.coefficients))


def _set_list_coefficient(index: int) -> Callable[[Any, float], None]:
    def setter(optic: Any, value: float, *, row: int) -> None:
        coefficients = _geometry(optic, row).coefficients
        while len(coefficients) <= index:
            coefficients.append(0.0)
        coefficients[index] = float(value)

    return setter


def _bind(setter: Callable[..., None], row: int) -> Callable[[Any, float], None]:
    return lambda optic, value: setter(optic, value, row=row)


def _get_1d(row: int, index: int, attribute: str = "coefficients") -> Callable:
    def getter(optic: Any) -> float | None:
        data = getattr(_geometry(optic, row), attribute)
        data = be.to_numpy(be.atleast_1d(data)) if not isinstance(data, list) else data
        return _to_float(data[index]) if index < len(data) else 0.0

    return getter


def _set_1d_array(row: int, index: int, attribute: str) -> Callable:
    def setter(optic: Any, value: float) -> None:
        geometry = _geometry(optic, row)
        data = [
            float(v) for v in be.to_numpy(be.atleast_1d(getattr(geometry, attribute)))
        ]
        while len(data) <= index:
            data.append(0.0)
        data[index] = float(value)
        setattr(geometry, attribute, be.array(data))

    return setter


def _get_2d(row: int, i: int, j: int) -> Callable:
    def getter(optic: Any) -> float | None:
        array = be.to_numpy(be.atleast_2d(_geometry(optic, row).coefficients))
        if i < array.shape[0] and j < array.shape[1]:
            return _to_float(array[i, j])
        return 0.0

    return getter


def _set_2d(row: int, i: int, j: int) -> Callable:
    def setter(optic: Any, value: float) -> None:
        geometry = _geometry(optic, row)
        array = be.to_numpy(be.atleast_2d(geometry.coefficients)).astype(float)
        rows, cols = max(array.shape[0], i + 1), max(array.shape[1], j + 1)
        padded = be.to_numpy(be.zeros((rows, cols)))
        padded[: array.shape[0], : array.shape[1]] = array
        padded[i, j] = float(value)
        geometry.coefficients = be.array(padded)

    return setter


def _get_dict_term(row: int, attribute: str, key: Any) -> Callable:
    def getter(optic: Any) -> float | None:
        return _to_float(getattr(_geometry(optic, row), attribute).get(key, 0.0))

    return getter


def _set_dict_term(row: int, attribute: str, key: Any) -> Callable:
    def setter(optic: Any, value: float) -> None:
        getattr(_geometry(optic, row), attribute)[key] = be.array(float(value))
        _geometry(optic, row)._prepare_coeffs()

    return setter


def _get_grid(row: int, attribute: str, index: tuple[int, ...]) -> Callable:
    def getter(optic: Any) -> float | None:
        array = be.to_numpy(getattr(_geometry(optic, row), attribute))
        return _to_float(array[index])

    return getter


def _set_grid(row: int, attribute: str, index: tuple[int, ...]) -> Callable:
    def setter(optic: Any, value: float) -> None:
        geometry = _geometry(optic, row)
        array = be.to_numpy(getattr(geometry, attribute)).astype(float)
        array[index] = float(value)
        setattr(geometry, attribute, be.array(array))

    return setter


def _scalar_attribute(row: int, attribute: str) -> Callable:
    return lambda optic: _to_float(getattr(_geometry(optic, row), attribute))


def _asphere_coefficients(row: int, geometry: Any) -> list[ParameterDescriptor]:
    """Descriptors of an even or odd asphere's power-series coefficients."""
    step = 2 if type(geometry).__name__ == "EvenAsphere" else 1
    out: list[ParameterDescriptor] = []
    for k in range(len(geometry.coefficients)):
        power = step * (k + 1)
        out.append(
            ParameterDescriptor(
                key=f"coeff:{k}",
                label=f"A{power}  r{_superscript(power)}" if power > 1 else "A1  r",
                section=SECTION_SHAPE,
                kind=KIND_COEFFICIENT,
                surface_index=row,
                getter=_get_1d(row, k),
                setter=_bind(_set_list_coefficient(k), row),
                variable_type="asphere_coeff",
                variable_kwargs={"surface_number": row, "coeff_number": k},
            )
        )
    return out


def _polynomial_term_label(i: int, j: int) -> str:
    """Label of the ``x^i y^j`` coefficient of a 2D polynomial."""
    x = "" if i == 0 else ("x" if i == 1 else f"x{_superscript(i)}")
    y = "" if j == 0 else ("y" if j == 1 else f"y{_superscript(j)}")
    return f"C[{i},{j}]  {x}{y}" if (x or y) else f"C[{i},{j}]  1"


def _polynomial_coefficients(row: int, geometry: Any) -> list[ParameterDescriptor]:
    """Descriptors of a polynomial or Chebyshev surface's 2D coefficient grid."""
    array = be.to_numpy(be.atleast_2d(geometry.coefficients))
    variable = (
        "polynomial_coeff"
        if type(geometry).__name__ == "PolynomialGeometry"
        else "chebyshev_coeff"
    )
    return [
        ParameterDescriptor(
            key=f"coeff:{i},{j}",
            label=_polynomial_term_label(i, j),
            section=SECTION_SHAPE,
            kind=KIND_COEFFICIENT,
            surface_index=row,
            getter=_get_2d(row, i, j),
            setter=_set_2d(row, i, j),
            variable_type=variable,
            variable_kwargs={"surface_number": row, "coeff_index": (i, j)},
        )
        for i in range(array.shape[0])
        for j in range(array.shape[1])
    ]


def _zernike_coefficients(row: int, geometry: Any) -> list[ParameterDescriptor]:
    """Descriptors of a Zernike surface's coefficients."""
    count = len(be.to_numpy(be.atleast_1d(geometry.coefficients)))
    return [
        ParameterDescriptor(
            key=f"coeff:{k}",
            label=f"Z{k + 1}",
            section=SECTION_SHAPE,
            kind=KIND_COEFFICIENT,
            surface_index=row,
            getter=_get_1d(row, k),
            setter=_set_1d_array(row, k, "coefficients"),
            variable_type="zernike_coeff",
            variable_kwargs={"surface_number": row, "coeff_index": k},
        )
        for k in range(count)
    ]


def _forbes_qbfs_coefficients(row: int, geometry: Any) -> list[ParameterDescriptor]:
    """Descriptors of a Forbes Q-bfs surface's radial orders."""
    orders = range(max(geometry.radial_terms, default=-1) + 1)
    return [
        ParameterDescriptor(
            key=f"coeff:{n}",
            label=f"Q{n}  Forbes order {n}",
            section=SECTION_SHAPE,
            kind=KIND_COEFFICIENT,
            surface_index=row,
            getter=_get_dict_term(row, "radial_terms", n),
            setter=_set_dict_term(row, "radial_terms", n),
            variable_type="forbes_qbfs_coeff",
            variable_kwargs={"surface_number": row, "coeff_number": n},
        )
        for n in orders
    ]


def _forbes_q2d_coefficients(row: int, geometry: Any) -> list[ParameterDescriptor]:
    """Descriptors of a Forbes Q-2D surface's freeform terms."""
    out: list[ParameterDescriptor] = []
    for key in sorted(geometry.freeform_coeffs, key=q2d_order):
        kind, m, n = key
        out.append(
            ParameterDescriptor(
                key=f"coeff:{kind},{m},{n}",
                label=f"{'cos' if kind == 'a' else 'sin'}  m={m}  n={n}",
                section=SECTION_SHAPE,
                kind=KIND_COEFFICIENT,
                surface_index=row,
                getter=_get_dict_term(row, "freeform_coeffs", key),
                setter=_set_dict_term(row, "freeform_coeffs", key),
                variable_type="forbes_q2d_coeff",
                variable_kwargs={"surface_number": row, "coeff_tuple": key},
            )
        )
    return out


def _grid_sag_coefficients(row: int, geometry: Any) -> list[ParameterDescriptor]:
    """Descriptors of a grid-sag surface's sag nodes."""
    grid = be.to_numpy(be.atleast_2d(geometry.sag_grid))
    return [
        ParameterDescriptor(
            key=f"coeff:{j},{i}",
            label=f"Sag[{j},{i}]",
            section=SECTION_SHAPE,
            kind=KIND_COEFFICIENT,
            surface_index=row,
            getter=_get_grid(row, "sag_grid", (j, i)),
            setter=_set_grid(row, "sag_grid", (j, i)),
            unit="mm",
            tooltip="Sag at one grid node (the optimizer cannot vary it)",
        )
        for j in range(grid.shape[0])
        for i in range(grid.shape[1])
    ]


def _nurbs_coefficients(row: int, geometry: Any) -> list[ParameterDescriptor]:
    """Descriptors of a NURBS surface's control-point heights."""
    if getattr(geometry, "P", None) is None:
        return []
    points = be.to_numpy(geometry.P)
    return [
        ParameterDescriptor(
            key=f"coeff:{j},{i}",
            label=f"Control point z[{j},{i}]",
            section=SECTION_SHAPE,
            kind=KIND_COEFFICIENT,
            surface_index=row,
            getter=_get_grid(row, "P", (2, j, i)),
            setter=_set_grid(row, "P", (2, j, i)),
            variable_type="nurbs_control_point",
            variable_kwargs={"surface_number": row, "coeff_index": (2, j, i)},
            unit="mm",
        )
        for j in range(points.shape[1])
        for i in range(points.shape[2])
    ]


def _toroidal_coefficients(row: int, geometry: Any) -> list[ParameterDescriptor]:
    """Descriptors of a toroidal surface's YZ polynomial coefficients."""
    count = len(be.to_numpy(be.atleast_1d(geometry.coeffs_poly_y)))
    return [
        ParameterDescriptor(
            key=f"coeff:{k}",
            label=f"Y{k + 1}",
            section=SECTION_SHAPE,
            kind=KIND_COEFFICIENT,
            surface_index=row,
            getter=_get_1d(row, k, "coeffs_poly_y"),
            setter=_set_1d_array(row, k, "coeffs_poly_y"),
        )
        for k in range(count)
    ]


_COEFFICIENT_BUILDERS: dict[str, Callable[[int, Any], list[ParameterDescriptor]]] = {
    "EvenAsphere": _asphere_coefficients,
    "OddAsphere": _asphere_coefficients,
    "PolynomialGeometry": _polynomial_coefficients,
    "ChebyshevPolynomialGeometry": _polynomial_coefficients,
    "ZernikePolynomialGeometry": _zernike_coefficients,
    "ForbesQNormalSlopeGeometry": _forbes_qbfs_coefficients,
    "ForbesQ2dGeometry": _forbes_q2d_coefficients,
    "GridSagGeometry": _grid_sag_coefficients,
    "NurbsGeometry": _nurbs_coefficients,
    "ToroidalGeometry": _toroidal_coefficients,
}


def _coefficient_descriptors(
    optic: Any, row: int, geometry: Any
) -> list[ParameterDescriptor]:
    """Coefficient descriptors for every polynomial-like geometry."""
    builder = _COEFFICIENT_BUILDERS.get(type(geometry).__name__)
    return [] if builder is None else builder(row, geometry)


def _toroidal_radii(row: int) -> list[ParameterDescriptor]:
    """Radius, rotation radius and conic of a toroidal surface."""
    return [
        ParameterDescriptor(
            "radius",
            "Radius YZ",
            SECTION_SHAPE,
            KIND_SCALAR,
            row,
            _scalar_attribute(row, "R_yz"),
            lde_column="radius",
            variable_type="radius",
            variable_kwargs={"surface_number": row, "axis": "y"},
            unit="mm",
        ),
        ParameterDescriptor(
            "radius_rot",
            "Radius of rotation XZ",
            SECTION_SHAPE,
            KIND_SCALAR,
            row,
            _scalar_attribute(row, "R_rot"),
            setter=lambda o, v, r=row: _geometry(o, r).set_radius_x(v),
            variable_type="radius",
            variable_kwargs={"surface_number": row, "axis": "x"},
            unit="mm",
        ),
        ParameterDescriptor(
            "conic",
            "Conic YZ",
            SECTION_SHAPE,
            KIND_SCALAR,
            row,
            _scalar_attribute(row, "k_yz"),
            lde_column="conic",
        ),
    ]


def set_biconic_radius_x(geo: Any, value: float) -> None:
    """Write the X radius of a biconic geometry and keep ``radius``/``cx`` in step."""
    geo.Rx = be.array(float(value))
    geo.radius = geo.Rx
    geo.cx = be.array(
        0.0 if (value == 0 or value == float("inf")) else 1.0 / float(value)
    )


def _biconic_radii(row: int) -> list[ParameterDescriptor]:
    """Radii and conics of a biconic surface."""
    return [
        ParameterDescriptor(
            "radius",
            "Radius Y",
            SECTION_SHAPE,
            KIND_SCALAR,
            row,
            _scalar_attribute(row, "Ry"),
            lde_column="radius",
            unit="mm",
        ),
        ParameterDescriptor(
            "conic",
            "Conic Y",
            SECTION_SHAPE,
            KIND_SCALAR,
            row,
            _scalar_attribute(row, "ky"),
            lde_column="conic",
        ),
        ParameterDescriptor(
            "radius_x",
            "Radius X",
            SECTION_SHAPE,
            KIND_SCALAR,
            row,
            _scalar_attribute(row, "Rx"),
            setter=lambda o, v, r=row: set_biconic_radius_x(_geometry(o, r), v),
            unit="mm",
        ),
        ParameterDescriptor(
            "conic_x",
            "Conic X",
            SECTION_SHAPE,
            KIND_SCALAR,
            row,
            _scalar_attribute(row, "kx"),
            setter=lambda o, v, r=row: setattr(
                _geometry(o, r), "kx", be.array(float(v))
            ),
        ),
    ]


def _standard_radii(row: int) -> list[ParameterDescriptor]:
    """Radius and conic of an ordinary rotationally symmetric surface."""
    return [
        ParameterDescriptor(
            "radius",
            "Radius",
            SECTION_SHAPE,
            KIND_SCALAR,
            row,
            lambda o, r=row: _to_float(o.surfaces.radii[r]),
            lde_column="radius",
            variable_type="radius",
            variable_kwargs={"surface_number": row},
            unit="mm",
        ),
        ParameterDescriptor(
            "conic",
            "Conic",
            SECTION_SHAPE,
            KIND_SCALAR,
            row,
            lambda o, r=row: _to_float(o.surfaces.conic[r]),
            lde_column="conic",
            variable_type="conic",
            variable_kwargs={"surface_number": row},
        ),
    ]


def _radius_descriptors(row: int, name: str) -> list[ParameterDescriptor]:
    """Radius and conic descriptors for the geometry class called *name*."""
    if name == "ToroidalGeometry":
        return _toroidal_radii(row)
    if name == "BiconicGeometry":
        return _biconic_radii(row)
    return [] if name == "GridSagGeometry" else _standard_radii(row)


def _chebyshev_norms(row: int) -> list[ParameterDescriptor]:
    """Normalization extents of a Chebyshev polynomial surface."""
    return [
        ParameterDescriptor(
            attribute,
            label,
            SECTION_SHAPE,
            KIND_SCALAR,
            row,
            _scalar_attribute(row, attribute),
            setter=lambda o, v, r=row, a=attribute: setattr(
                _geometry(o, r), a, be.array(float(v))
            ),
            unit="mm",
        )
        for attribute, label in (("norm_x", "Norm X"), ("norm_y", "Norm Y"))
    ]


def _norm_radius_descriptor(row: int) -> ParameterDescriptor:
    """Normalization radius of a geometry that has one."""
    return ParameterDescriptor(
        "norm_radius",
        "Normalization radius",
        SECTION_SHAPE,
        KIND_SCALAR,
        row,
        _scalar_attribute(row, "norm_radius"),
        setter=lambda o, v, r=row: o.updater.set_norm_radius(float(v), r),
        variable_type="norm_radius",
        variable_kwargs={"surface_number": row},
        unit="mm",
    )


def _refractive_shape_descriptors(
    optic: Any, row: int, geometry: Any
) -> list[ParameterDescriptor]:
    """Shape descriptors of an interior, non-paraxial surface."""
    name = type(geometry).__name__
    out = _radius_descriptors(row, name)
    out.extend(_grating_descriptors(row, geometry))
    out.extend(_coefficient_descriptors(optic, row, geometry))
    if name == "ChebyshevPolynomialGeometry":
        out.extend(_chebyshev_norms(row))
    if hasattr(geometry, "norm_radius"):
        out.append(_norm_radius_descriptor(row))
    return out


def _focal_length_descriptor(row: int) -> ParameterDescriptor:
    """Focal length of a paraxial (thin-lens) surface."""
    return ParameterDescriptor(
        "focal_length",
        "Focal length",
        SECTION_SHAPE,
        KIND_SCALAR,
        row,
        lambda o, r=row: _focal_length(o, r),
        lde_column="radius",
        unit="mm",
        tooltip="Thin-lens focal length; inf adds no power",
    )


def _thickness_descriptor(row: int) -> ParameterDescriptor:
    """Thickness to the next surface; the object thickness cannot be freed."""
    return ParameterDescriptor(
        "thickness",
        "Thickness",
        SECTION_POSITION,
        KIND_SCALAR,
        row,
        lambda o, r=row: _to_float(o.surfaces.get_thickness(r)[0]),
        lde_column="thickness",
        variable_type="thickness" if row > 0 else None,
        variable_kwargs={"surface_number": row},
        unit="mm",
    )


def _material_descriptors(surface: Any, row: int) -> list[ParameterDescriptor]:
    """Refractive index and semi-diameter of an interior surface."""
    reflective = bool(surface.interaction_model.is_reflective)
    return [
        ParameterDescriptor(
            "index",
            "Index",
            SECTION_MATERIAL,
            KIND_SCALAR,
            row,
            lambda o, r=row: _index_value(o, r),
            variable_type=None if reflective else "index",
            variable_kwargs={"surface_number": row, "wavelength": "primary"},
            tooltip="Refractive index at the primary wavelength",
        ),
        ParameterDescriptor(
            "semi_diameter",
            "Semi-diameter",
            SECTION_APERTURE,
            KIND_SCALAR,
            row,
            lambda o, r=row: _semi_diameter(o, r),
            lde_column="semi_diameter",
            unit="mm",
        ),
    ]


def describe_surface(optic: Any, row: int) -> list[ParameterDescriptor]:
    """List every parameter the Inspector shows for one surface.

    Args:
        optic: The optical system.
        row: Surface index. The object and image surfaces return only what
            applies to them (nothing for the object surface).

    Returns:
        Descriptors in display order, grouped by ``section``.
    """
    surfaces = optic.surfaces.surfaces
    if not 0 <= row < len(surfaces):
        return []
    surface = surfaces[row]
    ensure_surface_type(surface)
    interior = 0 < row < len(surfaces) - 1
    paraxial = getattr(surface, "surface_type", None) == "paraxial"
    out: list[ParameterDescriptor] = []
    if interior and paraxial:
        out.append(_focal_length_descriptor(row))
    if interior and not paraxial:
        out.extend(_refractive_shape_descriptors(optic, row, surface.geometry))
    if row != len(surfaces) - 1:
        out.append(_thickness_descriptor(row))
    if interior:
        out.extend(_material_descriptors(surface, row))
    return out


def _focal_length(optic: Any, row: int) -> float | None:
    surface = optic.surfaces.surfaces[row]
    model = getattr(surface, "interaction_model", None)
    return _to_float(getattr(model, "f", getattr(surface, "f", None)))


_GRATING_FIELDS = (
    ("grating_order", "Diffraction order", "", "Integer diffraction order m"),
    ("grating_period", "Groove period", "µm", "Distance between grooves"),
    (
        "groove_orientation_angle",
        "Groove angle",
        "rad",
        "Groove orientation in the surface plane",
    ),
)


def _grating_descriptors(row: int, geometry: Any) -> list[ParameterDescriptor]:
    """Order, period and orientation of a grating surface."""
    if not hasattr(geometry, "grating_period"):
        return []
    return [
        ParameterDescriptor(
            attribute,
            label,
            SECTION_SHAPE,
            KIND_SCALAR,
            row,
            _scalar_attribute(row, attribute),
            setter=lambda o, v, r=row, a=attribute: setattr(
                _geometry(o, r), a, be.array(float(v))
            ),
            unit=unit,
            tooltip=tooltip,
        )
        for attribute, label, unit, tooltip in _GRATING_FIELDS
    ]


def _index_value(optic: Any, row: int) -> float | None:
    material = optic.surfaces.surfaces[row].material_post
    try:
        wavelength = optic.primary_wavelength
        return _to_float(material.n(wavelength))
    except Exception:
        return None


def _semi_diameter(optic: Any, row: int) -> float | None:
    surface = optic.surfaces.surfaces[row]
    aperture = getattr(surface, "aperture", None)
    if aperture is not None and hasattr(aperture, "r_max"):
        return _to_float(aperture.r_max)
    return (
        _to_float(surface.semi_aperture) if surface.semi_aperture is not None else None
    )


def get_descriptor(optic: Any, row: int, key: str) -> ParameterDescriptor | None:
    """Return the descriptor of *row* with the given *key*, if any."""
    for descriptor in describe_surface(optic, row):
        if descriptor.key == key:
            return descriptor
    return None


# ----------------------------------------------------------------------
# Coefficient structure (add / remove terms)
# ----------------------------------------------------------------------

_LIST_GEOMETRIES = ("EvenAsphere", "OddAsphere")
_ARRAY_1D = {
    "ZernikePolynomialGeometry": "coefficients",
    "ToroidalGeometry": "coeffs_poly_y",
}
_ARRAY_2D = ("PolynomialGeometry", "ChebyshevPolynomialGeometry")
_FORBES = ("ForbesQNormalSlopeGeometry", "ForbesQ2dGeometry")


def supports_terms(optic: Any, row: int) -> bool:
    """Whether coefficient terms can be added to or removed from *row*."""
    name = type(_geometry(optic, row)).__name__
    return (
        name in _LIST_GEOMETRIES
        or name in _ARRAY_1D
        or name in _ARRAY_2D
        or name in _FORBES
    )


def _forbes_add(geometry: Any) -> None:
    if type(geometry).__name__ == "ForbesQNormalSlopeGeometry":
        n = max(geometry.radial_terms, default=-1) + 1
        geometry.radial_terms[n] = be.array(0.0)
    else:
        terms = geometry.freeform_coeffs
        for key in q2d_term_keys(len(terms) + 1):
            if key not in terms:
                terms[key] = be.array(0.0)
                break
    geometry._prepare_coeffs()


def _forbes_remove(geometry: Any) -> None:
    if type(geometry).__name__ == "ForbesQNormalSlopeGeometry":
        terms = geometry.radial_terms
        if terms:
            del terms[max(terms)]
    else:
        terms = geometry.freeform_coeffs
        if terms:
            del terms[max(terms, key=q2d_order)]
    geometry._prepare_coeffs()


def add_term(optic: Any, row: int) -> None:
    """Append one zero coefficient (one order for 2D polynomial surfaces)."""
    geometry = _geometry(optic, row)
    name = type(geometry).__name__
    if name in _LIST_GEOMETRIES:
        geometry.coefficients.append(0.0)
    elif name in _FORBES:
        _forbes_add(geometry)
    elif name in _ARRAY_1D:
        attribute = _ARRAY_1D[name]
        data = [
            float(v) for v in be.to_numpy(be.atleast_1d(getattr(geometry, attribute)))
        ]
        setattr(geometry, attribute, be.array([*data, 0.0]))
    elif name in _ARRAY_2D:
        array = be.to_numpy(be.atleast_2d(geometry.coefficients)).astype(float)
        size = max(array.shape) + 1
        padded = be.to_numpy(be.zeros((size, size)))
        padded[: array.shape[0], : array.shape[1]] = array
        geometry.coefficients = be.array(padded)
    else:
        raise ValueError(f"{name} has no coefficient terms.")


def remove_term(optic: Any, row: int) -> None:
    """Drop the last coefficient (the last order for 2D polynomial surfaces)."""
    geometry = _geometry(optic, row)
    name = type(geometry).__name__
    if name in _LIST_GEOMETRIES:
        if geometry.coefficients:
            geometry.coefficients.pop()
    elif name in _FORBES:
        _forbes_remove(geometry)
    elif name in _ARRAY_1D:
        attribute = _ARRAY_1D[name]
        data = [
            float(v) for v in be.to_numpy(be.atleast_1d(getattr(geometry, attribute)))
        ]
        setattr(geometry, attribute, be.array(data[:-1]))
    elif name in _ARRAY_2D:
        array = be.to_numpy(be.atleast_2d(geometry.coefficients)).astype(float)
        size = max(max(array.shape) - 1, 0)
        if size == 0:
            geometry.coefficients = be.zeros((1, 0))
        else:
            trimmed = be.to_numpy(be.zeros((size, size)))
            rows, cols = min(size, array.shape[0]), min(size, array.shape[1])
            trimmed[:rows, :cols] = array[:rows, :cols]
            geometry.coefficients = be.array(trimmed)
    else:
        raise ValueError(f"{name} has no coefficient terms.")


# ----------------------------------------------------------------------
# Toggling free / fixed through the connector
# ----------------------------------------------------------------------


def set_free(
    connector: Any,
    descriptor: ParameterDescriptor,
    free: bool,
    min_val: float | None = None,
    max_val: float | None = None,
) -> None:
    """Make a parameter free or fixed in the connector's variable list.

    Freeing a parameter that is already free keeps its bounds unless new ones
    are given.

    Args:
        connector: The ``OptilandConnector`` (or a stand-in with the same
            variable methods).
        descriptor: The parameter to change.
        free: ``True`` to free, ``False`` to fix.
        min_val: Lower bound for a newly freed parameter.
        max_val: Upper bound for a newly freed parameter.
    """
    state = free_state(connector.get_optimization_variables(), descriptor)
    if free:
        if state is None:
            connector.add_optimization_variable(
                descriptor.variable_definition(min_val, max_val)
            )
    elif state is not None:
        connector.remove_optimization_variable(state.index)


def set_bounds(
    connector: Any,
    descriptor: ParameterDescriptor,
    min_val: float | None,
    max_val: float | None,
) -> None:
    """Change the bounds of a free parameter; fixed parameters are untouched."""
    variables = connector.get_optimization_variables()
    state = free_state(variables, descriptor)
    if state is None:
        return
    updated = dict(variables[state.index])
    updated["min_val"] = min_val
    updated["max_val"] = max_val
    connector.set_optimization_variable(state.index, updated)


def free_descriptors(
    optic: Any, variables: Sequence[Mapping[str, Any]]
) -> dict[tuple[int, str], tuple[ParameterDescriptor, FreeState]]:
    """Map ``(surface, key)`` to descriptor and state for every free parameter.

    Variables that do not correspond to a described parameter (for example a
    tilt) are skipped.
    """
    result: dict[tuple[int, str], tuple[ParameterDescriptor, FreeState]] = {}
    rows = {v.get("surface_number") for v in variables}
    for row in rows:
        if not isinstance(row, int):
            continue
        for descriptor in describe_surface(optic, row):
            state = free_state(variables, descriptor)
            if state is not None:
                result[(row, descriptor.key)] = (descriptor, state)
    return result
