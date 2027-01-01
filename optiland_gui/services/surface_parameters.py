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

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import optiland.backend as be
from optiland.surfaces.factories.geometry_configs import (
    descriptor_for_geometry,
    descriptor_for_type,
)

from . import surface_position
from .coefficient_layouts import LAYOUTS
from .surface_types import ensure_surface_type

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from optiland.surfaces.factories.geometry_descriptors import (
        CoefficientTerms,
        ScalarParameter,
    )

logger = logging.getLogger(__name__)

#: Fraction of the bound span within which a value counts as pinned.
PIN_TOLERANCE = 0.02

SECTION_SHAPE = "shape"
SECTION_POSITION = "position"
SECTION_MATERIAL = "material"
SECTION_APERTURE = "aperture"
SECTIONS = (SECTION_SHAPE, SECTION_POSITION, SECTION_MATERIAL, SECTION_APERTURE)

KIND_SCALAR = "scalar"
KIND_COEFFICIENT = "coefficient"


def _to_float(value: Any) -> float | None:
    """Convert a backend scalar to ``float``; ``None`` if that is impossible."""
    try:
        array = be.to_numpy(value)
        return float(array.reshape(-1)[0]) if array.size == 1 else float(array)
    except Exception:
        logger.debug("No single array value.", exc_info=True)
        try:
            return float(value)
        except Exception:
            logger.debug("Not a number.", exc_info=True)
            return None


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
        configuration_kind: Kind of the lens configuration parameter that
            holds this value: ``"surface"`` for most values, ``"pose"`` for a
            tilt or decenter, which configurations reach through the
            optimizer's variables.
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
    configuration_kind: str = "surface"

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
            logger.debug("Parameter has no value.", exc_info=True)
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


def _owner(optic: Any, row: int, on_model: bool) -> Any:
    """Return the object that stores the shape values of a surface."""
    surface = optic.surfaces.surfaces[row]
    return surface.interaction_model if on_model else surface.geometry


def _scalar_setter(
    row: int, parameter: ScalarParameter, on_model: bool
) -> Callable[[Any, float], None] | None:
    """Return how to write a scalar; ``None`` if a table column writes it."""
    if parameter.role is not None:
        return None
    if parameter.write is None and parameter.attribute == "norm_radius":
        # The updater also stops the automatic normalization.
        return lambda optic, value: optic.updater.set_norm_radius(float(value), row)

    def setter(optic: Any, value: float) -> None:
        owner = _owner(optic, row, on_model)
        if parameter.write is not None:
            parameter.write(owner, value)
        else:
            setattr(owner, parameter.attribute, be.array(float(value)))

    return setter


def _scalar_descriptor(
    row: int, parameter: ScalarParameter, on_model: bool
) -> ParameterDescriptor:
    """Inspector row of one scalar parameter of a surface type."""

    def getter(optic: Any) -> float | None:
        owner = _owner(optic, row, on_model)
        if parameter.role == "conic":  # a plane has none
            return _to_float(getattr(owner, parameter.attribute, 0.0))
        return _to_float(getattr(owner, parameter.attribute))

    kwargs = {"surface_number": row, **parameter.variable_kwargs}
    return ParameterDescriptor(
        parameter.key,
        parameter.label,
        SECTION_SHAPE,
        KIND_SCALAR,
        row,
        getter,
        setter=_scalar_setter(row, parameter, on_model),
        lde_column=parameter.role,
        variable_type=parameter.variable,
        variable_kwargs=kwargs if parameter.variable else {},
        unit=parameter.unit,
        tooltip=parameter.tooltip,
    )


def _term_descriptor(
    row: int, terms: CoefficientTerms, index: Any
) -> ParameterDescriptor:
    """Inspector row of one coefficient."""
    layout = LAYOUTS[terms.layout]
    parts = index if isinstance(index, tuple) else (index,)
    if terms.layout == "fixed":
        parts = parts[-2:]
    kwargs = {"surface_number": row, terms.index_name: index}
    return ParameterDescriptor(
        key="coeff:" + ",".join(str(part) for part in parts),
        label=terms.label(*parts),
        section=SECTION_SHAPE,
        kind=KIND_COEFFICIENT,
        surface_index=row,
        getter=lambda optic: _to_float(
            layout.read(_geometry(optic, row), terms.attribute, index)
        ),
        setter=lambda optic, value: layout.write(
            _geometry(optic, row), terms.attribute, index, value
        ),
        variable_type=terms.variable,
        variable_kwargs=kwargs if terms.variable else {},
        unit=terms.unit,
        tooltip=terms.tooltip,
    )


def _shape_descriptors(surface: Any, row: int) -> list[ParameterDescriptor]:
    """Shape rows of an interior surface, as its type descriptor lists them."""
    described = descriptor_for_type(surface.surface_type or "")
    on_model = described.by_interaction
    if not on_model:
        described = descriptor_for_geometry(surface.geometry)
    out = [_scalar_descriptor(row, p, on_model) for p in described.vertex]
    terms = described.terms
    if terms is not None:
        indices = LAYOUTS[terms.layout].indices(surface.geometry, terms.attribute)
        out.extend(_term_descriptor(row, terms, index) for index in indices)
    out.extend(_scalar_descriptor(row, p, on_model) for p in described.norms)
    return out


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
    out = _shape_descriptors(surface, row) if interior else []
    if row != len(surfaces) - 1:
        out.append(_thickness_descriptor(row))
    out.extend(surface_position.position_descriptors(optic, row))
    if interior:
        out.extend(_material_descriptors(surface, row))
    return out


def _index_value(optic: Any, row: int) -> float | None:
    material = optic.surfaces.surfaces[row].material_post
    try:
        wavelength = optic.primary_wavelength
        return _to_float(material.n(wavelength))
    except Exception:
        logger.debug("No refractive index.", exc_info=True)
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


def supports_terms(optic: Any, row: int) -> bool:
    """Whether coefficient terms can be added to or removed from *row*."""
    terms = descriptor_for_geometry(_geometry(optic, row)).terms
    return terms is not None and LAYOUTS[terms.layout].grow is not None


def _resizable_terms(geometry: Any) -> CoefficientTerms:
    """Return the terms of a geometry whose number can change, or raise."""
    terms = descriptor_for_geometry(geometry).terms
    if terms is None or LAYOUTS[terms.layout].grow is None:
        raise ValueError(f"{type(geometry).__name__} has no coefficient terms.")
    return terms


def add_term(optic: Any, row: int) -> None:
    """Append one zero coefficient (one order for 2D polynomial surfaces)."""
    geometry = _geometry(optic, row)
    terms = _resizable_terms(geometry)
    LAYOUTS[terms.layout].grow(geometry, terms.attribute)


def remove_term(optic: Any, row: int) -> None:
    """Drop the last coefficient (the last order for 2D polynomial surfaces)."""
    geometry = _geometry(optic, row)
    terms = _resizable_terms(geometry)
    LAYOUTS[terms.layout].shrink(geometry, terms.attribute)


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
