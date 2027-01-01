"""Reads and writes the values of a lens that can differ between configurations.

There is one provider for each kind of parameter. A provider knows the optic and
nothing about the table.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import optiland.backend as be
from optiland.fields.field_types import AngleField
from optiland.geometries import Plane
from optiland.materials import IdealMaterial
from optiland.optimization.variable import Variable
from optiland_gui.services.shape_columns import write_shape_role
from optiland_gui.services.surface_links import value_link
from optiland_gui.services.surface_parameters import (
    ParameterDescriptor,
    describe_surface,
)

from .model import ParameterKey

if TYPE_CHECKING:
    from collections.abc import Callable

    from optiland.optic import Optic

    from .parameters import ConfigurableParameter


def _as_float(value: Any) -> float:
    return float(be.to_numpy(value).reshape(-1)[0])


def _require_finite(value: float) -> None:
    if not math.isfinite(value):
        raise ValueError("The value must be finite.")


def _require_positive(value: float) -> None:
    if not 0 < value < math.inf:
        raise ValueError("The value must be positive and finite.")


def _link_reason(optic: Optic, surface: int, name: str) -> str | None:
    """Say which link sets a value, so that a value written to it is lost."""
    link = value_link(optic, surface, name)
    if link is None:
        return None
    if not link.follows:
        return "A solve sets this value."
    source = "another lens" if link.source_row is None else f"surface {link.source_row}"
    return f"A pickup from {source} sets this value."


# ----------------------------------------------------------------------
# Surface values
# ----------------------------------------------------------------------


def _write_thickness(optic: Optic, row: int, value: float) -> None:
    if row > 0:  # only the object can be at infinity
        _require_finite(value)
    optic.updater.set_thickness(value, row)


def _exact_thickness(optic: Optic, row: int, gap: float) -> float:
    """Return the stored thickness that a gap between positions stands for.

    The lens table shows the difference of two positions, which has a rounding
    error. Writing that back would change the lens a little at every switch.
    """
    stored = getattr(optic.surfaces[row], "thickness", None)
    if stored is None:
        return gap
    stored = _as_float(stored)
    return stored if math.isclose(stored, gap, rel_tol=1e-9, abs_tol=1e-12) else gap


def _write_semi_diameter(optic: Optic, row: int, value: float) -> None:
    _require_positive(value)
    optic.surfaces[row].aperture.r_max = value


def _write_index(optic: Optic, row: int, value: float) -> None:
    _require_positive(value)
    optic.updater.set_index(value, row, wavelength=optic.primary_wavelength)


def _write_radius(optic: Optic, row: int, value: float) -> None:
    if value == 0:
        raise ValueError("The value cannot be zero.")
    write_shape_role(optic, row, "radius", value)


def _write_conic(optic: Optic, row: int, value: float) -> None:
    _require_finite(value)
    write_shape_role(optic, row, "conic", value)


#: How to write the values whose descriptor leaves that to the lens table.
_COLUMN_WRITERS: dict[str, Callable[[Any, int, float], None]] = {
    "radius": _write_radius,
    "conic": _write_conic,
    "thickness": _write_thickness,
    "semi_diameter": _write_semi_diameter,
    "index": _write_index,
}


def _automatic_semi_diameter(surface: Any) -> str | None:
    if hasattr(surface.aperture, "r_max"):
        return None
    return "The semi-diameter is automatic. Type a value first."


def _glass_index(surface: Any) -> str | None:
    # Writing an index replaces the material, so a glass could not come back
    # when its configuration is opened again.
    if isinstance(surface.material_post, IdealMaterial):
        return None
    return "The glass sets the index. Use a material with a fixed index first."


def _plane_conic(surface: Any) -> str | None:
    if isinstance(surface.geometry, Plane):
        return "A plane has no conic constant."
    return None


def _automatic_norm(surface: Any) -> str | None:
    if getattr(surface.geometry, "normalization_mode", "manual") == "auto":
        return "The normalization follows the semi-diameter. Type a value first."
    return None


#: Why a value of a surface cannot be kept per configuration, by its name.
_OBSTACLES: dict[str, Callable[[Any], str | None]] = {
    "semi_diameter": _automatic_semi_diameter,
    "index": _glass_index,
    "conic": _plane_conic,
    "norm_radius": _automatic_norm,
    "norm_x": _automatic_norm,
    "norm_y": _automatic_norm,
}


@dataclass(frozen=True)
class SurfaceParameter:
    """A value that the Inspector shows for a surface.

    Attributes:
        descriptor: The Inspector's own description of the value.
    """

    descriptor: ParameterDescriptor

    @property
    def key(self) -> ParameterKey:
        """Identifies the parameter."""
        return ParameterKey(
            "surface", self.descriptor.key, self.descriptor.surface_index
        )

    @property
    def label(self) -> str:
        """Display name, without the surface number."""
        return self.descriptor.label

    @property
    def unit(self) -> str:
        """Display unit, may be empty."""
        return self.descriptor.unit

    def read(self, optic: Optic) -> float:
        """Return the value in ``optic``.

        Raises:
            ValueError: If the lens has no value there.
        """
        value = self.descriptor.value(optic)
        if value is None:
            raise ValueError(f"{self.label} has no value.")
        if self.descriptor.lde_column == "thickness":
            return _exact_thickness(optic, self.descriptor.surface_index, value)
        return value

    def write(self, optic: Optic, value: float) -> None:
        """Store a value; the caller then runs ``optic.updater.update()``."""
        value = float(value)
        if self.descriptor.setter is not None:
            _require_finite_term(self.descriptor, value)
            self.descriptor.setter(optic, value)
            return
        name = self.descriptor.lde_column or self.descriptor.key
        _COLUMN_WRITERS[name](optic, self.descriptor.surface_index, value)

    def variable(self) -> dict | None:
        """Return the optimizer variable without bounds, None if there is none."""
        if not self.descriptor.can_free:
            return None
        return {
            "type": self.descriptor.variable_type,
            **self.descriptor.variable_kwargs,
        }

    def blocked_by(self, optic: Optic) -> str | None:
        """Say why the parameter cannot be a row, or return None."""
        name = self.descriptor.lde_column or self.descriptor.key
        row = self.descriptor.surface_index
        obstacle = _OBSTACLES.get(name)
        reason = None if obstacle is None else obstacle(optic.surfaces[row])
        return reason or _link_reason(optic, row, name)


def _require_finite_term(descriptor: ParameterDescriptor, value: float) -> None:
    """Refuse an infinite coefficient; a second radius may be infinite."""
    if descriptor.variable_type != "radius":
        _require_finite(value)


class SurfaceProvider:
    """The values that the Inspector shows, for every surface."""

    def parameters(self, optic: Optic) -> list[ConfigurableParameter]:
        """List the parameters of a lens."""
        return [
            SurfaceParameter(descriptor)
            for row in range(optic.surfaces.num_surfaces)
            for descriptor in describe_surface(optic, row)
            if descriptor.configuration_kind == "surface"
        ]

    def find(self, optic: Optic, key: ParameterKey) -> ConfigurableParameter | None:
        """Return the parameter with this key, None if the lens has none."""
        if key.surface is None:
            return None
        for descriptor in describe_surface(optic, key.surface):
            if (
                descriptor.key == key.name
                and descriptor.configuration_kind == "surface"
            ):
                return SurfaceParameter(descriptor)
        return None


# ----------------------------------------------------------------------
# Tilt and decenter
# ----------------------------------------------------------------------

_POSE = {
    "tilt_x": ("Tilt X", "rad"),
    "tilt_y": ("Tilt Y", "rad"),
    "decenter_x": ("Decenter X", "mm"),
    "decenter_y": ("Decenter Y", "mm"),
}


@dataclass(frozen=True)
class PoseParameter:
    """A tilt or decenter of a surface, through the optimizer's own variable.

    Attributes:
        key: Identifies the parameter.
    """

    key: ParameterKey

    @property
    def label(self) -> str:
        """Display name, without the surface number."""
        return _POSE[self.key.name][0]

    @property
    def unit(self) -> str:
        """Display unit."""
        return _POSE[self.key.name][1]

    def read(self, optic: Optic) -> float:
        """Return the value in ``optic``."""
        return _as_float(self._bind(optic).get_value())

    def write(self, optic: Optic, value: float) -> None:
        """Store a value; the caller then runs ``optic.updater.update()``."""
        _require_finite(value)
        self._bind(optic).update_value(be.array(float(value)))

    def variable(self) -> dict:
        """Return the optimizer variable without bounds."""
        kind, axis = self.key.name.split("_")
        return {"type": kind, "surface_number": self.key.surface, "axis": axis}

    def blocked_by(self, optic: Optic) -> str | None:
        """Say why the parameter cannot be a row, or return None."""
        return _link_reason(optic, self.key.surface, self.key.name)

    def _bind(self, optic: Optic) -> Any:
        definition = self.variable()
        return Variable(optic, definition.pop("type"), **definition).variable


class PoseProvider:
    """Tilts and decenters of every surface after the object."""

    def parameters(self, optic: Optic) -> list[ConfigurableParameter]:
        """List the parameters of a lens."""
        return [
            PoseParameter(ParameterKey("pose", name, row))
            for row in range(1, optic.surfaces.num_surfaces)
            for name in _POSE
        ]

    def find(self, optic: Optic, key: ParameterKey) -> ConfigurableParameter | None:
        """Return the parameter with this key, None if the lens has none."""
        if key.name not in _POSE or key.surface is None:
            return None
        if not 0 < key.surface < optic.surfaces.num_surfaces:
            return None
        return PoseParameter(key)


# ----------------------------------------------------------------------
# System values
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class ApertureParameter:
    """The value of the system aperture; its type is shared."""

    unit: str
    key: ParameterKey = ParameterKey("system", "aperture")
    label: str = "Aperture"

    def read(self, optic: Optic) -> float:
        """Return the value in ``optic``."""
        return _as_float(optic.aperture.value)

    def write(self, optic: Optic, value: float) -> None:
        """Store a value; the caller then runs ``optic.updater.update()``."""
        _require_positive(value)
        optic.set_aperture(optic.aperture.ap_type, float(value))

    def variable(self) -> None:
        """Return None: the optimizer cannot vary it."""

    def blocked_by(self, optic: Optic) -> None:
        """Return None: no pickup or solve sets it."""


@dataclass(frozen=True)
class MaxFieldParameter:
    """The largest field; writing it scales all fields together."""

    unit: str
    key: ParameterKey = ParameterKey("system", "max_field")
    label: str = "Maximum field"

    def read(self, optic: Optic) -> float:
        """Return the value in ``optic``."""
        return _as_float(optic.fields.max_field)

    def write(self, optic: Optic, value: float) -> None:
        """Store a value; the caller then runs ``optic.updater.update()``."""
        # At zero the ratios between the fields would be lost for good.
        _require_positive(value)
        present = self.read(optic)
        if value == present:
            return
        for field in optic.fields.fields:
            field.x = _as_float(field.x) * value / present
            field.y = _as_float(field.y) * value / present

    def variable(self) -> None:
        """Return None: the optimizer cannot vary it."""

    def blocked_by(self, optic: Optic) -> str | None:
        """Say why the parameter cannot be a row, or return None."""
        if self.read(optic) == 0:
            return "All fields are on the axis. Add a field first."
        return None


class SystemProvider:
    """The aperture and the field."""

    def parameters(self, optic: Optic) -> list[ConfigurableParameter]:
        """List the parameters of a lens."""
        found: list[ConfigurableParameter] = []
        if optic.aperture is not None:
            found.append(ApertureParameter("mm" if optic.aperture.is_scalable else ""))
        if len(optic.fields):
            angular = isinstance(optic.fields.field_definition, AngleField)
            found.append(MaxFieldParameter("\N{DEGREE SIGN}" if angular else "mm"))
        return found

    def find(self, optic: Optic, key: ParameterKey) -> ConfigurableParameter | None:
        """Return the parameter with this key, None if the lens has none."""
        return next((p for p in self.parameters(optic) if p.key == key), None)
