"""A surface type that core knows needs no edit in the GUI."""

from __future__ import annotations

import ast
from dataclasses import dataclass, replace
from pathlib import Path
from typing import ClassVar

import pytest

import optiland.backend as be
import optiland_gui
from optiland.coordinate_system import CoordinateSystem
from optiland.geometries import StandardGeometry
from optiland.optimization.variable.asphere_coeff import AsphereCoeffVariable
from optiland.phase.constant import ConstantPhaseProfile
from optiland.surfaces.factories.geometry_configs import (
    config_registry,
    descriptor_for_type,
)
from optiland.surfaces.factories.geometry_descriptors import (
    CoefficientTerms,
    GeometryDescriptor,
    ScalarParameter,
)
from optiland.surfaces.factories.geometry_factory import (
    GeometryFactory,
    geometry_mapper,
)
from optiland.surfaces.factories.surface_factory import _SURFACE_INTERACTION_OVERRIDES
from optiland_gui.optiland_connector import OptilandConnector
from optiland_gui.services.surface_types import infer_surface_type
from optiland_gui.surface_inspector import type_display_name

ROW = 1


class RippleGeometry(StandardGeometry):
    """A sphere with two values of its own; the ripples do not change the sag."""

    def __init__(self, cs, radius, conic, ripples, period):
        super().__init__(cs, radius, conic)
        self.ripples = be.array(ripples)
        self.period = be.array(period)

    def to_dict(self):
        ripples = [float(r) for r in self.ripples]
        return {**super().to_dict(), "ripples": ripples, "period": float(self.period)}

    @classmethod
    def from_dict(cls, data):
        cs = CoordinateSystem.from_dict(data["cs"])
        return cls(cs, data["radius"], data["conic"], data["ripples"], data["period"])


@dataclass
class RippleConfig:
    """Configuration of the test type. It is not a ``GeometryConfig``."""

    radius: float = float("inf")
    conic: float = 0.0
    ripples: tuple = ()
    period: float = 1.0
    descriptor: ClassVar[GeometryDescriptor] = GeometryDescriptor(
        "Ripple plate",
        geometries=("RippleGeometry",),
        vertex=(
            ScalarParameter("radius", "Base radius", "radius", role="radius"),
            ScalarParameter("period", "Period", "period", box_label="Period"),
        ),
        terms=CoefficientTerms("ripples", "array", lambda k: f"Ripple {k}"),
        seed=lambda seed: {**seed.base, "ripples": [0.0, 0.0], "period": 2.0},
        normalized=True,
    )


@pytest.fixture
def connector(qapp, set_test_backend):
    """A real connector with an interior surface and the test type registered."""
    GeometryFactory.register(
        "ripple",
        lambda cs, c: RippleGeometry(cs, c.radius, c.conic, c.ripples, c.period),
        RippleConfig,
    )
    connector = OptilandConnector()
    if connector._surface_service.get_surface_count() < 3:
        connector._surface_service.add_surface()
    yield connector
    del geometry_mapper["ripple"], config_registry["ripple"]


def test_registered_type_works_everywhere_in_the_gui(connector):
    service = connector._surface_service
    surface = connector._optic.surfaces.surfaces[ROW]

    assert "ripple" in service.get_geometry_types()
    assert type_display_name("ripple") == "Ripple plate"
    assert service.set_surface_type(ROW, "ripple")
    assert infer_surface_type(surface) == "ripple"

    headers = service.get_column_headers(ROW)
    assert headers[connector.COL_RADIUS] == "Base Radius"
    assert headers[connector.COL_CONIC] == "N/A"
    service.set_surface_data(ROW, connector.COL_RADIUS, "75")
    assert service.get_surface_data(ROW, connector.COL_RADIUS) == "75.0000"

    rows = {p.key: p for p in service.get_surface_parameters(ROW)}
    assert rows["period"].getter(connector._optic) == 2.0
    assert rows["coeff:1"].label == "Ripple 1"
    rows["coeff:1"].setter(connector._optic, 0.25)
    assert float(surface.geometry.ripples[1]) == 0.25

    assert list(service.get_surface_geometry_params(ROW)) == ["Period"]
    service.set_surface_geometry_params(ROW, {"Period": "3.5"})
    assert float(surface.geometry.period) == 3.5

    def keys():
        return [p.key for p in service.get_surface_parameters(ROW)]

    before = keys()
    service.add_coefficient_term(ROW)
    assert set(keys()) - set(before) == {"coeff:2"}
    service.remove_coefficient_term(ROW)
    assert keys() == before


def test_registered_type_survives_undo_and_redo(connector):
    service = connector._surface_service
    service.set_surface_type(ROW, "ripple")
    service.set_surface_data(ROW, connector.COL_RADIUS, "75")
    connector.undo()
    service._ensure_types()
    surface = connector._optic.surfaces.surfaces[ROW]
    assert surface.surface_type == "ripple"
    assert service.get_surface_data(ROW, connector.COL_RADIUS) == "inf"
    connector.redo()
    assert service.get_surface_data(ROW, connector.COL_RADIUS) == "75.0000"


def test_type_with_a_forced_phase_model_gets_its_profile(connector, monkeypatch):
    profile = ConstantPhaseProfile(0.5)
    monkeypatch.setattr(
        RippleConfig,
        "descriptor",
        replace(
            RippleConfig.descriptor,
            seed=lambda seed: {**seed.base, "phase_profile": profile},
        ),
    )
    monkeypatch.setitem(_SURFACE_INTERACTION_OVERRIDES, "ripple", "phase")
    service = connector._surface_service
    assert service.set_surface_type(ROW, "ripple")
    model = connector._optic.surfaces.surfaces[ROW].interaction_model
    assert model.phase_profile is profile


def test_asphere_coefficient_in_an_array_can_be_edited(connector):
    service = connector._surface_service
    service.set_surface_type(ROW, "even_asphere")
    geometry = connector._optic.surfaces.surfaces[ROW].geometry
    # Reading a term past the last one turns the list into an array.
    AsphereCoeffVariable(connector._optic, ROW, 6).get_value()
    assert not isinstance(geometry.coefficients, list)
    (first, *_) = (
        p for p in service.get_surface_parameters(ROW) if p.key == "coeff:0"
    )
    first.setter(connector._optic, 0.25)
    assert float(geometry.coefficients[0]) == 0.25


def test_box_skips_a_list_typed_for_a_radius(connector):
    service = connector._surface_service
    service.set_surface_data(ROW, connector.COL_RADIUS, "50")
    service.set_surface_type(ROW, "biconic")
    service.set_surface_geometry_params(ROW, {"Conic X": "-1", "Radius X": "[1,2]"})
    geometry = connector._optic.surfaces.surfaces[ROW].geometry
    assert (float(geometry.kx), float(geometry.Rx)) == (-1.0, 50.0)


def test_abbe_lens_is_an_abbe_lens(connector):
    service = connector._surface_service
    assert service.set_surface_type(ROW, "abbe_lens")
    surface = connector._optic.surfaces.surfaces[ROW]
    assert surface.interaction_model.interaction_type == "abbe_lens"
    assert service.get_column_headers(ROW)[connector.COL_RADIUS] == "Focal Length"
    service.set_surface_data(ROW, connector.COL_RADIUS, "25")
    assert float(surface.interaction_model.f) == 25.0

    assert service.set_surface_type(ROW, "standard")
    model = connector._optic.surfaces.surfaces[ROW].interaction_model
    assert model.interaction_type == "refractive_reflective"


def test_gui_does_not_name_surface_types():
    """Type keys and geometry classes stand in the core descriptors only."""
    keys = set(config_registry) - {"standard", "plane"}
    classes = {n for key in keys for n in descriptor_for_type(key).geometries}
    # A biconic surface with infinite radii is stored as a plane, and the
    # properties box turns it into a biconic geometry.
    allowed = {("surface_service.py", n) for n in ("biconic", "BiconicGeometry")}
    # This is the ray aiming mode of the same name.
    allowed.add(("_aiming_report.py", "paraxial"))

    found = set()
    for path in Path(optiland_gui.__file__).parent.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                name = node.value
            elif isinstance(node, ast.Name):
                name = node.id
            elif isinstance(node, ast.Attribute):
                name = node.attr
            else:
                continue
            if name in classes or (name in keys and isinstance(node, ast.Constant)):
                found.add((path.name, name))
    assert found == allowed
