"""Tests for the lens values that can differ between configurations."""

from __future__ import annotations

import math

import pytest

import optiland.backend as be
from optiland.materials import IdealMaterial
from optiland.optic import Optic
from optiland_gui.configurations.model import Cell, ParameterKey
from optiland_gui.configurations.parameters import (
    apply_column,
    find_parameter,
    list_parameters,
    read_column,
    register_provider,
    same_variable,
    usable_parameter,
)
from optiland_gui.services._optimization_inputs import variable_arguments
from tests.utils import assert_allclose


def _key(name, surface=1, kind="surface"):
    return ParameterKey(kind, name, surface)


APERTURE = ParameterKey("system", "aperture")
MAX_FIELD = ParameterKey("system", "max_field")


@pytest.fixture()
def lens(set_test_backend):
    """An aspheric lens of a fixed index, a plane and an image."""
    optic = Optic()
    optic.surfaces.add(index=0, thickness=math.inf)
    optic.surfaces.add(
        index=1,
        surface_type="even_asphere",
        radius=50.0,
        conic=-0.5,
        coefficients=[0.0, 1e-6],
        thickness=5.0,
        material=IdealMaterial(1.5),
        aperture=16.0,
        is_stop=True,
    )
    optic.surfaces.add(index=2, thickness=40.0)
    optic.surfaces.add(index=3, radius=-80.0, thickness=20.0)
    optic.surfaces.add(index=4)
    optic.set_aperture("EPD", 10.0)
    optic.fields.set_type("angle")
    optic.fields.add(y=0.0)
    optic.fields.add(y=7.0)
    optic.fields.add(x=3.0, y=10.0)
    optic.wavelengths.add(0.55, is_primary=True)
    optic.updater.update()
    return optic


@pytest.mark.parametrize(
    ("key", "value"),
    [
        (_key("radius"), 61.0),
        (_key("radius"), math.inf),
        (_key("radius", 2), 45.0),
        (_key("conic"), 0.3),
        (_key("thickness"), 7.5),
        (_key("coeff:1"), 3e-6),
        (_key("index"), 1.62),
        (_key("semi_diameter"), 6.5),
        (_key("tilt_x", kind="pose"), 0.02),
        (_key("tilt_y", 2, "pose"), -0.03),
        (_key("decenter_x", kind="pose"), 0.4),
        (_key("decenter_y", 3, "pose"), -0.5),
        (APERTURE, 8.0),
        (MAX_FIELD, 14.0),
    ],
)
def test_write_and_restore(lens, key, value):
    start = read_column(lens, [key])[key]
    assert apply_column(lens, {key: Cell(value)}) == {}
    assert_allclose(find_parameter(lens, key).read(lens), value)
    apply_column(lens, {key: Cell(start)})
    assert_allclose(find_parameter(lens, key).read(lens), start)


def test_every_variable_changes_its_parameter(lens):
    """The optimizer's variable and the row must be the same value."""
    from optiland.optimization import OptimizationProblem

    checked = set()
    for parameter in list_parameters(lens):
        definition = parameter.variable()
        if definition is None or parameter.blocked_by(lens):
            continue
        problem = OptimizationProblem()
        problem.add_variable(
            lens, definition["type"], **variable_arguments(lens, definition)
        )
        (variable,) = problem.variables
        raw = parameter.read(lens)
        if not math.isfinite(raw):
            continue
        variable.update(variable.value + 1e-3)
        changed = [
            p.key
            for p in list_parameters(lens)
            if p.key == parameter.key and p.read(lens) != raw
        ]
        assert changed == [parameter.key]
        checked.add(definition["type"])
    assert {"radius", "conic", "thickness", "asphere_coeff", "index"} <= checked
    assert {"tilt", "decenter"} <= checked


def test_units(lens):
    units = {p.key: p.unit for p in list_parameters(lens)}
    assert units[MAX_FIELD] == "°"
    assert units[APERTURE] == "mm"
    lens.set_aperture("imageFNO", 4.0)
    assert find_parameter(lens, APERTURE).unit == ""


def test_the_field_keeps_its_proportions(lens):
    apply_column(lens, {MAX_FIELD: Cell(2 * float(be.to_numpy(lens.fields.max_field)))})
    assert_allclose([f.y for f in lens.fields.fields], [0.0, 14.0, 20.0])
    assert_allclose([f.x for f in lens.fields.fields], [0.0, 0.0, 6.0])


def test_a_plane_can_become_a_conic(lens):
    """The radius goes first, whatever the order of the rows."""
    column = {_key("conic", 2): Cell(-1.0), _key("radius", 2): Cell(30.0)}
    assert apply_column(lens, column) == {}
    assert_allclose(find_parameter(lens, _key("conic", 2)).read(lens), -1.0)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        (_key("radius"), 0.0),
        (_key("conic"), math.inf),
        (_key("coeff:1"), math.inf),
        (_key("thickness"), math.inf),
        (_key("index"), -1.0),
        (_key("semi_diameter"), 0.0),
        (_key("tilt_x", kind="pose"), math.inf),
        (APERTURE, 0.0),
        (MAX_FIELD, 0.0),
    ],
)
def test_a_value_the_lens_cannot_have_is_refused(lens, key, value):
    with pytest.raises(ValueError):
        apply_column(lens, {key: Cell(value)})


class TestBlocked:
    def _reason(self, lens, key):
        parameter, reason = usable_parameter(lens, key)
        assert (parameter is None) == bool(reason)
        return reason

    @pytest.mark.parametrize(
        ("path", "name", "kind"),
        [
            ("radius", "radius", "surface"),
            ("conic", "conic", "surface"),
            ("thickness", "thickness", "surface"),
            ("surfaces.surfaces[i].geometry.radius", "radius", "surface"),
            ("surfaces.surfaces[i].geometry.coefficients", "coeff:0", "surface"),
            ("surfaces.surfaces[i].geometry.cs.rx", "tilt_x", "pose"),
            ("surfaces.surfaces[i].geometry.cs.y", "decenter_y", "pose"),
        ],
    )
    def test_pickup_target(self, lens, path, name, kind):
        lens.pickups.add(1, path, 1)
        key = _key(name, kind=kind)
        assert "pickup" in self._reason(lens, key)
        before = find_parameter(lens, key).read(lens)
        assert key in apply_column(lens, {key: Cell(0.7)})
        assert_allclose(find_parameter(lens, key).read(lens), before)
        others = [p for p in list_parameters(lens) if p.key.surface == 1]
        blocked = {p.key.name for p in others if p.blocked_by(lens)}
        expected = {"coeff:0", "coeff:1"} if name.startswith("coeff") else {name}
        assert blocked == expected

    def test_pickup_source_stays_usable(self, lens):
        lens.pickups.add(1, "radius", 3, scale=-1)
        assert self._reason(lens, _key("radius")) == ""
        apply_column(lens, {_key("radius"): Cell(40.0)})
        assert_allclose(find_parameter(lens, _key("radius", 3)).read(lens), -40.0)

    def test_solves(self, lens):
        lens.solves.add("marginal_ray_height", 4, 0.0)
        assert "solve" in self._reason(lens, _key("thickness", 3))
        assert self._reason(lens, _key("thickness", 2)) == ""

    def test_curvature_solve(self, lens):
        lens.solves.add("marginal_ray_angle", 3, -0.1)
        assert "solve" in self._reason(lens, _key("radius", 3))
        assert self._reason(lens, _key("radius", 1)) == ""

    def test_values_that_follow_something_else(self, lens):
        assert "plane" in self._reason(lens, _key("conic", 2))
        assert "automatic" in self._reason(lens, _key("semi_diameter", 3))

    def test_glass(self, minimal_optic):
        assert "glass" in self._reason(minimal_optic, _key("index"))

    def test_fields_on_the_axis(self, minimal_optic):
        assert "axis" in self._reason(minimal_optic, MAX_FIELD)

    def test_missing_parameters_are_skipped(self, lens):
        lost = [
            _key("thickness", 99),
            _key("coeff:42"),
            _key("tilt_x", 0, "pose"),
            _key("x", kind="unknown"),
            ParameterKey("system", "unknown"),
        ]
        assert set(apply_column(lens, dict.fromkeys(lost, Cell(1.0)))) == set(lost)
        assert read_column(lens, lost) == {}


def test_same_variable():
    asphere = {"type": "asphere_coeff", "surface_number": 1, "coeff_number": 1}
    assert same_variable(asphere, {**asphere, "min_val": 0.0, "max_val": None})
    assert not same_variable(asphere, {**asphere, "coeff_number": 2})
    term = {"type": "zernike_coeff", "surface_number": 1, "coeff_index": (0, 1)}
    assert same_variable(term, {**term, "coeff_index": [0, 1]})
    radius = {"type": "radius", "surface_number": 1}
    assert same_variable(radius, {**radius, "type": "reciprocal_radius"})
    assert not same_variable(radius, {**radius, "type": "conic"})


def test_a_provider_kind_is_unique():
    with pytest.raises(ValueError, match="already"):
        register_provider("surface", None)
