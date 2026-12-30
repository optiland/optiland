"""Unit tests for surface parameter descriptors and free/fixed state (no Qt)."""

from __future__ import annotations

import pytest

import optiland.backend as be
from optiland.geometries import (
    ChebyshevPolynomialGeometry,
    EvenAsphere,
    OddAsphere,
    PolynomialGeometry,
    StandardGeometry,
    ToroidalGeometry,
    ZernikePolynomialGeometry,
)
from optiland.geometries.biconic import BiconicGeometry
from optiland.optic import Optic
from optiland_gui.services import surface_parameters as sp
from tests.utils import assert_allclose


def _optic_with(make_geometry):
    """Object, one interior surface with the given geometry, image."""
    optic = Optic()
    optic.surfaces.add(index=0, radius=be.inf, thickness=be.inf)
    optic.surfaces.add(index=1, radius=50.0, thickness=5.0, material="N-BK7")
    optic.surfaces.add(index=2)
    optic.set_aperture("EPD", 10.0)
    optic.fields.set_type("angle")
    optic.fields.add(y=0.0)
    optic.wavelengths.add(0.55, is_primary=True)
    surface = optic.surfaces.surfaces[1]
    surface.geometry = make_geometry(surface.geometry.cs)
    return optic


GEOMETRIES = {
    "even": lambda cs: EvenAsphere(cs, 50.0, 0.0, coefficients=[1e-4, -2e-6, 3e-8]),
    "odd": lambda cs: OddAsphere(cs, 50.0, 0.0, coefficients=[1e-3, -2e-5]),
    "poly": lambda cs: PolynomialGeometry(
        cs, 50.0, 0.0, coefficients=[[0.0, 1e-3], [2e-3, 0.0]]
    ),
    "cheb": lambda cs: ChebyshevPolynomialGeometry(
        cs, 50.0, 0.0, coefficients=[[0.0, 1e-3], [2e-3, 0.0]], norm_x=5.0, norm_y=5.0
    ),
    "zern": lambda cs: ZernikePolynomialGeometry(
        cs, 50.0, 0.0, coefficients=[0.0, 1e-3, 2e-3], norm_radius=5.0
    ),
}


class TestDescriptors:
    def test_standard_surface(self, set_test_backend):
        optic = _optic_with(lambda cs: StandardGeometry(cs, 50.0, -0.5))
        keys = [d.key for d in sp.describe_surface(optic, 1)]
        assert keys == [
            "radius",
            "conic",
            "thickness",
            "decenter_x",
            "decenter_y",
            "tilt_x",
            "tilt_y",
            "tilt_z",
            "index",
            "semi_diameter",
        ]
        radius = sp.get_descriptor(optic, 1, "radius")
        assert radius.variable_type == "radius"
        assert radius.variable_kwargs == {"surface_number": 1}
        assert_allclose(radius.value(optic), 50.0)
        assert_allclose(sp.get_descriptor(optic, 1, "conic").value(optic), -0.5)
        assert_allclose(sp.get_descriptor(optic, 1, "thickness").value(optic), 5.0)

    def test_object_and_image_surfaces(self, set_test_backend):
        optic = _optic_with(lambda cs: StandardGeometry(cs, 50.0, 0.0))
        assert [d.key for d in sp.describe_surface(optic, 0)] == ["thickness"]
        assert sp.get_descriptor(optic, 0, "thickness").variable_type is None
        image = [d.key for d in sp.describe_surface(optic, 2)]
        assert image == ["decenter_x", "decenter_y", "tilt_x", "tilt_y", "tilt_z"]
        assert sp.describe_surface(optic, 7) == []

    def test_even_asphere_coefficients(self, set_test_backend):
        optic = _optic_with(GEOMETRIES["even"])
        coeffs = [d for d in sp.describe_surface(optic, 1) if d.kind == "coefficient"]
        assert [d.key for d in coeffs] == ["coeff:0", "coeff:1", "coeff:2"]
        assert [d.label.split()[0] for d in coeffs] == ["A2", "A4", "A6"]
        assert coeffs[1].variable_type == "asphere_coeff"
        assert coeffs[1].variable_kwargs == {"surface_number": 1, "coeff_number": 1}
        assert_allclose(coeffs[1].value(optic), -2e-6)

    def test_odd_asphere_powers(self, set_test_backend):
        optic = _optic_with(GEOMETRIES["odd"])
        labels = [
            d.label.split()[0]
            for d in sp.describe_surface(optic, 1)
            if d.kind == "coefficient"
        ]
        assert labels == ["A1", "A2"]

    def test_polynomial_is_two_dimensional(self, set_test_backend):
        optic = _optic_with(GEOMETRIES["poly"])
        coeffs = [d for d in sp.describe_surface(optic, 1) if d.kind == "coefficient"]
        assert [d.key for d in coeffs] == [
            "coeff:0,0",
            "coeff:0,1",
            "coeff:1,0",
            "coeff:1,1",
        ]
        assert coeffs[1].variable_type == "polynomial_coeff"
        assert coeffs[1].variable_kwargs["coeff_index"] == (0, 1)
        assert_allclose(coeffs[2].value(optic), 2e-3)

    def test_chebyshev_has_norms_without_variables(self, set_test_backend):
        optic = _optic_with(GEOMETRIES["cheb"])
        descriptors = {d.key: d for d in sp.describe_surface(optic, 1)}
        assert descriptors["coeff:0,1"].variable_type == "chebyshev_coeff"
        assert_allclose(descriptors["norm_x"].value(optic), 5.0)
        assert not descriptors["norm_x"].can_free
        descriptors["norm_y"].setter(optic, 7.0)
        assert_allclose(descriptors["norm_y"].value(optic), 7.0)

    def test_zernike_norm_radius_variable(self, set_test_backend):
        optic = _optic_with(GEOMETRIES["zern"])
        descriptors = {d.key: d for d in sp.describe_surface(optic, 1)}
        assert descriptors["coeff:2"].variable_kwargs["coeff_index"] == 2
        assert descriptors["coeff:2"].variable_type == "zernike_coeff"
        assert descriptors["norm_radius"].variable_type == "norm_radius"
        assert_allclose(descriptors["norm_radius"].value(optic), 5.0)

    def test_biconic_and_toroidal(self, set_test_backend):
        optic = _optic_with(lambda cs: BiconicGeometry(cs, 80.0, 60.0, 0.1, 0.2))
        keys = {d.key: d for d in sp.describe_surface(optic, 1)}
        assert_allclose(keys["radius"].value(optic), 60.0)
        assert_allclose(keys["radius_x"].value(optic), 80.0)
        assert not keys["radius"].can_free
        keys["radius_x"].setter(optic, 90.0)
        assert_allclose(optic.surfaces.surfaces[1].geometry.cx, 1.0 / 90.0)

        optic = _optic_with(lambda cs: ToroidalGeometry(cs, 100.0, 50.0, 0.0, [0.0]))
        keys = {d.key: d for d in sp.describe_surface(optic, 1)}
        assert keys["radius"].variable_kwargs == {"surface_number": 1, "axis": "y"}
        assert keys["radius_rot"].variable_kwargs["axis"] == "x"
        assert_allclose(keys["radius_rot"].value(optic), 100.0)
        assert "coeff:0" in keys

    @pytest.mark.parametrize("name", list(GEOMETRIES))
    def test_setters_round_trip(self, set_test_backend, name):
        optic = _optic_with(GEOMETRIES[name])
        coeffs = [d for d in sp.describe_surface(optic, 1) if d.kind == "coefficient"]
        target = coeffs[-1]
        target.setter(optic, 0.0123)
        assert_allclose(target.value(optic), 0.0123)
        # Other terms stay untouched.
        untouched = coeffs[0]
        before = untouched.value(optic)
        target.setter(optic, 0.5)
        assert_allclose(untouched.value(optic), before)

    def test_variable_names_exist_in_optimizer(self, set_test_backend):
        from optiland.optimization.variable.variable import Variable

        for name, make in GEOMETRIES.items():
            optic = _optic_with(make)
            for descriptor in sp.describe_surface(optic, 1):
                if not descriptor.can_free:
                    continue
                kwargs = {
                    k: v
                    for k, v in descriptor.variable_kwargs.items()
                    if k != "wavelength"
                }
                if descriptor.variable_type == "index":
                    kwargs["wavelength"] = 0.55
                Variable(optic, descriptor.variable_type, **kwargs)  # must not raise


class TestTerms:
    @pytest.mark.parametrize("name", list(GEOMETRIES))
    def test_add_and_remove(self, set_test_backend, name):
        optic = _optic_with(GEOMETRIES[name])
        assert sp.supports_terms(optic, 1)

        def count():
            return sum(d.kind == "coefficient" for d in sp.describe_surface(optic, 1))

        n = count()
        sp.add_term(optic, 1)
        assert count() > n
        sp.remove_term(optic, 1)
        assert count() == n

    def test_standard_has_no_terms(self, set_test_backend):
        optic = _optic_with(lambda cs: StandardGeometry(cs, 50.0, 0.0))
        assert not sp.supports_terms(optic, 1)
        with pytest.raises(ValueError):
            sp.add_term(optic, 1)


class TestFreeState:
    def test_variable_definition_and_matching(self, set_test_backend):
        optic = _optic_with(GEOMETRIES["even"])
        descriptor = sp.get_descriptor(optic, 1, "coeff:1")
        definition = descriptor.variable_definition(-1e-5, 1e-5)
        assert definition == {
            "type": "asphere_coeff",
            "surface_number": 1,
            "coeff_number": 1,
            "min_val": -1e-5,
            "max_val": 1e-5,
        }
        assert descriptor.matches(definition)
        other = sp.get_descriptor(optic, 1, "coeff:2")
        assert not other.matches(definition)
        assert not sp.get_descriptor(optic, 1, "radius").matches(definition)

    def test_index_matches_any_wavelength(self, set_test_backend):
        optic = _optic_with(GEOMETRIES["even"])
        descriptor = sp.get_descriptor(optic, 1, "index")
        assert descriptor.matches(
            {"type": "index", "surface_number": 1, "wavelength": 0.6328}
        )

    def test_fixed_only_values_refuse_variable(self, set_test_backend):
        optic = _optic_with(GEOMETRIES["even"])
        with pytest.raises(ValueError):
            sp.get_descriptor(optic, 1, "semi_diameter").variable_definition()

    def test_free_state_lookup(self, set_test_backend):
        optic = _optic_with(GEOMETRIES["even"])
        descriptor = sp.get_descriptor(optic, 1, "radius")
        variables = [
            {"type": "thickness", "surface_number": 1},
            {"type": "radius", "surface_number": 1, "min_val": 10, "max_val": None},
        ]
        state = sp.free_state(variables, descriptor)
        assert (state.index, state.min_val, state.max_val) == (1, 10.0, None)
        assert not state.bounded
        assert state.tooltip == "Variable · bounds [10, ∞]"
        assert sp.free_state([], descriptor) is None
        assert sp.FreeState(0, None, None).tooltip == "Variable · unbounded"
        assert sp.FreeState(0, -1, 2).tooltip == "Variable · bounds [-1, 2]"

    def test_free_descriptors_maps_surface_and_key(self, set_test_backend):
        optic = _optic_with(GEOMETRIES["even"])
        variables = [
            {"type": "asphere_coeff", "surface_number": 1, "coeff_number": 2},
            {"type": "conic", "surface_number": 1},
            {"type": "tilt", "surface_number": 1, "axis": "x"},
        ]
        mapping = sp.free_descriptors(optic, variables)
        assert set(mapping) == {(1, "coeff:2"), (1, "conic")}
        assert mapping[(1, "conic")][1].index == 1


class TestGauge:
    def test_fraction(self):
        assert sp.gauge_fraction(5, 0, 10) == 0.5
        assert sp.gauge_fraction(-3, 0, 10) == 0.0
        assert sp.gauge_fraction(30, 0, 10) == 1.0
        assert sp.gauge_fraction(5, None, 10) is None
        assert sp.gauge_fraction(5, 3, 3) is None
        assert sp.gauge_fraction(None, 0, 1) is None

    def test_pinned_within_two_percent_of_span(self):
        assert sp.is_pinned(0.019, 0, 1)
        assert sp.is_pinned(0.981, 0, 1)
        assert not sp.is_pinned(0.03, 0, 1)
        assert not sp.is_pinned(0.5, 0, 1)
        assert not sp.is_pinned(None, 0, 1)

    def test_pinned_with_one_bound(self):
        assert sp.is_pinned(10.1, 10, None)
        assert not sp.is_pinned(12, 10, None)
        assert not sp.is_pinned(12, None, None)


class _FakeConnector:
    def __init__(self):
        self.variables = []

    def get_optimization_variables(self):
        return list(self.variables)

    def add_optimization_variable(self, definition):
        self.variables.append(dict(definition))

    def remove_optimization_variable(self, index):
        self.variables.pop(index)

    def set_optimization_variable(self, index, definition):
        self.variables[index] = dict(definition)


class TestToggling:
    def test_free_fix_and_bounds(self, set_test_backend):
        optic = _optic_with(GEOMETRIES["even"])
        connector = _FakeConnector()
        descriptor = sp.get_descriptor(optic, 1, "coeff:0")
        sp.set_free(connector, descriptor, True, -1.0, 1.0)
        sp.set_free(connector, descriptor, True)  # already free: no duplicate
        assert len(connector.variables) == 1
        sp.set_bounds(connector, descriptor, -2.0, None)
        assert connector.variables[0]["min_val"] == -2.0
        assert connector.variables[0]["max_val"] is None
        sp.set_free(connector, descriptor, False)
        assert connector.variables == []
        sp.set_bounds(connector, descriptor, 0, 1)  # fixed: untouched
        assert connector.variables == []
