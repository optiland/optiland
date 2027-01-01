"""Setting the conic must change the surface that is traced."""

from __future__ import annotations

import numpy as np
import pytest

import optiland.backend as be
from optiland.geometries import (
    BiconicGeometry,
    SagErrorGeometry,
    ToroidalGeometry,
)
from optiland.materials import IdealMaterial
from optiland.optic import Optic
from optiland.optimization import OptimizationProblem

from .utils import assert_allclose

KINDS = ["biconic", "toroidal", "sag_error"]


def _lens(kind, conic=0.0):
    lens = Optic()
    lens.surfaces.add(index=0, thickness=be.inf)
    shape = {"radius_x": 30.0, "radius_y": 30.0}
    if kind == "standard":
        shape = {"radius": 30.0, "conic": conic}
    elif kind == "toroidal":
        shape["conic"] = conic
    else:
        shape["conic_x"] = conic
    lens.surfaces.add(
        index=1,
        surface_type="biconic" if kind == "sag_error" else kind,
        thickness=3.0,
        material=IdealMaterial(1.5),
        is_stop=True,
        **shape,
    )
    lens.surfaces.add(index=2, thickness=60.0)
    lens.surfaces.add(index=3)
    lens.set_aperture("EPD", 10.0)
    lens.fields.set_type("angle")
    lens.fields.add(y=0.0)
    lens.wavelengths.add(0.55, is_primary=True)
    if kind == "sag_error":
        surface = lens.surfaces[1]
        surface.geometry = SagErrorGeometry(surface.geometry, [0.0] * 4 + [1e-3], 5.0)
    return lens


def _edge_rays(lens):
    """Returns the image x of the edge ray in x, and the image y of that in y."""
    x = lens.trace_generic(Hx=0.0, Hy=0.0, Px=1.0, Py=0.0, wavelength=0.55).x
    y = lens.trace_generic(Hx=0.0, Hy=0.0, Px=0.0, Py=1.0, wavelength=0.55).y
    return x, y


def _assert_same_rays(lens, expected):
    for value, other in zip(_edge_rays(lens), _edge_rays(expected), strict=True):
        assert_allclose(value, other)


@pytest.mark.parametrize("kind", KINDS)
def test_set_conic_equals_a_new_lens(set_test_backend, kind):
    changed, new = _lens(kind), _lens(kind, -2.0)
    changed.updater.set_conic(-2.0, 1)

    _assert_same_rays(changed, new)
    assert_allclose(changed.surfaces.conic[1], -2.0)


@pytest.mark.parametrize("kind", ["biconic", "toroidal"])
def test_new_lens_reports_its_conic(set_test_backend, kind):
    assert_allclose(_lens(kind, -2.0).surfaces.conic[1], -2.0)


def test_set_conic_keeps_the_biconic_y_conic(set_test_backend):
    lens = _lens("biconic")
    geometry = lens.surfaces[1].geometry
    geometry.ky = be.array(0.5)
    lens.updater.set_conic(-2.0, 1)

    assert isinstance(geometry, BiconicGeometry)
    assert_allclose(geometry.kx, -2.0)
    assert_allclose(geometry.ky, 0.5)


@pytest.mark.parametrize("kind", ["biconic", "toroidal"])
def test_set_conic_survives_a_dict_round_trip(set_test_backend, kind):
    lens = _lens(kind)
    lens.updater.set_conic(-2.0, 1)
    loaded = Optic.from_dict(lens.to_dict())

    assert_allclose(loaded.surfaces.conic[1], -2.0)
    _assert_same_rays(loaded, lens)


@pytest.mark.parametrize("kind", ["biconic", "toroidal"])
def test_conic_pickup_from_a_standard_surface(set_test_backend, kind):
    """The source is a second, standard surface in front of the target."""
    lens, new = _lens(kind), _lens(kind, -2.0)
    for optic in (lens, new):
        optic.surfaces.add(index=2, radius=-200.0, conic=-2.0, thickness=1.0)
    lens.pickups.add(2, "conic", 1)

    _assert_same_rays(lens, new)


@pytest.mark.parametrize("kind", ["biconic", "toroidal"])
def test_conic_variable_moves_the_rays(set_test_backend, kind):
    lens = _lens(kind)
    problem = OptimizationProblem()
    problem.add_variable(lens, "conic", surface_number=1)
    variable = problem.variables[0].variable
    variable.update_value(-2.0)

    assert isinstance(lens.surfaces[1].geometry, BiconicGeometry | ToroidalGeometry)
    assert_allclose(variable.get_value(), -2.0)
    _assert_same_rays(lens, _lens(kind, -2.0))


@pytest.mark.parametrize("kind", ["biconic", "toroidal"])
def test_conic_gradient_matches_a_finite_difference(set_test_backend, kind):
    if be.get_backend() != "torch":
        pytest.skip("gradients need the torch backend")
    import torch

    def height(conic):
        lens = _lens(kind)
        problem = OptimizationProblem()
        problem.add_variable(lens, "conic", surface_number=1)
        problem.variables[0].variable.update_value(conic)
        # The conic belongs to the x profile of a biconic, the y one of a toroid.
        return _edge_rays(lens)[0 if kind == "biconic" else 1][0]

    conic = torch.tensor(-2.0, dtype=torch.float64, requires_grad=True)
    height(conic).backward()
    step = 1e-4
    difference = (height(-2.0 + step) - height(-2.0 - step)).item() / (2 * step)
    gradient = conic.grad.item()

    assert np.isfinite(gradient) and abs(gradient) > 1e-3
    np.testing.assert_allclose(gradient, difference, rtol=1e-5)
