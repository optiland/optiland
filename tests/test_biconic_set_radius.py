"""Setting the radius of a biconic must change the surface that is traced."""

from __future__ import annotations

import pytest

import optiland.backend as be
from optiland.materials import IdealMaterial
from optiland.optic import Optic
from optiland.optimization import OptimizationProblem, OptimizerGeneric

from .utils import assert_allclose


def _lens(radius_x):
    lens = Optic()
    lens.surfaces.add(index=0, thickness=be.inf)
    lens.surfaces.add(
        index=1,
        surface_type="biconic",
        radius_x=radius_x,
        radius_y=30.0,
        thickness=3.0,
        material=IdealMaterial(1.5),
        is_stop=True,
    )
    lens.surfaces.add(index=2, thickness=40.0)
    lens.surfaces.add(index=3)
    lens.set_aperture("EPD", 4.0)
    lens.fields.set_type("angle")
    lens.fields.add(y=0.0)
    lens.wavelengths.add(0.55, is_primary=True)
    return lens


def _edge_rays(lens):
    """Returns the image x of the edge ray in x, and the image y of that in y."""
    x = lens.trace_generic(Hx=0.0, Hy=0.0, Px=1.0, Py=0.0, wavelength=0.55).x
    y = lens.trace_generic(Hx=0.0, Hy=0.0, Px=0.0, Py=1.0, wavelength=0.55).y
    return x, y


@pytest.mark.parametrize("radius", [20.0, -25.0, float("inf")])
def test_set_radius_equals_a_new_lens(set_test_backend, radius):
    changed, new = _lens(30.0), _lens(radius)
    changed.updater.set_radius(radius, 1)

    assert_allclose(changed.paraxial.f2(), new.paraxial.f2())
    for value, expected in zip(_edge_rays(changed), _edge_rays(new), strict=True):
        assert_allclose(value, expected)


def test_radius_variable_moves_the_rays(set_test_backend):
    """An optimizer must be able to focus the x profile with the radius."""
    lens = _lens(30.0)
    problem = OptimizationProblem()
    problem.add_operand(
        "real_x_intercept",
        target=0.0,
        weight=1.0,
        input_data={
            "optic": lens,
            "surface_number": 3,
            "Hx": 0.0,
            "Hy": 0.0,
            "Px": 1.0,
            "Py": 0.0,
            "wavelength": 0.55,
        },
    )
    problem.add_variable(lens, "radius", surface_number=1)
    OptimizerGeneric(problem).optimize(tol=1e-12, disp=False)

    assert abs(float(_edge_rays(lens)[0][0])) < 1e-3
