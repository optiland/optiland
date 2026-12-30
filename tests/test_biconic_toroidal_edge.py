"""Edge behavior of the biconic and toroidal geometries."""

from __future__ import annotations

import pytest

import optiland.backend as be
from optiland.coordinate_system import CoordinateSystem
from optiland.geometries import BiconicGeometry, StandardGeometry, ToroidalGeometry
from optiland.rays import RealRays

from .utils import assert_allclose


def _biconic(rx=10.0, ry=10.0):
    return BiconicGeometry(CoordinateSystem(), rx, ry)


def _toroidal(rx=20.0, ry=10.0):
    return ToroidalGeometry(CoordinateSystem(), rx, ry)


def _rays(y, angle=0.0):
    y = be.atleast_1d(be.array(y))
    zero = be.zeros_like(y)
    angle = be.radians(be.array(angle))
    return RealRays(
        zero,
        y - 15.0 * be.tan(angle),
        zero - 15.0,
        zero,
        zero + be.sin(angle),
        zero + be.cos(angle),
        zero + 1.0,
        zero + 0.55,
    )


@pytest.mark.parametrize("make", [_biconic, _toroidal])
@pytest.mark.parametrize("radius", [10.0, -10.0])
def test_no_surface_past_the_edge(set_test_backend, make, radius):
    geometry = make(ry=radius)
    sphere = StandardGeometry(CoordinateSystem(), radius)
    y = be.array([9.9, 10.0, 10.1, 12.0, 15.0])
    edge = be.array([False, False, True, True, True])
    assert be.all(be.isnan(sphere.distance(_rays(y))) == edge)
    assert be.all(be.isnan(geometry.distance(_rays(y))) == edge)
    assert be.all(be.isnan(geometry.sag(be.zeros_like(y), y)) == edge)


@pytest.mark.parametrize("make", [_biconic, _toroidal])
@pytest.mark.parametrize("radius", [10.0, -10.0])
@pytest.mark.parametrize("angle", [0.0, 20.0, 40.0])
def test_rays_inside_the_edge_are_kept(set_test_backend, make, radius, angle):
    geometry = make(rx=radius, ry=radius)
    rays = _rays(be.linspace(-9.5, 9.5, 101), angle)
    t = geometry.distance(rays)
    # For a sphere-like biconic or toroid the meridional section is the circle.
    expected = StandardGeometry(CoordinateSystem(), radius).distance(rays)
    hit = be.isfinite(expected)
    assert_allclose(t[hit], expected[hit], atol=1e-8)


@pytest.mark.parametrize("make", [_biconic, _toroidal])
def test_gradients_are_finite_when_a_ray_misses(set_test_backend, make):
    if be.get_backend() != "torch":
        pytest.skip("gradients need the torch backend")
    radius = be.array(10.0).requires_grad_(True)
    geometry = make(ry=10.0)
    if make is _biconic:
        geometry.Ry, geometry.cy = radius, 1.0 / radius
    else:
        geometry.R_yz, geometry.c_yz = radius, 1.0 / radius
    t = geometry.distance(_rays([3.0, 12.0]))
    assert bool(be.isnan(t[1]))
    y = be.array([3.0, 12.0])
    sag = geometry.sag(be.zeros_like(y), y)
    (t[0] + sag[0]).backward()
    assert bool(be.isfinite(radius.grad))
    assert float(radius.grad) != 0.0
