"""The radius of a biconic must follow Rx when the surface is flipped or scaled."""

from __future__ import annotations

import pytest

import optiland.backend as be
from optiland.coordinate_system import CoordinateSystem
from optiland.geometries import BiconicGeometry
from optiland.materials import IdealMaterial
from optiland.optic import Optic
from optiland.rays import RealRays

from .utils import assert_allclose


def _biconic(rx, ry):
    return BiconicGeometry(CoordinateSystem(), rx, ry)


def _singlet():
    lens = Optic()
    lens.surfaces.add(index=0, thickness=be.inf)
    for index, radius, thickness, material in (
        (1, -9.0, 3.0, IdealMaterial(1.7)),
        (2, -6.5, 20.0, "air"),
    ):
        lens.surfaces.add(
            index=index,
            thickness=thickness,
            surface_type="biconic",
            radius_x=radius,
            radius_y=radius,
            material=material,
            is_stop=index == 1,
        )
    lens.surfaces.add(index=3)
    lens.set_aperture(aperture_type="EPD", value=2.0)
    lens.fields.set_type("angle")
    lens.fields.add(y=0.0)
    lens.wavelengths.add(value=0.55, is_primary=True)
    return lens


def _rays(y):
    y = be.array(y)
    zero, one = be.zeros_like(y), be.ones_like(y)
    return RealRays(zero, y, zero - 15.0, zero, zero, one, one, 0.55 * one)


def test_biconic_flip_keeps_focal_length(set_test_backend):
    lens = _singlet()
    f2 = lens.paraxial.f2()
    lens.updater.flip()
    assert_allclose(lens.paraxial.f2(), f2)


def test_biconic_scale_scales_focal_length(set_test_backend):
    lens = _singlet()
    f2 = lens.paraxial.f2()
    lens.updater.scale_system(2.0)
    assert_allclose(lens.paraxial.f2(), 2.0 * f2)


@pytest.mark.parametrize(
    "change, rx, ry",
    [(lambda g: g.flip(), 9.0, 6.5), (lambda g: g.scale(2.0), -18.0, -13.0)],
)
def test_biconic_changed_equals_new(set_test_backend, change, rx, ry):
    changed, new = _biconic(-9.0, -6.5), _biconic(rx, ry)
    change(changed)
    y = [0.0, 1.0, 3.0]
    assert_allclose(changed.radius, new.radius)
    assert_allclose(changed.sag(be.array(y), 1.0), new.sag(be.array(y), 1.0))
    assert_allclose(changed.distance(_rays(y)), new.distance(_rays(y)))
