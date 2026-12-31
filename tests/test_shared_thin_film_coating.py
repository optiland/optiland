"""One ThinFilmCoating object may be the coating of several surfaces."""

from __future__ import annotations

import copy

import numpy as np
import pytest

import optiland.backend as be
from optiland.coatings import ThinFilmCoating
from optiland.materials import IdealMaterial
from optiland.optic import Optic
from optiland.rays import PolarizationState

from .utils import assert_allclose

WAVELENGTH = 0.55
N_FILM, D_FILM = 1.38, 0.0996
N_CROWN, N_FLINT = 1.52, 1.9


def _film_transmittance(n0, n2, d=D_FILM):
    """One lossless film at normal incidence, from the Airy sum."""
    r01, r12 = (n0 - N_FILM) / (n0 + N_FILM), (N_FILM - n2) / (N_FILM + n2)
    e = np.exp(4j * np.pi * N_FILM * d / WAVELENGTH)
    return 1 - abs((r01 + r12 * e) / (1 + r01 * r12 * e)) ** 2


def _coating():
    return ThinFilmCoating(
        IdealMaterial(1.0),
        IdealMaterial(N_CROWN),
        [(IdealMaterial(N_FILM), D_FILM * 1000, "MgF2")],
    )


def _two_plates(first, second):
    """A crown and a flint plate in air, coated on their front faces only."""
    lens = Optic()
    lens.surfaces.add(index=0, thickness=np.inf)
    lens.surfaces.add(
        index=1,
        thickness=5,
        material=IdealMaterial(N_CROWN),
        is_stop=True,
        coating=first,
    )
    lens.surfaces.add(index=2, thickness=5)
    lens.surfaces.add(
        index=3, thickness=5, material=IdealMaterial(N_FLINT), coating=second
    )
    lens.surfaces.add(index=4, thickness=5)
    lens.surfaces.add(index=5)
    lens.set_aperture("EPD", 1)
    lens.fields.set_type("angle")
    lens.fields.add(y=0)
    lens.wavelengths.add(WAVELENGTH, is_primary=True)
    lens.updater.set_polarization(PolarizationState())
    return lens


def _power(lens):
    rays = lens.trace(0, 0, WAVELENGTH, num_rays=3, distribution="hexapolar")
    return be.to_numpy(rays.i)


def _expected(d=D_FILM):
    return _film_transmittance(1.0, N_CROWN, d) * _film_transmittance(1.0, N_FLINT, d)


@pytest.mark.parametrize("shared", [True, False])
def test_each_surface_uses_its_own_substrate(set_test_backend, shared):
    first = _coating()
    lens = _two_plates(first, first if shared else _coating())
    assert_allclose(_power(lens), _expected())
    assert_allclose(_power(copy.deepcopy(lens)), _expected())
    assert_allclose(_power(Optic.from_dict(lens.to_dict())), _expected())


def test_caller_coating_keeps_its_media(set_test_backend):
    coating = _coating()
    _two_plates(coating, coating)
    for medium in (coating.material_post, coating.stack.substrate_material):
        assert medium == IdealMaterial(N_CROWN)


def test_coating_follows_a_material_change(set_test_backend):
    coating = _coating()
    lens = _two_plates(coating, coating)
    lens.surfaces[1].material_post = IdealMaterial(1.7)
    expected = _film_transmittance(1.0, 1.7) * _film_transmittance(1.0, N_FLINT)
    assert_allclose(_power(lens), expected)


def test_layer_edits_reach_every_surface(set_test_backend):
    """The design stays one design: a thickness set through the caller's object,
    or a layer added to it, changes each surface that uses it."""
    coating = _coating()
    lens = _two_plates(coating, coating)
    coating.stack.layers[0].update_thickness(0.05)
    assert_allclose(_power(lens), _expected(0.05))
    coating.stack.add_layer_nm(IdealMaterial(N_FILM), 49.6)
    assert_allclose(_power(lens), _expected())
