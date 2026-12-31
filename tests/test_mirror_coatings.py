"""Mirrors reflect as the coating they were given, whatever medium they sit in."""

from __future__ import annotations

import copy

import numpy as np
import pytest

import optiland.backend as be
from optiland.coatings import FresnelCoating, ThinFilmCoating
from optiland.materials import IdealMaterial
from optiland.optic import Optic
from optiland.rays import PolarizationState

from .utils import assert_allclose

WAVELENGTH = 0.55
N_AL = 0.96 + 6.69j
N_FILM, D_FILM = 1.38, 0.0996


def _aluminium():
    return IdealMaterial(N_AL.real, N_AL.imag)


def _mirror_optic(coating, medium, angle=0.0):
    lens = Optic()
    lens.surfaces.add(index=0, thickness=np.inf, material=medium)
    lens.surfaces.add(index=1, thickness=10, material=medium)
    lens.surfaces.add(
        index=2, thickness=-10, material="mirror", is_stop=True, coating=coating
    )
    lens.surfaces.add(index=3, material=medium)
    return _finish(lens, angle)


def _finish(lens, angle=0.0):
    lens.set_aperture("EPD", 1)
    lens.fields.set_type("angle")
    lens.fields.add(y=angle)
    lens.wavelengths.add(WAVELENGTH, is_primary=True)
    lens.updater.set_polarization(PolarizationState())
    return lens


def _power(lens):
    rays = lens.trace(0, 1, WAVELENGTH, num_rays=3, distribution="hexapolar")
    return be.to_numpy(rays.i)


def _bare(n0, n2):
    return abs((n0 - n2) / (n0 + n2)) ** 2


def _one_film(n0, n1, n2, d):
    """Reflectance of one film at normal incidence, from the Airy sum."""
    r01, r12 = (n0 - n1) / (n0 + n1), (n1 - n2) / (n1 + n2)
    e = np.exp(4j * np.pi * n1 * d / WAVELENGTH)
    return abs((r01 + r12 * e) / (1 + r01 * r12 * e)) ** 2


def _protected(incident, substrate):
    return ThinFilmCoating(
        incident, substrate, [(IdealMaterial(N_FILM), D_FILM * 1000, "MgF2")]
    )


@pytest.mark.parametrize(
    ("make", "reflectance"),
    [
        (FresnelCoating, lambda n0: _bare(n0, N_AL)),
        (_protected, lambda n0: _one_film(n0, N_FILM, N_AL, D_FILM)),
    ],
    ids=["bare metal", "protected metal"],
)
class TestMetalMirror:
    def test_reflectance_is_that_of_the_metal(
        self, set_test_backend, make, reflectance
    ):
        lens = _mirror_optic(make(IdealMaterial(1.0), _aluminium()), IdealMaterial(1.0))
        assert_allclose(_power(lens), reflectance(1.0))

    def test_incident_medium_is_that_of_the_optic(
        self, set_test_backend, make, reflectance
    ):
        """Only the medium in front follows the optic, also when it changes."""
        lens = _mirror_optic(make(IdealMaterial(1.0), _aluminium()), IdealMaterial(1.5))
        assert_allclose(_power(lens), reflectance(1.5))
        for surface in lens.surfaces:
            surface.material_post = IdealMaterial(1.3)
        assert_allclose(_power(lens), reflectance(1.3))

    def test_metal_survives_copy_save_and_flip(
        self, set_test_backend, make, reflectance
    ):
        lens = _mirror_optic(make(IdealMaterial(1.0), _aluminium()), IdealMaterial(1.0))
        assert_allclose(_power(copy.deepcopy(lens)), reflectance(1.0))
        assert_allclose(_power(Optic.from_dict(lens.to_dict())), reflectance(1.0))
        lens.surfaces[2].flip()
        assert_allclose(_power(lens), reflectance(1.0))

    def test_metal_is_kept_in_a_sequence(self, set_test_backend, make, reflectance):
        """A two-mirror path meets both mirrors on their coated side."""
        air = IdealMaterial(1.0)
        lens = Optic()
        lens.surfaces.add(index=0, thickness=np.inf)
        lens.surfaces.add(
            index=1,
            thickness=-10,
            material="mirror",
            is_stop=True,
            coating=make(air, _aluminium()),
        )
        lens.surfaces.add(
            index=2, thickness=30, material="mirror", coating=make(air, _aluminium())
        )
        lens.surfaces.add(index=3)
        sequence = _finish(lens).add_sequence("nominal", steps=[0, 1, 2, 3])
        assert_allclose(_power(lens), reflectance(1.0) ** 2)
        assert_allclose(_power(sequence), reflectance(1.0) ** 2)


def test_total_internal_reflection_face_reflects_everything(set_test_backend):
    glass = IdealMaterial(1.5)
    lens = _mirror_optic(FresnelCoating(glass, IdealMaterial(1.0)), glass, angle=60.0)
    assert_allclose(_power(lens), 1.0)


def test_fresnel_keyword_mirror_has_no_boundary_after_a_medium_change(set_test_backend):
    """``coating="fresnel"`` names no substrate, so none may appear."""
    lens = _mirror_optic("fresnel", IdealMaterial(1.0))
    for surface in lens.surfaces:
        surface.material_post = IdealMaterial(1.5)
    assert_allclose(_power(lens), 0.0)


@pytest.mark.parametrize("coating_type", [FresnelCoating, ThinFilmCoating])
def test_coating_of_a_refracting_surface_follows_both_media(
    set_test_backend, coating_type
):
    air = IdealMaterial(1.0)
    lens = Optic()
    lens.surfaces.add(index=0, thickness=np.inf)
    lens.surfaces.add(
        index=1,
        thickness=5,
        material=IdealMaterial(1.5),
        is_stop=True,
        coating=coating_type(air, IdealMaterial(1.5)),
    )
    lens.surfaces.add(index=2)
    _finish(lens)
    lens.surfaces[1].material_post = IdealMaterial(1.9)
    lens.surfaces[0].material_post = IdealMaterial(1.3)
    assert_allclose(_power(lens), 1 - _bare(1.3, 1.9))


@pytest.mark.parametrize("coating_type", [FresnelCoating, ThinFilmCoating])
def test_ghost_bounces_reflect_the_far_medium(set_test_backend, coating_type):
    """Light bounced twice inside a plate has T^2 R^2, not zero, power."""
    air, glass = IdealMaterial(1.0), IdealMaterial(1.5)
    lens = Optic()
    lens.surfaces.add(index=0, thickness=np.inf)
    lens.surfaces.add(
        index=1,
        thickness=5,
        material=glass,
        is_stop=True,
        coating=coating_type(air, glass),
    )
    lens.surfaces.add(index=2, thickness=5, coating=coating_type(glass, air))
    lens.surfaces.add(index=3)
    ghost = _finish(lens).add_sequence(
        "ghost", steps=[0, 1, (2, "reflect"), (1, "reflect"), 2, 3]
    )
    assert_allclose(_power(ghost), 0.96**2 * 0.04**2, atol=1e-10)
