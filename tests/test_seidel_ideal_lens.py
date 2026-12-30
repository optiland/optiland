"""Seidel coefficients of a system with an ideal lens (a ``paraxial`` surface).

An ideal lens has no aberrations, so S1 to S5 are 0 at it. Before the fix S5 was not
0 at any ideal lens away from the stop, and S3 was not 0 either with another index
behind the lens or with a reflective lens.
"""

from __future__ import annotations

import numpy as np
import pytest

import optiland.backend as be
from optiland.materials import IdealMaterial
from optiland.optic import Optic

from .utils import assert_allclose

FIELD_DEG = 8.0
WAVELENGTH_UM = 0.55


def _finish(optic: Optic) -> Optic:
    optic.set_aperture("EPD", 8.0)
    optic.fields.set_type("angle")
    optic.fields.add(y=0.0)
    optic.fields.add(y=FIELD_DEG)
    optic.wavelengths.add(WAVELENGTH_UM, is_primary=True)
    return optic


def _ideal_lens(
    index_before: float = 1.0, index_behind: float = 1.0, is_reflective: bool = False
) -> Optic:
    """An ideal lens 30 mm behind its stop that focuses a collimated beam."""
    f = -80.0 if is_reflective else 80.0  # a mirror focuses with f < 0
    before = IdealMaterial(index_before)
    behind = "mirror" if is_reflective else IdealMaterial(index_behind)
    optic = Optic()
    optic.surfaces.add(index=0, thickness=np.inf, material=before)
    optic.surfaces.add(index=1, thickness=30.0, is_stop=True, material=before)
    optic.surfaces.add(
        index=2,
        surface_type="paraxial",
        f=f,
        thickness=f * index_behind,
        material=behind,
        is_reflective=is_reflective,
    )
    optic.surfaces.add(index=3)
    return _finish(optic)


def _ideal_lens_and_singlet(index_before: float = 1.0) -> Optic:
    before = IdealMaterial(index_before)
    optic = Optic()
    optic.surfaces.add(index=0, thickness=np.inf, material=before)
    optic.surfaces.add(index=1, thickness=30.0, is_stop=True, material=before)
    optic.surfaces.add(index=2, surface_type="paraxial", f=80.0, thickness=5.0)
    optic.surfaces.add(
        index=3, radius=60.0, thickness=4.0, material=IdealMaterial(1.5168)
    )
    optic.surfaces.add(index=4, radius=-200.0, thickness=30.0)
    optic.surfaces.add(index=5)
    _finish(optic)
    optic.updater.image_solve()
    return optic


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"index_behind": 1.33},
        {"index_before": 1.33},
        {"is_reflective": True},
    ],
    ids=["air", "water_behind", "water_before", "reflective"],
)
def test_an_ideal_lens_has_no_seidel_aberrations(set_test_backend, options):
    seidels = _ideal_lens(**options).aberrations.seidels()
    assert_allclose(seidels, np.zeros((5, 1)), rtol=0, atol=1e-12)


def test_on_axis_only(set_test_backend):
    """With only an axial field the spherical term has its own formula."""
    optic = Optic()
    optic.surfaces.add(index=0, thickness=160.0)
    optic.surfaces.add(
        index=1,
        surface_type="paraxial",
        f=80.0,
        thickness=160.0 * 1.33,
        material=IdealMaterial(1.33),
        is_stop=True,
    )
    optic.surfaces.add(index=2)
    optic.set_aperture("EPD", 8.0)
    optic.fields.set_type("angle")
    optic.fields.add(y=0.0)
    optic.wavelengths.add(WAVELENGTH_UM, is_primary=True)
    assert_allclose(optic.aberrations.TSC(), 0.0, rtol=0, atol=1e-12)


@pytest.mark.parametrize("index_before", [1.0, 1.33])
def test_the_distortion_of_a_system_is_that_of_the_real_rays(
    set_test_backend, index_before
):
    """S5 / (2 H) is the third-order distortion, H the invariant."""
    optic = _ideal_lens_and_singlet(index_before)
    s5 = be.to_numpy(optic.aberrations.seidels()).ravel()[4]
    invariant = be.to_numpy(optic.paraxial.invariant()).ravel()[0]

    def height_per_tangent(relative_field: float) -> float:
        rays = optic.trace_generic(0.0, relative_field, 0.0, 0.0, WAVELENGTH_UM)
        tangent = np.tan(np.radians(relative_field * FIELD_DEG))
        return be.to_numpy(rays.y).ravel()[0] / tangent

    # At a small field the distortion is third order: scale it to the full field.
    small = 0.1
    scale = (np.tan(np.radians(FIELD_DEG)) / np.tan(np.radians(small * FIELD_DEG))) ** 2
    distortion = (height_per_tangent(small) / height_per_tangent(1e-3) - 1) * scale
    assert abs(distortion) > 1e-3
    assert_allclose(-s5 / (2 * invariant), distortion, rtol=1e-3)


def test_the_other_surfaces_keep_their_terms(set_test_backend):
    per_surface = be.to_numpy(
        _ideal_lens_and_singlet().aberrations.seidels_per_surface()
    )
    assert_allclose(per_surface[:, 1], np.zeros(5), rtol=0, atol=1e-12)
    assert np.all(np.abs(per_surface[:, 2:]) > 0)
