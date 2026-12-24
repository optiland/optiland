"""The chief-ray reference where the exit pupil is at, or very near, the image."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import optiland.backend as be
from optiland.materials import IdealMaterial
from optiland.optic import Optic
from optiland.psf import FFTPSF, HuygensPSF
from optiland.rays import PolarizationState
from optiland.wavefront import Wavefront
from optiland.wavefront._beam_reference import reference_for_beam
from optiland.wavefront.reference_geometry import (
    PlanarReference,
    SphericalReference,
    TelecentricSphericalReference,
)
from tests.utils import assert_allclose

WAVELENGTH = 0.55
TOO_SMALL = "reference sphere at field .* is too small for the beam"


def weak_lens(stop_to_image, clear_radius=None):
    """A weak negative lens (f = -2000 mm): a 15 mm beam that is nearly collimated.

    The stop follows the lens, so the exit pupil is ``stop_to_image`` from the image.
    """
    optic = Optic()
    optic.surfaces.add(index=0, thickness=np.inf)
    optic.surfaces.add(
        index=1,
        radius=-1000,
        thickness=2,
        material=IdealMaterial(1.5),
        aperture=None if clear_radius is None else 2 * clear_radius,
    )
    optic.surfaces.add(index=2, thickness=100 - stop_to_image)
    optic.surfaces.add(index=3, thickness=stop_to_image, is_stop=True)
    optic.surfaces.add(index=4)
    optic.set_aperture("EPD", 15)
    optic.fields.set_type("angle")
    optic.fields.add(y=0)
    optic.fields.add(y=2)
    optic.wavelengths.add(WAVELENGTH, is_primary=True)
    return optic


def wavefront_data(optic, field=(0, 0), **options):
    wavefront = Wavefront(optic, [field], [WAVELENGTH], num_rays=6, **options)
    return wavefront.get_data(field, WAVELENGTH)


@pytest.mark.parametrize("field", [(0, 0), (0, 1)])
@pytest.mark.parametrize("stop_to_image", [0, 0.001, 1, 7])
def test_sphere_smaller_than_beam_gives_the_plane(
    set_test_backend, stop_to_image, field
):
    optic = weak_lens(stop_to_image)
    with pytest.warns(UserWarning, match=TOO_SMALL) as caught:
        data = wavefront_data(optic, field)
    plane = wavefront_data(optic, field, afocal=True)

    assert caught[0].filename == __file__
    assert np.isinf(data.radius)
    assert data.reference_center is None
    for name in ("opd", "pupil_x", "pupil_y", "pupil_z", "intensity"):
        assert_allclose(getattr(data, name), getattr(plane, name))


def test_opd_does_not_depend_on_where_the_nearby_stop_is(set_test_backend):
    """The rays are the same, so the edge of the pupil has the same OPD."""
    for stop_to_image in (0, 1):
        with pytest.warns(UserWarning, match=TOO_SMALL):
            data = wavefront_data(weak_lens(stop_to_image))
        edge = np.argmax(be.to_numpy(data.pupil_x**2 + data.pupil_y**2))
        assert_allclose(data.opd[edge], -26.86, atol=0.01)


@pytest.mark.parametrize("stop_to_image", [10, 60])
def test_sphere_that_every_ray_meets_is_kept(set_test_backend, stop_to_image):
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        data = wavefront_data(weak_lens(stop_to_image))
    assert_allclose(data.radius, stop_to_image)
    distance = be.sqrt(data.pupil_x**2 + data.pupil_y**2 + (data.pupil_z - 102) ** 2)
    assert_allclose(distance, be.full_like(distance, stop_to_image), atol=1e-9)


def test_vignetted_rays_do_not_count(set_test_backend):
    """The beam is 7.5 mm in radius, but only 4 mm of it gets through the lens."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        data = wavefront_data(weak_lens(5, clear_radius=4))
    assert_allclose(data.radius, 5)
    assert np.any(be.to_numpy(data.intensity) == 0)


def test_infinite_sphere_is_never_replaced(set_test_backend):
    """The radius of the telecentric reference only places the pupil samples."""
    optic = weak_lens(1)
    chief = optic.trace_generic(0, 0, 0, 0, WAVELENGTH)
    rays = optic.trace(0, 0, WAVELENGTH, 6, "hexapolar")
    center, radius = (0.0, 0.0, 102.0), 1.0

    infinite = TelecentricSphericalReference(center, radius)
    assert reference_for_beam(infinite, chief, rays, rays.i, (0, 0)) is infinite

    sphere = SphericalReference(center, radius)
    with pytest.warns(UserWarning, match=TOO_SMALL):
        plane = reference_for_beam(sphere, chief, rays, rays.i, (0, 0))
    assert isinstance(plane, PlanarReference)


@pytest.mark.parametrize("field", [(0, 0), (0, 1)])
@pytest.mark.parametrize("polarized", [False, True])
def test_huygens_psf_says_that_it_needs_a_sphere(set_test_backend, polarized, field):
    optic = weak_lens(0)
    if polarized:
        optic.updater.set_polarization(PolarizationState(is_polarized=False))
    with (
        pytest.warns(UserWarning, match=TOO_SMALL),
        pytest.raises(ValueError, match="needs a wavefront on a reference sphere"),
    ):
        HuygensPSF(optic, field, WAVELENGTH, num_rays=16, image_size=16)


def test_fft_psf_uses_the_plane(set_test_backend):
    optic = weak_lens(1)
    with pytest.warns(UserWarning, match=TOO_SMALL):
        psf = FFTPSF(optic, (0, 0), WAVELENGTH, num_rays=32).psf
    plane = FFTPSF(optic, (0, 0), WAVELENGTH, num_rays=32, afocal=True).psf
    assert_allclose(psf, plane)
