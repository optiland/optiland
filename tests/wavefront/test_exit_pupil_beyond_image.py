"""The wavefront when the exit pupil lies beyond the image.

The reference sphere is crossed where the exit pupil is. A perfect thin lens gives a
check that needs no reference sphere: Fresnel diffraction from the stop straight to
the image plane, with the ray matrix ``[[A, B], [C, D]]`` between them (the Collins
integral). About the chief-ray image point, the phase over the stop is
``k * (A * r**2 / 2 - r . p) / B`` at the image offset ``p``, for every field.
"""

from __future__ import annotations

import numpy as np
import pytest

import optiland.backend as be
from optiland.distribution import create_distribution
from optiland.materials import IdealMaterial
from optiland.optic import Optic
from optiland.optimization.block import DefaultMeritBlock, direct_context
from optiland.psf import FFTPSF, HuygensPSF
from optiland.psf.huygens_fresnel_strategies import _forward_inputs
from optiland.rays import PolarizationState
from optiland.tolerancing import AsBuiltMeritBlock, Tolerancing
from optiland.wavefront import Wavefront
from tests.utils import assert_allclose

F, STOP_RADIUS, WAVELENGTH = 100.0, 4.0, 0.55
FIELDS = [(0, 0), (0, 1)]


def _optic(rows, epd, field):
    optic = Optic()
    optic.surfaces.add(index=0, thickness=np.inf)
    for index, row in enumerate(rows, 1):
        optic.surfaces.add(index=index, **row)
    optic.set_aperture("EPD", epd)
    optic.fields.set_type("angle")
    optic.fields.add(y=0)
    optic.fields.add(y=field)
    optic.wavelengths.add(WAVELENGTH, is_primary=True)
    return optic


def thin_lens(stop, defocus):
    """SYNTHETIC. The exit pupil is beyond the image if the stop is before the focus."""
    rows = [
        {"thickness": stop, "is_stop": True},
        {"surface_type": "paraxial", "f": F, "thickness": F + defocus},
        {},
    ]
    return _optic(rows, 2 * STOP_RADIUS, 3)


def singlet(image_tilt=0.0):
    """SYNTHETIC. Stop 150 mm before the lens: spherical aberration, coma, defocus."""
    rows = [
        {"thickness": 150, "is_stop": True},
        {"radius": 60, "thickness": 4, "material": IdealMaterial(1.5)},
        {"radius": -300, "thickness": 97},
        {"rx": image_tilt},
    ]
    return _optic(rows, 12, 1)


def mirror():
    """SYNTHETIC. The light travels to -z at the image."""
    rows = [
        {"thickness": 200, "is_stop": True},
        {"radius": -200, "material": "mirror", "thickness": -100.5},
        {},
    ]
    return _optic(rows, 16, 1)


def wavefront_data(optic, field, **options):
    return Wavefront(optic, [field], [WAVELENGTH], **options).get_data(
        field, WAVELENGTH
    )


def ray_matrix(stop, defocus):
    image = F + defocus
    return 1 - image / F, stop + image - stop * image / F


@pytest.mark.parametrize("field", FIELDS)
@pytest.mark.parametrize("defocus", [1, 10])
@pytest.mark.parametrize("stop", [50, 200])
def test_opd_matches_diffraction_from_the_stop(set_test_backend, stop, defocus, field):
    data = wavefront_data(thin_lens(stop, defocus), field)
    A, B = ray_matrix(stop, defocus)
    edge = abs(A * STOP_RADIUS**2 / (2 * B)) / (WAVELENGTH * 1e-3)
    # The rest is the difference between a parabola and a sphere.
    assert_allclose(be.max(be.abs(data.opd)), edge, rtol=5e-3)


@pytest.mark.parametrize("field", FIELDS)
@pytest.mark.parametrize("psf", [FFTPSF, HuygensPSF])
def test_psf_matches_diffraction_from_the_stop(set_test_backend, psf, field):
    """At this defocus the centre is almost dark."""
    size = {"grid_size": 256}
    if psf is HuygensPSF:
        size = {"image_size": 4, "pixel_pitch": 0.001}
    result = psf(thin_lens(200, 2), field, WAVELENGTH, num_rays=128, **size).psf
    half = result.shape[0] // 2
    # By hand 0.011 %. With the crossing before the image it is 0.29 %.
    assert be.to_numpy(result)[half, half] < 0.05


@pytest.mark.parametrize("field", FIELDS)
@pytest.mark.parametrize("lens", [singlet, mirror])
def test_huygens_psf_matches_fft_psf(set_test_backend, lens, field):
    optic = lens()
    fft = FFTPSF(optic, field, WAVELENGTH, num_rays=64, grid_size=512)
    pitch = fft._get_psf_units(fft.psf)[1] / 512 * 1e-3
    huygens = HuygensPSF(
        optic, field, WAVELENGTH, num_rays=64, image_size=32, pixel_pitch=pitch
    ).psf
    expected = be.to_numpy(fft.psf)[240:272, 240:272]
    # Off axis, the FFT places its samples only to first order in the pupil.
    assert_allclose(huygens, expected, atol=0.04 * expected.max(), rtol=0)


def test_vectorial_psf_matches_scalar_psf(set_test_backend):
    options = dict(num_rays=32, image_size=16, pixel_pitch=0.002)
    scalar = HuygensPSF(singlet(), (0, 1), WAVELENGTH, **options).psf
    optic = singlet()
    # Circular light gives the sum complex amplitudes.
    optic.updater.set_polarization(
        PolarizationState(is_polarized=True, Ex=1, Ey=1, phase_x=0, phase_y=np.pi / 2)
    )
    vectorial = HuygensPSF(optic, (0, 1), WAVELENGTH, **options).psf
    assert_allclose(vectorial, scalar, atol=0.01 * float(be.max(scalar)), rtol=0)


def test_phase_of_the_amplitude_acts_like_the_opd(set_test_backend):
    """The field of polarized light holds a part of the phase in its amplitude."""
    psf = HuygensPSF(singlet(), (0, 1), WAVELENGTH, num_rays=32, image_size=16)
    data = psf.get_data((0, 1), WAVELENGTH)
    amplitude = be.sqrt(data.intensity)
    wave = WAVELENGTH * 1e-3
    field = amplitude * be.exp(-2j * be.pi * data.opd)
    in_opd, in_field = (
        psf._summation_strategy.compute(
            *psf._get_image_coordinates(),
            data.pupil_x,
            data.pupil_y,
            data.pupil_z,
            *_forward_inputs(data, *inputs),
            wave,
            data.radius,
            data.reference_center,
        )
        for inputs in ((amplitude, data.opd * wave), (field, 0 * data.opd))
    )
    assert_allclose(in_field, in_opd, rtol=1e-6)


@pytest.mark.parametrize("field", FIELDS)
@pytest.mark.parametrize("lens", [singlet, mirror, lambda: singlet(image_tilt=0.3)])
def test_samples_lie_on_the_side_of_the_exit_pupil(set_test_backend, lens, field):
    optic = lens()
    data = wavefront_data(optic, field)
    pupil = [be.to_numpy(be.ravel(p))[0] for p in optic.paraxial.exit_pupil_point_gcs()]
    samples = [be.to_numpy(p) for p in (data.pupil_x, data.pupil_y, data.pupil_z)]
    offsets = np.stack(samples, axis=1) - data.reference_center
    assert np.all(offsets @ (pupil - np.array(data.reference_center)) > 0)
    assert data.radius > 0
    assert_allclose(np.linalg.norm(offsets, axis=1), data.radius)


def test_wavefront_is_smooth_through_the_telecentric_case(set_test_backend):
    """On the axis the rays do not depend on the stop position, so equal steps of the
    pupil curvature must give equal steps of the wavefront."""
    before, telecentric, beyond = (
        be.max(be.abs(wavefront_data(thin_lens(stop, 5), (0, 0)).opd))
        for stop in (90, 100, 110)
    )
    assert telecentric > before
    assert_allclose(beyond - telecentric, telecentric - before, rtol=0.02)


def test_pupil_just_beyond_the_image_gives_the_plane(set_test_backend):
    # The pupil is 0.05 mm beyond the image, where the beam is 0.4 mm wide.
    optic = thin_lens(2100, 4.95)
    with pytest.warns(UserWarning, match="too small for the beam"):
        data = wavefront_data(optic, (0, 0))
    assert np.isinf(data.radius)
    plane = wavefront_data(optic, (0, 0), afocal=True)
    assert_allclose(data.opd, plane.opd)


def as_built(optic):
    tolerancing = Tolerancing(optic)
    tolerancing.add_tolerance("thickness", 0.01, surface_number=2)
    return AsBuiltMeritBlock(tolerancing, fields="all", rings=3, arms=6)


def default_merit(reference):
    return lambda optic: DefaultMeritBlock(optic, "wavefront", reference=reference)


def rows_of(block):
    return block.residuals(direct_context([block]))


@pytest.mark.parametrize("lens", [singlet, mirror])
def test_default_merit_uses_the_side_of_the_wavefront(set_test_backend, lens):
    block = default_merit("chief")(lens())
    pupil = create_distribution("gaussian_quad")
    pupil.generate_points(3, 6)
    expected = [
        be.sqrt(pupil.weights) * wavefront_data(lens(), field, distribution=pupil).opd
        for field in FIELDS
    ]
    assert_allclose(rows_of(block), be.concatenate(expected), atol=1e-7)


def test_as_built_merit_uses_the_side_of_the_default_merit(set_test_backend):
    """Its rows are those of the default merit, without piston and tilt."""
    optic = singlet()
    rows = be.to_numpy(rows_of(as_built(optic)))[:36].reshape(2, 18)
    default = default_merit("centroid")(optic)
    expected = be.to_numpy(rows_of(default)).reshape(2, 18)
    root = np.sqrt(be.to_numpy(default._quadrature))
    context = direct_context([default])
    for row, reference, request in zip(
        rows, expected, default.trace_requests(), strict=True
    ):
        tilts = [be.to_numpy(context.read(request, a))[:18] for a in ("L", "M")]
        basis = root[:, None] * np.stack([np.ones(18), *tilts], axis=1)
        fit = basis @ np.linalg.lstsq(basis, reference, rcond=None)[0]
        assert_allclose(row, reference - fit, atol=2e-6)


@pytest.mark.parametrize(
    "values",
    [
        lambda optic: wavefront_data(optic, (0, 1)).opd,
        lambda optic: rows_of(default_merit("chief")(optic)),
        lambda optic: rows_of(default_merit("centroid")(optic)),
        lambda optic: rows_of(as_built(optic)),
    ],
    ids=["wavefront", "default_chief", "default_centroid", "as_built"],
)
def test_gradient_matches_differences(set_test_backend, values):
    """Derivative of the mean square with respect to the image distance."""
    if be.get_backend() != "torch":
        pytest.skip("needs autograd")

    def merit(shift):
        optic = singlet()
        image = optic.surfaces[-1].geometry.cs
        image.z = image.z + shift
        return be.sum(values(optic) ** 2)

    shift = be.array(0.0).detach().clone().requires_grad_(True)
    merit(shift).backward()
    step = 1e-4
    difference = merit(be.array(step)) - merit(be.array(-step))
    assert_allclose(shift.grad, difference / (2 * step), rtol=1e-6)
