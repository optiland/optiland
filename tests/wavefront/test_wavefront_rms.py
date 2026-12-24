"""The RMS wavefront error: one definition, correct weights, valid gradients."""

from __future__ import annotations

import math

import numpy as np
import pytest

import optiland.backend as be
from optiland.analysis import RmsWavefrontErrorVsField
from optiland.distribution import create_distribution
from optiland.optimization.operand import ImageQualityOperand
from optiland.physical_apertures import RadialAperture
from optiland.samples.objectives import CookeTriplet, DoubleGauss
from optiland.wavefront import OPD, WavefrontData
from optiland.wavefront._rms import weighted_rms
from tests.utils import assert_allclose
from tests.validation.systems import parabola

WAVELENGTH = 0.55
FIELDS = [(0, 0), (0, 1)]


def _vignetted_triplet():
    lens = CookeTriplet()
    lens.surfaces[1].aperture = RadialAperture(r_max=6.0)
    return lens


@pytest.mark.parametrize("field", FIELDS)
@pytest.mark.parametrize("lens_type", [CookeTriplet, DoubleGauss])
def test_default_sampling_is_within_one_percent(set_test_backend, lens_type, field):
    lens = lens_type()
    converged = ImageQualityOperand.rms_wavefront(lens, *field, 24, WAVELENGTH)
    assert_allclose(OPD(lens, field, WAVELENGTH).rms(), converged, rtol=0.01, atol=0)


@pytest.mark.parametrize("distribution", ["hexapolar", "gaussian_quad", "uniform"])
@pytest.mark.parametrize("make_lens", [CookeTriplet, _vignetted_triplet])
def test_every_entry_point_gives_the_same_value(
    set_test_backend, make_lens, distribution
):
    lens = make_lens()
    sampling = {"num_rays": 6, "distribution": distribution}
    curve = RmsWavefrontErrorVsField(
        lens, num_fields=2, wavelengths=[WAVELENGTH], **sampling
    )
    for k, field in enumerate(FIELDS):
        rms = OPD(lens, field, WAVELENGTH, **sampling).rms()
        operand = ImageQualityOperand.rms_wavefront(
            lens, *field, wavelength=WAVELENGTH, **sampling
        )
        assert_allclose(rms, operand, rtol=1e-12, atol=0)
        assert_allclose(curve._wavefront_error[k, 0], rms, rtol=1e-12, atol=0)


def test_defocus_matches_the_closed_form(set_test_backend):
    """The RMS of pure defocus is the peak-to-valley value over 2 sqrt(3)."""
    opd = OPD(parabola(defocus=0.1), (0, 0), WAVELENGTH)
    samples = be.to_numpy(opd.get_data((0, 0), WAVELENGTH).opd)
    assert_allclose(opd.rms(), np.ptp(samples) / (2 * math.sqrt(3)), rtol=2e-3, atol=0)


def test_piston_does_not_count(set_test_backend):
    opd = OPD(CookeTriplet(), (0, 1), WAVELENGTH)
    before = be.to_numpy(opd.rms())
    data = opd.get_data((0, 1), WAVELENGTH)
    data.opd = data.opd + 3.7
    assert_allclose(opd.rms(), before, rtol=1e-12, atol=0)


def test_vignetted_rays_do_not_count(set_test_backend):
    opd = OPD(_vignetted_triplet(), (0, 1), WAVELENGTH)
    data = opd.get_data((0, 1), WAVELENGTH)
    clipped = be.to_numpy(data.intensity) == 0
    assert 0 < clipped.sum() < clipped.size
    before = be.to_numpy(opd.rms())
    assert np.isfinite(before)
    data.opd = be.where(data.intensity > 0, data.opd, be.full_like(data.opd, 1e3))
    assert_allclose(opd.rms(), before, rtol=1e-12, atol=0)


def _samples(lost_value: float, intensity: float = 1.0):
    """Coma and defocus on 4 rings; the last ray is lost."""
    pupil = create_distribution("hexapolar")
    pupil.generate_points(4)
    x, y = be.to_numpy(pupil.x), be.to_numpy(pupil.y)
    opd = (x**2 + y**2) * (1 + y)
    power = np.full_like(x, intensity)
    for values in (x, y, opd):
        values[-1] = lost_value
    power[-1] = 0.0
    arrays = [be.array(v) for v in (x, y, np.zeros_like(x), opd, power)]
    return WavefrontData(*arrays, radius=100.0), pupil


@pytest.mark.parametrize("remove_tilt", [False, True])
def test_nan_in_a_lost_ray(set_test_backend, remove_tilt):
    expected = weighted_rms(*_samples(0.0), remove_tilt)
    data, pupil = _samples(math.nan)
    if be.get_backend() == "torch":
        data.opd = data.opd.detach().clone().requires_grad_(True)
    rms = weighted_rms(data, pupil, remove_tilt)
    assert_allclose(rms, expected, rtol=1e-12, atol=0)
    if be.get_backend() == "torch":
        rms.backward()
        gradient = be.to_numpy(data.opd.grad)
        assert np.isfinite(gradient).all()
        assert gradient[-1] == 0


def test_no_valid_ray(set_test_backend):
    opd = OPD(CookeTriplet(), (0, 0), WAVELENGTH, num_rays=3)
    data = opd.get_data((0, 0), WAVELENGTH)
    data.intensity = be.zeros_like(data.intensity)
    with pytest.raises(ValueError, match="No valid rays"):
        opd.rms()


@pytest.mark.parametrize("make_lens", [CookeTriplet, _vignetted_triplet])
def test_gradient_agrees_with_finite_differences(set_test_backend, make_lens):
    if be.get_backend() != "torch":
        pytest.skip("autograd needs the torch backend")
    import torch

    def rms(radius):
        lens = make_lens()
        lens.surfaces[1].geometry.radius = radius
        return OPD(lens, (0, 1), WAVELENGTH, num_rays=6).rms()

    r0, step = float(CookeTriplet().surfaces[1].geometry.radius), 1e-4
    radius = torch.tensor(r0, dtype=torch.float64, requires_grad=True)
    gradient = torch.autograd.grad(rms(radius), radius)[0]
    with torch.no_grad():
        upper, lower = (
            rms(torch.tensor(r0 + s, dtype=torch.float64)) for s in (step, -step)
        )
    assert_allclose(gradient, (upper - lower) / (2 * step), rtol=1e-5, atol=0)
