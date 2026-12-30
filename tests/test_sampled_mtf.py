"""Unit tests for the SampledMTF class."""

from __future__ import annotations

import math

import numpy as np
import pytest

import optiland.backend as be
from optiland.materials import IdealMaterial
from optiland.mtf import FFTMTF, SampledMTF
from optiland.optic import Optic
from optiland.optimization.operand import ImageQualityOperand
from optiland.physical_apertures import RadialAperture
from optiland.samples.objectives import CookeTriplet
from tests.utils import assert_allclose


class TestSampledMTF:
    """Tests for the SampledMTF class."""

    def test_sampled_mtf_instantiation(self, set_test_backend):
        """Test that SampledMTF can be instantiated without errors."""
        optic = CookeTriplet()

        # On-axis field, primary wavelength from optic
        field = (0, 0)
        wavelength = optic.primary_wavelength

        sampled_mtf_instance = SampledMTF(
            optic=optic,
            field=field,
            wavelength=wavelength,
            num_rays=32,
            distribution="uniform",
            zernike_terms=37,
            zernike_type="fringe",
        )
        assert sampled_mtf_instance is not None
        assert sampled_mtf_instance.optic == optic
        assert sampled_mtf_instance.field == field
        assert sampled_mtf_instance.wavelength == wavelength
        assert sampled_mtf_instance.num_rays == 32

    def test_mtf_at_zero_frequency(self, set_test_backend):
        """Test that MTF at zero frequency is 1.0."""
        optic = CookeTriplet()
        field = optic.fields.get_field_coords()[0]

        sampled_mtf_instance = SampledMTF(
            optic=optic,
            field=field,
            wavelength=0.55,
        )

        frequencies = [(0.0, 0.0)]
        mtf_values = sampled_mtf_instance.calculate_mtf(frequencies)

        assert len(mtf_values) == 1
        assert_allclose(mtf_values[0], 1.0)

    def test_triplet_system_behavior(self, set_test_backend):
        """Test MTF properties for a well-behaved system."""
        optic = CookeTriplet()
        field = (0, 0)

        sampled_mtf_instance = SampledMTF(
            optic=optic, field=field, wavelength=0.55, num_rays=32, zernike_terms=37
        )

        freqs = [(30.0, 0.0), (0.0, 30.0), (20.0, 20.0)]
        mtf_values = sampled_mtf_instance.calculate_mtf(frequencies=freqs)

        assert len(mtf_values) == len(freqs)
        assert_allclose(mtf_values, [0.77603492, 0.77603492, 0.79473325])

    def test_defocused_system_behavior(self, set_test_backend):
        """Test that defocus lowers the MTF compared to a focused system."""
        optic = CookeTriplet()
        field = (0, 1)

        # Defocus
        optic.image_surface.geometry.cs.z = optic.image_surface.geometry.cs.z + 0.5

        sampled_mtf_focused = SampledMTF(
            optic=optic,
            field=field,
            wavelength=0.6,
            num_rays=32,
        )

        freq = (25.0, 0.0)  # A single non-zero frequency
        mtf_values = sampled_mtf_focused.calculate_mtf(frequencies=[freq])
        assert_allclose(mtf_values, 0.02517194)

    def test_calculate_mtf_multiple_calls(self, set_test_backend):
        """Test consistency of calculate_mtf with multiple calls."""
        optic = CookeTriplet()
        field = (0.5, 0.5)

        sampled_mtf_instance = SampledMTF(
            optic=optic,
            field=field,
            wavelength=0.6,
        )

        freq1 = (5.0, 0.0)
        freq2 = (10.0, 0.0)

        mtf_val1_list = sampled_mtf_instance.calculate_mtf(frequencies=[freq1])
        mtf_val2_list = sampled_mtf_instance.calculate_mtf(frequencies=[freq2])

        mtf_vals_combined_list = sampled_mtf_instance.calculate_mtf(
            frequencies=[freq1, freq2]
        )

        assert_allclose(mtf_val1_list + mtf_val2_list, mtf_vals_combined_list)

    def test_zero_xpd_handling(self, set_test_backend):
        """Test MTF calculation when Exit Pupil Diameter (XPD) is zero."""
        optic = CookeTriplet()
        field = (0, 0)

        sampled_mtf_instance = SampledMTF(
            optic=optic,
            field=field,
            wavelength=0.56,
        )

        sampled_mtf_instance.xpd = 0.0

        frequencies = [(0.0, 0.0), (10.0, 0.0), (0.0, 10.0), (5.0, 5.0)]
        expected_mtfs = [1.0, 0.0, 0.0, 0.0]

        mtf_values = sampled_mtf_instance.calculate_mtf(frequencies=frequencies)

        assert_allclose(mtf_values, expected_mtfs)


def fft_mtf(optic, field, frequency):
    """(tangential, sagittal) FFT MTF at one frequency, on converged sampling."""
    fft = FFTMTF(optic, fields=[field], wavelength=0.55, num_rays=256, grid_size=1024)
    return [
        np.interp(frequency, be.to_numpy(freq[0]), be.to_numpy(mtf))
        for freq, mtf in zip((fft.freq_tang, fft.freq_sag), fft.mtf[0], strict=True)
    ]


def sampled_mtf(optic, field, frequency):
    """(tangential, sagittal) sampled MTF at one frequency."""
    mtf = SampledMTF(optic, field, 0.55)
    values = mtf.calculate_mtf([(0.0, frequency), (frequency, 0.0)])
    return [float(be.to_numpy(value)) for value in values]


class TestSampledMTFPupilShift:
    """The pupil shift of a frequency follows each field and pupil axis."""

    @pytest.mark.parametrize("frequency", [20.0, 50.0])
    @pytest.mark.parametrize("Hy", [0.0, 0.7, 1.0])
    def test_matches_fft_mtf(self, set_test_backend, Hy, frequency):
        optic = CookeTriplet()
        assert_allclose(
            sampled_mtf(optic, (0.0, Hy), frequency),
            fft_mtf(optic, (0.0, Hy), frequency),
            atol=5e-3,
        )

    @pytest.mark.parametrize("frequency", [20.0, 50.0])
    def test_field_in_x_swaps_the_axes(self, set_test_backend, frequency):
        optic = CookeTriplet()
        in_x = sampled_mtf(optic, (1.0, 0.0), frequency)
        assert_allclose(in_x, sampled_mtf(optic, (0.0, 1.0), frequency)[::-1])
        assert_allclose(in_x, fft_mtf(optic, (1.0, 0.0), frequency), atol=5e-3)

    @pytest.mark.parametrize(
        ("frequency", "expected"), [(20.0, 0.868996), (50.0, 0.526514)]
    )
    def test_on_axis_values(self, set_test_backend, frequency, expected):
        values = sampled_mtf(CookeTriplet(), (0.0, 0.0), frequency)
        assert_allclose(values, [expected, expected], atol=1e-3)

    def test_finite_object(self, set_test_backend):
        optic = CookeTriplet()
        optic.updater.set_thickness(2000.0, 0)
        assert_allclose(
            sampled_mtf(optic, (0.0, 1.0), 10.0),
            fft_mtf(optic, (0.0, 1.0), 10.0),
            atol=5e-3,
        )

    def test_image_inside_glass(self, set_test_backend):
        # An ellipsoid with eccentricity 1 / n focuses a collimated beam
        # without aberration inside the glass. The cutoff is 2 NA / wavelength,
        # with NA = n sin(theta).
        n, distance, epd = 1.5, 100.0, 10.0
        glass = IdealMaterial(n)
        optic = Optic()
        optic.surfaces.add(index=0, radius=be.inf, thickness=be.inf)
        optic.surfaces.add(
            index=1,
            radius=distance * (n - 1) / n,
            conic=-1 / n**2,
            thickness=distance,
            material=glass,
            is_stop=True,
        )
        optic.surfaces.add(index=2, material=glass)
        optic.set_aperture(aperture_type="EPD", value=epd)
        optic.fields.set_type(field_type="angle")
        optic.fields.add(y=0)
        optic.wavelengths.add(value=0.55, is_primary=True)

        sag = (epd / 2) ** 2 / (2 * distance * (n - 1) / n)
        sine = (epd / 2) / math.hypot(epd / 2, distance - sag)
        cutoff = 2 * n * sine / 0.55e-3
        phi = math.acos(0.5)
        expected = 2.0 / math.pi * (phi - math.cos(phi) * math.sin(phi))
        assert_allclose(
            sampled_mtf(optic, (0.0, 0.0), 0.5 * cutoff),
            [expected, expected],
            atol=5e-3,
        )

    def test_clipped_edge_ray_falls_back_with_a_warning(self, set_test_backend):
        # The aperture clips only the outermost rays of the full field, so the
        # MTF must stay close to that of the open lens.
        def singlet(aperture):
            optic = Optic()
            optic.surfaces.add(index=0, radius=be.inf, thickness=be.inf)
            optic.surfaces.add(
                index=1, radius=102.4, thickness=3.58, material="N-BK7", is_stop=True
            )
            optic.surfaces.add(
                index=2, radius=-102.4, thickness=98.806, aperture=aperture
            )
            optic.surfaces.add(index=3)
            optic.set_aperture(aperture_type="EPD", value=10.0)
            optic.fields.set_type(field_type="angle")
            optic.fields.add(y=0)
            optic.fields.add(y=10)
            optic.wavelengths.add(value=0.55, is_primary=True)
            return optic

        reference = sampled_mtf(singlet(None), (0.0, 1.0), 3.0)
        clipping = singlet(RadialAperture(r_max=5.0, r_min=0.0))
        with pytest.warns(UserWarning, match="^PSF/MTF tangential frequency axis"):
            values = sampled_mtf(clipping, (0.0, 1.0), 3.0)
        assert_allclose(values, reference, atol=5e-3)

    def test_telecentric_image_space(self, set_test_backend):
        # A paraboloid with the stop at its focus has its exit pupil at
        # infinity, and is aberration-free on axis.
        focal_length, diameter = 100.0, 10.0
        optic = Optic()
        optic.surfaces.add(index=0, radius=be.inf, thickness=be.inf)
        optic.surfaces.add(index=1, thickness=focal_length, is_stop=True)
        optic.surfaces.add(
            index=2,
            radius=-2 * focal_length,
            conic=-1.0,
            thickness=-focal_length,
            material="mirror",
        )
        optic.surfaces.add(index=3)
        optic.set_aperture(aperture_type="EPD", value=diameter)
        optic.fields.set_type(field_type="angle")
        optic.fields.add(y=0)
        optic.wavelengths.add(value=0.55, is_primary=True)

        cutoff = diameter / (0.55e-3 * focal_length)
        phi = math.acos(0.5)
        expected = 2.0 / math.pi * (phi - math.cos(phi) * math.sin(phi))
        assert_allclose(
            sampled_mtf(optic, (0.0, 0.0), 0.5 * cutoff),
            [expected, expected],
            atol=5e-3,
        )


@pytest.mark.skipif(
    "torch" not in be.list_available_backends(), reason="Requires the Torch backend"
)
@pytest.mark.parametrize("set_test_backend", ["torch"], indirect=True)
@pytest.mark.parametrize("azimuth", ["tangential", "sagittal"])
def test_off_axis_operand_gradient(set_test_backend, azimuth):
    import torch

    def evaluate(radius):
        optic = CookeTriplet()
        optic.surfaces[1].geometry.radius = radius
        return ImageQualityOperand.mtf(
            optic, 0.0, 1.0, 0.55, 20.0, azimuth, num_rays=32
        )

    radius0 = float(CookeTriplet().surfaces[1].geometry.radius)
    radius = torch.tensor(radius0, dtype=torch.float64, requires_grad=True)
    (gradient,) = torch.autograd.grad(evaluate(radius), radius)
    assert bool(torch.isfinite(gradient))

    step = 1e-5
    with torch.no_grad():
        upper = evaluate(torch.tensor(radius0 + step, dtype=torch.float64))
        lower = evaluate(torch.tensor(radius0 - step, dtype=torch.float64))
    assert_allclose(gradient, (upper - lower) / (2 * step), rtol=1e-4)
