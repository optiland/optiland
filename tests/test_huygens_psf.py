from __future__ import annotations

from unittest.mock import patch

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest

import optiland.backend as be
from optiland.psf.huygens_fresnel import HuygensPSF
from optiland.psf.huygens_fresnel_strategies import NumbaSummation
from optiland.samples.objectives import CookeTriplet, DoubleGauss, ReverseTelephoto
from tests.utils import assert_allclose

matplotlib.use("Agg")  # use non-interactive backend for testing


@pytest.fixture(autouse=True)
def set_numpy_backend():
    """Ensure the numpy backend is used for all tests in this module and restore after."""
    original_backend = be.get_backend()
    be.set_backend("numpy")
    yield
    be.set_backend(original_backend)


@pytest.fixture(scope="module")
def cooke_triplet_optic():
    """Provides a CookeTriplet instance."""
    return CookeTriplet()


@pytest.fixture(scope="module")
def double_gauss_optic():
    """Provides a DoubleGauss instance."""
    return DoubleGauss()


@pytest.fixture(scope="module")
def reverse_telephoto_optic():
    """Provides a ReverseTelephoto instance."""
    return ReverseTelephoto()


class TestHuygensPSF:
    """
    Test suite for the HuygensPSF class.
    """

    # Default parameters for faster tests; can be overridden for specific tests
    WAVELENGTH_GREEN = 0.550  # microns (e.g., green light)
    NUM_RAYS_LOW = 32  # Lower number of rays for speed in most tests
    IMAGE_SIZE_LOW = 32  # Smaller image size for speed in most tests
    NUM_RAYS_HIGH = 128  # Higher number of rays for more accurate Strehl/PSF
    IMAGE_SIZE_HIGH = 128  # Larger image size for more accurate Strehl/PSF

    OPTIC_FIXTURES = [
        "cooke_triplet_optic",
        "double_gauss_optic",
        "reverse_telephoto_optic",
    ]
    FIELDS_TO_TEST = [(0, 0), (0.5, 0.0), (0.0, 0.7)]  # On-axis and off-axis

    def test_obliquity_is_unity_at_reference_sphere_center(self):
        """A wavelet normal points inward from the sphere to its image point."""
        center = (4.0, -3.0, 20.0)
        radius = 10.0
        result = NumbaSummation().compute(
            np.array([[center[0]]]),
            np.array([[center[1]]]),
            np.array([[center[2]]]),
            np.array([center[0]]),
            np.array([center[1]]),
            np.array([center[2] - radius]),
            np.ones(1),
            np.zeros(1),
            0.00055,
            radius,
            center,
        )

        assert result[0, 0] == pytest.approx(1.0 / radius**2)

    def test_summation_is_invariant_to_global_translation(self):
        """Moving the complete geometry must not change the Huygens result."""
        center = np.array([1.25, -2.5, 30.0])
        radius = 20.0
        pupil_x = np.array([-2.0, 0.5, 3.0]) + center[0]
        pupil_y = np.array([0.5, -1.0, 1.5]) + center[1]
        radial_xy_sq = (pupil_x - center[0]) ** 2 + (pupil_y - center[1]) ** 2
        pupil_z = center[2] - np.sqrt(radius**2 - radial_xy_sq)
        image_x = np.array([[center[0] - 0.01, center[0] + 0.01]])
        image_y = np.array([[center[1], center[1]]])
        image_z = np.array([[center[2], center[2]]])
        amplitude = np.array([1.0, 0.8, 0.6])
        opd = np.array([0.0, 1e-4, -2e-4])

        summation = NumbaSummation()
        reference = summation.compute(
            image_x,
            image_y,
            image_z,
            pupil_x,
            pupil_y,
            pupil_z,
            amplitude,
            opd,
            0.00055,
            radius,
            tuple(center),
        )

        translation = np.array([11.0, -7.0, 5.0])
        translated = summation.compute(
            image_x + translation[0],
            image_y + translation[1],
            image_z + translation[2],
            pupil_x + translation[0],
            pupil_y + translation[1],
            pupil_z + translation[2],
            amplitude,
            opd,
            0.00055,
            radius,
            tuple(center + translation),
        )

        np.testing.assert_allclose(translated, reference, rtol=1e-10, atol=1e-10)

    @pytest.mark.parametrize("optic_fixture_name", OPTIC_FIXTURES)
    @pytest.mark.parametrize("field", FIELDS_TO_TEST)
    def test_huygens_psf_initialization(self, optic_fixture_name, field, request):
        """
        Tests the initialization of HuygensPSF instance, checking attributes
        and that the PSF is computed.
        """
        optic = request.getfixturevalue(optic_fixture_name)
        psf_instance = HuygensPSF(
            optic=optic,
            field=field,
            wavelength=self.WAVELENGTH_GREEN,
            num_rays=self.NUM_RAYS_LOW,
            image_size=self.IMAGE_SIZE_LOW,
        )

        assert psf_instance.optic == optic
        assert [fp.coord for fp in psf_instance.fields] == [
            field
        ]  # BasePSF stores fields as a list
        assert [wp.value for wp in psf_instance.wavelengths] == [
            self.WAVELENGTH_GREEN
        ]  # BasePSF stores wavelengths as a list
        assert psf_instance.num_rays == self.NUM_RAYS_LOW
        assert psf_instance.image_size == self.IMAGE_SIZE_LOW  #

        assert psf_instance.psf is not None, "PSF should be computed on init"  #
        assert isinstance(psf_instance.psf, np.ndarray), "PSF should be a numpy array"
        assert psf_instance.psf.shape == (self.IMAGE_SIZE_LOW, self.IMAGE_SIZE_LOW)  #

        assert psf_instance.cx is not None, "Image center x (cx) not set"  #
        assert psf_instance.cy is not None, "Image center y (cy) not set"  #
        assert psf_instance.pixel_pitch is not None, "Pixel pitch not set"  #
        assert psf_instance.pixel_pitch > 0, "Pixel pitch must be positive"

    @patch("optiland.backend.get_backend", return_value="cupy")
    def test_huygens_psf_unsupported_backend_check(
        self, mock_get_backend, cooke_triplet_optic
    ):
        """
        Tests that HuygensPSF raises ValueError for an unsupported backend.
        """
        with pytest.raises(
            ValueError, match="Unsupported backend for HuygensPSF: cupy"
        ):
            HuygensPSF(
                optic=cooke_triplet_optic,
                field=(0, 0),
                wavelength=self.WAVELENGTH_GREEN,
                num_rays=self.NUM_RAYS_LOW,
                image_size=self.IMAGE_SIZE_LOW,
            )

    @pytest.mark.parametrize("optic_fixture_name", OPTIC_FIXTURES)
    def test_get_image_extent(self, optic_fixture_name, request):
        """
        Tests the _get_image_extent method's effects (cx, cy, pixel_pitch) and return
        values.
        """
        optic = request.getfixturevalue(optic_fixture_name)
        # Initialize instance (this calls _get_image_extent via _get_image_coordinates
        # via _compute_psf)
        psf_instance = HuygensPSF(
            optic=optic,
            field=(0, 0),
            wavelength=self.WAVELENGTH_GREEN,
            num_rays=self.NUM_RAYS_LOW,
            image_size=self.IMAGE_SIZE_LOW,
        )

        # Check attributes set by _get_image_extent (via constructor path)
        assert isinstance(psf_instance.cx, float)
        assert isinstance(psf_instance.cy, float)
        assert (
            isinstance(psf_instance.pixel_pitch, float) and psf_instance.pixel_pitch > 0
        )  #

        # Call directly to check return values
        xmin, xmax, ymin, ymax = psf_instance._get_image_extent()  #
        assert isinstance(xmin, float)
        assert isinstance(xmax, float)
        assert isinstance(ymin, float)
        assert isinstance(ymax, float)
        assert xmin < xmax, "xmin should be less than xmax"
        assert ymin < ymax, "ymin should be less than ymax"

    @pytest.mark.parametrize("optic_fixture_name", OPTIC_FIXTURES)
    def test_get_image_coordinates(self, optic_fixture_name, request):
        """
        Tests the _get_image_coordinates method for correct shape and type of output.
        """
        optic = request.getfixturevalue(optic_fixture_name)
        psf_instance = HuygensPSF(
            optic=optic,
            field=(0, 0),
            wavelength=self.WAVELENGTH_GREEN,
            num_rays=self.NUM_RAYS_LOW,
            image_size=self.IMAGE_SIZE_LOW,
        )
        image_x, image_y, image_z = psf_instance._get_image_coordinates()

        assert isinstance(image_x, np.ndarray)
        assert isinstance(image_y, np.ndarray)
        assert isinstance(image_z, np.ndarray)

        expected_shape = (self.IMAGE_SIZE_LOW, self.IMAGE_SIZE_LOW)
        assert image_x.shape == expected_shape, "Image_x shape mismatch"
        assert image_y.shape == expected_shape, "Image_y shape mismatch"
        assert image_z.shape == expected_shape, "Image_z shape mismatch"

    @pytest.mark.parametrize("optic_fixture_name", OPTIC_FIXTURES)
    def test_compute_psf_properties_and_normalization(
        self, optic_fixture_name, request
    ):
        """
        Tests properties of the computed PSF: non-negativity and normalization
        (peak value). Uses higher resolution for a more stable peak for
        normalization check.
        """
        optic = request.getfixturevalue(optic_fixture_name)
        field_on_axis = (0, 0)
        psf_instance = HuygensPSF(
            optic=optic,
            field=field_on_axis,  # Test normalization with on-axis field
            wavelength=self.WAVELENGTH_GREEN,
            num_rays=self.NUM_RAYS_HIGH,  # More rays for better PSF
            image_size=self.IMAGE_SIZE_HIGH,  # Larger image for better peak capture
        )
        psf = psf_instance.psf

        assert isinstance(psf, np.ndarray)
        assert psf.shape == (self.IMAGE_SIZE_HIGH, self.IMAGE_SIZE_HIGH)
        assert np.all(psf >= 0), "PSF values must be non-negative"

        # The PSF is normalized such that an ideal diffraction-limited system's
        # peak would be 100.0.
        # For real systems, the peak will be Strehl Ratio * 100.0.
        # Thus, the peak value should be <= 100.0 (allowing for small numerical margin
        # if SR > 1 due to artifacts).
        max_psf_value = np.max(psf)
        assert 0 < max_psf_value <= 100.5, (
            f"PSF peak {max_psf_value} out of expected range (0, 100.5]"
        )

        # The peak of the PSF should correspond to Strehl * 100
        # Strehl is peak of actual PSF / peak of diffraction-limited PSF.
        # Here, psf is already normalized. The value at the center (approx peak) should
        # be SR*100. This is more thoroughly checked in strehl ratio tests.

    @pytest.mark.parametrize("optic_fixture_name", OPTIC_FIXTURES)
    @pytest.mark.parametrize(
        "field, expected_strehl_min",
        [
            ((0, 0), 0.05),
            ((0.7, 0.0), 0.005),
        ],
    )
    def test_strehl_ratio_general(
        self, optic_fixture_name, field, expected_strehl_min, request
    ):
        """
        Tests the Strehl ratio calculation for various optics and fields.
        Uses higher resolution for more accurate Strehl.
        """
        # For this general test, we use a placeholder minimum.
        # The `test_strehl_ratio_specific_values` is for more precise checks.
        optic = request.getfixturevalue(optic_fixture_name)
        print(
            f"Testing Strehl for {optic.__class__.__name__} at field {field}. "
            f"Expected min: {expected_strehl_min}"
        )

        psf_instance = HuygensPSF(
            optic=optic,
            field=field,
            wavelength=self.WAVELENGTH_GREEN,
            num_rays=self.NUM_RAYS_HIGH,
            image_size=self.IMAGE_SIZE_HIGH,
        )
        sr = psf_instance.strehl_ratio()  #

        assert isinstance(sr, float), "Strehl ratio must be a float"
        assert expected_strehl_min <= sr <= 1.005, (
            f"Strehl ratio {sr:.4f} for {optic.__class__.__name__} at field {field} "
            f"out of expected range [{expected_strehl_min}, 1.005]. "
        )

        # Verify Strehl calculation from BasePSF: array peak / 100
        expected_sr_from_psf_peak = np.max(be.to_numpy(psf_instance.psf)) / 100.0
        assert np.isclose(sr, expected_sr_from_psf_peak), (
            "Strehl ratio mismatch with definition"
        )

    def test_strehl_ratio_specific_values(
        self, cooke_triplet_optic, double_gauss_optic, reverse_telephoto_optic
    ):
        EXPECTED_STREHL_VALUES = {
            "CookeTriplet": {
                (0, 0): 0.30797721174137493,
                (
                    0.7,
                    0.0,
                ): 0.023837284283406722,
            },
            "DoubleGauss": {
                (
                    0,
                    0,
                ): 0.07348338951447812,
                (
                    0.7,
                    0.0,
                ): 0.0073382783730852694,
            },
            "ReverseTelephoto": {
                (
                    0,
                    0,
                ): 0.9897438335540847,
                (
                    0.7,
                    0.0,
                ): 0.9351285415300045,
            },
        }
        # Tolerance for Strehl comparison
        strehl_tolerance = 0.001

        optics_map = {
            "CookeTriplet": cooke_triplet_optic,
            "DoubleGauss": double_gauss_optic,
            "ReverseTelephoto": reverse_telephoto_optic,
        }

        for optic_name, field_strehl_map in EXPECTED_STREHL_VALUES.items():
            optic_under_test = optics_map[optic_name]
            for field, expected_sr in field_strehl_map.items():
                print(
                    f"Testing specific Strehl for {optic_name} at {field}. "
                    f"Expected: ~{expected_sr}"
                )
                psf_instance = HuygensPSF(
                    optic=optic_under_test,
                    field=field,
                    wavelength=self.WAVELENGTH_GREEN,
                    num_rays=self.NUM_RAYS_HIGH,  # Use high resolution
                    image_size=self.IMAGE_SIZE_HIGH,
                )
                actual_sr = psf_instance.strehl_ratio()
                assert np.isclose(actual_sr, expected_sr, atol=strehl_tolerance), (
                    f"Strehl for {optic_name} at {field}: expected ~{expected_sr}, "
                    f"got {actual_sr:.4f}"
                )
                print(
                    f"  Actual Strehl for {optic_name} at {field}: {actual_sr:.4f} "
                    f"(Expected ~{expected_sr})"
                )

    @pytest.mark.parametrize("optic_fixture_name", OPTIC_FIXTURES)
    def test_get_psf_units(self, optic_fixture_name, request):
        """
        Tests the _get_psf_units method for correct calculation of physical extent.
        """
        optic = request.getfixturevalue(optic_fixture_name)
        psf_instance = HuygensPSF(
            optic=optic,
            field=(0, 0),
            wavelength=self.WAVELENGTH_GREEN,
            num_rays=self.NUM_RAYS_LOW,
            image_size=self.IMAGE_SIZE_LOW,
        )

        # Create a dummy image (e.g., a zoomed portion of PSF)
        # Its shape determines the extent to be calculated
        dummy_image_shape_x = self.IMAGE_SIZE_LOW // 2
        dummy_image_shape_y = self.IMAGE_SIZE_LOW // 2
        dummy_image_np = np.zeros((dummy_image_shape_x, dummy_image_shape_y))

        # Method under test
        x_extent_um, y_extent_um = psf_instance._get_psf_units(dummy_image_np)  #

        assert isinstance(x_extent_um.item(), (np.float64, float))
        assert isinstance(y_extent_um.item(), (np.float64, float))
        assert x_extent_um > 0, "X extent must be positive"
        assert y_extent_um > 0, "Y extent must be positive"

        # Verify calculation: num_pixels * pixel_pitch_mm * 1000 um/mm
        expected_x_extent_um = dummy_image_shape_x * psf_instance.pixel_pitch * 1e3
        expected_y_extent_um = dummy_image_shape_y * psf_instance.pixel_pitch * 1e3

        assert np.isclose(x_extent_um, expected_x_extent_um), (
            "Calculated X extent is incorrect"
        )
        assert np.isclose(y_extent_um, expected_y_extent_um), (
            "Calculated Y extent is incorrect"
        )

    @pytest.mark.parametrize("optic_fixture_name", OPTIC_FIXTURES)
    @pytest.mark.parametrize("projection", ["2d", "3d"])
    @pytest.mark.parametrize("log_scale", [True, False])
    def test_view_runs_without_error(
        self, optic_fixture_name, projection, log_scale, request
    ):
        """
        Tests that the `view` method (inherited from BasePSF) runs without raising
        errors and calls `plt.show()`.
        """
        optic = request.getfixturevalue(optic_fixture_name)
        psf_instance = HuygensPSF(
            optic=optic,
            field=(0, 0),
            wavelength=self.WAVELENGTH_GREEN,
            num_rays=self.NUM_RAYS_LOW,  # Low res for speed
            image_size=self.IMAGE_SIZE_LOW,
        )

        try:
            fig, ax = psf_instance.view(
                projection=projection, log=log_scale, num_points=32
            )  # Use fewer points for interpolation
        except Exception as e:
            pytest.fail(f"view() raised an exception: {e}")

        assert fig is not None
        assert ax is not None
        assert isinstance(fig, matplotlib.figure.Figure)
        assert isinstance(ax, matplotlib.axes.Axes)
        plt.close(fig)

    def test_view_invalid_projection(self, cooke_triplet_optic):
        """
        Tests that `view` raises ValueError for an invalid projection type.
        """
        psf_instance = HuygensPSF(
            optic=cooke_triplet_optic,
            field=(0, 0),
            wavelength=self.WAVELENGTH_GREEN,
            num_rays=self.NUM_RAYS_LOW,
            image_size=self.IMAGE_SIZE_LOW,
        )
        with pytest.raises(ValueError, match='Projection must be "2d" or "3d".'):  #
            psf_instance.view(projection="invalid_projection_type")

    @pytest.mark.parametrize(
        "projection",
        [
            "2d",
            "3d",
        ],
    )
    @patch("matplotlib.figure.Figure.text")
    def test_view_annotate_sampling(self, mock_text, projection, cooke_triplet_optic):
        psf_instance = HuygensPSF(
            optic=cooke_triplet_optic,
            field=(0, 1),
            wavelength=self.WAVELENGTH_GREEN,
            num_rays=self.NUM_RAYS_LOW,
            image_size=self.IMAGE_SIZE_LOW,
        )
        psf_instance.view(projection=projection, num_points=32)

        mock_text.assert_called_once()

        plt.close("all")

    @pytest.mark.parametrize(
        "projection",
        [
            "2d",
            "3d",
        ],
    )
    def test_view_oversampling(self, projection, cooke_triplet_optic):
        psf_instance = HuygensPSF(
            optic=cooke_triplet_optic,
            field=(0, 1),
            wavelength=self.WAVELENGTH_GREEN,
            num_rays=self.NUM_RAYS_LOW,
            image_size=self.IMAGE_SIZE_LOW,
        )

        with pytest.warns(
            UserWarning, match="The PSF view has a high oversampling factor"
        ):
            psf_instance.view(projection=projection, log=False, num_points=128)

    @pytest.mark.parametrize("optic_fixture_name", OPTIC_FIXTURES)
    def test_get_normalization_value_positive(self, optic_fixture_name, request):
        """
        Tests that _get_normalization returns a positive value.
        The exact value is complex to predict, but it must be positive.
        """
        optic = request.getfixturevalue(optic_fixture_name)
        psf_instance = HuygensPSF(
            optic=optic,
            field=(0, 0),  # Normalization is based on on-axis ideal case
            wavelength=self.WAVELENGTH_GREEN,
            num_rays=self.NUM_RAYS_LOW,
            image_size=self.IMAGE_SIZE_LOW,
        )
        # _get_normalization is called during __init__ via _compute_psf.
        # We can call it again if we want to isolate its test, or trust it was called.
        # For this test, let's retrieve it by re-calling:
        norm_factor = psf_instance._get_normalization()

        assert isinstance(norm_factor, float), "Normalization factor must be a float"
        assert norm_factor > 0, "Normalization factor must be positive"

    # The following tests address cases that are hard/impossible to trigger in
    #  HuygensPSF because self.psf is always set in __init__. They are more relevant
    # for direct BasePSF users.
    def test_view_psf_not_computed_error_case_not_directly_triggerable(
        self, cooke_triplet_optic
    ):
        """
        This RuntimeError from BasePSF is not directly triggerable in HuygensPSF
        as `psf` is computed in `__init__`. This documents the expected BasePSF
        behavior.
        """
        psf_instance = HuygensPSF(
            optic=cooke_triplet_optic,
            field=(0, 0),
            wavelength=self.WAVELENGTH_GREEN,
            num_rays=self.NUM_RAYS_LOW,
            image_size=self.IMAGE_SIZE_LOW,
        )
        # To test this, we'd have to manually set psf_instance.psf = None
        psf_instance.psf = None  # Manually override
        with pytest.raises(RuntimeError, match="PSF has not been computed."):
            psf_instance.view()
        # Restore psf for any subsequent internal state dependent tests if object is
        # reused (not typical in pytest fixtures per test)
        # psf_instance.psf = psf_instance._compute_psf()

    def test_strehl_ratio_psf_not_computed_error_case_not_directly_triggerable(
        self, cooke_triplet_optic
    ):
        """
        This RuntimeError from BasePSF is not directly triggerable in HuygensPSF.
        Documents the expected BasePSF behavior.
        """
        psf_instance = HuygensPSF(
            optic=cooke_triplet_optic,
            field=(0, 0),
            wavelength=self.WAVELENGTH_GREEN,
            num_rays=self.NUM_RAYS_LOW,
            image_size=self.IMAGE_SIZE_LOW,
        )
        psf_instance.psf = None  # Manually override
        with pytest.raises(RuntimeError, match="PSF has not been computed."):
            psf_instance.strehl_ratio()

    def test_pixel_pitch_override(self, cooke_triplet_optic):
        """
        Tests that providing a pixel_pitch in the constructor overrides the
        automatic calculation.
        """
        custom_pixel_pitch = 0.005  # 5 um in mm
        image_size = self.IMAGE_SIZE_LOW

        psf_instance = HuygensPSF(
            optic=cooke_triplet_optic,
            field=(0, 0),
            wavelength=self.WAVELENGTH_GREEN,
            num_rays=self.NUM_RAYS_LOW,
            image_size=image_size,
            pixel_pitch=custom_pixel_pitch,
        )

        # 1. Check if the instance's pixel_pitch is set correctly
        assert psf_instance.pixel_pitch == custom_pixel_pitch

        # 2. Check if the image extent is calculated based on this pixel_pitch
        # The total extent is image_size * pixel_pitch. Half-extent is half of that.
        expected_extent = 0.5 * image_size * custom_pixel_pitch
        xmin, xmax, ymin, ymax = psf_instance._get_image_extent()

        # The extent is centered around (cx, cy)
        assert np.isclose(xmax - xmin, 2 * expected_extent)
        assert np.isclose(ymax - ymin, 2 * expected_extent)


def _immersed_paraboloid(n):
    """Paraboloid fully immersed in a medium of index n: perfect on-axis focus."""
    from optiland.materials import IdealMaterial
    from optiland.optic import Optic

    optic = Optic()
    medium = IdealMaterial(n)
    optic.surfaces.add(index=0, thickness=np.inf, material=medium)
    optic.surfaces.add(
        index=1, radius=-50, conic=-1, thickness=-25, material="mirror", is_stop=True
    )
    optic.surfaces.add(index=2, material=medium)
    optic.set_aperture("EPD", 12)
    optic.fields.set_type("angle")
    optic.fields.add(y=0)
    optic.wavelengths.add(0.55, is_primary=True)
    return optic


@pytest.mark.parametrize("vectorial", [False, True])
def test_psf_scales_with_image_space_index(vectorial):
    """Immersion in index n shrinks the PSF n-fold (NA = n sin u)."""
    from optiland.psf.huygens_fresnel import ScalarHuygensPSF
    from optiland.psf.vectorial_huygens import VectorialHuygensPSF
    from optiland.rays import PolarizationState

    n = 1.5
    pitch = 0.1e-3  # mm
    psfs = []
    for index, pixel_pitch in ((1.0, pitch), (n, pitch / n)):
        optic = _immersed_paraboloid(index)
        psf_cls = ScalarHuygensPSF
        if vectorial:
            optic.updater.set_polarization(
                PolarizationState(
                    is_polarized=True, Ex=1.0, Ey=0.0, phase_x=0.0, phase_y=0.0
                )
            )
            psf_cls = VectorialHuygensPSF
        psf = psf_cls(
            optic, (0, 0), 0.55, num_rays=32, image_size=33, pixel_pitch=pixel_pitch
        )
        psfs.append(be.to_numpy(psf.psf))

    np.testing.assert_allclose(psfs[1], psfs[0], atol=0.5)


def _perfect_parabola():
    """F/10 paraboloidal mirror (f = 100 mm): perfect on-axis focus."""
    from optiland.optic import Optic

    optic = Optic()
    optic.surfaces.add(index=0, radius=be.inf, thickness=be.inf)
    optic.surfaces.add(
        index=1, radius=-200, conic=-1.0, thickness=-100, material="mirror", is_stop=True
    )
    optic.surfaces.add(index=2)
    optic.set_aperture("EPD", 10)
    optic.fields.set_type("angle")
    optic.fields.add(y=0.0)
    optic.wavelengths.add(0.55, is_primary=True)
    return optic


def _airy_best_fit_scale(psf):
    """Scale s of the analytic Airy pattern 100 * (2 J1(v) / v)^2 that best fits
    the PSF, with v = pi r / (lambda N_w s) and r measured from pixel N // 2.

    s = 1 means the PSF has the Airy size 1.22 lambda N_w at the reported pixel
    pitch (Born & Wolf, Principles of Optics, ch. 8).
    """
    from scipy.special import j1

    image = be.to_numpy(psf.psf)
    n = image.shape[0]
    pitch_um = float(be.to_numpy(psf.pixel_pitch)) * 1e3
    lambda_n = 0.55 * float(be.to_numpy(psf._get_working_FNO()))
    x = (np.arange(n) - n // 2) * pitch_um
    r = np.hypot(*np.meshgrid(x, x))
    window = r < 3 * 1.22 * lambda_n  # central lobe and first two rings

    scales = np.linspace(0.9, 1.1, 2001)
    costs = []
    for s in scales:
        v = np.maximum(np.pi * r[window] / (lambda_n * s), 1e-12)
        model = np.where(v > 1e-9, (2 * j1(v) / v) ** 2, 1.0) * 100
        costs.append(np.sum((image[window] - model) ** 2))
    return scales[int(np.argmin(costs))]


@pytest.mark.parametrize("image_size", [32, 33])
def test_perfect_mirror_peak_on_center_pixel(set_test_backend, image_size):
    """A perfect system peaks at exactly 100 (Strehl 1) on pixel N // 2."""
    psf = HuygensPSF(
        _perfect_parabola(), (0, 0), 0.55, num_rays=32, image_size=image_size
    )
    image = be.to_numpy(psf.psf)
    center = image_size // 2
    assert np.unravel_index(np.argmax(image), image.shape) == (center, center)
    assert_allclose(image[center, center], 100.0, rtol=1e-9, atol=0)
    assert_allclose(psf.strehl_ratio(), 1.0, rtol=1e-9, atol=0)


@pytest.mark.parametrize("image_size", [24, 25])
def test_perfect_mirror_matches_airy_size(set_test_backend, image_size):
    """The PSF has the Airy size 1.22 lambda N_w at the reported pixel pitch.

    The best-fit scale is 1.0032 with 64 x 64 pupil samples (1.0007 with
    128 x 128); the residual comes from the pupil sampling.
    """
    psf = HuygensPSF(
        _perfect_parabola(), (0, 0), 0.55, num_rays=64, image_size=image_size
    )
    assert abs(_airy_best_fit_scale(psf) - 1.0) < 0.006


@pytest.mark.parametrize("image_size", [8, 9])
def test_user_pixel_pitch_is_exact(set_test_backend, image_size):
    """The samples are spaced by exactly the user's pixel pitch."""
    pitch = 0.7e-3  # mm
    psf = HuygensPSF(
        _perfect_parabola(),
        (0, 0),
        0.55,
        num_rays=16,
        image_size=image_size,
        pixel_pitch=pitch,
    )
    image_x, image_y, _ = psf._get_image_coordinates()
    assert_allclose(be.diff(image_x[0, :]), pitch, rtol=1e-9, atol=0)
    assert_allclose(be.diff(image_y[:, 0]), pitch, rtol=1e-9, atol=0)
    dx, dy, _ = psf._get_pixel_pitch()
    assert_allclose(dx, pitch * 1e3, rtol=1e-12, atol=0)
    assert_allclose(dy, pitch * 1e3, rtol=1e-12, atol=0)


@pytest.mark.parametrize("image_size", [16, 17])
def test_center_pixel_on_chief_ray_off_axis(set_test_backend, image_size):
    """Pixel N // 2 is on the chief ray; the spot fits on the grid."""
    optic = CookeTriplet()
    psf = HuygensPSF(optic, (0, 1), 0.55, num_rays=16, image_size=image_size)
    image_x, image_y, _ = psf._get_image_coordinates()

    chief = optic.trace_generic(Hx=0, Hy=1, Px=0.0, Py=0.0, wavelength=0.55)
    center = image_size // 2
    assert_allclose(image_x[center, center], be.atleast_1d(chief.x)[0], atol=1e-12)
    assert_allclose(image_y[center, center], be.atleast_1d(chief.y)[0], atol=1e-12)

    # the outermost samples on the shorter side still cover the geometric spot
    rx, ry = psf._determine_image_center()
    spot_radius = be.max(be.hypot(rx - psf.cx, ry - psf.cy))
    half_span = ((image_size - 1) // 2) * psf.pixel_pitch
    assert be.to_numpy(half_span) >= be.to_numpy(spot_radius) * (1 - 1e-12)


def test_center_falls_back_to_spot_mean_without_chief_ray():
    """If the chief ray fails to trace, the grid is centred on the spot mean."""
    from types import SimpleNamespace

    optic = CookeTriplet()
    psf = HuygensPSF(optic, (0, 1), 0.55, num_rays=16, image_size=16)
    rx, ry = psf._determine_image_center()
    nan = be.array([float("nan")])
    failed = SimpleNamespace(x=nan, y=nan, z=nan, i=be.array([0.0]))
    with patch.object(optic, "trace_generic", return_value=failed):
        cx, cy = psf._chief_ray_intercept(rx, ry)
    assert_allclose(cx, be.mean(rx))
    assert_allclose(cy, be.mean(ry))


def _obscured_parabola():
    """Perfect on-axis paraboloid with a central obscuration of half the radius."""
    from optiland.optic import Optic
    from optiland.physical_apertures import RadialAperture

    optic = Optic()
    optic.surfaces.add(index=0, radius=be.inf, thickness=be.inf)
    optic.surfaces.add(index=1, thickness=0, is_stop=True)
    optic.surfaces[1].aperture = RadialAperture(r_max=5, r_min=2.5)
    optic.surfaces.add(
        index=2, radius=-200, conic=-1.0, thickness=-100, material="mirror"
    )
    optic.surfaces.add(index=3)
    optic.set_aperture("EPD", 10)
    optic.fields.set_type("angle")
    optic.fields.add(y=0.0)
    optic.wavelengths.add(0.55, is_primary=True)
    return optic


def test_obscured_perfect_mirror_has_unit_strehl(set_test_backend):
    """Blocked rays do not count in the ideal peak of the Strehl ratio."""
    from optiland.psf import FFTPSF

    huygens = HuygensPSF(_obscured_parabola(), (0, 0), 0.55, num_rays=32, image_size=33)
    fft = FFTPSF(_obscured_parabola(), (0, 0), 0.55)

    assert_allclose(huygens.strehl_ratio(), 1.0, rtol=1e-9, atol=0)
    assert_allclose(huygens.strehl_ratio(), fft.strehl_ratio(), rtol=1e-6, atol=0)


def _annular_cassegrain(dy=0.0, dz=0.0, polarization="ignore"):
    """Two-mirror telescope whose central obscuration blocks the chief ray."""
    from optiland.optic import Optic
    from optiland.physical_apertures import RadialAperture

    optic = Optic()
    optic.surfaces.add(index=0, thickness=be.inf)
    optic.surfaces.add(
        index=1, z=0.0, is_stop=True, aperture=RadialAperture(r_max=50, r_min=25)
    )
    optic.surfaces.add(index=2, z=200.0, radius=-500.0, conic=-1.0, material="mirror")
    optic.surfaces.add(
        index=3, z=30.0 + dz, y=dy, radius=-200.0, conic=-2.25, material="mirror"
    )
    optic.surfaces.add(index=4, z=430.0)
    optic.set_aperture("EPD", 100.0)
    optic.fields.set_type("angle")
    optic.fields.add(y=0)
    optic.wavelengths.add(0.55, is_primary=True)
    optic.updater.set_polarization(polarization)
    return optic


@pytest.mark.parametrize("polarized", [False, True], ids=["scalar", "vectorial"])
def test_strehl_is_normalized_where_the_ideal_wave_converges(
    set_test_backend, polarized
):
    """A decentered mirror moves the image but does not raise the Strehl ratio."""
    from optiland.psf.vectorial_huygens import VectorialHuygensPSF
    from optiland.rays import PolarizationState

    psf_class = VectorialHuygensPSF if polarized else HuygensPSF
    polarization = PolarizationState(is_polarized=False) if polarized else "ignore"

    def psf(dy):
        return psf_class(
            _annular_cassegrain(dy=dy, polarization=polarization),
            (0, 0),
            0.55,
            num_rays=32,
            image_size=33,
            pixel_pitch=1e-3,
        )

    centered, decentered = psf(0.0), psf(0.02)
    # the image moves 80 um, many Airy radii away from the image surface vertex
    assert abs(float(be.to_numpy(decentered.cy))) > 0.07
    assert_allclose(decentered.normalization, centered.normalization, rtol=1e-4)
    assert 0.9 < float(decentered.strehl_ratio() / centered.strehl_ratio()) <= 1.0


@pytest.mark.parametrize("shift", [{"dy": 0.02}, {"dz": 0.05}])
def test_grid_stays_on_a_chief_ray_behind_an_obscuration(set_test_backend, shift):
    """An obscuration blocks the light of the chief ray, not its path."""
    optic = _annular_cassegrain(**shift)
    psf = HuygensPSF(optic, (0, 0), 0.55, num_rays=16, image_size=16, pixel_pitch=1e-3)
    chief = optic.trace_generic(Hx=0, Hy=0, Px=0.0, Py=0.0, wavelength=0.55)
    assert float(be.atleast_1d(chief.i)[0]) == 0.0
    assert_allclose(psf.cx, be.atleast_1d(chief.x)[0], atol=1e-12)
    assert_allclose(psf.cy, be.atleast_1d(chief.y)[0], atol=1e-12)


def _telecentric_relay(
    shift: float = 0.0,
    telecentric: bool = True,
    defocus: float = 0.0,
    wavelengths: tuple[float, ...] = (0.55,),
    polarized: bool = False,
):
    """4f paraxial relay with the exit pupil at infinity when ``shift == 0``."""
    from optiland.optic import Optic
    from optiland.rays import PolarizationState

    optic = Optic()
    optic.surfaces.add(index=0, thickness=100.0)
    optic.surfaces.add(index=1, surface_type="paraxial", f=100.0, thickness=100.0 + shift)
    optic.surfaces.add(index=2, thickness=50.0 - shift, is_stop=True)
    optic.surfaces.add(
        index=3, surface_type="paraxial", f=50.0, thickness=50.0 + defocus
    )
    optic.surfaces.add(index=4)
    optic.set_aperture("objectNA", 0.02)
    optic.fields.set_type("object_height")
    optic.obj_space_telecentric = telecentric
    optic.fields.add(y=0.0)
    optic.fields.add(y=5.0)
    for idx, wl in enumerate(wavelengths):
        optic.wavelengths.add(wl, is_primary=(idx == 0))
    if polarized:
        optic.updater.set_polarization(
            PolarizationState(
                is_polarized=True, Ex=1, Ey=1, phase_x=0, phase_y=np.pi / 2
            )
        )
    return optic


@pytest.mark.parametrize("polarized", [False, True], ids=["scalar", "vectorial"])
def test_telecentric_huygens_psf_continuous_out_of_focus(set_test_backend, polarized):
    """HuygensPSF with exit pupil at infinity matches the finite-pupil limit."""
    near_neg = HuygensPSF(
        _telecentric_relay(-1e-6, False, 10.0, polarized=polarized),
        field=(0, 1),
        wavelength=0.55,
        num_rays=32,
        image_size=32,
    ).psf
    exact = HuygensPSF(
        _telecentric_relay(0.0, True, 10.0, polarized=polarized),
        field=(0, 1),
        wavelength=0.55,
        num_rays=32,
        image_size=32,
    ).psf
    near_pos = HuygensPSF(
        _telecentric_relay(1e-6, False, 10.0, polarized=polarized),
        field=(0, 1),
        wavelength=0.55,
        num_rays=32,
        image_size=32,
    ).psf

    assert_allclose(exact, 0.5 * (near_neg + near_pos), rtol=0, atol=2e-3)
    assert_allclose(be.max(exact), 0.5 * (be.max(near_neg) + be.max(near_pos)), rtol=1e-2)
    assert_allclose(be.sum(exact), 0.5 * (be.sum(near_neg) + be.sum(near_pos)), rtol=1e-2)

    in_focus = HuygensPSF(
        _telecentric_relay(0.0, True, 0.0, polarized=polarized),
        field=(0, 1),
        wavelength=0.55,
        num_rays=32,
        image_size=32,
    )
    assert_allclose(in_focus.strehl_ratio(), 1.0, rtol=1e-6, atol=0)


def test_telecentric_huygens_psf_polychromatic_continuous(set_test_backend):
    """Polychromatic HuygensPSF at exact telecentricity matches finite-pupil limits."""
    wls = (0.486, 0.587, 0.656)
    near_neg = HuygensPSF(
        _telecentric_relay(-1e-6, False, 10.0, wavelengths=wls),
        field=(0, 1),
        wavelength="all",
        num_rays=32,
        image_size=32,
    ).psf
    exact = HuygensPSF(
        _telecentric_relay(0.0, True, 10.0, wavelengths=wls),
        field=(0, 1),
        wavelength="all",
        num_rays=32,
        image_size=32,
    ).psf
    near_pos = HuygensPSF(
        _telecentric_relay(1e-6, False, 10.0, wavelengths=wls),
        field=(0, 1),
        wavelength="all",
        num_rays=32,
        image_size=32,
    ).psf

    assert_allclose(be.max(exact), 0.5 * (be.max(near_neg) + be.max(near_pos)), rtol=1e-2)
    assert_allclose(be.sum(exact), 0.5 * (be.sum(near_neg) + be.sum(near_pos)), rtol=1e-2)


def test_telecentric_huygens_psf_matches_fft_psf_out_of_focus(set_test_backend):
    """Defocused telecentric HuygensPSF agrees with FFTPSF on the same grid."""
    from optiland.psf import FFTPSF

    optic = _telecentric_relay(0.0, True, 10.0)
    fft = FFTPSF(optic, field=(0, 1), wavelength=0.55, num_rays=64, grid_size=256)
    pitch = float(be.to_numpy(fft._get_psf_units(fft.psf)[1])) / 256 * 1e-3
    huygens = HuygensPSF(
        optic, field=(0, 1), wavelength=0.55, num_rays=64, image_size=32, pixel_pitch=pitch
    ).psf
    expected = be.to_numpy(fft.psf)[112:144, 112:144]
    assert_allclose(huygens, expected, atol=2e-3 * expected.max(), rtol=0)


def test_strategy_without_plane_wave_sum_says_so():
    """A summation strategy that lacks the plane-wave sum names itself."""
    from optiland.psf.huygens_fresnel_strategies import HuygensFresnelSummation

    class SphereOnly(HuygensFresnelSummation):
        def compute(self, *args):
            return None

    with pytest.raises(NotImplementedError, match="SphereOnly"):
        SphereOnly().compute_plane_wave(*([None] * 5))
