from __future__ import annotations

from unittest.mock import patch

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d import Axes3D

import optiland.backend as be
from optiland import distribution
from optiland.materials import IdealMaterial, Material
from optiland.optic import Optic
from optiland.physical_apertures import RadialAperture
from optiland.samples.eyepieces import EyepieceErfle
from optiland.samples.objectives import CookeTriplet, DoubleGauss
from optiland.wavefront import OPD, OPDFan, Wavefront, WavefrontData, ZernikeOPD
from tests.utils import assert_allclose

matplotlib.use("Agg")  # use non-interactive backend for testing


class TestWavefront:
    @pytest.mark.parametrize("OpticClass", [CookeTriplet, DoubleGauss, EyepieceErfle])
    def test_wavefront_initialization(self, OpticClass, set_test_backend):
        optic = OpticClass()
        w = Wavefront(optic)
        assert w.num_rays == 12
        assert [fp.coord for fp in w.fields] == optic.fields.get_field_coords()
        assert [wp.value for wp in w.wavelengths] == optic.wavelengths.get_wavelengths()
        assert isinstance(w.distribution, distribution.HexagonalDistribution)

    def test_wavefront_init_custom(self, set_test_backend):
        optic = DoubleGauss()
        w = Wavefront(
            optic,
            num_rays=100,
            distribution="random",
            wavelengths="primary",
        )
        assert w.num_rays == 100
        assert isinstance(w.distribution, distribution.RandomDistribution)
        assert [wp.value for wp in w.wavelengths] == [optic.primary_wavelength]

    def test_generate_data(self, set_test_backend):
        optic = EyepieceErfle()
        w = Wavefront(optic)
        assert isinstance(w.data, dict)
        assert isinstance(w.data[((0.0, 0.0), 0.5876)], WavefrontData)
        assert isinstance(w.data[((0.0, 0.0), 0.5876)].intensity, be.ndarray)
        assert isinstance(w.data[((0.0, 0.7), 0.5876)].opd, be.ndarray)
        assert isinstance(w.data[((0.0, 0.0), 0.5876)].pupil_x, be.ndarray)
        assert (
            be.size(w.data[((0.0, 1.0), 0.6563)].opd) == 469
        )  # num points in the pupil


class TestOPDFan:
    def test_opd_fan_initialization(self, set_test_backend):
        optic = DoubleGauss()
        opd_fan = OPDFan(optic)
        assert opd_fan.num_rays == 100
        assert [fp.coord for fp in opd_fan.fields] == optic.fields.get_field_coords()
        assert [
            wp.value for wp in opd_fan.wavelengths
        ] == optic.wavelengths.get_wavelengths()
        assert isinstance(opd_fan.distribution, distribution.CrossDistribution)
        arr = be.linspace(-1, 1, opd_fan.num_rays)
        assert be.all(opd_fan.pupil_coord == arr)

    @patch("matplotlib.pyplot.show")
    def test_opd_fan_view(self, moch_show, set_test_backend):
        optic = DoubleGauss()
        opd_fan = OPDFan(optic)
        fig, ax = opd_fan.view()
        assert fig is not None
        assert ax is not None
        assert isinstance(fig, Figure)
        plt.close(fig)

    @patch("matplotlib.pyplot.show")
    def test_opd_fan_view_large(self, moch_show, set_test_backend):
        optic = DoubleGauss()
        opd_fan = OPDFan(optic)
        fig, ax = opd_fan.view(figsize=(20, 20))
        assert fig is not None
        assert ax is not None
        assert isinstance(fig, Figure)
        plt.close(fig)


class TestOPD:
    def test_opd_initialization(self, set_test_backend):
        optic = EyepieceErfle()
        opd = OPD(optic, (0, 1), 0.55)
        assert opd.num_rays == 15
        assert [fp.coord for fp in opd.fields] == [(0, 1)]
        assert [wp.value for wp in opd.wavelengths] == [0.55]
        assert isinstance(opd.distribution, distribution.HexagonalDistribution)

    @patch("matplotlib.pyplot.show")
    def test_opd_view(self, moch_show, set_test_backend):
        optic = DoubleGauss()
        opd = OPD(optic, (0, 1), 0.55)
        fig, ax = opd.view()
        assert fig is not None
        assert ax is not None
        assert isinstance(fig, Figure)
        assert isinstance(ax, Axes)
        plt.close(fig)

    @patch("matplotlib.pyplot.show")
    def test_opd_view_large(self, moch_show, set_test_backend):
        optic = DoubleGauss()
        opd = OPD(optic, (0, 1), 0.55)
        fig, ax = opd.view(figsize=(20, 20))
        assert fig is not None
        assert ax is not None
        assert isinstance(fig, Figure)
        assert isinstance(ax, Axes)
        plt.close(fig)

    @patch("matplotlib.pyplot.show")
    def test_opd_view_3d(self, moch_show, set_test_backend):
        optic = DoubleGauss()
        opd = OPD(optic, (0, 1), 0.55)
        fig, ax = opd.view(projection="3d")
        assert fig is not None
        assert ax is not None
        assert isinstance(fig, Figure)
        assert isinstance(ax, Axes3D)
        plt.close(fig)

    def test_old_invalid_projection(self, set_test_backend):
        optic = EyepieceErfle()
        opd = OPD(optic, (0, 1), 0.55)
        with pytest.raises(ValueError):
            opd.view(projection="invalid")

    def test_opd_rms(self, set_test_backend):
        optic = CookeTriplet()
        opd = OPD(optic, (0, 1), 0.55)
        rms = opd.rms()
        assert_allclose(rms, 0.4197857843233916)

    def test_virtual_dummy_planes_preserve_wavefront(self, set_test_backend) -> None:
        """Index-matched virtual detours preserve the finite-object wavefront."""
        optics = []
        wavefronts = []
        # Stop-relative paths: 0 -> 20 versus 0 -> 10 -> 5 -> 20 mm.
        for thicknesses in ([100.0, 20.0], [100.0, 10.0, -5.0, 15.0]):
            optic = Optic()
            medium = IdealMaterial(1.5)
            for index, thickness in enumerate(thicknesses):
                optic.surfaces.add(
                    index=index,
                    thickness=thickness,
                    material=medium,
                    is_stop=index == 1,
                )
            optic.surfaces.add(index=len(thicknesses), material=medium)
            optic.set_aperture("EPD", 4.0)
            optic.fields.set_type("object_height")
            optic.fields.add(y=0.0)
            optic.wavelengths.add(0.55, is_primary=True)

            analysis = OPD(
                optic,
                (0.0, 0.0),
                0.55,
                num_rays=6,
                strategy="chief_ray",
                afocal=True,
                remove_tilt=False,
            )
            data = analysis.get_data((0.0, 0.0), 0.55)
            assert be.size(data.opd) > 1
            assert be.all(data.intensity > 0)
            assert be.all(be.isfinite(data.opd))
            # Angular diversity makes the virtual-path error pupil-dependent.
            final_ns = optic.surfaces.N[-1]
            assert be.max(final_ns) - be.min(final_ns) > 1e-6
            optics.append(optic)
            wavefronts.append(data)

        direct, detour = optics
        for component in ("x", "y", "z", "L", "M", "N"):
            assert_allclose(
                getattr(direct.surfaces, component)[-1],
                getattr(detour.surfaces, component)[-1],
                rtol=0,
                atol=1e-12,
            )
        for component in ("pupil_x", "pupil_y"):
            assert_allclose(
                getattr(wavefronts[0], component),
                getattr(wavefronts[1], component),
                rtol=0,
                atol=1e-12,
            )
        # Subtracting ~180 mm paths in float64 then dividing by 0.00055 mm
        # amplifies roundoff to ~1e-10 waves; 1e-9 allows a few dozen ulps.
        # The direct finite-object wavefront need not itself be flat.
        assert_allclose(wavefronts[0].opd, wavefronts[1].opd, rtol=0, atol=1e-9)


class TestZernikeOPD:
    def test_zernike_opd_initialization(self, set_test_backend):
        optic = DoubleGauss()
        zernike_opd = ZernikeOPD(optic, (0, 1), 0.55)
        assert zernike_opd.num_rays == 15
        assert [fp.coord for fp in zernike_opd.fields] == [(0, 1)]
        assert [wp.value for wp in zernike_opd.wavelengths] == [0.55]
        assert isinstance(zernike_opd.distribution, distribution.HexagonalDistribution)
        assert be.allclose(zernike_opd.x, zernike_opd.distribution.x)
        assert be.allclose(zernike_opd.y, zernike_opd.distribution.y)
        assert be.allclose(zernike_opd.z, zernike_opd.data[((0, 1), 0.55)].opd)
        assert zernike_opd.zernike_type == "fringe"
        assert zernike_opd.num_terms == 37

    @patch("matplotlib.pyplot.show")
    def test_zernike_opd_view(self, moch_show, set_test_backend):
        optic = DoubleGauss()
        zernike_opd = ZernikeOPD(optic, (0, 1), 0.55)
        fig, ax = zernike_opd.view()
        assert fig is not None
        assert ax is not None
        assert isinstance(fig, Figure)
        assert isinstance(ax, Axes)
        plt.close(fig)

    @patch("matplotlib.pyplot.show")
    def test_zernike_opd_view_large(self, moch_show, set_test_backend):
        optic = DoubleGauss()
        zernike_opd = ZernikeOPD(optic, (0, 1), 0.55)
        fig, ax = zernike_opd.view(figsize=(20, 20))
        assert fig is not None
        assert ax is not None
        assert isinstance(fig, Figure)
        assert isinstance(ax, Axes)
        plt.close(fig)

    @patch("matplotlib.pyplot.show")
    def test_zernike_opd_view_3d(self, moch_show, set_test_backend):
        optic = DoubleGauss()
        zernike_opd = ZernikeOPD(optic, (0, 1), 0.55)
        fig, ax = zernike_opd.view(projection="3d")
        assert fig is not None
        assert ax is not None
        assert isinstance(fig, Figure)
        assert isinstance(ax, Axes3D)
        plt.close(fig)

    def test_zernike_opd_rms(self, set_test_backend):
        optic = CookeTriplet()
        zernike_opd = ZernikeOPD(optic, (0, 1), 0.55)
        rms = zernike_opd.rms()
        assert_allclose(rms, 0.4197857843233916)

    def test_zernike_opd_fit(self, set_test_backend):
        optic = CookeTriplet()
        zernike_opd = ZernikeOPD(optic, (0, 1), 0.55)
        c = zernike_opd.zernike.coeffs
        assert_allclose(c[0], 0.8430890395012354)
        assert_allclose(c[1], 6.863699034904449e-13)
        assert_allclose(c[2], 0.14504379704525455)
        assert_allclose(c[6], -1.160298338689596e-13)
        assert_allclose(c[24], -0.0007283668376039182)

    @staticmethod
    def _clipped_cooke_triplet(r_min, r_max):
        """Cooke triplet with a ring aperture on the stop that clips rays."""
        optic = CookeTriplet()
        stop = next(s for s in optic.surfaces if s.is_stop)
        stop.aperture = RadialAperture(r_max=r_max, r_min=r_min)
        return optic

    def test_zernike_opd_no_valid_rays_raises(self, set_test_backend):
        # a ring aperture so narrow that no ray of the bundle passes
        optic = self._clipped_cooke_triplet(r_min=0.0005, r_max=0.001)
        with pytest.raises(ValueError, match="No valid rays"):
            ZernikeOPD(optic, (0, 0), 0.55, num_rings=6, num_terms=37)

    def test_zernike_opd_partly_vignetted_fits_valid_rays(self, set_test_backend):
        # r_max = 2 mm keeps 37 of the 127 rays
        optic = self._clipped_cooke_triplet(r_min=0.0, r_max=2.0)
        zernike_opd = ZernikeOPD(optic, (0, 0), 0.55, num_rings=6, num_terms=37)
        data = zernike_opd.get_data(zernike_opd.fields[0], zernike_opd.wavelengths[0])
        num_valid = int(be.sum(data.intensity > 0))
        assert 0 < num_valid < 127
        assert zernike_opd.num_pts == num_valid
        assert be.all(be.isfinite(zernike_opd.coeffs))

    def test_zernike_xy_symmetry(self, set_test_backend):
        optic = CookeTriplet()
        zernike_opd0 = ZernikeOPD(optic, (0, 1), 0.55)
        c0 = zernike_opd0.zernike.coeffs

        # swap x and y fields
        optic.fields.fields[0].x = 0
        optic.fields.fields[0].y = 0
        optic.fields.fields[1].x = 14
        optic.fields.fields[1].y = 0
        optic.fields.fields[2].x = 20
        optic.fields.fields[2].y = 0

        # run at max y field (should be the same field)
        zernike_opd1 = ZernikeOPD(optic, (0, 1), 0.55)
        c1 = zernike_opd1.zernike.coeffs
        assert be.allclose(c0, c1)

    def test_zernike_xy_axis_swap(self, set_test_backend):
        optic = CookeTriplet()
        zernike_opd0 = ZernikeOPD(optic, (0, 1), 0.55)
        c0 = zernike_opd0.zernike.coeffs

        # swap x and y fields
        optic.fields.fields[0].x = 0
        optic.fields.fields[0].y = 0
        optic.fields.fields[1].x = 0
        optic.fields.fields[1].y = 14
        optic.fields.fields[2].x = 0
        optic.fields.fields[2].y = 20

        # run at max x field
        zernike_opd1 = ZernikeOPD(optic, (1, 0), 0.55)
        c1 = zernike_opd1.zernike.coeffs

        # x and y tilts swapped
        assert be.isclose(c0[1], c1[2])
        assert be.isclose(c0[2], c1[1])


def test_finite_conjugate_angle_field_opd(set_test_backend):
    """
    Test that OPD for finite conjugate systems with AngleField is correctly
    calculated without artificial tilt.

    This was added after a bug was found where the OPD was calculated with an
    artificial tilt for finite conjugate systems with AngleField.
    """
    # Create a simple finite conjugate system
    optic = Optic()
    optic.surfaces.add(index=0, thickness=100.0)  # Object to lens
    optic.surfaces.add(
        index=1, radius=50.0, thickness=5.0, material="BK7", is_stop=True
    )
    optic.surfaces.add(index=2, radius=-50.0, thickness=95.0)  # lens to image

    optic.set_aperture("EPD", 10.0)
    optic.wavelengths.add(0.55, is_primary=True)

    # 1. Set field type to angle
    optic.fields.set_type("angle")
    optic.fields.add(y=5.0)  # 5 degrees

    opd_angle = OPD(
        optic,
        field=(0, 1),
        wavelength="primary",
        num_rays=10,
        distribution="line_y",
        remove_tilt=False,
    )
    data_angle = opd_angle.get_data((0, 1), optic.primary_wavelength)

    # 2. Set field type to object height
    # EPL is at surface 1 (z=0). Object is at z=-100.
    EPL = optic.paraxial.EPL()
    obj_z = optic.surfaces.positions[0].item()
    dist = EPL - obj_z
    h_obj = dist * be.tan(be.radians(5.0))

    optic2 = Optic()
    optic2.surfaces.add(index=0, thickness=100.0)
    optic2.surfaces.add(
        index=1, radius=50.0, thickness=5.0, material="BK7", is_stop=True
    )
    optic2.surfaces.add(index=2, radius=-50.0, thickness=95.0)
    optic2.set_aperture("EPD", 10.0)
    optic2.wavelengths.add(0.55, is_primary=True)

    optic2.fields.set_type("object_height")
    optic2.fields.add(y=h_obj)

    opd_height = OPD(
        optic2,
        field=(0, 1),
        wavelength="primary",
        num_rays=10,
        distribution="line_y",
        remove_tilt=False,
    )
    data_height = opd_height.get_data((0, 1), optic2.primary_wavelength)

    # Verify that OPD values are close
    assert_allclose(data_angle.opd, data_height.opd, atol=1.0)

    # Check RMS
    assert_allclose(opd_angle.rms(), opd_height.rms(), rtol=0.1)


GLASS_RADIUS, GLASS_LENGTH, GLASS_EPD = 20.0, 43.0, 12.0


def _image_in_glass(primary: float) -> Optic:
    """One refracting surface, the stop, that images an object at infinity in N-SF6."""
    glass = Material("N-SF6", reference="schott")
    lens = Optic()
    lens.surfaces.add(index=0, thickness=be.inf)
    lens.surfaces.add(
        index=1,
        radius=GLASS_RADIUS,
        thickness=GLASS_LENGTH,
        material=glass,
        is_stop=True,
    )
    lens.surfaces.add(index=2, material=glass)
    lens.set_aperture("EPD", GLASS_EPD)
    lens.fields.set_type("angle")
    lens.fields.add(y=0)
    for wavelength in (0.45, 0.6563):
        lens.wavelengths.add(wavelength, is_primary=wavelength == primary)
    return lens


def _marginal_opd_by_hand(wavelength: float) -> float:
    """OPD of the edge ray in waves, on the sphere through the vertex of the surface."""
    glass = Material("N-SF6", reference="schott")
    n = float(np.ravel(be.to_numpy(glass.n(wavelength)))[0])
    y = GLASS_EPD / 2
    sag = GLASS_RADIUS - np.sqrt(GLASS_RADIUS**2 - y**2)
    incidence = np.arcsin(y / GLASS_RADIUS)
    slope = incidence - np.arcsin(np.sin(incidence) / n)
    # Distance along the ray from the surface to the sphere around the image vertex.
    dy, dz = y, sag - GLASS_LENGTH
    b = -dy * np.sin(slope) + dz * np.cos(slope)
    distance = -b - np.sqrt(b**2 - (dy**2 + dz**2 - GLASS_LENGTH**2))
    return -(sag + n * distance) / (wavelength * 1e-3)


@pytest.mark.parametrize("primary", [0.45, 0.6563])
def test_opd_with_the_image_in_dispersive_glass(set_test_backend, primary):
    """Each wavelength travels in the glass with its own refractive index."""
    fan = Wavefront(_image_in_glass(primary), num_rays=3, distribution="line_y")
    for wavelength in (0.45, 0.6563):
        opd = be.to_numpy(fan.get_data((0, 0), wavelength).opd)
        assert_allclose(opd[[0, 1]], [_marginal_opd_by_hand(wavelength), 0], atol=1e-4)


@pytest.mark.parametrize("strategy", ["chief_ray", "centroid", "best_fit"])
def test_opd_does_not_depend_on_the_primary_wavelength(set_test_backend, strategy):
    expected, other = (
        OPD(_image_in_glass(primary), (0, 0), 0.45, strategy=strategy)
        for primary in (0.45, 0.6563)
    )
    assert_allclose(
        other.get_data((0, 0), 0.45).opd,
        expected.get_data((0, 0), 0.45).opd,
        atol=1e-6,
    )
