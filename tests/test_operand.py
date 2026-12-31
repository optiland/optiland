from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

import optiland.backend as be
from optiland.distribution import create_distribution
from optiland.optic import Optic
from optiland.optimization import operand
from optiland.optimization.operand import LensOperand, RayOperand
from optiland.samples.objectives import CookeTriplet
from optiland.samples.telescopes import HubbleTelescope
from optiland.wavefront import Wavefront

from .utils import assert_allclose


@pytest.fixture
def hubble():
    return HubbleTelescope()


@pytest.fixture
def cooke_triplet():
    return CookeTriplet()


class TestParaxialOperand:
    def test_f1(self, set_test_backend, hubble):
        assert_allclose(operand.ParaxialOperand.f1(hubble), -57600.08099840297)

    def test_f2(self, set_test_backend, hubble):
        assert_allclose(operand.ParaxialOperand.f2(hubble), 57600.080998403595)

    def test_F1(self, set_test_backend, hubble):
        assert_allclose(operand.ParaxialOperand.F1(hubble), -471891.9369498712)

    def test_F2(self, set_test_backend, hubble):
        assert_allclose(operand.ParaxialOperand.F2(hubble), 0.016864237529848742)

    def test_P1(self, set_test_backend, hubble):
        assert_allclose(operand.ParaxialOperand.P1(hubble), -414291.8559514682)

    def test_P2(self, set_test_backend, hubble):
        assert_allclose(operand.ParaxialOperand.P2(hubble), -57600.06413416607)

    def test_N1(self, set_test_backend, hubble):
        assert_allclose(operand.ParaxialOperand.N1(hubble), -414291.8559514676)

    def test_N2(self, set_test_backend, hubble):
        assert_allclose(operand.ParaxialOperand.N2(hubble), -57600.06413416545)

    def test_EPL(self, set_test_backend, hubble):
        assert_allclose(operand.ParaxialOperand.EPL(hubble), 4910.01016)

    def test_EPD(self, set_test_backend, hubble):
        assert_allclose(operand.ParaxialOperand.EPD(hubble), 2400)

    def test_XPL(self, set_test_backend, hubble):
        assert_allclose(operand.ParaxialOperand.XPL(hubble), -6958.363551642134)

    def test_XPD(self, set_test_backend, hubble):
        assert_allclose(operand.ParaxialOperand.XPD(hubble), 289.93210961932573)

    def test_magnification(self, set_test_backend, hubble):
        assert_allclose(operand.ParaxialOperand.magnification(hubble), 0.0)

    def test_total_track(self, set_test_backend, hubble):
        assert_allclose(operand.ParaxialOperand.total_track(hubble), 6365.20955)

    def test_f2_range(self, set_test_backend, cooke_triplet):
        assert_allclose(
            operand.ParaxialOperand.f2_range(cooke_triplet, 1, 2),
            cooke_triplet.paraxial.f2_range(1, 2),
        )

    def test_f2_range_full_system_matches_f2(self, set_test_backend, cooke_triplet):
        last = cooke_triplet.surfaces.num_surfaces - 1
        assert_allclose(
            operand.ParaxialOperand.f2_range(cooke_triplet, 1, last),
            cooke_triplet.paraxial.f2(),
        )

    def test_f2_range_wavelength(self, set_test_backend, cooke_triplet):
        blue = operand.ParaxialOperand.f2_range(cooke_triplet, 1, 2, wavelength=0.4861)
        assert_allclose(blue, cooke_triplet.paraxial.f2_range(1, 2, 0.4861))
        red = operand.ParaxialOperand.f2_range(cooke_triplet, 1, 2, wavelength=0.6563)
        assert float(be.to_numpy(blue)) < float(be.to_numpy(red))

    def test_f2_range_registered(self, set_test_backend, cooke_triplet):
        op = operand.Operand(
            operand_type="f2_range",
            target=0.0,
            input_data={"optic": cooke_triplet, "start": 3, "end": 4},
        )
        assert_allclose(op.value, cooke_triplet.paraxial.f2_range(3, 4))

    def test_f2_range_optimization_reaches_target(self, set_test_backend):
        from optiland.optimization import LeastSquares, OptimizationProblem

        lens = CookeTriplet()
        target = 1.1 * float(be.to_numpy(lens.paraxial.f2_range(1, 2)))

        problem = OptimizationProblem()
        problem.add_operand(
            "f2_range",
            target=target,
            weight=1.0,
            input_data={"optic": lens, "start": 1, "end": 2},
        )
        problem.add_variable(lens, "radius", surface_number=1)
        LeastSquares(problem).optimize(maxiter=50)

        assert_allclose(lens.paraxial.f2_range(1, 2), target, rtol=1e-6)


class TestAberrationOperand:
    def test_seidel(self, set_test_backend, hubble):
        assert_allclose(
            operand.AberrationOperand.seidels(hubble, 0),
            0.0007595410648595602,
        )

    def test_TSC(self, set_test_backend, hubble):
        assert_allclose(
            operand.AberrationOperand.TSC(hubble, 2), -0.08528104851182583,
        )

    def test_SC(self, set_test_backend, hubble):
        assert_allclose(
            operand.AberrationOperand.SC(hubble, 2), -4.093496084924931,
        )

    def test_CC(self, set_test_backend, hubble):
        assert_allclose(
            operand.AberrationOperand.CC(hubble, 2), -1.7735249708111127,
        )

    def test_TCC(self, set_test_backend, hubble):
        assert_allclose(
            operand.AberrationOperand.TCC(hubble, 1), 5.344862220471395,
        )

    def test_TAC(self, set_test_backend, hubble):
        assert_allclose(
            operand.AberrationOperand.TAC(hubble, 1), -0.04291149104517085,
        )

    def test_AC(self, set_test_backend, hubble):
        assert_allclose(
            operand.AberrationOperand.AC(hubble, 1), -2.059754466636744,
        )

    def test_TPC(self, set_test_backend, hubble):
        assert_allclose(
            operand.AberrationOperand.TPC(hubble, 1), 0.04291149104517085,
        )

    def test_PC(self, set_test_backend, hubble):
        assert_allclose(
            operand.AberrationOperand.PC(hubble, 1), 2.059754466636744,
        )

    def test_DC(self, set_test_backend, hubble):
        # Surface 1 (flat stop, R=inf) contributes 0 to distortion.
        assert_allclose(operand.AberrationOperand.DC(hubble, 1), 0.0)

    def test_TAchC(self, set_test_backend, hubble):
        assert_allclose(operand.AberrationOperand.TAchC(hubble, 1), 0.0)

    def test_LchC(self, set_test_backend, hubble):
        assert_allclose(operand.AberrationOperand.LchC(hubble, 1), 0.0)

    def test_TchC(self, set_test_backend, hubble):
        assert_allclose(operand.AberrationOperand.TchC(hubble, 1), 0.0)

    def test_TSC_sum(self, set_test_backend, hubble):
        assert_allclose(
            operand.AberrationOperand.TSC_sum(hubble), -6.735430351945126e-05,
        )

    def test_SC_sum(self, set_test_backend, hubble):
        assert_allclose(
            operand.AberrationOperand.SC_sum(hubble), -0.003233011115258755,
        )

    def test_CC_sum(self, set_test_backend, hubble):
        assert_allclose(
            operand.AberrationOperand.CC_sum(hubble), 0.008095769346019077,
        )

    def test_TCC_sum(self, set_test_backend, hubble):
        assert_allclose(
            operand.AberrationOperand.TCC_sum(hubble), 0.024287308038056565,
        )

    def test_TAC_sum(self, set_test_backend, hubble):
        assert_allclose(
            operand.AberrationOperand.TAC_sum(hubble), -0.034842575437082024,
        )

    def test_AC_sum(self, set_test_backend, hubble):
        assert_allclose(
            operand.AberrationOperand.AC_sum(hubble), -1.6724459728074144,
        )

    def test_TPC_sum(self, set_test_backend, hubble):
        assert_allclose(
            operand.AberrationOperand.TPC_sum(hubble), -0.3081888930539122,
        )

    def test_PC_sum(self, set_test_backend, hubble):
        assert_allclose(
            operand.AberrationOperand.PC_sum(hubble), -14.793087668927964,
        )

    def test_DC_sum(self, set_test_backend, hubble):
        assert_allclose(
            operand.AberrationOperand.DC_sum(hubble), 0.018229011190635025,
        )

    def test_TAchC_sum(self, set_test_backend, hubble):
        assert_allclose(operand.AberrationOperand.TAchC_sum(hubble), 0.0)

    def test_LchC_sum(self, set_test_backend, hubble):
        assert_allclose(operand.AberrationOperand.LchC_sum(hubble), 0.0)

    def test_TchC_sum(self, set_test_backend, hubble):
        assert_allclose(operand.AberrationOperand.TchC_sum(hubble), 0.0)


class TestRayOperand:
    def test_x_intercept(self, set_test_backend, hubble):
        data = {
            "optic": hubble,
            "surface_number": -1,
            "Hx": 1.0,
            "Hy": 0.0,
            "Px": 0.0,
            "Py": 0.0,
            "wavelength": 0.55,
        }
        assert_allclose(operand.RayOperand.x_intercept(**data), 150.42338010762842)

    def test_y_intercept(self, set_test_backend, hubble):
        data = {
            "optic": hubble,
            "surface_number": -1,
            "Hx": 0.0,
            "Hy": 1.0,
            "Px": 0.0,
            "Py": 0.0,
            "wavelength": 0.55,
        }
        assert_allclose(operand.RayOperand.y_intercept(**data), 150.42338010762842)

    def test_z_intercept(self, set_test_backend, hubble):
        data = {
            "optic": hubble,
            "surface_number": -1,
            "Hx": 0.0,
            "Hy": 1.0,
            "Px": 0.0,
            "Py": 0.0,
            "wavelength": 0.55,
        }
        assert_allclose(operand.RayOperand.z_intercept(**data), 6347.146837237045)

    def test_x_intercept_lcs(self, set_test_backend, hubble):
        data = {
            "optic": hubble,
            "surface_number": -1,
            "Hx": 1.0,
            "Hy": 0.0,
            "Px": 0.0,
            "Py": 0.0,
            "wavelength": 0.55,
        }
        assert_allclose(
            operand.RayOperand.x_intercept_lcs(**data),
            150.42338010762842,
        )

    def test_y_intercept_lcs(self, set_test_backend, hubble):
        data = {
            "optic": hubble,
            "surface_number": -1,
            "Hx": 0.0,
            "Hy": 1.0,
            "Px": 0.0,
            "Py": 0.0,
            "wavelength": 0.55,
        }
        assert_allclose(
            operand.RayOperand.y_intercept_lcs(**data),
            150.42338010762842,
        )

    def test_z_intercept_lcs(self, set_test_backend, hubble):
        data = {
            "optic": hubble,
            "surface_number": -1,
            "Hx": 0.0,
            "Hy": 1.0,
            "Px": 0.0,
            "Py": 0.0,
            "wavelength": 0.55,
        }
        assert_allclose(
            operand.RayOperand.z_intercept_lcs(**data),
            -18.062712762936826,
        )  # Because Hubble's image is curved, otherwise it would be 0

    def test_L(self, set_test_backend, hubble):
        data = {
            "optic": hubble,
            "surface_number": -1,
            "Hx": 0.0,
            "Hy": 1.0,
            "Px": 0.0,
            "Py": 0.0,
            "wavelength": 0.55,
        }
        assert_allclose(operand.RayOperand.L(**data), 0.0)

    def test_M(self, set_test_backend, hubble):
        data = {
            "optic": hubble,
            "surface_number": -1,
            "Hx": 0.0,
            "Hy": 1.0,
            "Px": 0.0,
            "Py": 0.0,
            "wavelength": 0.55,
        }
        assert_allclose(operand.RayOperand.M(**data), 0.021668820646914833)

    def test_N(self, set_test_backend, hubble):
        data = {
            "optic": hubble,
            "surface_number": -1,
            "Hx": 0.0,
            "Hy": 1.0,
            "Px": 0.0,
            "Py": 0.0,
            "wavelength": 0.55,
        }
        assert_allclose(operand.RayOperand.N(**data), 0.9997652035411982)

    def test_rms_spot_size(self, set_test_backend, hubble):
        data = {
            "optic": hubble,
            "surface_number": -1,
            "Hx": 0.0,
            "Hy": 1.0,
            "wavelength": 0.55,
            "num_rays": 100,
        }
        assert_allclose(
            operand.RayOperand.rms_spot_size(**data),
            0.025626727777956947,
        )

    def test_rms_spot_size_all_wave(self, set_test_backend, hubble):
        data = {
            "optic": hubble,
            "surface_number": -1,
            "Hx": 0.0,
            "Hy": 1.0,
            "wavelength": "all",
            "num_rays": 100,
        }
        assert_allclose(
            operand.RayOperand.rms_spot_size(**data),
            0.025626727777956947,
        )

    def create_tir_optic(self):
        """A finite-conjugate singlet whose marginal rays undergo total
        internal reflection, producing NaN intersections on the image
        surface (see issue #396).
        """
        lens = Optic()
        lens.surfaces.add(index=0, thickness=10)
        lens.surfaces.add(
            index=1, thickness=7, radius=20.0, is_stop=True, material="N-SF11"
        )
        lens.surfaces.add(index=2, thickness=23.0)
        lens.surfaces.add(index=3)
        lens.set_aperture(aperture_type="EPD", value=20)
        lens.fields.set_type(field_type="angle")
        lens.fields.add(y=0)
        lens.wavelengths.add(value=0.55, is_primary=True)
        return lens

    def test_rms_spot_size_nan_policy_propagate(self, set_test_backend):
        data = {
            "optic": self.create_tir_optic(),
            "surface_number": -1,
            "Hx": 0.0,
            "Hy": 0.0,
            "wavelength": 0.55,
            "num_rays": 5,
        }
        assert be.isnan(operand.RayOperand.rms_spot_size(**data))

    def test_rms_spot_size_nan_policy_omit(self, set_test_backend):
        data = {
            "optic": self.create_tir_optic(),
            "surface_number": -1,
            "Hx": 0.0,
            "Hy": 0.0,
            "wavelength": 0.55,
            "num_rays": 5,
            "nan_policy": "omit",
        }
        result = operand.RayOperand.rms_spot_size(**data)
        assert not be.isnan(result)
        assert_allclose(result, 10.27176337005003)

    def test_rms_spot_size_nan_policy_raise(self, set_test_backend):
        data = {
            "optic": self.create_tir_optic(),
            "surface_number": -1,
            "Hx": 0.0,
            "Hy": 0.0,
            "wavelength": 0.55,
            "num_rays": 5,
            "nan_policy": "raise",
        }
        with pytest.raises(ValueError, match="NaN ray intersection"):
            operand.RayOperand.rms_spot_size(**data)

    def test_rms_spot_size_invalid_nan_policy(self, set_test_backend, hubble):
        data = {
            "optic": hubble,
            "surface_number": -1,
            "Hx": 0.0,
            "Hy": 1.0,
            "wavelength": 0.55,
            "num_rays": 100,
            "nan_policy": "bogus",
        }
        with pytest.raises(ValueError, match="Invalid nan_policy"):
            operand.RayOperand.rms_spot_size(**data)

    def test_opd_diff(self, set_test_backend, hubble):
        data = {
            "optic": hubble,
            "Hx": 0.0,
            "Hy": 1.0,
            "wavelength": 0.55,
            "num_rays": 3,
        }
        assert_allclose(operand.RayOperand.OPD_difference(**data),  0.22240780)

    def test_opd_diff_on_axis(self, set_test_backend, hubble):
        data = {
            "optic": hubble,
            "Hx": 0.0,
            "Hy": 0.0,
            "wavelength": 0.55,
            "num_rays": 3,
        }
        assert_allclose(
            operand.RayOperand.OPD_difference(**data),
            0.001325817471,
        )

    def test_opd_diff_new_dist(self, set_test_backend, hubble):
        data = {
            "optic": hubble,
            "Hx": 0.0,
            "Hy": 1.0,
            "wavelength": 0.55,
            "num_rays": 100,
            "distribution": "hexapolar",
        }
        assert_allclose(operand.RayOperand.OPD_difference(**data), 0.2211995620762635)

    @pytest.mark.parametrize("Hy", [0.0, 0.7, 1.0])
    def test_opd_diff_converges_to_the_pupil_mean(
        self, set_test_backend, cooke_triplet, Hy
    ):
        # Midpoint rule in rho^2 and angle: every ray stands for the same area,
        # so plain means over these rays are means over the pupil.
        rho = np.sqrt((np.arange(60) + 0.5) / 60)
        theta = 2.0 * np.pi * (np.arange(64) + 0.5) / 64
        rho, theta = np.meshgrid(rho, theta)
        pupil = create_distribution("hexapolar")
        pupil.x = be.array((rho * np.cos(theta)).ravel())
        pupil.y = be.array((rho * np.sin(theta)).ravel())
        wavefront = Wavefront(cooke_triplet, [(0, Hy)], [0.55], None, pupil)
        opd = be.to_numpy(wavefront.get_data((0, Hy), 0.55).opd)
        expected = np.mean(np.abs(opd - np.mean(opd)))

        data = {"optic": cooke_triplet, "Hx": 0.0, "Hy": Hy, "wavelength": 0.55}
        value = operand.RayOperand.OPD_difference(**data, num_rays=20)
        assert_allclose(value, expected, rtol=5e-3)
        # A user-made distribution has equal weights in both means
        value = operand.RayOperand.OPD_difference(
            **data, num_rays=None, distribution=pupil
        )
        assert_allclose(value, expected)

    @pytest.mark.parametrize("piston", [0.0, 7.0])
    def test_opd_diff_of_a_known_wavefront(
        self, set_test_backend, cooke_triplet, monkeypatch, piston
    ):
        # W = rho^4 has the pupil mean 1/3, and |W - 1/3| the mean 4 / (9 sqrt(3))
        def get_data(self, field, wavelength):
            rho2 = self.distribution.x**2 + self.distribution.y**2
            return SimpleNamespace(opd=rho2**2 + piston)

        monkeypatch.setattr(Wavefront, "get_data", get_data)
        value = operand.RayOperand.OPD_difference(cooke_triplet, 0, 0, 40, 0.55)
        assert_allclose(value, 4.0 / (9.0 * np.sqrt(3.0)), rtol=2e-3)

    def create_test_optic(self):
        lens = Optic(name="TMA")
        lens.set_aperture(aperture_type="EPD", value=10)
        lens.fields.set_type(field_type="angle")
        lens.fields.add(y=0)
        lens.fields.add(y=+1.5)
        lens.fields.add(y=-1.5)
        lens.wavelengths.add(value=0.55, is_primary=True)

        lens.surfaces.add(index=0, radius=be.inf, thickness=be.inf)
        lens.surfaces.add(
            index=1,
            radius=-100,
            thickness=-20,
            conic=0,
            material="mirror",
            rx=be.radians(-15.0),
            is_stop=True,
        )
        lens.surfaces.add(
            index=2,
            radius=-100,
            thickness=+20,
            conic=0,
            material="mirror",
            rx=be.radians(-10.0),
            dy=-11.5,
        )
        lens.surfaces.add(
            index=3,
            radius=-100,
            thickness=-19,
            conic=0,
            material="mirror",
            rx=be.radians(-1.0),
            dy=-15,
        )
        lens.surfaces.add(index=4, dy=-19.3)
        return lens

    def test_clearance(self, set_test_backend):
        optic = self.create_test_optic()
        wavelength = 0.55

        dist1 = RayOperand.clearance(
            optic=optic,
            line_ray_surface_idx=1,
            line_ray_field_coords=(0.0, 0.0),
            line_ray_pupil_coords=(0.0, -1.0),
            point_ray_surface_idx=3,
            point_ray_field_coords=(0.0, 1.0),
            point_ray_pupil_coords=(0.0, 0.0),
            wavelength=wavelength,
        )
        assert_allclose(dist1, 7.4120948347460525)

        dist2 = RayOperand.clearance(
            optic=optic,
            line_ray_surface_idx=1,
            line_ray_field_coords=(0.0, 0.0),
            line_ray_pupil_coords=(0.0, 0.0),
            point_ray_surface_idx=3,
            point_ray_field_coords=(0.0, 0.0),
            point_ray_pupil_coords=(0.0, 0.0),
            wavelength=wavelength,
        )
        assert_allclose(dist2, 13.065596389231784)

        dist3 = RayOperand.clearance(
            optic=optic,
            line_ray_surface_idx=1,
            line_ray_field_coords=(0.0, -1.0),
            line_ray_pupil_coords=(0.0, 1.0),
            point_ray_surface_idx=3,
            point_ray_field_coords=(0.0, 1.0),
            point_ray_pupil_coords=(0.0, 0.0),
            wavelength=wavelength,
        )
        assert_allclose(dist3, 15.730530102711763)

    def test_clearance_non_reflective(self, set_test_backend, cooke_triplet):
        """Sign should not flip for a forward-propagating (N > 0) line ray.

        This guards against reintroducing a blanket sign correction in
        `clearance` (see issue #354): such a change would leave the
        mirror-based `test_clearance` cases looking fixed while silently
        flipping this case, which is expected to be unaffected since N > 0
        throughout this system.
        """
        dist = RayOperand.clearance(
            optic=cooke_triplet,
            line_ray_surface_idx=1,
            line_ray_field_coords=(0.0, 0.0),
            line_ray_pupil_coords=(0.0, -1.0),
            point_ray_surface_idx=7,
            point_ray_field_coords=(0.0, 1.0),
            point_ray_pupil_coords=(0.0, 0.0),
            wavelength=0.55,
        )
        assert_allclose(dist, 17.765903028537014)

    def test_AOI(self, set_test_backend, cooke_triplet):
        """Test the angle of incidence operand using CookeTriplet."""

        # Test AOI on first surface (spherical)
        data_1 = {
            "optic": cooke_triplet,
            "surface_number": 1,
            "Hx": 0.0,
            "Hy": 0.5,
            "Px": 0.0,
            "Py": 0.0,
            "wavelength": 0.55,
        }
        aoi_1 = operand.RayOperand.AOI(**data_1)

        data_2 = {
            "optic": cooke_triplet,
            "surface_number": 7,
            "Hx": 0.0,
            "Hy": 1.0,  # Maximum field
            "Px": 0.0,
            "Py": 0.0,
            "wavelength": 0.55,
        }
        aoi_2 = operand.RayOperand.AOI(**data_2)

        data_3 = {
            "optic": cooke_triplet,
            "surface_number": 7,
            "Hx": 0.0,
            "Hy": 0.0,
            "Px": 0.0,
            "Py": 1.0,  # Marginal ray
            "wavelength": 0.55,
        }
        aoi_3 = operand.RayOperand.AOI(**data_3)

        assert_allclose(aoi_1, 4.751694988282298e000)
        assert_allclose(aoi_2, 1.898548831778711e001)
        assert_allclose(aoi_3, 5.764367266821943e000)

        assert aoi_1
        aoi_2
        aoi_3 > 0.0


class TestLensOperand:
    def setup_method(self):
        self.optic = Optic()
        self.optic.set_aperture(aperture_type="EPD", value=20.0)
        self.optic.surfaces.add(index=0, thickness=be.inf)
        self.optic.surfaces.add(
            index=1, thickness=10.0, is_stop=True
        )  # dummy, stop surface
        self.optic.wavelengths.add(value=0.550, is_primary=True)
        self.optic.fields.set_type(field_type="angle")
        self.optic.fields.add(y=0.0)

    def test_edge_thickness_simple_biconvex(self, set_test_backend):
        """
        Test the edge thickness calculation for a simple biconvex lens
        with identical semi-apertures.
        """

        self.optic.surfaces.add(index=2, radius=50.0, thickness=5.0, material="N-BK7")
        self.optic.surfaces.add(index=3, radius=-50.0, thickness=100.0, material="air")
        self.optic.surfaces.add(index=4)

        self.optic.updater.update_paraxial()

        sa1 = self.optic.surfaces[2].semi_aperture
        sa2 = self.optic.surfaces[3].semi_aperture
        semi_aperture = be.maximum(sa1, sa2)

        r1 = 50.0
        r2 = -50.0
        t = 5.0
        r_sq = semi_aperture**2

        sag1 = r_sq / (r1 * (1 + be.sqrt(1 - r_sq / r1**2)))
        sag2 = r_sq / (r2 * (1 + be.sqrt(1 - r_sq / r2**2)))
        expected_edge_thickness = t - sag1 + sag2

        edge_thickness = LensOperand.edge_thickness(self.optic, surface_number=2)
        assert_allclose(edge_thickness, expected_edge_thickness)

    def test_edge_thickness_auto_initializes_semi_apertures(self, set_test_backend):
        self.optic.surfaces.add(index=2, radius=50.0, thickness=5.0, material="N-BK7")
        self.optic.surfaces.add(index=3, radius=-50.0, thickness=100.0, material="air")
        self.optic.surfaces.add(index=4)

        # No explicit updater.update_paraxial() call on purpose.
        assert self.optic.surfaces[2].semi_aperture is None
        assert self.optic.surfaces[3].semi_aperture is None

        edge_thickness = LensOperand.edge_thickness(self.optic, surface_number=2)

        assert self.optic.surfaces[2].semi_aperture is not None
        assert self.optic.surfaces[3].semi_aperture is not None
        assert be.to_numpy(edge_thickness).ndim == 0

    @pytest.mark.skipif(
        "torch" not in be.list_available_backends(), reason="Requires the Torch backend"
    )
    @pytest.mark.parametrize("set_test_backend", ["torch"], indirect=True)
    def test_edge_thickness_gradient(self, set_test_backend):
        """The scalar keeps the Torch graph from the radius."""
        import torch

        self.optic.surfaces.add(index=2, radius=50.0, thickness=5.0, material="N-BK7")
        self.optic.surfaces.add(index=3, radius=-50.0, thickness=100.0, material="air")
        self.optic.surfaces.add(index=4)
        self.optic.surfaces[2].semi_aperture = 10.0
        self.optic.surfaces[3].semi_aperture = 10.0
        radius = torch.tensor(50.0, dtype=torch.float64, requires_grad=True)
        self.optic.surfaces[2].geometry.radius = radius

        edge_thickness = LensOperand.edge_thickness(self.optic, surface_number=2)
        (gradient,) = torch.autograd.grad(edge_thickness, radius)

        # At the semi-aperture h, the edge thickness is
        # t - (R - sqrt(R**2 - h**2)) + sag2. Its derivative with respect to
        # R is R / sqrt(R**2 - h**2) - 1.
        assert_allclose(gradient, 50.0 / be.sqrt(50.0**2 - 10.0**2) - 1.0)

    def test_edge_thickness_plano_concave(self, set_test_backend):
        self.optic.surfaces.add(index=2, radius=be.inf, thickness=2.0, material="N-BK7")
        self.optic.surfaces.add(index=3, radius=50.0, thickness=100.0, material="air")
        self.optic.surfaces.add(index=4)

        self.optic.updater.update_paraxial()

        r2 = 50.0
        t = 2.0
        semi_aperture = 10.0

        sag1 = 0.0
        sag2 = r2 - be.sqrt(r2**2 - semi_aperture**2)
        expected_edge_thickness = t - sag1 + sag2

        edge_thickness = LensOperand.edge_thickness(self.optic, surface_number=2)

        assert_allclose(edge_thickness, expected_edge_thickness)

    def test_edge_thickness_different_semi_apertures(self, set_test_backend):
        # add a lens with two surfaces having different semi apts
        self.optic.surfaces.add(index=2, radius=50.0, thickness=5.0, material="N-BK7")
        self.optic.surfaces.add(index=3, radius=-50.0, thickness=100.0, material="air")
        self.optic.surfaces.add(index=4)

        self.optic.updater.update_paraxial()
        self.optic.surfaces[2].semi_aperture = 10.0
        self.optic.surfaces[3].semi_aperture = 8.0

        # expected value calculation
        r1 = 50.0
        r2 = -50.0
        t = 5.0
        semi_aperture = 10.0

        sag1 = r1 - be.sqrt(r1**2 - semi_aperture**2)
        sag2 = r2 + be.sqrt(r2**2 - semi_aperture**2)
        expected_edge_thickness = t - sag1 + sag2

        edge_thickness = LensOperand.edge_thickness(self.optic, surface_number=2)

        assert_allclose(edge_thickness, expected_edge_thickness)

    def test_edge_thickness_aspheric_surface(self, set_test_backend):
        # add an aspheric surface to the lens
        coeffs = [1e-5]
        self.optic.surfaces.add(
            index=2,
            surface_type="even_asphere",
            radius=50.0,
            thickness=5.0,
            material="N-BK7",
            coefficients=coeffs,
        )
        self.optic.surfaces.add(index=3, radius=-50.0, thickness=100.0, material="air")
        self.optic.surfaces.add(index=4)

        self.optic.updater.update_paraxial()

        sa1 = self.optic.surfaces[2].semi_aperture
        sa2 = self.optic.surfaces[3].semi_aperture
        semi_aperture = be.maximum(sa1, sa2)

        r1 = 50.0
        r2 = -50.0
        t = 5.0

        r2_val = semi_aperture**2
        sag1_base = r2_val / (r1 * (1 + be.sqrt(1 - r2_val / r1**2)))
        sag1_asphere = coeffs[0] * r2_val
        sag1 = sag1_base + sag1_asphere

        sag2 = r2 + be.sqrt(r2**2 - semi_aperture**2)
        expected_edge_thickness = t - sag1 + sag2

        edge_thickness = LensOperand.edge_thickness(self.optic, surface_number=2)

        assert_allclose(edge_thickness, expected_edge_thickness)


class TestOperand:
    def test_get_value(self, set_test_backend, hubble):
        input_data = {"optic": hubble}
        op = operand.Operand(
            operand_type="f2",
            target=1,
            weight=1,
            input_data=input_data,
        )
        assert_allclose(op.value, 57600.080998403595)

    def test_invalid_operand(self, set_test_backend, hubble):
        input_data = {"optic": hubble}
        op = operand.Operand(
            operand_type="f3",
            target=1,
            weight=1,
            input_data=input_data,
        )
        with pytest.raises(ValueError):
            op.value

    def test_delta(self, set_test_backend, hubble):
        input_data = {"optic": hubble}
        op = operand.Operand(
            operand_type="f2",
            target=5000,
            weight=1,
            input_data=input_data,
        )
        assert_allclose(op.delta(), 52600.080998403595)

    def test_fun(self, set_test_backend, hubble):
        input_data = {"optic": hubble}
        op = operand.Operand(
            operand_type="f2",
            target=1e5,
            weight=1.5,
            input_data=input_data,
        )
        assert_allclose(op.fun(), -63599.87850239461)

    def test_reregister_operand(self, set_test_backend):
        try:
            operand.operand_registry._registry.pop("f3")
        except KeyError:
            pass

        operand.operand_registry.register("f3", lambda x: x)
        with pytest.raises(ValueError):
            operand.operand_registry.register("f3", lambda x: x)

    def test_contains(self, set_test_backend):
        assert "f1" in operand.operand_registry
        assert "invalid" not in operand.operand_registry

    def test_repr(self, set_test_backend):
        assert isinstance(repr(operand.operand_registry), str)

    def test_invalid_bounds(self, set_test_backend):
        with pytest.raises(ValueError):
            operand.Operand(operand_type="f1", min_val=1, max_val=0)

    def test_invalid_bounds_and_target(self, set_test_backend):
        with pytest.raises(ValueError):
            operand.Operand(operand_type="f1", min_val=1, max_val=0, target=1)

    def test_delta_ineq(self, set_test_backend):
        input_data = {"optic": HubbleTelescope()}
        op = operand.Operand(
            operand_type="f2",
            min_val=1e6,
            max_val=1e11,
            weight=1,
            input_data=input_data,
        )
        hubble = HubbleTelescope()
        f2 = hubble.paraxial.f2()

        # check on the lower bound
        assert_allclose(op.delta_ineq(), 1e6 - f2)

        op = operand.Operand(
            operand_type="f2",
            min_val=0,
            max_val=1,
            weight=1,
            input_data=input_data,
        )

        # check on the upper bound
        assert_allclose(op.delta_ineq(), f2 - 1)

    def test_delta_ineq_no_bounds(self, set_test_backend):
        input_data = {"optic": HubbleTelescope()}
        op = operand.Operand(operand_type="f2", weight=1, input_data=input_data)
        assert_allclose(op.delta_ineq(), 0)

    def test_delta_with_bounds(self, set_test_backend):
        input_data = {"optic": HubbleTelescope()}
        op = operand.Operand(
            operand_type="f2",
            min_val=1e6,
            max_val=1e11,
            weight=1,
            input_data=input_data,
        )
        hubble = HubbleTelescope()
        f2 = hubble.paraxial.f2()

        # check on the lower bound
        assert_allclose(op.delta(), 1e6 - f2)

        op = operand.Operand(
            operand_type="f2",
            min_val=0,
            max_val=1,
            weight=1,
            input_data=input_data,
        )

        # check on the upper bound
        assert_allclose(op.delta(), f2 - 1)

    def test_invalid_delta(self, set_test_backend):
        input_data = {"optic": HubbleTelescope()}
        op = operand.Operand(operand_type="f2", input_data=input_data)
        # manually remove target to make the operand invalid
        op.target = None
        with pytest.raises(ValueError):
            op.delta()


class TestOperandManager:
    def test_add(self, set_test_backend):
        manager = operand.OperandManager()
        manager.add("f1", 1)
        assert len(manager) == 1

    def test_clear(self, set_test_backend):
        manager = operand.OperandManager()
        manager.add("f1", 1)
        manager.clear()
        assert len(manager) == 0

    def test_iter(self, set_test_backend):
        manager = operand.OperandManager()
        manager.add("f1", 1)
        manager.add("f2", 1)
        for op in manager:
            assert isinstance(op, operand.Operand)

    def test_nested_iteration(self, set_test_backend):
        manager = operand.OperandManager()
        manager.add("f2", 1)
        manager.add("f1", 2)
        pairs = [(a, b) for a in manager for b in manager]
        first, second = manager
        assert pairs == [
            (first, first),
            (first, second),
            (second, first),
            (second, second),
        ]

    def test_next_on_the_manager(self, set_test_backend):
        """``next(manager)`` walks the operands after ``iter(manager)``."""
        manager = operand.OperandManager()
        manager.add("f2", 1)
        manager.add("f1", 2)
        for _ in range(2):
            iter(manager)
            assert next(manager) is manager[0]
            assert next(manager) is manager[1]
            with pytest.raises(StopIteration):
                next(manager)

    def test_getitem(self, set_test_backend):
        manager = operand.OperandManager()
        manager.add("f1", 1)
        assert isinstance(manager[0], operand.Operand)

    def test_setitem(self, set_test_backend):
        manager = operand.OperandManager()
        manager.add("f1", 1)
        manager[0] = operand.Operand(
            operand_type="f2",
            target=1,
            weight=1,
            input_data={},
        )
        assert len(manager) == 1

    def test_len(self, set_test_backend):
        manager = operand.OperandManager()
        manager.add("f1", 1)
        manager.add("f2", 1)
        assert len(manager) == 2

    def test_getitem_error(self, set_test_backend):
        manager = operand.OperandManager()
        with pytest.raises(IndexError):
            manager[0]

    def test_setitem_invalid_type(self, set_test_backend):
        manager = operand.OperandManager()
        manager.add("f1", 1)
        with pytest.raises(ValueError):
            manager[0] = 1

    def test_delitem(self, set_test_backend):
        manager = operand.OperandManager()
        manager.add("f1", 1)
        del manager[0]
        assert len(manager) == 0
