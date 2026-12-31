"""C1d: flux_sq accumulation, variance and relative-error maps, report quote.

Kramer Harrison, 2026
"""

from __future__ import annotations

from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pytest

import optiland.backend as be
from optiland.backend.utils import to_numpy
from optiland.coordinate_system import CoordinateSystem
from optiland.nonsequential import (
    CollimatedSourceConfig,
    IrradianceDetectorConfig,
    NSQScene,
    Spectrum,
)
from optiland.nonsequential.detectors.far_field import FarFieldDetector
from optiland.nonsequential.detectors.irradiance import IrradianceDetector
from optiland.nonsequential.detectors.spectral import SpectralDetector
from optiland.nonsequential.results.far_field_pattern import FarFieldPattern
from optiland.nonsequential.results.irradiance_map import IrradianceMap
from optiland.nonsequential.results.spectral_result import SpectralResult


def _rays(x, flux, direction=(0.0, 0.0, 1.0), wavelength=0.55):
    """Minimal ray bundle: rays at z=0 on the detector plane."""
    n = len(x)
    full = lambda v: be.array(np.full(n, float(v)))  # noqa: E731
    return SimpleNamespace(
        x=be.array(np.asarray(x, dtype=float)),
        y=full(0.0),
        z=full(0.0),
        L=full(direction[0]),
        M=full(direction[1]),
        N=full(direction[2]),
        flux=be.array(np.asarray(flux, dtype=float)),
        wavelength=full(wavelength),
    )


def _record(det, x, flux, **kw):
    rays = _rays(x, flux, **kw)
    det.record(rays, be.zeros(len(x)), be.ones(len(x)) > 0)


# ---------------------------------------------------------------------------
# flux_sq, hand-built
# ---------------------------------------------------------------------------


def test_irradiance_hard_flux_sq_is_sum_of_squared_weights(set_test_backend):
    det = IrradianceDetector(
        CoordinateSystem(), width=2.0, height=1.0, num_pixels_x=2, num_pixels_y=1,
        splat="hard",
    )
    _record(det, [-0.5, -0.5, 0.5], [0.5, 0.3, 0.2])
    res = det.get_result()
    np.testing.assert_allclose(res.flux_sq, [[0.5**2 + 0.3**2, 0.2**2]], atol=1e-15)
    np.testing.assert_allclose(res.flux, [[0.8, 0.2]], atol=1e-15)


def test_irradiance_bilinear_flux_sq_squares_each_splat_term(set_test_backend):
    det = IrradianceDetector(
        CoordinateSystem(), width=2.0, height=1.0, num_pixels_x=2, num_pixels_y=1,
        splat="bilinear",
    )
    # x=0 sits on the pixel boundary: weights 0.5 / 0.5 (y exactly centred).
    _record(det, [0.0], [0.6])
    res = det.get_result()
    np.testing.assert_allclose(res.flux, [[0.3, 0.3]], atol=1e-15)
    np.testing.assert_allclose(res.flux_sq, [[0.3**2, 0.3**2]], atol=1e-15)


def test_irradiance_flux_sq_is_detached_and_reset(set_test_backend):
    det = IrradianceDetector(
        CoordinateSystem(), width=2.0, height=1.0, num_pixels_x=2, num_pixels_y=1,
        splat="bilinear",
    )
    _record(det, [-0.5], [1.0])
    assert isinstance(det.get_result().flux_sq, np.ndarray)
    det.reset()
    assert not det.get_result().flux_sq.any()


def test_far_field_flux_sq_hand_built():
    det = FarFieldDetector(
        CoordinateSystem(), theta_max_deg=90.0, num_bins_theta=3, num_bins_phi=2
    )
    # Two on-axis rays (theta=0 -> bin 0) with different weights, one at 45 deg.
    s = np.sqrt(0.5)
    rays = SimpleNamespace(
        L=np.array([0.0, 0.0, s]),
        M=np.array([0.0, 0.0, 0.0]),
        N=np.array([1.0, 1.0, s]),
        flux=np.array([0.5, 0.3, 0.2]),
    )
    det.record(rays, np.zeros(3), np.ones(3, dtype=bool))
    res = det.get_result()
    assert res.flux.sum() == pytest.approx(1.0)
    assert res.flux_sq.sum() == pytest.approx(0.25 + 0.09 + 0.04)
    assert res.flux_sq.max() == pytest.approx(0.25 + 0.09)  # shared bin


def test_spectral_flux_sq_hand_built():
    det = SpectralDetector(
        CoordinateSystem(), width=2.0, height=1.0, num_pixels_x=2, num_pixels_y=1,
        wavelength_bins=np.array([0.4, 0.5, 0.6]), splat="hard",
    )
    _record(det, [-0.5, -0.5], [0.5, 0.3], wavelength=0.45)
    _record(det, [-0.5], [0.2], wavelength=0.55)
    res = det.get_result()
    np.testing.assert_allclose(res.flux[0, 0], [0.8, 0.2], atol=1e-15)
    np.testing.assert_allclose(res.flux_sq[0, 0], [0.34, 0.04], atol=1e-15)


# ---------------------------------------------------------------------------
# far-field plot
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_phi", [1, 36, 360])
def test_far_field_plot_shows_the_intensity_for_any_number_of_azimuth_bins(num_phi):
    """1 W spread evenly over a hemisphere is 1 / (2 pi) W/sr at every angle."""
    num_theta, rays_per_theta = 9, 360
    # One ray in each 1 deg azimuth step of each polar bin, with the flux that a
    # uniform hemisphere sends into its solid angle.
    edges = np.radians(np.linspace(0.0, 90.0, num_theta + 1))
    theta = np.repeat(0.5 * (edges[:-1] + edges[1:]), rays_per_theta)
    phi = np.tile(np.radians(np.arange(rays_per_theta) - 179.5), num_theta)
    share = np.cos(edges[:-1]) - np.cos(edges[1:])
    rays = SimpleNamespace(
        L=np.sin(theta) * np.cos(phi),
        M=np.sin(theta) * np.sin(phi),
        N=np.cos(theta),
        flux=np.repeat(share / rays_per_theta, rays_per_theta),
    )
    det = FarFieldDetector(CoordinateSystem(), 90.0, num_theta, num_phi)
    det.record(rays, np.zeros(theta.size), np.ones(theta.size, dtype=bool))
    pattern = det.get_result()

    fig = pattern.plot()
    line = fig.axes[0].lines[0]
    np.testing.assert_allclose(line.get_xdata(), np.arange(5.0, 90.0, 10.0))
    # The bin solid angle is a midpoint value, 0.13 % off for 10 deg bins.
    np.testing.assert_allclose(line.get_ydata(), 1.0 / (2.0 * np.pi), rtol=2e-3)
    assert "mean over phi" in fig.axes[0].get_ylabel()
    plt.close(fig)


# ---------------------------------------------------------------------------
# variance and relative_error
# ---------------------------------------------------------------------------


def _map(flux, flux_sq, n):
    flux = np.asarray(flux, dtype=float)
    return IrradianceMap(
        irradiance=flux.copy(),
        x_coords=np.arange(flux.shape[1]),
        y_coords=np.arange(flux.shape[0]),
        total_flux=float(flux.sum()),
        num_rays_hit=1,
        data=flux.ravel(),
        flux_sq=np.asarray(flux_sq, dtype=float),
        num_rays_launched=n,
    )


def test_variance_formula_fixed_n_estimator():
    res = _map([[0.8, 0.2, 0.0]], [[0.34, 0.04, 0.0]], n=10)
    np.testing.assert_allclose(
        res.variance, [[0.34 - 0.64 / 10, 0.04 - 0.04 / 10, 0.0]], atol=1e-15
    )


def test_variance_falls_back_to_flux_sq_when_n_unknown():
    res = _map([[0.8, 0.2]], [[0.34, 0.04]], n=0)
    np.testing.assert_allclose(res.variance, [[0.34, 0.04]])


def test_variance_clipped_at_zero():
    # Every one of N rays lands here with equal weight: zero variance.
    n, w = 100, 0.01
    res = _map([[n * w]], [[n * w * w]], n=n)
    assert res.variance[0, 0] == pytest.approx(0.0, abs=1e-18)
    res = _map([[1.0]], [[0.0]], n=2)  # round-off-style negative -> 0
    assert res.variance[0, 0] == 0.0


def test_relative_error_nan_on_unlit_bins():
    res = _map([[0.8, 0.0]], [[0.34, 0.0]], n=10)
    rel = res.relative_error
    assert rel[0, 0] == pytest.approx(np.sqrt(0.34 - 0.064) / 0.8)
    assert np.isnan(rel[0, 1])


def test_results_without_variance_data_report_none():
    res = IrradianceMap(
        irradiance=np.zeros((1, 1)), x_coords=np.zeros(1), y_coords=np.zeros(1),
        total_flux=0.0, num_rays_hit=0,
    )
    assert res.variance is None and res.relative_error is None
    ff = FarFieldPattern(np.zeros((1, 1)), np.zeros(1), np.zeros(1), 0.0, 0)
    assert ff.variance is None and ff.relative_error is None
    sp = SpectralResult(
        np.zeros((1, 1, 1)), np.zeros(1), np.zeros(1), np.zeros(1), 0.0, 0
    )
    assert sp.variance is None and sp.relative_error is None


# ---------------------------------------------------------------------------
# End to end: N is handed to the results; report quotes the median error
# ---------------------------------------------------------------------------


def _half_beam_scene(num_rays_flux: float = 1.0) -> NSQScene:
    scene = NSQScene()
    scene.add_source(
        "S",
        CoordinateSystem(),
        CollimatedSourceConfig(
            spectrum=Spectrum.monochromatic(0.55),
            total_flux=num_rays_flux,
            aperture_radius=1.0,
        ),
    )
    scene.add_detector(
        "D",
        CoordinateSystem(z=5.0),
        IrradianceDetectorConfig(
            width=4.0, height=4.0, num_pixels_x=2, num_pixels_y=1, splat="hard"
        ),
    )
    return scene


def test_trace_hands_ray_count_to_results_and_variance_is_binomial():
    n = 20_000
    result = _half_beam_scene().trace(num_rays=n, seed=3)
    det = result.detectors["D"]
    assert det.num_rays_launched == n
    # Equal weights w = 1/N, half the rays per bin: relative error of the
    # sum is sqrt((1 - p) / (N p)) with p = 1/2.
    expected = np.sqrt(0.5 / (n * 0.5))
    # The aperture is a disc centred on the pixel boundary, so p = 1/2 per bin.
    np.testing.assert_allclose(det.relative_error[0], expected, rtol=0.05)


def test_report_quotes_median_relative_error():
    result = _half_beam_scene().trace(num_rays=20_000, seed=3)
    diag = result.diagnostics.detectors[0]
    assert diag.median_relative_error == pytest.approx(
        float(np.nanmedian(result.detectors["D"].relative_error))
    )
    assert "median rel. error" in result.report()


def test_report_omits_quote_without_variance_data():
    from optiland.nonsequential.diagnostics import DetectorDiagnostic, Diagnostics

    diag = Diagnostics(
        detectors=(
            DetectorDiagnostic("D", 10, 4, 2.5, True, 1000),
        )
    )
    assert "median rel. error" not in diag.report()
    assert to_numpy(np.zeros(1)).size == 1
