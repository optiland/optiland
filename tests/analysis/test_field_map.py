"""Numerical and plotting checks for full-field aberration maps."""

from __future__ import annotations

from math import isclose, pi

import matplotlib.pyplot as plt
import numpy as np
import pytest

import optiland.backend as be
from optiland.analysis import FieldMap, RmsSpotSizeVsField, SpotDiagram
from optiland.analysis.field_map import (
    FieldMapMetric,
    MetricValue,
    RmsSpotMetric,
    RmsWavefrontMetric,
    ZernikeVectorMetric,
)
from optiland.optic import Optic
from optiland.physical_apertures import RadialAperture
from optiland.wavefront import OPD, ZernikeOPD
from tests.utils import assert_allclose


class _CoordinateMetric(FieldMapMetric):
    name = "Coordinate test"
    unit = "test units"
    is_vector = False

    def evaluate(self, optic, Hx, Hy, wavelength):
        if Hx < 0 and Hy == 0:
            raise ValueError("simulated trace failure")
        return MetricValue(10 * Hx + Hy + wavelength)


def _get_value(result, hx, hy, key="magnitude"):
    data = result.data[result.optic.primary_wavelength]
    matches = (abs(data["Hx"] - hx) < 1e-7) & (abs(data["Hy"] - hy) < 1e-7)
    assert int(be.sum(matches)) == 1
    return data[key][matches][0].item()


def _singlet(dy=0.0, aperture=None):
    lens = Optic()
    lens.surfaces.add(index=0, z=0)
    lens.surfaces.add(index=1, z=150, radius=35, material="N-SF11", is_stop=True)
    lens.surfaces.add(index=2, z=157, radius=-55, y=dy, aperture=aperture)
    lens.surfaces.add(index=3, z=188.53)
    lens.set_aperture(aperture_type="EPD", value=10)
    lens.fields.set_type("object_height")
    lens.fields.add(y=0)
    lens.fields.add(y=5)
    for wavelength in (0.4861, 0.5876, 0.6563):
        lens.wavelengths.add(value=wavelength, is_primary=(wavelength == 0.5876))
    return lens


@pytest.mark.parametrize(("shape", "size"), [("circle", 81), ("square", 121)])
def test_grid_and_failed_field(set_test_backend, shape, size):
    lens = _singlet()
    result = FieldMap(lens, _CoordinateMetric(), wavelengths="all", shape=shape)
    assert list(result.data) == [w.value for w in result.wavelengths]
    for wavelength, data in result.data.items():
        hx, hy, mag, angle = (data[k] for k in ("Hx", "Hy", "magnitude", "angle"))
        assert len(hx) == size
        failed = (hx < 0) & (hy == 0)
        assert be.all(be.isnan(mag[failed]))
        assert be.all(be.isnan(angle))
        assert_allclose(mag[~failed], 10 * hx[~failed] + hy[~failed] + wavelength)
    assert isclose(_get_value(result, 0.6, 0.8), 6.8 + lens.primary_wavelength)


@pytest.mark.parametrize("metric_type", [RmsSpotMetric, RmsWavefrontMetric])
def test_radial_scalar_symmetry(set_test_backend, metric_type):
    lens = _singlet()
    result = FieldMap(lens, metric_type(), num_points=11)
    values = [
        _get_value(result, x, y)
        for x, y in [(1, 0), (0, 1), (-1, 0), (0, -1), (0.6, 0.8), (-0.8, 0.6)]
    ]
    assert values[0] > 0
    assert_allclose(be.array(values), be.array([values[0]] * len(values)), rtol=1e-6)


def test_spot_vs_field_with_coincident_references(set_test_backend):
    lens = Optic()
    lens.surfaces.add(index=0, thickness=be.inf)
    lens.surfaces.add(
        index=1,
        surface_type="paraxial",
        f=50,
        thickness=60,
        is_stop=True,
    )
    lens.surfaces.add(index=2)
    lens.set_aperture(aperture_type="EPD", value=2)
    lens.fields.set_type(field_type="angle")
    lens.fields.add(y=0)
    lens.fields.add(y=0.01)
    lens.wavelengths.add(value=0.5876, is_primary=True)
    legacy = RmsSpotSizeVsField(lens, num_fields=3, wavelengths="primary")
    result = FieldMap(lens, RmsSpotMetric(), num_points=5)
    actual = [_get_value(result, 0, hy) for hy in (0, 0.5, 1)]
    expected = [row[0].item() * 1e3 for row in legacy.rms_spot_radius()]
    assert min(actual) > 0
    assert_allclose(be.array(actual), be.array(expected), rtol=1e-9, atol=0)


def test_spot_uses_centroid_for_aberrated_lens(set_test_backend):
    lens = _singlet()
    wl = lens.primary_wavelength
    spot = SpotDiagram(lens, fields=[(0, 1)], wavelengths=[wl], reference="centroid")
    value = RmsSpotMetric().evaluate(lens, 0, 1, wl)
    assert isclose(
        value.magnitude, spot.rms_spot_radius()[0][0].item() * 1e3, rel_tol=1e-9
    )


def test_wavefront_matches_opd_rms(set_test_backend):
    lens = _singlet()
    wl = lens.primary_wavelength
    expected = OPD(lens, (0.3, 0.5), wl, num_rays=6).rms()
    observed = RmsWavefrontMetric().evaluate(lens, 0.3, 0.5, wl)
    assert isclose(observed.magnitude, expected.item(), rel_tol=1e-9)


def test_astigmatism_follows_field_azimuth(set_test_backend):
    lens = _singlet()
    result = FieldMap(lens, ZernikeVectorMetric("astigmatism"), num_points=5)
    assert abs(_get_value(result, 0, 0)) < 1e-8
    for hx, hy in [(1, 0), (0, 1), (-0.5, 0.5), (0.5, 0.5)]:
        assert _get_value(result, hx, hy) > 1e-3
        theta = _get_value(result, hx, hy, "angle")
        azimuth = np.arctan2(hy, hx)
        error = (theta - azimuth + pi / 4) % (pi / 2) - pi / 4
        assert abs(error) < pi / 180


def test_coma_reconstructs_the_signed_coefficients(set_test_backend):
    lens = _singlet()
    wl = lens.primary_wavelength
    fit = ZernikeOPD(lens, (0.6, -0.8), wl)
    coma = ZernikeVectorMetric("coma").evaluate(lens, 0.6, -0.8, wl)
    assert coma.magnitude > 1e-3
    components = coma.magnitude * be.array([np.cos(coma.angle), np.sin(coma.angle)])
    assert_allclose(components, fit.coeffs[6:8], atol=1e-10, rtol=0)


def test_decenter_breaks_radial_symmetry(set_test_backend):
    lens = _singlet(dy=1.0)
    result = FieldMap(lens, RmsSpotMetric(), num_points=5)
    upper, lower = (_get_value(result, 0, hy) for hy in (1, -1))
    assert abs(upper - lower) > 1  # µm


@pytest.mark.parametrize(
    "metric", [RmsSpotMetric(), RmsWavefrontMetric(), ZernikeVectorMetric("coma")]
)
def test_fully_blocked_field_is_nan(set_test_backend, metric):
    lens = _singlet(aperture=RadialAperture(r_min=100, r_max=101))
    result = FieldMap(lens, metric, num_points=3)
    assert be.all(be.isnan(result.data[lens.primary_wavelength]["magnitude"]))


def test_scalar_plot_on_existing_figure(set_test_backend, monkeypatch):
    lens = _singlet()
    result = FieldMap(lens, _CoordinateMetric(), wavelengths="all", num_points=3)
    fig = plt.figure()
    old_ax = fig.add_subplot()
    monkeypatch.setattr(plt, "show", lambda: pytest.fail("unexpected plt.show()"))
    try:
        embedded, axes = result.view(fig_to_plot_on=fig, show=False)
        assert embedded is fig
        assert old_ax not in fig.axes
        assert len(axes) == 3
        assert len(fig.axes) == 6  # three maps and three colorbars
        assert all(len(ax.collections[0].get_offsets()) == 4 for ax in axes)
        assert all(ax.get_aspect() == 1 for ax in axes)
        fig.canvas.draw()
    finally:
        plt.close(fig)


def test_vector_plot_has_centered_segments_and_scale(set_test_backend):
    lens = _singlet()
    result = FieldMap(lens, ZernikeVectorMetric("astigmatism"), num_points=3)
    fig, ax = result.view(show=False)
    try:
        data = result.data[lens.primary_wavelength]
        segments = np.array(ax.collections[0].get_segments())
        valid = (data["magnitude"] > 0) & be.isfinite(data["angle"])
        expected = be.to_numpy(be.stack((data["Hx"][valid], data["Hy"][valid]), axis=1))
        np.testing.assert_allclose(segments.mean(axis=1), expected, atol=1e-14)
        assert isclose(
            np.linalg.norm(segments[:, 1] - segments[:, 0], axis=1).max(), 0.75
        )
        assert len(ax.artists) == 1  # scale bar
        fig.canvas.draw()
    finally:
        plt.close(fig)
