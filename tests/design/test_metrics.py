"""Tests for the metric registry: each metric against its source."""

from __future__ import annotations

import numpy as np
import pytest

import optiland.backend as be
from optiland.analysis import Distortion, LateralColor, RelativeIllumination
from optiland.design import Metric, MetricRegistry, Sample, metric_registry
from optiland.distribution import UniformDistribution
from optiland.mtf import FFTMTF
from optiland.optic import Optic
from optiland.optimization.operand.operand import operand_registry
from optiland.physical_apertures import RadialAperture
from optiland.samples.objectives import CookeTriplet
from optiland.wavefront import Wavefront

NAMES = [
    "efl_mm",
    "fno",
    "hfov_deg",
    "ttl_mm",
    "bfd_mm",
    "rms_spot_um",
    "rms_wfe_waves",
    "mtf",
    "max_distortion_pct",
    "min_relative_illumination",
    "lateral_color_um",
    "min_center_thickness_mm",
    "min_edge_thickness_mm",
]


def tir_lens(epd=16.0):
    """A plano-convex lens whose rim rays undergo total internal reflection."""
    lens = Optic()
    lens.surfaces.add(index=0, radius=be.inf, thickness=be.inf)
    lens.surfaces.add(
        index=1, radius=be.inf, thickness=5, material="N-BK7", is_stop=True
    )
    lens.surfaces.add(index=2, radius=-9, thickness=20)
    lens.surfaces.add(index=3)
    lens.set_aperture("EPD", epd)
    lens.fields.set_type("angle")
    lens.fields.add(y=0)
    lens.fields.add(y=5)
    lens.wavelengths.add(0.55, is_primary=True)
    return lens


def measure(name, lens, **options):
    return metric_registry.get(name).measure(lens, **options)


def values(samples):
    return np.array([s.value for s in samples])


def test_registry_holds_the_version_one_metrics(set_test_backend):
    assert [m.name for m in metric_registry] == NAMES
    for metric in metric_registry:
        assert metric.name in metric_registry
        assert metric.description
        assert metric.operands is None


def test_registry_rejects_unknown_and_duplicate():
    registry = MetricRegistry()
    metric = Metric("x", "mm", "A length.", lambda optic: [], {})
    registry.register(metric)
    assert registry.get("x") is metric
    with pytest.raises(ValueError, match="already"):
        registry.register(metric)
    with pytest.raises(ValueError, match="Did you mean: rms_spot_um"):
        metric_registry.get("rms_spot")


@pytest.mark.parametrize(
    ("name", "expected", "atol"),
    [("efl_mm", 49.99978, 1e-4), ("fno", 5.0, 1e-4), ("ttl_mm", 60.17675, 1e-4)],
)
def test_reference_values(set_test_backend, name, expected, atol):
    (sample,) = measure(name, CookeTriplet())
    assert sample.value == pytest.approx(expected, abs=atol)


def test_first_order_against_sources(set_test_backend):
    lens = CookeTriplet()
    assert values(measure("efl_mm", lens))[0] == pytest.approx(
        float(be.to_numpy(lens.paraxial.f2()))
    )
    assert values(measure("fno", lens))[0] == pytest.approx(
        float(be.to_numpy(lens.paraxial.FNO()))
    )
    assert values(measure("bfd_mm", lens))[0] == pytest.approx(42.20778, abs=1e-4)


def test_every_metric_has_a_plain_label():
    for metric in metric_registry:
        assert metric.label != metric.name
        assert "_" not in metric.label
    unnamed = Metric("custom", "", "A metric.", lambda optic: [], {})
    assert unnamed.label == "custom"


def test_hfov_is_the_chief_ray_angle(set_test_backend):
    (sample,) = measure("hfov_deg", CookeTriplet())
    assert sample.value == pytest.approx(20.0, abs=1e-4)
    assert sample.field == (0.0, 1.0)


def test_hfov_ignores_rim_rays_that_fail(set_test_backend):
    (sample,) = measure("hfov_deg", tir_lens())
    assert sample.value == pytest.approx(5.0, abs=1e-4)


@pytest.mark.parametrize("angle", [0.15, 5.0, 25.0])
def test_hfov_keeps_its_digits_in_float32(set_test_backend, angle):
    if be.get_backend() == "torch":
        be.set_precision("float32")
    try:
        lens = CookeTriplet()
        lens.fields.fields.clear()
        lens.fields.add(y=angle)
        (sample,) = measure("hfov_deg", lens)
    finally:
        if be.get_backend() == "torch":
            be.set_precision("float64")
    # LensSpec allows a relative shortfall of 1e-6.
    assert sample.value == pytest.approx(angle, rel=8e-7)


def test_hfov_needs_an_object_at_infinity(set_test_backend):
    lens = CookeTriplet()
    lens.surfaces[0].geometry.cs.z = be.array(-100.0)
    with pytest.raises(ValueError, match="infinity"):
        measure("hfov_deg", lens)


@pytest.mark.parametrize("wavelength", ["primary", "all"])
def test_rms_spot_against_operand(set_test_backend, wavelength):
    lens = CookeTriplet()
    samples = measure("rms_spot_um", lens, wavelength=wavelength)
    assert len(samples) == 3 * (1 if wavelength == "primary" else 3)
    operand = operand_registry.get("rms_spot_size")
    for s in samples:
        direct = operand(lens, -1, *s.field, 6, s.wavelength, "hexapolar")
        assert s.value == pytest.approx(1000 * float(be.to_numpy(direct)))


def test_rms_wavefront_against_operand(set_test_backend):
    lens = CookeTriplet()
    samples = measure("rms_wfe_waves", lens)
    operand = operand_registry.get("rms_wavefront")
    assert [s.field for s in samples] == [
        (0.0, 0.0),
        pytest.approx((0.0, 0.7)),
        (0.0, 1.0),
    ]
    for s in samples:
        direct = operand(lens, *s.field, 6, s.wavelength)
        assert s.value == pytest.approx(float(be.to_numpy(direct)))


def test_mtf_against_fft_mtf_on_both_azimuths(set_test_backend):
    # At the frequencies where FFTMTF has a sample, the metric returns it.
    lens = CookeTriplet()
    source = FFTMTF(lens, wavelength=0.55, num_rays=128)
    for k in range(3):
        for azimuth, steps, curve in (
            ("tangential", source.freq_tang[k], source.mtf[k][0]),
            ("sagittal", source.freq_sag[k], source.mtf[k][1]),
        ):
            for index in (3, 9):
                frequency = float(be.to_numpy(steps)[index])
                samples = measure("mtf", lens, frequency=frequency)
                sample = samples[2 * k + (azimuth == "sagittal")]
                assert len(samples) == 6
                assert sample.detail == azimuth
                assert sample.wavelength == 0.55
                expected = float(be.to_numpy(curve)[index])
                assert sample.value == pytest.approx(expected, abs=1e-6)


def blurred_triplet(scale):
    lens = CookeTriplet()
    lens.updater.set_radius(lens.surfaces.radii[1] * scale, 1)
    return lens


@pytest.mark.parametrize("scale", [1.0, 1.004, 1.01, 1.03])
def test_mtf_of_a_blurred_lens(set_test_backend, scale):
    # On axis, near kinks of the contrast curve and beyond what the default
    # sampling resolves. The reference is the overlap of two shifted pupils,
    # from a dense trace. Interpolating FFTMTF is off by up to 0.2 here.
    lens = blurred_triplet(scale)
    samples = 400
    axis = (np.arange(samples) + 0.5) / samples * 2 - 1
    x, y = (v.ravel() for v in np.meshgrid(axis, axis))
    slope = abs(float(be.to_numpy(lens.trace_generic(0.0, 0.0, 0.0, 1.0, 0.55).M)[0]))

    for frequency in (7.0, 10.0, 20.0):
        shift = frequency * 0.55e-3 / (2 * slope)
        inside = np.hypot(x, np.abs(y) + shift) <= 1

        def opd(height, inside=inside):
            pupil = UniformDistribution()
            pupil.x, pupil.y = be.array(x[inside]), be.array(height)
            wavefront = Wavefront(lens, [(0.0, 0.0)], [0.55], 1, pupil)
            return be.to_numpy(wavefront.get_data((0.0, 0.0), 0.55).opd)

        phase = 2 * np.pi * (opd(y[inside] + shift) - opd(y[inside] - shift))
        total = np.count_nonzero(np.hypot(x, y) <= 1)
        expected = abs(np.exp(1j * phase).sum()) / total
        measured = measure("mtf", lens, frequency=frequency)[0].value
        assert measured == pytest.approx(expected, abs=0.01)


def test_mtf_of_a_hopeless_blur_is_not_a_number_made_up(set_test_backend):
    with pytest.raises(ValueError, match="too blurred"):
        measure("mtf", blurred_triplet(1.2), frequency=10.0)


@pytest.mark.parametrize("frequency", [400.0, 5000.0])
def test_mtf_above_cutoff_is_zero(set_test_backend, frequency):
    # The on-axis cutoff of this lens is about 364 cycles/mm.
    samples = measure("mtf", CookeTriplet(), frequency=frequency)
    assert np.all(values(samples) == 0.0)


def test_mtf_all_wavelengths(set_test_backend):
    samples = measure("mtf", CookeTriplet(), frequency=50.0, wavelength="all")
    assert sorted({s.wavelength for s in samples}) == [0.48, 0.55, 0.65]
    assert len(samples) == 18


def test_distortion_reference_value(set_test_backend):
    lens = CookeTriplet()
    samples = measure("max_distortion_pct", lens, wavelength="all")
    assert max(values(samples)) == pytest.approx(0.0641, abs=1e-4)
    source = Distortion(lens, "all", 32)
    direct = max(np.abs(be.to_numpy(d)).max() for d in source.data)
    assert max(values(samples)) == pytest.approx(direct)


def test_relative_illumination_against_source(set_test_backend):
    lens = CookeTriplet()
    samples = measure("min_relative_illumination", lens)
    source = RelativeIllumination(lens, num_fields=16)
    ri = be.to_numpy(source.data["relative_illumination"][0])
    assert len(samples) == 16
    assert min(values(samples)) == pytest.approx(ri.min())


def test_unreliable_relative_illumination_is_nan(set_test_backend, monkeypatch):
    def data(self):
        flags = be.array([True, False])
        return {
            "Hy": be.array([0.0, 1.0]),
            "relative_illumination": [be.array([1.0, 0.9])],
            "irradiance": [be.array([1.0, 0.9])],
            "reliable": [flags],
        }

    monkeypatch.setattr(RelativeIllumination, "_generate_data", data)
    good, bad = measure("min_relative_illumination", CookeTriplet(), num_fields=2)
    assert good.value == 1.0
    assert np.isnan(bad.value)
    assert "caustic" in bad.detail


def test_relative_illumination_curved_image_is_a_value_error(set_test_backend):
    lens = CookeTriplet()
    lens.surfaces[-1].geometry = lens.surfaces[1].geometry
    with pytest.raises(ValueError, match="planar"):
        measure("min_relative_illumination", lens)


def test_lateral_color_against_source(set_test_backend):
    lens = CookeTriplet()
    samples = measure("lateral_color_um", lens)
    heights = np.array(
        [
            be.to_numpy(v)
            for v in LateralColor(lens, num_points=16).data["lateral_color"]
        ]
    )
    spread = 1000 * (heights.max(axis=0) - heights.min(axis=0))
    np.testing.assert_allclose(values(samples), spread)


def test_thickness_against_operands(set_test_backend):
    lens = CookeTriplet()
    for name, operand_name in (
        ("min_center_thickness_mm", "center_thickness"),
        ("min_edge_thickness_mm", "edge_thickness"),
    ):
        samples = measure(name, lens)
        assert [s.detail for s in samples] == ["surface 1", "surface 3", "surface 5"]
        operand = operand_registry.get(operand_name)
        for s, number in zip(samples, (1, 3, 5), strict=True):
            direct = operand(CookeTriplet(), number)
            assert s.value == pytest.approx(float(be.to_numpy(direct)))
    assert lens.surfaces[1].semi_aperture is None


@pytest.mark.parametrize("name", ["rms_spot_um", "rms_wfe_waves", "mtf"])
def test_failed_rays_are_nan(set_test_backend, name):
    options = {"frequency": 10.0} if name == "mtf" else {}
    samples = measure(name, tir_lens(), **options)
    assert np.all(np.isnan(values(samples)))
    assert all("trace" in s.detail for s in samples)


def test_failed_rays_make_relative_illumination_nan(set_test_backend):
    samples = measure("min_relative_illumination", tir_lens(), num_fields=3)
    assert np.isnan(values(samples)).any()


@pytest.mark.parametrize("name", ["rms_spot_um", "rms_wfe_waves", "mtf"])
def test_blocked_field_is_nan(set_test_backend, name):
    lens = CookeTriplet()
    lens.surfaces[1].aperture = RadialAperture(r_max=1.0, r_min=0.9)
    lens.surfaces[2].aperture = RadialAperture(r_max=0.1)
    options = {"frequency": 10.0} if name == "mtf" else {}
    samples = measure(name, lens, **options)
    assert np.all(np.isnan(values(samples)))


def test_spot_leaves_out_clipped_rays(set_test_backend):
    # A central obscuration removes the rays near the centroid, so counting
    # them would flatter the lens.
    lens = CookeTriplet()
    lens.surfaces[4].aperture = RadialAperture(r_max=8, r_min=3.09)
    lens.updater.set_thickness(lens.surfaces.get_thickness(6)[0] + 0.3, 6)
    sample = measure("rms_spot_um", lens)[0]
    rays = lens.trace(0.0, 0.0, 0.55, 6, "hexapolar")
    lit = be.to_numpy(rays.i) > 0
    x, y = be.to_numpy(rays.x)[lit], be.to_numpy(rays.y)[lit]
    assert 0 < lit.sum() < lit.size
    expected = 1000 * np.sqrt(np.mean((x - x.mean()) ** 2 + (y - y.mean()) ** 2))
    assert sample.value == pytest.approx(expected, rel=1e-5)
    everything = operand_registry.get("rms_spot_size")(lens, -1, 0, 0, 6, 0.55)
    assert sample.value > 1.2 * 1000 * float(be.to_numpy(everything))


@pytest.mark.parametrize(
    "name", ["rms_spot_um", "rms_wfe_waves", "mtf", "min_relative_illumination"]
)
def test_a_later_aperture_does_not_hide_failed_rays(set_test_backend, name):
    # The aperture clips nothing real, but it sets the intensity of a ray
    # without coordinates to zero, as if that ray had been vignetted.
    lens = tir_lens()
    lens.surfaces[3].aperture = RadialAperture(r_max=1000)
    options = {"frequency": 10.0} if name == "mtf" else {}
    samples = measure(name, lens, **options)
    assert np.any(np.isnan(values(samples)))
    assert any("fail to trace" in (s.detail or "") for s in samples)


@pytest.mark.parametrize(
    ("field", "names"),
    [
        ((0, 20), ("tangential", "sagittal")),
        ((20, 0), ("sagittal", "tangential")),
        ((14, 14), ("along y", "along x")),
    ],
)
def test_mtf_azimuth_names_follow_the_field(set_test_backend, field, names):
    lens = CookeTriplet()
    lens.fields.fields.clear()
    lens.fields.add(x=0, y=0)
    lens.fields.add(x=field[0], y=field[1])
    samples = measure("mtf", lens, frequency=50.0)[-2:]
    assert tuple(s.detail for s in samples) == names
    if "tangential" in names:
        by_name = {s.detail: s.value for s in samples}
        assert by_name["tangential"] == pytest.approx(0.139, abs=0.004)
        assert by_name["sagittal"] == pytest.approx(0.112, abs=0.004)


def test_lateral_color_needs_two_wavelengths(set_test_backend):
    lens = CookeTriplet()
    del lens.wavelengths.wavelengths[2]
    del lens.wavelengths.wavelengths[0]
    with pytest.raises(ValueError, match="two wavelengths"):
        measure("lateral_color_um", lens)


def test_field_of_view_of_a_dark_field_is_not_a_number(set_test_backend):
    lens = CookeTriplet()
    lens.surfaces[1].aperture = RadialAperture(r_max=0.01)
    sample = measure("hfov_deg", lens)[0]
    assert np.isnan(sample.value)
    assert "no ray" in sample.detail


def test_edge_thickness_does_not_use_stale_semi_apertures(set_test_backend):
    lens = CookeTriplet()
    fresh = values(measure("min_edge_thickness_mm", lens))
    for surface in lens.surfaces[1:-1]:
        surface.set_derived_semi_aperture(1.0)
    assert values(measure("min_edge_thickness_mm", lens)) == pytest.approx(fresh)
    stale = [
        float(be.to_numpy(operand_registry.get("edge_thickness")(lens, k)).ravel()[0])
        for k in (1, 3, 5)
    ]
    assert not np.allclose(stale, fresh)


def test_sample_defaults():
    sample = Sample(1.0)
    assert (sample.field, sample.wavelength, sample.detail) == (None, None, None)
