"""Tests for ``LensSpec.evaluate`` and ``SpecReport``."""

from __future__ import annotations

import json

import pytest

import optiland.backend as be
from optiland.analysis import RelativeIllumination
from optiland.design import (
    LensSpec,
    RequirementResult,
    SpecReport,
    Status,
    _metrics,
    _mtf,
)
from optiland.optic import Optic
from optiland.physical_apertures import RadialAperture
from optiland.samples.objectives import CookeTriplet

from .test_metrics import tir_lens


def cooke_spec(**kwargs):
    base = {"efl": 50.0, "fno": 5.0, "hfov": 20.0}
    base.update(kwargs)
    return LensSpec(**base)


def ttl():
    return float(be.to_numpy(CookeTriplet().total_track))


def last(spec, lens=None):
    return spec.evaluate(lens or CookeTriplet())[-1]


def dump(report):
    return json.dumps(report.to_dict(), allow_nan=False)


def test_cooke_passes_first_order(set_test_backend):
    report = cooke_spec().evaluate(CookeTriplet())
    assert isinstance(report, SpecReport)
    assert report.passed
    assert len(report) == 3
    assert all(isinstance(r, RequirementResult) for r in report)
    assert [r.status for r in report] == [Status.PASS] * 3
    assert report.diagnostics.ok


def test_max_margin(set_test_backend):
    limit = ttl() + 2.0
    result = last(cooke_spec().require("ttl_mm", max=limit))
    assert result.margin == pytest.approx(2.0)
    assert result.relative_margin == pytest.approx(2.0 / limit)
    assert result.value == pytest.approx(ttl())
    assert result.unit == "mm"
    assert result.status is Status.PASS


def test_min_margin_violated(set_test_backend):
    limit = ttl() + 3.0
    report = cooke_spec().require("ttl_mm", min=limit).evaluate(CookeTriplet())
    result = report[-1]
    assert result.status is Status.FAIL
    assert result.margin == pytest.approx(-3.0)
    assert result.relative_margin == pytest.approx(-3.0 / limit)
    assert not report.passed
    assert report.worst is result


def test_report_keeps_the_spec_it_judged(set_test_backend):
    spec = cooke_spec()
    report = spec.evaluate(CookeTriplet())
    spec.require("mtf", min=0.99, frequency=50)
    assert report.to_dict()["spec"]["requirements"] == []
    assert len(report) == len(report.spec.all_requirements())


def test_virtual_image_fails_a_back_focal_distance_of_zero(set_test_backend):
    lens = CookeTriplet()
    lens.updater.set_thickness(-5.0, lens.surfaces.num_surfaces - 2)
    report = LensSpec(efl=50, fno=5, hfov=20, min_bfd=0).evaluate(lens)
    assert report[-1].requirement.metric == "bfd_mm"
    assert report[-1].status is Status.FAIL


def test_worst_of_a_passing_lens_is_not_its_field_of_view(set_test_backend):
    report = cooke_spec().evaluate(CookeTriplet())
    assert report.passed
    assert report.worst.requirement.metric != "hfov_deg"
    narrow = LensSpec(efl=50, fno=5, hfov=30).evaluate(CookeTriplet())
    assert narrow.worst.requirement.metric == "hfov_deg"


def test_range_margin_scales_with_half_width(set_test_backend):
    result = last(cooke_spec().require("ttl_mm", min=ttl() - 1, max=ttl() + 3))
    assert result.margin == pytest.approx(1.0)
    assert result.relative_margin == pytest.approx(0.5)


def test_zero_limit_scales_with_one_unit(set_test_backend):
    result = last(cooke_spec().require("max_distortion_pct", min=0.0))
    assert result.margin == pytest.approx(result.value)
    assert result.relative_margin == pytest.approx(result.value)


def test_value_on_the_limit_passes(set_test_backend):
    value = last(cooke_spec().require("ttl_mm", min=0)).value
    for limits in ({"min": value}, {"max": value}, {"min": value, "max": value}):
        result = last(cooke_spec().require("ttl_mm", **limits))
        assert result.status is Status.PASS
        assert result.margin == 0.0
        assert result.relative_margin == 0.0


def test_worst_sample_is_the_smallest_margin(set_test_backend):
    result = last(cooke_spec().require("mtf", min=0.0, frequency=50))
    samples = _metrics.metric_registry.get("mtf").measure(
        CookeTriplet(), frequency=50.0
    )
    lowest = min(samples, key=lambda s: s.value)
    assert result.value == pytest.approx(lowest.value)
    assert result.worst.field == pytest.approx(lowest.field)
    assert result.worst.detail == lowest.detail


def test_small_field_fails_hfov(set_test_backend):
    lens = CookeTriplet()
    lens.fields.fields.clear()
    lens.fields.add(y=0)
    lens.fields.add(y=5)
    report = cooke_spec().evaluate(lens)
    assert report[2].requirement.metric == "hfov_deg"
    assert report[2].status is Status.FAIL
    assert report[2].value == pytest.approx(5.0, abs=1e-4)
    assert not report.passed


def test_nan_metric_is_an_error(set_test_backend):
    spec = LensSpec(efl=17.4, fno=1.09, hfov=5)
    spec.require("rms_spot_um", max=1e9)
    report = spec.evaluate(tir_lens())
    result = report[-1]
    assert result.status is Status.ERROR
    assert (result.value, result.margin, result.relative_margin) == (None,) * 3
    assert "trace" in result.message
    assert result.worst.field == (0.0, 0.0)
    assert not report.passed
    assert report.worst is result
    dump(report)


@pytest.mark.parametrize("error", [ValueError("boom"), ZeroDivisionError("boom")])
def test_value_and_arithmetic_errors_are_reported(set_test_backend, monkeypatch, error):
    def fail(self):
        raise error

    monkeypatch.setattr(RelativeIllumination, "_generate_data", fail)
    result = last(cooke_spec().require("min_relative_illumination", min=0.5))
    assert result.status is Status.ERROR
    assert result.message == f"{type(error).__name__}: boom"


def test_other_exceptions_propagate(set_test_backend, monkeypatch):
    def fail(self):
        raise TypeError("a bug")

    monkeypatch.setattr(RelativeIllumination, "_generate_data", fail)
    spec = cooke_spec().require("min_relative_illumination", min=0.5)
    with pytest.raises(TypeError, match="a bug"):
        spec.evaluate(CookeTriplet())


def test_nothing_to_measure_is_an_error(set_test_backend):
    lens = CookeTriplet()
    for number in (1, 3, 5):
        lens.surfaces[number].material_post = lens.surfaces[0].material_post
    result = last(cooke_spec().require("min_center_thickness_mm", min=1), lens)
    assert result.status is Status.ERROR
    assert "nothing to measure" in result.message


def test_broken_system_measures_nothing(set_test_backend, monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("must not measure")

    monkeypatch.setattr(_mtf, "FFTMTF", fail)
    spec = cooke_spec().require("mtf", min=0.1, frequency=10)
    report = spec.evaluate(Optic())
    assert not report.passed
    assert not report.diagnostics.ok
    assert [r.status for r in report] == [Status.ERROR] * 4
    assert all("OPT" in r.message for r in report)
    dump(report)
    assert "ERROR" in str(report)


def test_evaluate_leaves_the_optic_unchanged(set_test_backend):
    lens = CookeTriplet()
    lens.trace(0.0, 1.0, 0.55, 3, "hexapolar")
    before = json.dumps(lens.to_dict(), default=str, sort_keys=True)
    traced = be.to_numpy(lens.surfaces.y).copy()
    spec = cooke_spec()
    for metric in _metrics.metric_registry:
        if metric.name not in ("efl_mm", "fno", "hfov_deg"):
            options = {"frequency": 20} if metric.name == "mtf" else {}
            spec.require(metric.name, max=1e9, **options)
    report = spec.evaluate(lens)
    assert all(r.status is Status.PASS for r in report[3:])
    assert json.dumps(lens.to_dict(), default=str, sort_keys=True) == before
    assert lens.surfaces[1].semi_aperture is None
    assert (be.to_numpy(lens.surfaces.y) == traced).all()


def test_one_fft_mtf_per_wavelength_and_sampling(set_test_backend, monkeypatch):
    calls = []
    real = _mtf.FFTMTF

    def counting(optic, **kwargs):
        calls.append((kwargs["wavelength"], kwargs["num_rays"]))
        return real(optic, **kwargs)

    monkeypatch.setattr(_mtf, "FFTMTF", counting)
    spec = cooke_spec()
    spec.require("mtf", min=0.1, frequency=20)
    spec.require("mtf", min=0.1, frequency=50)
    spec.require("mtf", min=0.1, frequency=50, wavelength="all")
    spec.require("mtf", min=0.1, frequency=50, num_rays=64)
    spec.evaluate(CookeTriplet())
    assert sorted(calls) == [(0.48, 128), (0.55, 64), (0.55, 128), (0.65, 128)]
    calls.clear()
    spec.evaluate(CookeTriplet())
    assert len(calls) == 4, "nothing is kept between evaluations"


def test_failed_construction_is_not_repeated(set_test_backend, monkeypatch):
    calls = []

    def fail(optic, **kwargs):
        calls.append(1)
        raise ValueError("no frequency axis")

    monkeypatch.setattr(_mtf, "FFTMTF", fail)
    spec = cooke_spec()
    spec.require("mtf", min=0.1, frequency=20)
    spec.require("mtf", min=0.1, frequency=50)
    report = spec.evaluate(CookeTriplet())
    assert [r.status for r in report[-2:]] == [Status.ERROR] * 2
    assert len(calls) == 1


def test_vignetted_lens(set_test_backend):
    lens = CookeTriplet()
    lens.surfaces[5].aperture = RadialAperture(r_max=4.5)
    spec = cooke_spec().require("min_relative_illumination", min=0.95)
    spec.require("rms_spot_um", max=1e9)
    report = spec.evaluate(lens)
    illumination, spot = report[-2], report[-1]
    assert illumination.status is Status.FAIL
    assert spot.status is Status.PASS


def test_to_dict(set_test_backend):
    spec = cooke_spec().require("mtf", min=0.3, frequency=50)
    report = spec.evaluate(CookeTriplet())
    data = json.loads(dump(report))
    assert data["passed"] is report.passed
    assert data["spec"] == spec.to_dict()
    assert data["wavelengths"] == [0.48, 0.55, 0.65]
    assert data["primary_wavelength"] == 0.55
    assert data["fields"][2] == [0.0, 1.0]
    assert data["optiland_version"]
    row = data["results"][-1]
    assert row["metric"] == "mtf"
    assert row["options"] == {"frequency": 50.0}
    assert row["worst"]["wavelength"] == 0.55
    assert row["worst"]["detail"] in ("tangential", "sagittal")


def test_summary(set_test_backend):
    report = cooke_spec().require("mtf", min=0.3, frequency=50).evaluate(CookeTriplet())
    frame = report.summary()
    assert list(frame["metric"]) == ["efl_mm", "fno", "hfov_deg", "mtf"]
    assert frame["status"].iloc[-1] == report[-1].status.value
    assert frame["wavelength"].iloc[-1] == 0.55


def test_text_labels_mtf(set_test_backend):
    spec = cooke_spec().require("mtf", min=0.3, frequency=50)
    spec.require("mtf", min=0.9, frequency=20, wavelength="all")
    report = spec.evaluate(CookeTriplet())
    for text, micron in ((str(report), "um"), (report._repr_html_(), "\u00b5m")):
        assert f"MTF at 50 cycles/mm, 0.55 {micron}" in text
        assert "MTF at 20 cycles/mm, all wavelengths" in text
        assert "FAIL" in text


def test_text_is_a_framed_ascii_table(set_test_backend):
    lines = str(cooke_spec().evaluate(CookeTriplet())).splitlines()
    table = [line for line in lines if line[0] in "+|"]
    assert len({len(line) for line in table}) == 1
    assert "\n".join(lines).isascii()


def test_html_colors_the_status(set_test_backend):
    report = cooke_spec(max_ttl=10.0).evaluate(CookeTriplet())
    page = report._repr_html_()
    assert page.count("#2e8b57") == 3
    assert page.count("#c0392b") == 1


def test_float32_is_flagged(set_test_backend):
    if be.get_backend() != "torch":
        report = cooke_spec().evaluate(CookeTriplet())
        assert report.precision == report.to_dict()["precision"] == 64
        assert "float32" not in str(report)
        return
    be.set_precision("float32")
    try:
        report = cooke_spec().evaluate(CookeTriplet())
    finally:
        be.set_precision("float64")
    assert report.passed
    assert report.precision == report.to_dict()["precision"] == 32
    assert "float32" in str(report)
    assert "float32" in report._repr_html_()


def test_html_is_escaped(set_test_backend, monkeypatch):
    def fail(self):
        raise ValueError("<script>x</script>")

    monkeypatch.setattr(RelativeIllumination, "_generate_data", fail)
    spec = cooke_spec().require("min_relative_illumination", min=0.5)
    html = spec.evaluate(CookeTriplet())._repr_html_()
    assert "<script>" not in html
    assert "&lt;script&gt;" in html


def test_status_values():
    assert [s.value for s in Status] == ["pass", "fail", "error"]
