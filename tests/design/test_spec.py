"""Tests for ``LensSpec`` and ``Requirement``."""

from __future__ import annotations

import json
import math

import pytest

from optiland.design import LensSpec, Requirement


def make_spec(**kwargs):
    base = {"efl": 50.0, "fno": 5.0, "hfov": 20.0}
    base.update(kwargs)
    return LensSpec(**base)


def test_first_order_requirements():
    spec = make_spec(max_ttl=80.0, min_bfd=30.0)
    reqs = {r.metric: r for r in spec.all_requirements()}
    assert list(reqs) == ["efl_mm", "fno", "hfov_deg", "ttl_mm", "bfd_mm"]
    assert reqs["efl_mm"].min == pytest.approx(49.5)
    assert reqs["efl_mm"].max == pytest.approx(50.5)
    assert reqs["fno"].min == pytest.approx(4.9)
    assert reqs["fno"].max == pytest.approx(5.1)
    assert reqs["hfov_deg"].min == pytest.approx(20.0 * (1 - 1e-6), rel=1e-12)
    assert reqs["hfov_deg"].max is None
    assert (reqs["ttl_mm"].min, reqs["ttl_mm"].max) == (None, 80.0)
    assert (reqs["bfd_mm"].min, reqs["bfd_mm"].max) == (30.0, None)


def test_optional_lengths_are_left_out():
    names = [r.metric for r in make_spec().all_requirements()]
    assert names == ["efl_mm", "fno", "hfov_deg"]


def test_require_chains_and_appends_after_first_order():
    spec = make_spec()
    out = spec.require("mtf", min=0.3, frequency=50).require(
        "max_distortion_pct", max=1.0
    )
    assert out is spec
    reqs = spec.all_requirements()
    assert [r.metric for r in reqs][-2:] == ["mtf", "max_distortion_pct"]
    assert reqs[-2].options == {"frequency": 50.0}


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"metric": "mft", "min": 0.3}, "Did you mean: mtf"),
        ({"metric": "mtf", "min": 0.3}, "frequency"),
        ({"metric": "mtf", "min": 0.3, "frequency": 50, "freq": 1}, "num_rays"),
        ({"metric": "rms_spot_um"}, "min or max"),
        ({"metric": "rms_spot_um", "min": 2, "max": 1}, "min"),
        ({"metric": "rms_spot_um", "max": math.nan}, "finite"),
        ({"metric": "rms_spot_um", "max": math.inf}, "finite"),
        ({"metric": "rms_spot_um", "max": 10**400}, "finite"),
        ({"metric": "mtf", "min": 0.3, "frequency": math.inf}, "frequency"),
        ({"metric": "mtf", "min": 0.3, "frequency": -1}, "frequency"),
        ({"metric": "rms_spot_um", "max": 1, "wavelength": 0.55}, "wavelength"),
        ({"metric": "rms_spot_um", "max": 1, "num_rings": 1}, "num_rings"),
        ({"metric": "rms_wfe_waves", "max": 1, "num_rays": 1}, "num_rays"),
        ({"metric": "min_relative_illumination", "min": 0, "num_fields": 1}, "2"),
        ({"metric": "efl_mm", "min": 1}, "efl_mm"),
        ({"metric": "hfov_deg", "min": 1}, "hfov_deg"),
    ],
)
def test_require_rejects(kwargs, match):
    spec = make_spec()
    metric = kwargs.pop("metric")
    with pytest.raises(ValueError, match=match):
        spec.require(metric, **kwargs)
    assert spec.requirements == []


def test_length_metric_is_free_when_the_constructor_does_not_set_it():
    spec = make_spec().require("ttl_mm", max=70)
    assert spec.all_requirements()[-1].metric == "ttl_mm"
    with pytest.raises(ValueError, match="ttl_mm"):
        make_spec(max_ttl=80).require("ttl_mm", max=70)


def test_requirements_passed_to_constructor_are_checked():
    with pytest.raises(ValueError, match="fno"):
        make_spec(requirements=[Requirement("fno", max=4)])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"efl": 0},
        {"efl": math.nan},
        {"fno": -1},
        {"hfov": 0},
        {"hfov": 90},
        {"max_ttl": math.inf},
        {"min_bfd": math.nan},
        {"efl_tol": -0.1},
        {"fno_tol": math.nan},
    ],
)
def test_constructor_rejects(kwargs):
    with pytest.raises(ValueError):
        make_spec(**kwargs)


def test_round_trip(tmp_path):
    spec = make_spec(max_ttl=80, efl_tol=0.05)
    spec.require("mtf", min=0.3, frequency=50, wavelength="all")
    spec.require("max_distortion_pct", max=1.0)
    data = spec.to_dict()
    assert data["schema"] == 1
    text = json.dumps(data, allow_nan=False)
    assert LensSpec.from_dict(json.loads(text)) == spec
    path = tmp_path / "spec.json"
    spec.save(path)
    assert LensSpec.load(path) == spec
    assert LensSpec.load(str(path)) == spec


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"schema": 2}, "schema"),
        ({"schema": 0}, "schema"),
        ({"schema": True}, "schema"),
        ({"requirements": None}, "list"),
        ({"requirements": [{"metric": ["mtf"], "min": 1}]}, "name"),
        ({"requirements": [{"metric": "fno", "min": 1, "options": None}]}, "options"),
        ({"efl": None}, "efl"),
        ({"typo": 1}, "typo"),
        ({"requirements": [{"metric": "mtf", "mn": 1}]}, "mn"),
    ],
)
def test_from_dict_rejects(change, match):
    data = make_spec().to_dict() | change
    with pytest.raises(ValueError, match=match):
        LensSpec.from_dict(data)


def test_from_dict_names_a_missing_key():
    data = make_spec().to_dict()
    del data["fno"]
    with pytest.raises(ValueError, match="fno"):
        LensSpec.from_dict(data)
