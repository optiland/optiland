"""Tests for BaseAnalysis.to_dict()."""

from __future__ import annotations

import json

import pytest

import optiland.backend as be
from optiland import analysis
from optiland.mtf import GeometricMTF
from optiland.samples.objectives import CookeTriplet

from tests.utils import assert_allclose

OUTER_KEYS = {
    "analysis",
    "optiland_version",
    "fields",
    "wavelengths",
    "units",
    "results",
}


def _check_envelope(result, name, lens):
    json.dumps(result, allow_nan=False)
    assert set(result) == OUTER_KEYS
    assert result["analysis"] == name
    assert_allclose(result["wavelengths"], [w.value for w in lens.wavelengths])


def test_spot_diagram(set_test_backend):
    lens = CookeTriplet()
    spot = analysis.SpotDiagram(lens, num_rings=3)
    result = spot.to_dict()

    _check_envelope(result, "SpotDiagram", lens)
    assert len(result["fields"]) == 3
    spots = result["results"]["spots"]
    assert len(spots) == 3
    assert len(spots[0]) == 3
    assert_allclose(spots[1][0]["x"], spot.data[1][0].x)
    assert_allclose(spots[1][0]["rms_radius"], spot.rms_spot_radius()[1][0])
    assert result["units"]["rms_radius"] == "mm"


def test_ray_fan_gives_none_for_failed_rays_without_changing_data(
    set_test_backend,
):
    lens = CookeTriplet()
    fan = analysis.RayFan(lens, num_points=11)
    curve = fan.data[f"{fan.fields[0].coord}"][f"{fan.wavelengths[0].value}"]
    curve["intensity_x"][0] = 0.0
    before = be.to_numpy(curve["x"]).copy()

    result = fan.to_dict()

    _check_envelope(result, "RayFan", lens)
    fans = result["results"]["fans"]
    assert fans[0][0]["x"][0] is None
    assert_allclose(fans[0][0]["x"][1:], before[1:])
    assert_allclose(curve["x"], before)
    assert len(result["results"]["Px"]) == len(fans[0][0]["x"]) == 11


def test_distortion(set_test_backend):
    lens = CookeTriplet()
    distortion = analysis.Distortion(lens, num_points=8)
    result = distortion.to_dict()

    _check_envelope(result, "Distortion", lens)
    assert result["fields"] == []
    assert result["units"]["field"] == "deg"
    assert_allclose(result["results"]["field"][-1], lens.fields.max_field)
    assert_allclose(result["results"]["distortion"][1], distortion.data[1])


@pytest.mark.parametrize(
    "factory",
    [
        analysis.FieldCurvature,
        analysis.EncircledEnergy,
        analysis.RmsSpotSizeVsField,
        GeometricMTF,
    ],
)
def test_unsupported_analysis_raises(set_test_backend, factory):
    result = factory(CookeTriplet())
    with pytest.raises(NotImplementedError, match="does not support to_dict"):
        result.to_dict()
