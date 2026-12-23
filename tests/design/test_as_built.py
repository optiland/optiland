"""Tests for :func:`optiland.design.as_built`."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

import optiland.backend as be
from optiland.analysis import Distortion
from optiland.design import (
    AsBuiltReport,
    LensSpec,
    _as_built,
    as_built,
    metric_registry,
)
from optiland.design._spec_problem import metric_label
from optiland.optimization.operand.image_quality import ImageQualityOperand
from optiland.optimization.operand.operand import operand_registry
from optiland.samples.objectives import CookeTriplet
from optiland.tolerancing import RangeSampler, Tolerancing
from optiland.tolerancing.monte_carlo import MonteCarlo

pytestmark = pytest.mark.filterwarnings("ignore:Gradient tracking")

LAST_GAP = 6


def cooke_spec(**kwargs):
    return LensSpec(**({"efl": 50.0, "fno": 5.0, "hfov": 20.0} | kwargs))


def swept_gap(start, stop, steps):
    """One trial per value of the last gap, the back focal distance."""
    tolerancing = Tolerancing(CookeTriplet())
    tolerancing.add_perturbation(
        "thickness", RangeSampler(start, stop, steps), surface_number=LAST_GAP
    )
    return tolerancing


def loose_radii(limit=0.05):
    tolerancing = Tolerancing(CookeTriplet())
    for surface in (1, 4, 6):
        tolerancing.add_tolerance("radius", limit, surface_number=surface)
    return tolerancing


def plain(value):
    """A tensor as numbers; with Torch some lengths are stored as tensors."""
    return np.ravel(be.to_numpy(value)).tolist()


def snapshot(tolerancing):
    lens = tolerancing.optic
    return (
        json.dumps(lens.to_dict(), default=plain, sort_keys=True).translate(
            str.maketrans("", "", "[]")
        ),
        [
            None if s.semi_aperture is None else float(s.semi_aperture)
            for s in lens.surfaces
        ],
        list(tolerancing.operands),
        list(tolerancing.compensator.operands),
        tolerancing.compensator.initial_value,
        list(tolerancing.compensator.variables),
        list(tolerancing.perturbations),
        tolerancing.quick_focus,
    )


def test_yield_counted_by_hand(set_test_backend):
    # Gaps of 40, 41, 42, 43 and 44 mm against a minimum of 41.5 mm.
    report = as_built(cooke_spec(min_bfd=41.5), swept_gap(40.0, 44.0, 5), 5)
    assert isinstance(report, AsBuiltReport)
    assert report.yield_fraction == pytest.approx(0.6)
    assert report.num_trials == 5

    # Wilson: (p + z²/2n ± z sqrt(p(1 - p)/n + z²/4n²)) / (1 + z²/n)
    p, n, z = 0.6, 5, 1.959964
    center = p + z**2 / (2 * n)
    spread = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    low, high = ((center + s * spread) / (1 + z**2 / n) for s in (-1, 1))
    assert report.yield_interval == pytest.approx((low, high), abs=1e-6)

    table = report.per_requirement.set_index("metric")
    assert table.loc["efl_mm", "yield"] == 1.0
    assert table.loc["bfd_mm", "yield"] == pytest.approx(0.6)
    assert table.loc["bfd_mm", "p50"] == pytest.approx(42.0)
    assert table.loc["bfd_mm", "p10"] == pytest.approx(40.4)
    assert (table["not_measured"] == 0).all()


def test_a_trial_must_meet_every_requirement(set_test_backend):
    # 41.5 mm at least leaves 42, 43, 44; a track of 61.1 mm at most leaves
    # 40 to 43, because the lens itself is 17.97 mm long.
    spec = cooke_spec(min_bfd=41.5, max_ttl=61.1)
    report = as_built(spec, swept_gap(40.0, 44.0, 5), 5)
    table = report.per_requirement.set_index("metric")
    assert table.loc["ttl_mm", "yield"] == pytest.approx(0.8)
    assert report.yield_fraction == pytest.approx(0.4)


def test_two_sided_and_repeated_requirements(set_test_backend):
    spec = cooke_spec().require("bfd_mm", min=40.5, max=43.5)
    spec.require("bfd_mm", min=42.5)
    report = as_built(spec, swept_gap(40.0, 44.0, 5), 5)
    rows = report.per_requirement[report.per_requirement.metric == "bfd_mm"]
    assert list(rows["yield"]) == pytest.approx([0.6, 0.4])
    assert report.yield_fraction == pytest.approx(0.2)


def test_what_is_not_tested_is_stated(set_test_backend):
    spec = cooke_spec().require("lateral_color_um", max=100)
    report = as_built(spec, swept_gap(42.0, 42.2, 2), 2)
    assert report.not_tested == ("fno", "hfov_deg", "lateral_color_um")
    names = ", ".join(metric_label(name) for name in report.not_tested)
    for text in (str(report), repr(report), report._repr_html_()):
        assert f"Not tested: {names}" in text
        assert "49.5 to 50.5 mm" in text
        assert metric_label("efl_mm") in text
    assert "As-built yield: 100.0% of 2 trials" in str(report)


@pytest.mark.parametrize("seeded", [None, 5])
def test_everything_is_restored(set_test_backend, seeded):
    tolerancing = loose_radii()
    tolerancing.add_operand("f2", {"optic": tolerancing.optic}, target=50.0)
    tolerancing.add_compensator("thickness", surface_number=LAST_GAP)
    tolerancing.add_compensator("quick_focus")
    operands = tolerancing.operands
    before = snapshot(tolerancing)
    spec = cooke_spec().require("min_edge_thickness_mm", min=0.5)
    as_built(spec, tolerancing, 3, seed=seeded)
    assert tolerancing.operands is operands
    assert snapshot(tolerancing) == before


def test_everything_is_restored_after_an_exception(set_test_backend, monkeypatch):
    tolerancing = loose_radii()
    tolerancing.add_operand("f2", {"optic": tolerancing.optic}, target=50.0)
    tolerancing.add_compensator("thickness", surface_number=LAST_GAP)
    before = snapshot(tolerancing)
    calls = []

    def fail(self):
        calls.append(float(self.perturbations[0].value))
        raise TypeError("a bug")

    monkeypatch.setattr(_as_built._Trials, "evaluate", fail)
    with pytest.raises(TypeError, match="a bug"):
        as_built(cooke_spec(), tolerancing, 3, seed=1)
    assert calls[0] != 0.0, "it failed on a perturbed lens"
    assert snapshot(tolerancing) == before


def test_user_analysis_is_the_same_before_and_after(set_test_backend):
    tolerancing = loose_radii()
    tolerancing.add_operand("f2", {"optic": tolerancing.optic}, target=50.0)

    def run():
        study = MonteCarlo(tolerancing)
        study.run(3, seed=2)
        return study.get_results().to_numpy(dtype=float)

    before = run()
    as_built(cooke_spec(), tolerancing, 2, seed=9)
    assert np.array_equal(run(), before)


def test_values_are_those_of_the_metrics(set_test_backend):
    """One trial, with the lens built by hand."""
    tolerancing = Tolerancing(CookeTriplet())
    radius = float(be.to_numpy(tolerancing.optic.surfaces[1].geometry.radius))
    tolerancing.add_tolerance("radius", minus=0.2, plus=0.2, surface_number=1)
    spec = cooke_spec()
    spec.require("rms_spot_um", max=100)
    spec.require("rms_wfe_waves", max=100)
    spec.require("mtf", min=0, frequency=20)
    report = as_built(spec, tolerancing, 1, seed=0)

    lens = CookeTriplet()
    lens.updater.set_radius(radius + 0.2, 1)
    tested = {r.requirement.metric: r.value for r in spec.evaluate(lens)}
    for _, row in report.per_requirement.iterrows():
        name = row["metric"]
        tolerance = 0.01 if name == "mtf" else 1e-6
        assert row["p50"] == pytest.approx(tested[name], abs=tolerance), name


def test_edge_thickness_at_the_nominal_semi_apertures(set_test_backend):
    tolerancing = Tolerancing(CookeTriplet())
    tolerancing.add_tolerance("thickness", minus=0.1, plus=0.1, surface_number=1)
    nominal = CookeTriplet()
    spec = cooke_spec().require("min_edge_thickness_mm", min=0)
    expected = [
        s.value for s in metric_registry.get("min_edge_thickness_mm").measure(nominal)
    ]
    expected[0] += 0.1
    report = as_built(spec, tolerancing, 1, seed=0)
    value = report.per_requirement["p50"].iloc[-1]
    assert value == pytest.approx(min(expected), abs=1e-9)
    assert tolerancing.optic.surfaces[1].semi_aperture is None


def test_the_lens_can_be_evaluated_afterwards(set_test_backend):
    tolerancing = loose_radii()
    tolerancing.add_compensator("thickness", surface_number=LAST_GAP)
    spec = cooke_spec().require("rms_spot_um", max=30)
    before = spec.evaluate(tolerancing.optic).to_dict()
    as_built(spec, tolerancing, 2, seed=0)
    assert spec.evaluate(tolerancing.optic).to_dict() == before


def test_distortion_does_not_count_a_change_of_scale(set_test_backend):
    """A shift of the image changes its scale, not its distortion."""
    tolerancing = swept_gap(41.0, 41.0, 1)
    lens = CookeTriplet()
    lens.updater.set_thickness(41.0, LAST_GAP)
    expected = max(
        abs(float(v))
        for v in be.to_numpy(Distortion(lens, [0.55], 11).data[0])[[7, 10]]
    )
    spec = cooke_spec().require("max_distortion_pct", max=0.5)
    report = as_built(spec, tolerancing, 1)
    assert report.per_requirement["p50"].iloc[-1] == pytest.approx(expected, abs=1e-5)
    assert report.yield_fraction == 1.0


def test_a_value_that_cannot_be_computed_fails(set_test_backend, monkeypatch):
    real = _as_built._MetricOperand.value.fget
    trials = []

    def sometimes(self):
        if self.operand_type == "rms_spot_size":
            trials.append(1)
            if len(trials) == 1:
                raise ValueError("no ray")
            if len(trials) == 4:
                return math.nan
        return real(self)

    monkeypatch.setattr(_as_built._MetricOperand, "value", property(sometimes))
    spec = cooke_spec().require("rms_spot_um", max=1e6)
    report = as_built(spec, swept_gap(42.0, 42.3, 4), 4)
    assert report.yield_fraction == pytest.approx(0.5)
    assert report.per_requirement["not_measured"].iloc[-1] == 2
    assert math.isfinite(report.per_requirement["p50"].iloc[-1])


@pytest.mark.parametrize("error", [ValueError, ZeroDivisionError])
def test_an_operand_that_raises_does_not_stop_the_run(
    set_test_backend, monkeypatch, error
):
    """The sampled MTF raises if no marginal ray can be traced."""
    tolerancing = swept_gap(42.0, 42.2, 3)

    def mtf(optic, **data):
        (gap,) = plain(optic.surfaces.get_thickness(LAST_GAP))
        if gap == pytest.approx(42.1):
            raise error("no usable marginal rays")
        return ImageQualityOperand.mtf(optic, **data)

    monkeypatch.setitem(operand_registry._registry, "mtf", mtf)
    spec = cooke_spec().require("mtf", min=0.0, frequency=20)
    report = as_built(spec, tolerancing, 3)
    assert report.yield_fraction == pytest.approx(2 / 3)
    assert report.per_requirement["not_measured"].iloc[-1] == 1


def test_a_compensator_that_fails_in_a_trial_fails_the_trial(
    set_test_backend, monkeypatch
):
    tolerancing = swept_gap(42.0, 42.3, 4)
    tolerancing.add_compensator("quick_focus")
    real = type(tolerancing.quick_focus).apply
    calls = []

    def sometimes(self):
        calls.append(1)
        if len(calls) == 3:  # the first call checks the nominal lens
            raise ValueError("no focus")
        return real(self)

    monkeypatch.setattr(type(tolerancing.quick_focus), "apply", sometimes)
    report = as_built(cooke_spec(), tolerancing, 4)
    assert report.yield_fraction == pytest.approx(0.75)


def test_a_wrong_compensator_is_an_error_not_a_zero_yield(set_test_backend):
    tolerancing = Tolerancing(CookeTriplet(), method="nonsense")
    tolerancing.add_tolerance("radius", 0.1, surface_number=1)
    tolerancing.add_compensator("thickness", surface_number=LAST_GAP)
    with pytest.raises(ValueError, match="nonsense"):
        as_built(cooke_spec(), tolerancing, 2)


def test_rays_that_fail_do_not_flatter_the_wavefront(set_test_backend, monkeypatch):
    monkeypatch.setattr(_as_built, "_ray_problem", lambda *_: "rays fail to trace")
    spec = cooke_spec().require("rms_wfe_waves", max=1e6)
    report = as_built(spec, swept_gap(42.0, 42.1, 2), 2)
    assert report.yield_fraction == 0.0
    assert report.per_requirement["not_measured"].iloc[-1] == 2


def test_quick_focus_raises_the_yield(set_test_backend):
    spec = cooke_spec(efl_tol=0.1).require("rms_spot_um", max=25)
    fixed = as_built(spec, swept_gap(41.0, 43.4, 5), 5)
    refocused = swept_gap(41.0, 43.4, 5)
    refocused.add_compensator("quick_focus")
    focused = as_built(spec, refocused, 5)
    assert fixed.yield_fraction < 1.0
    assert focused.yield_fraction == 1.0


def test_optimizer_compensator_without_operands_uses_the_spec(set_test_backend):
    tolerancing = Tolerancing(CookeTriplet(), method="least_squares")
    tolerancing.add_tolerance("thickness", minus=0.6, plus=0.6, surface_number=5)
    tolerancing.add_compensator("thickness", surface_number=LAST_GAP)
    spec = cooke_spec().require("bfd_mm", min=43.0)
    report = as_built(spec, tolerancing, 1, seed=0)
    value = report.per_requirement["p50"].iloc[-1]
    # The compensator aims 0.1 % inside the limit.
    assert value == pytest.approx(43.043, abs=1e-3)
    assert list(tolerancing.operands) == []
    assert len(tolerancing.compensator.operands) == 0


def test_tilts_are_tested(set_test_backend, recwarn):
    tolerancing = Tolerancing(CookeTriplet())
    tolerancing.add_tolerance("element_tilt", 0.05, first=3, last=4, axis="x")
    spec = cooke_spec().require("mtf", min=0.0, frequency=20)
    spec.require("max_distortion_pct", max=5)
    report = as_built(spec, tolerancing, 2, seed=0)
    assert report.yield_fraction == 1.0
    assert not [w for w in recwarn if "araxial" in str(w.message)]


def test_seed_repeats_the_result(set_test_backend):
    spec = cooke_spec().require("rms_spot_um", max=20)
    tolerancing = loose_radii()
    one = as_built(spec, tolerancing, 4, seed=3).per_requirement
    two = as_built(spec, tolerancing, 4, seed=3).per_requirement
    other = as_built(spec, tolerancing, 4, seed=4).per_requirement
    assert one.equals(two)
    assert not one.equals(other)


def test_two_workers_give_the_same_result():
    be.set_backend("numpy")
    tolerancing = loose_radii()
    before = snapshot(tolerancing)
    spec = cooke_spec().require("rms_spot_um", max=20)
    spec.require("max_distortion_pct", max=0.1)
    one = as_built(spec, tolerancing, 4, seed=3)
    two = as_built(spec, tolerancing, 4, seed=3, workers=2)
    assert one.per_requirement.equals(two.per_requirement)
    assert one.yield_fraction == two.yield_fraction
    assert snapshot(tolerancing) == before


def test_bad_arguments(set_test_backend):
    with pytest.raises(ValueError, match="num_trials"):
        as_built(cooke_spec(), loose_radii(), 0)
    with pytest.raises(ValueError, match="perturbations"):
        as_built(cooke_spec(), Tolerancing(CookeTriplet()), 2)


@pytest.mark.parametrize("method", ["generic", "least_squares"])
def test_a_compensator_aims_inside_the_limits(set_test_backend, method):
    """Refocusing brings each trial within the limit, not just onto it."""
    spec = LensSpec(efl=50, fno=5, hfov=20, efl_tol=0.05).require("rms_spot_um", max=18)
    tolerancing = Tolerancing(CookeTriplet(), method=method)
    tolerancing.add_tolerance("radius", 0.3, surface_number=1)
    tolerancing.add_compensator("thickness", surface_number=6)
    assert as_built(spec, tolerancing, 6, seed=1).yield_fraction == 1.0


def test_distortion_of_a_decentered_lens_in_single_precision():
    """The image scale is not lost when the axis point is not at zero."""
    be.set_backend("torch")
    be.set_precision("float32")
    try:
        spec = LensSpec(efl=50, fno=5, hfov=20).require("max_distortion_pct", max=1)
        tolerancing = Tolerancing(CookeTriplet())
        tolerancing.add_tolerance("surface_decenter", 0.02, surface_number=3, axis="y")
        report = as_built(spec, tolerancing, 5, seed=0)
        row = report.per_requirement.set_index("metric").loc["max_distortion_pct"]
        assert row["yield"] == 1.0
        assert row["p50"] == pytest.approx(0.06, abs=0.02)
        assert "float32" in str(report)
    finally:
        be.set_backend("numpy")
