"""Tests for ``LensSpec.problem`` and the operands behind it."""

from __future__ import annotations

import pickle
import warnings

import numpy as np
import pytest

import optiland.backend as be
from optiland.analysis import Distortion
from optiland.design import LensSpec, Status, metric_registry
from optiland.design._spec_problem import (
    BaseBuilder,
    SpecBuilder,
    describe,
    metric_label,
    requirement_operands,
    with_headroom,
)
from optiland.distribution import UniformDistribution
from optiland.optic import Optic
from optiland.optimization import minimize
from optiland.optimization.operand.operand import operand_registry
from optiland.samples.objectives import CookeTriplet
from optiland.wavefront import Wavefront

pytestmark = pytest.mark.filterwarnings("ignore:Gradient tracking")

WITHOUT_OPERANDS = {
    "fno",
    "hfov_deg",
    "min_relative_illumination",
    "lateral_color_um",
}


def cooke_spec(**kwargs):
    return LensSpec(**({"efl": 50.0, "fno": 5.0, "hfov": 20.0} | kwargs))


def number(value):
    return float(np.ravel(be.to_numpy(value))[0])


def set_radius(lens, surface, factor):
    radius = number(lens.surfaces[surface].geometry.radius)
    lens.updater.set_radius(radius * factor, surface)
    return lens


def singlet(stop_first):
    """A lens with the stop on one side: the side sets the sign of distortion."""
    lens = Optic()
    lens.surfaces.add(index=0, thickness=be.inf)
    if stop_first:
        lens.surfaces.add(index=1, thickness=10, is_stop=True)
        lens.surfaces.add(index=2, radius=60, thickness=4, material="N-BK7")
        lens.surfaces.add(index=3, radius=-43, thickness=47)
        lens.surfaces.add(index=4)
    else:
        lens.surfaces.add(index=1, radius=60, thickness=4, material="N-BK7")
        lens.surfaces.add(index=2, radius=-43, thickness=10)
        lens.surfaces.add(index=3, thickness=37, is_stop=True)
        lens.surfaces.add(index=4)
    lens.set_aperture("EPD", 3)
    lens.fields.set_type("angle")
    for y in (0, 7, 15):
        lens.fields.add(y=y)
    lens.wavelengths.add(0.55, is_primary=True)
    return lens


def operand_values(metric, lens, **options):
    values = []
    for spec in metric_registry.get(metric).operands(lens, **options):
        operand = operand_registry.get(spec.operand_type)
        values.append(spec.metric_value(number(operand(lens, **spec.input_data))))
    return values


def extra_operands(spec, lens):
    """The operands that the requirements add to the base problem."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        base = len(BaseBuilder(spec)(lens).operands)
        return list(spec.problem(lens).operands)[base:]


def test_metrics_with_and_without_operands(set_test_backend):
    without = {m.name for m in metric_registry if m.operands is None}
    assert without == WITHOUT_OPERANDS


@pytest.mark.parametrize(
    ("metric", "tolerance"),
    [
        ("efl_mm", 1e-6),
        ("ttl_mm", 1e-6),
        ("bfd_mm", 1e-6),
        ("rms_spot_um", 1e-6),
        ("rms_wfe_waves", 1e-6),
        ("min_center_thickness_mm", 1e-6),
        ("min_edge_thickness_mm", 1e-6),
    ],
)
def test_operand_is_the_metric(set_test_backend, metric, tolerance):
    lens = CookeTriplet()
    samples = [s.value for s in metric_registry.get(metric).measure(lens)]
    assert operand_values(metric, lens) == pytest.approx(samples, abs=tolerance)


@pytest.mark.parametrize("frequency", [20.0, 50.0])
def test_mtf_operand_agrees_with_the_fft(set_test_backend, frequency):
    lens = CookeTriplet()
    options = {"frequency": frequency, "wavelength": "all"}
    samples = metric_registry.get("mtf").measure(lens, **options)
    values = operand_values("mtf", lens, **options)
    assert len(values) == len(samples) == 18
    assert values == pytest.approx([s.value for s in samples], abs=0.01)


def overlap_mtf(lens, wavelength, frequency, samples=300):
    """On-axis MTF from the overlap of two shifted copies of the pupil."""
    axis = (np.arange(samples) + 0.5) / samples * 2 - 1
    x, y = (v.ravel() for v in np.meshgrid(axis, axis))
    slope = number(lens.trace_generic(0.0, 0.0, 0.0, 1.0, wavelength).M)
    shift = frequency * wavelength * 1e-3 / (2 * abs(slope))
    inside = np.hypot(x, np.abs(y) + shift) <= 1

    def opd(height):
        pupil = UniformDistribution()
        pupil.x, pupil.y = be.array(x[inside]), be.array(height)
        wavefront = Wavefront(lens, [(0.0, 0.0)], [wavelength], 1, pupil)
        return be.to_numpy(wavefront.get_data((0.0, 0.0), wavelength).opd)

    phase = 2 * np.pi * (opd(y[inside] + shift) - opd(y[inside] - shift))
    return abs(np.exp(1j * phase).sum()) / np.count_nonzero(np.hypot(x, y) <= 1)


def test_mtf_operand_of_an_aberrated_lens(set_test_backend):
    """Near a minimum of the contrast curve, against an independent value."""
    lens = set_radius(CookeTriplet(), 1, 1.004)
    values = operand_values("mtf", lens, frequency=20.0)
    assert values[0] == pytest.approx(overlap_mtf(lens, 0.55, 20.0), abs=0.003)
    assert values[0] == pytest.approx(0.0893, abs=0.003)


def test_mtf_operand_agrees_with_the_fft_along_x(set_test_backend):
    lens = CookeTriplet()
    lens.fields.fields.clear()
    lens.fields.add(y=0, x=14)
    samples = metric_registry.get("mtf").measure(lens, frequency=20.0)
    values = operand_values("mtf", lens, frequency=20.0)
    assert values == pytest.approx([s.value for s in samples], abs=0.01)


@pytest.mark.parametrize("stop_first", [True, False])
def test_distortion_operand_has_the_sign_of_the_analysis(set_test_backend, stop_first):
    lens = singlet(stop_first)
    signed = number(Distortion(lens, [0.55], 2).data[0][1])
    assert (signed < -0.05) if stop_first else (signed > 0.05)

    spec = metric_registry.get("max_distortion_pct").operands(lens)[-1]
    value = number(operand_registry.get("distortion")(lens, **spec.input_data))
    assert value == pytest.approx(signed, abs=1e-7)
    measured = metric_registry.get("max_distortion_pct").measure(lens)
    assert spec.metric_value(value) == pytest.approx(measured[0].value, abs=1e-7)


@pytest.mark.parametrize("stop_first", [True, False])
def test_distortion_residual_is_the_relative_shortfall(set_test_backend, stop_first):
    lens = singlet(stop_first)
    efl = number(lens.paraxial.f2())
    value = metric_registry.get("max_distortion_pct").measure(lens)[0].value
    limit = value / 2
    spec = cooke_spec(efl=efl).require("max_distortion_pct", max=limit)
    operand = extra_operands(spec, lens)[-1]
    shortfall = -spec.evaluate(lens)[-1].relative_margin
    assert shortfall == pytest.approx(1.0)
    # The operand aims 5 % of the limit inside the limit.
    assert number(operand.fun()) == pytest.approx(shortfall + 0.05, rel=1e-5)


def test_distortion_cannot_be_hidden_by_the_focal_length(set_test_backend):
    """A scaled lens has the same distortion, so scaling must not help."""
    lens = CookeTriplet()
    spec = cooke_spec().require("max_distortion_pct", max=0.01)
    operands = extra_operands(spec, lens)
    assert [o.input_data["Hy"] for o in operands] == pytest.approx([0.7, 1.0])
    before = [number(o.fun()) for o in operands]
    assert max(before) > 0
    lens.updater.scale_system(1.02)
    assert [number(o.fun()) for o in operands] == pytest.approx(before, rel=1e-3)


def test_distortion_needs_an_object_at_infinity(set_test_backend):
    lens = CookeTriplet()
    lens.surfaces[0].geometry.cs.z = be.array(-1000.0)
    spec = cooke_spec().require("max_distortion_pct", max=1)
    with pytest.warns(UserWarning, match="has no optimization") as caught:
        spec.problem(lens)
    assert sum("no optimization" in str(w.message) for w in caught) == 1


def test_first_order_only_is_the_base_problem(set_test_backend):
    spec = cooke_spec(max_ttl=70, min_bfd=30)
    lens = CookeTriplet()
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*no optimization operand")
        problem = spec.problem(lens)
    types = [o.operand_type for o in problem.operands]
    assert types.count("f2") == types.count("total_track") == 1
    assert types.count("rms_spot_size") == 9
    assert types.count("center_thickness") == 4
    assert all(o.input_data["optic"] is lens for o in problem.operands)


@pytest.mark.parametrize(("wavelength", "count"), [("primary", 3), ("all", 9)])
def test_one_operand_per_field_and_wavelength(set_test_backend, wavelength, count):
    lens = CookeTriplet()
    spec = cooke_spec().require("rms_spot_um", max=10, wavelength=wavelength)
    operands = extra_operands(spec, lens)
    assert len(operands) == count
    waves = {o.input_data["wavelength"] for o in operands}
    assert waves == ({0.55} if wavelength == "primary" else {0.48, 0.55, 0.65})
    assert all(o.max_val == pytest.approx(0.95 * 0.010) for o in operands)
    assert all(o.min_val is None for o in operands)


def test_residuals_are_relative_shortfalls(set_test_backend):
    lens = CookeTriplet()
    spec = cooke_spec().require("mtf", min=0.9, frequency=20)
    spec.require("rms_spot_um", max=2.0)
    spec.require("ttl_mm", min=61, max=65)
    report = spec.evaluate(lens)
    operands = extra_operands(spec, lens)
    # The aim is 5 % inside a limit: 0.1 % for a length, and for an MTF 5 % of
    # what is left up to 1.
    for result, kind, headroom, tol in zip(
        report[3:],
        ("mtf", "rms_spot_size", "total_track"),
        (0.05 * 0.1 / 0.9, 0.05, 0.001),
        (0.02, 1e-6, 1e-6),
        strict=True,
    ):
        worst = max(number(o.fun()) for o in operands if o.operand_type == kind)
        assert result.relative_margin < 0
        assert worst == pytest.approx(headroom - result.relative_margin, abs=tol)


def solved_status(spec, maxiter):
    """Status of the last requirement before and after solving."""
    lens = CookeTriplet()
    before = spec.evaluate(lens)[-1].status
    minimize(spec.problem(lens), "dls", maxiter=maxiter)
    return before, spec.evaluate(lens)[-1].status


@pytest.mark.parametrize("limits", [{"max_ttl": 58}, {"min_bfd": 44}])
def test_an_active_length_limit_is_met(set_test_backend, limits):
    """Bounds on the limit itself would end a hair outside it."""
    assert solved_status(cooke_spec(**limits), 100) == (Status.FAIL, Status.PASS)


def test_an_active_requirement_is_met():
    be.set_backend("numpy")
    spec = cooke_spec().require("mtf", min=0.23, frequency=30)
    assert solved_status(spec, 30) == (Status.FAIL, Status.PASS)


def test_met_requirements_add_nothing(set_test_backend):
    lens = CookeTriplet()
    spec = cooke_spec().require("mtf", min=0.05, frequency=20)
    spec.require("max_distortion_pct", max=1.0)
    spec.require("rms_wfe_waves", max=5)
    base = number(BaseBuilder(spec)(lens).sum_squared())
    assert number(spec.problem(lens).sum_squared()) == pytest.approx(base, rel=1e-9)


def test_thickness_requirements_replace_the_defaults(set_test_backend):
    lens = CookeTriplet()
    spec = cooke_spec().require("min_center_thickness_mm", min=2.5)
    spec.require("min_edge_thickness_mm", min=1.7, max=9.0)
    operands = list(spec.problem(lens).operands)
    centers = [o for o in operands if o.operand_type == "center_thickness"]
    edges = [o for o in operands if o.operand_type == "edge_thickness"]
    assert [o.min_val for o in centers] == pytest.approx([1.05 * 2.5] * 3)
    step = 0.05 * (9.0 - 1.7) / 2
    lowest = sorted(o.min_val or 0 for o in edges)
    assert lowest == pytest.approx([0, 0, 0] + [1.7 + step] * 3)
    highest = sorted(o.max_val or 0 for o in edges)
    assert highest == pytest.approx([0, 0, 0] + [9.0 - step] * 3)


def test_edge_operand_uses_fresh_semi_apertures(set_test_backend):
    lens = CookeTriplet()
    lens.updater.update_paraxial()
    lens.set_aperture("EPD", 7)
    lens.surfaces[1].set_derived_semi_aperture(be.array(1.0))
    lens.surfaces[2].set_derived_semi_aperture(be.array(1.0))
    spec = cooke_spec().require("min_edge_thickness_mm", min=1.0)
    problem = spec.problem(lens)
    values = [o.value for o in problem.operands if o.operand_type == "edge_thickness"]
    measured = metric_registry.get("min_edge_thickness_mm").measure(lens)
    assert min(map(number, values)) == pytest.approx(min(s.value for s in measured))


def test_requirement_without_operand_warns_once(set_test_backend):
    spec = cooke_spec().require("lateral_color_um", max=5)
    spec.require("min_relative_illumination", min=0.4)
    spec.require("max_distortion_pct", min=0.01)
    spec.require("mtf", min=0.1, frequency=20)
    with pytest.warns(UserWarning) as caught:
        spec.problem(CookeTriplet())
    texts = [str(w.message) for w in caught if "no optimization" in str(w.message)]
    assert [t.split(" has no ")[0] for t in texts] == [
        metric_label("lateral_color_um"),
        metric_label("min_relative_illumination"),
        metric_label("max_distortion_pct"),
    ]
    assert all(
        w.filename == __file__ for w in caught if "no optimization" in str(w.message)
    )


def test_describe_names_the_options():
    spec = cooke_spec().require("mtf", min=0.1, frequency=50, wavelength="all")
    names = [describe(r) for r in spec.all_requirements()]
    mtf = f"{metric_label('mtf')} at 50 cycles/mm, all wavelengths"
    assert names == [metric_label(m) for m in ("efl_mm", "fno", "hfov_deg")] + [mtf]


def test_builders_pickle(set_test_backend):
    spec = cooke_spec().require("mtf", min=0.1, frequency=50)
    lens = CookeTriplet()
    expected = len(spec.problem(lens).operands)
    for builder in (spec.problem, SpecBuilder(spec)):
        assert len(pickle.loads(pickle.dumps(builder))(lens).operands) == expected
    copy = pickle.loads(pickle.dumps(BaseBuilder(spec)))
    assert len(copy(lens).operands) == expected - 6


def test_solving_moves_toward_the_spec(set_test_backend):
    lens = set_radius(CookeTriplet(), 6, 1.01)
    spec = cooke_spec().require("rms_spot_um", max=6.0)
    before = spec.evaluate(lens)[-1].value
    minimize(spec.problem(lens), maxiter=60)
    assert spec.evaluate(lens)[-1].value < before


def test_mirror_has_no_glass_operand(set_test_backend):
    lens = Optic()
    lens.surfaces.add(index=0, thickness=be.inf)
    lens.surfaces.add(
        index=1, radius=-100, thickness=-50, material="mirror", is_stop=True
    )
    lens.surfaces.add(index=2)
    lens.set_aperture("EPD", 5)
    lens.fields.set_type("angle")
    lens.fields.add(y=0)
    lens.wavelengths.add(0.55, is_primary=True)
    spec = cooke_spec().require("min_center_thickness_mm", min=1)
    assert requirement_operands(spec.requirements[0], lens) == []


def test_two_limits_on_one_metric_aim_between_them(set_test_backend):
    """Limits given apart aim where one requirement with both limits aims."""
    lens = CookeTriplet()
    apart = (
        cooke_spec()
        .require("mtf", min=0.3, frequency=20)
        .require("mtf", max=0.4, frequency=20)
    )
    low, high = (with_headroom(r, apart.requirements) for r in apart.requirements)
    assert (low.min, high.max) == pytest.approx((0.3025, 0.3975))
    other = cooke_spec().require("mtf", max=0.4, frequency=50).requirements[0]
    alone = with_headroom(apart.requirements[0], [other])
    assert alone.min == pytest.approx(0.315)
    assert apart.problem(lens).operands


def test_an_mtf_aim_stays_below_one():
    requirement = cooke_spec().require("mtf", min=0.96, frequency=5).requirements[0]
    assert with_headroom(requirement, []).min == pytest.approx(0.962)


@pytest.mark.parametrize(
    ("limits", "count"),
    [
        ({"max": 1}, 2),
        ({"min": 0, "max": 1}, 2),
        ({"min": 0.1, "max": 1}, 0),
        ({"max": -1}, 0),
    ],
)
def test_which_distortion_limits_are_optimized(set_test_backend, limits, count):
    spec = cooke_spec().require("max_distortion_pct", **limits)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        operands = spec.problem(CookeTriplet()).operands
    assert sum(op.operand_type == "distortion" for op in operands) == count
