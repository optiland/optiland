"""Tests for first-order tolerance sensitivities from a single Jacobian."""

from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import pandas as pd
import pytest

import optiland.backend as be
from optiland.optimization import evaluators
from optiland.optimization.operand import operand_registry
from optiland.samples.objectives import CookeTriplet
from optiland.tolerancing import (
    DistributionSampler,
    RangeSampler,
    ScalarSampler,
    SensitivityAnalysis,
    Tolerancing,
)
from optiland.tolerancing.gradient_sensitivity import GradientSensitivityAnalysis
from tests.utils import assert_allclose

if TYPE_CHECKING:
    from optiland.optic import Optic

RADIUS_SURFACE = 1
THICKNESS_SURFACE = 4
PERTURBATIONS = [
    ("radius", RADIUS_SURFACE, {}),
    ("thickness", THICKNESS_SURFACE, {}),
    ("tilt", 3, {"axis": "x"}),
    ("decenter", 5, {"axis": "y"}),
]


def scalar(value: object) -> float:
    """Read a single value on either backend."""
    return be.to_numpy(value).item()


def add_spot_operand(tolerancing: Tolerancing, height: float = 0.7) -> None:
    """Add a four-ring off-axis RMS spot measurement."""
    tolerancing.add_operand(
        "rms_spot_size",
        {
            "optic": tolerancing.optic,
            "surface_number": -1,
            "Hx": 0.0,
            "Hy": height,
            "num_rays": 4,
            "distribution": "hexapolar",
            "wavelength": 0.55,
        },
    )


def sampler_for(optic: Optic, variable_type: str, surface_number: int) -> RangeSampler:
    """Use absolute ranges around the Cooke triplet's nominal coordinates."""
    if variable_type == "tilt":
        return RangeSampler(-1e-5, 1e-5, 3)
    if variable_type == "decenter":
        return RangeSampler(-1e-4, 1e-4, 3)
    if variable_type == "radius":
        nominal = scalar(optic.surfaces[surface_number].geometry.radius)
    else:
        nominal = scalar(optic.surfaces.get_thickness(surface_number))
    return RangeSampler(nominal - 0.001, nominal + 0.001, 3)


def full_system(
    perturbations: list[tuple[str, int, dict]] = PERTURBATIONS,
) -> Tolerancing:
    """Build independent systems for the Jacobian and reference sweep."""
    optic = CookeTriplet()
    system = Tolerancing(optic)
    system.add_operand("f2", {"optic": optic})
    add_spot_operand(system)
    for kind, surface, kwargs in perturbations:
        system.add_perturbation(
            kind, sampler_for(optic, kind, surface), surface_number=surface, **kwargs
        )
    return system


def surface_state(optic: Optic) -> list[tuple]:
    """Snapshot the geometry and pose of every surface."""
    state = []
    for surface in optic.surfaces.surfaces:
        geometry = surface.geometry
        cs = geometry.cs
        state.append(
            tuple(
                scalar(value)
                for value in (
                    geometry.radius,
                    getattr(geometry, "k", 0.0),
                    surface.thickness,
                    cs.x,
                    cs.y,
                    cs.z,
                    cs.rx,
                    cs.ry,
                )
            )
        )
    return state


def check_sweep(analysis: GradientSensitivityAnalysis, system: Tolerancing) -> None:
    """Use a separate three-point sweep to verify slopes and both predictions."""
    sweep = SensitivityAnalysis(system)
    sweep.run()
    trials = sweep.get_results()
    for row in analysis.get_results().itertuples(index=False):
        group = trials[trials["perturbation_type"] == row.perturbation]
        start, nominal, end = map(scalar, group["perturbation_value"])
        values = group[row.operand]
        slope = (values.iloc[-1] - values.iloc[0]) / (end - start)
        if slope == 0.0:
            assert abs(row.sensitivity) < 1e-9
        else:
            assert abs(row.sensitivity / slope - 1) < 0.01
            assert_allclose(
                [row.predicted_change_start, row.predicted_change_end],
                [slope * (start - nominal), slope * (end - nominal)],
                rtol=0.01,
                atol=0,
            )


@pytest.mark.parametrize("spec", PERTURBATIONS)
def test_sensitivity_matches_sweep_slope(
    set_test_backend: None, spec: tuple[str, int, dict]
) -> None:
    """Each individual column agrees with a three-point sweep."""
    analysis = GradientSensitivityAnalysis(full_system([spec]))
    analysis.run()
    check_sweep(analysis, full_system([spec]))


def test_sensitivity_matches_sweep_at_half_the_step(set_test_backend: None) -> None:
    """Halving the tolerance range halves both changes at the same slope."""
    slopes = []
    for h in (0.001, 0.0005):
        system, sweep = (full_system(PERTURBATIONS[:1]) for _ in range(2))
        radius = scalar(system.optic.surfaces[RADIUS_SURFACE].geometry.radius)
        for case in (system, sweep):
            case.perturbations[0].sampler = RangeSampler(radius - h, radius + h, 3)
        analysis = GradientSensitivityAnalysis(system)
        analysis.run()
        check_sweep(analysis, sweep)
        slopes.append(analysis.get_results()["sensitivity"].to_numpy())
    assert_allclose(*slopes, rtol=1e-12, atol=0)


def test_one_jacobian_for_all_columns(
    set_test_backend: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both real-ray metrics respond to tilt and decenter on this off-axis field."""
    system, reference = full_system(), full_system()
    for case in (system, reference):
        case.add_operand(
            "real_y_intercept",
            {
                "optic": case.optic,
                "surface_number": -1,
                "Hx": 0.0,
                "Hy": 0.7,
                "Px": 0.0,
                "Py": 0.5,
                "wavelength": 0.55,
            },
        )

    cls = evaluator_class()
    original = cls.jacobian
    calls = []

    def record(evaluator, x, r0=None):
        jacobian = original(evaluator, x, r0)
        calls.append(evaluator.nfev)
        return jacobian

    monkeypatch.setattr(cls, "jacobian", record)
    analysis = GradientSensitivityAnalysis(system)
    analysis.run()
    assert calls == [1 if be.get_backend() == "torch" else 9]
    check_sweep(analysis, reference)


def test_asymmetric_range_uses_nominal_inside_bounds(set_test_backend: None) -> None:
    """For F(t) = t the derivative is one even inside the allowed interval."""
    lens = CookeTriplet()
    system = Tolerancing(lens)
    t = scalar(lens.surfaces.get_thickness(4))
    system.add_operand(
        "center_thickness",
        {"optic": lens, "surface_number": 4},
        min_val=t - 1,
        max_val=t + 1,
    )
    system.add_perturbation(
        "thickness", RangeSampler(t - 0.02, t + 0.01, 3), surface_number=4
    )
    analysis = GradientSensitivityAnalysis(system)
    analysis.run()
    row = analysis.get_results().iloc[0]
    assert_allclose(
        [row.sensitivity, row.predicted_change_start, row.predicted_change_end],
        [1.0, -0.02, 0.01],
        rtol=1e-8,
        atol=0,
    )
    fig, ax = analysis.view()
    try:
        assert_allclose(ax.images[0].get_array(), [[0.02]], rtol=1e-8, atol=0)
    finally:
        plt.close(fig)


def test_results_shape_and_order(set_test_backend: None) -> None:
    """Rows are ordered by perturbation index and then operand index."""
    tolerancing = full_system()
    analysis = GradientSensitivityAnalysis(tolerancing)
    analysis.run()
    results = analysis.get_results()

    m, n = len(analysis.operand_names), len(tolerancing.perturbations)
    assert (m, n) == (2, 4)
    assert len(results) == m * n
    assert list(results.columns) == [
        "operand_index",
        "operand",
        "perturbation_index",
        "perturbation",
        "nominal_value",
        "sensitivity",
        "delta_start",
        "delta_end",
        "predicted_change_start",
        "predicted_change_end",
    ]
    order = list(
        zip(results["perturbation_index"], results["operand_index"], strict=True)
    )
    assert order == [(j, i) for j in range(n) for i in range(m)]
    assert list(results["operand"].unique()) == analysis.operand_names
    assert len(results["perturbation"].unique()) == n
    assert [p.label for p in tolerancing.perturbations] == list(
        results["perturbation"].drop_duplicates()
    )


def test_predictions_are_sensitivity_times_delta(set_test_backend: None) -> None:
    """Both predictions follow the endpoint offsets exactly."""
    analysis = GradientSensitivityAnalysis(full_system())
    analysis.run()
    results = analysis.get_results()
    for side in ("start", "end"):
        expected = results["sensitivity"] * results[f"delta_{side}"]
        assert_allclose(
            results[f"predicted_change_{side}"].to_numpy(),
            expected.to_numpy(),
            rtol=1e-12,
            atol=0,
        )


def test_delta_is_endpoint_offset_from_nominal(set_test_backend: None) -> None:
    """Each delta is the sampler endpoint minus the nominal coordinate."""
    tolerancing = full_system()
    analysis = GradientSensitivityAnalysis(tolerancing)
    analysis.run()
    results = analysis.get_results()

    for j, perturbation in enumerate(tolerancing.perturbations):
        values = be.to_numpy(perturbation.sampler.values)
        nominal = scalar(perturbation.variable.value)
        rows = results[results["perturbation_index"] == j]
        assert rows["nominal_value"].nunique() == 1
        assert float(rows["nominal_value"].iloc[0]) == pytest.approx(nominal, abs=1e-12)
        assert float(rows["delta_start"].iloc[0]) == pytest.approx(
            values[0] - nominal, abs=1e-12
        )
        assert float(rows["delta_end"].iloc[0]) == pytest.approx(
            values[-1] - nominal, abs=1e-12
        )


def test_descending_range_keeps_its_direction(set_test_backend: None) -> None:
    """Reversing a range swaps its predictions and preserves the slope."""
    system = full_system(PERTURBATIONS[:1])
    analysis = GradientSensitivityAnalysis(system)
    analysis.run()
    original = analysis.get_results().iloc[0]
    r = original.nominal_value
    system.perturbations[0].sampler = RangeSampler(r + 0.001, r - 0.001, 3)
    analysis.run()
    row = analysis.get_results().iloc[0]
    assert_allclose(
        [row.delta_start, row.delta_end], [0.001, -0.001], rtol=0, atol=1e-12
    )
    assert_allclose(
        row.predicted_change_start, -row.predicted_change_end, rtol=1e-12, atol=1e-15
    )
    assert_allclose(row.sensitivity, original.sensitivity, rtol=1e-10, atol=0)


def test_optic_and_perturbations_are_untouched(set_test_backend: None) -> None:
    """A run changes nothing on the caller's objects."""
    tolerancing = full_system()
    surfaces_before = surface_state(tolerancing.optic)
    values_before = [p.value for p in tolerancing.perturbations]
    indices_before = [p.sampler.index for p in tolerancing.perturbations]

    GradientSensitivityAnalysis(tolerancing).run()

    assert surface_state(tolerancing.optic) == surfaces_before
    assert [p.value for p in tolerancing.perturbations] == values_before
    assert [p.sampler.index for p in tolerancing.perturbations] == indices_before


def test_sampler_position_survives_a_pre_advanced_index(set_test_backend: None) -> None:
    """A sampler the caller already stepped through keeps its position."""
    tolerancing = full_system()
    for perturbation in tolerancing.perturbations:
        perturbation.sampler.index = 2
    before = [p.sampler.index for p in tolerancing.perturbations]

    GradientSensitivityAnalysis(tolerancing).run()

    assert [p.sampler.index for p in tolerancing.perturbations] == before


def test_run_uses_nominal_after_a_perturbation_is_applied(
    set_test_backend: None,
) -> None:
    """A perturbation the caller already applied is undone only on the copy."""
    tolerancing = full_system()
    surfaces_before = surface_state(tolerancing.optic)
    tolerancing.perturbations[0].apply()
    applied = surface_state(tolerancing.optic)
    assert applied != surfaces_before

    analysis = GradientSensitivityAnalysis(tolerancing)
    analysis.run()

    # The caller keeps the applied state; the analysis was taken at nominal.
    assert surface_state(tolerancing.optic) == applied
    reference = GradientSensitivityAnalysis(full_system())
    reference.run()
    assert_allclose(
        analysis.get_results()["sensitivity"].to_numpy(dtype=float),
        reference.get_results()["sensitivity"].to_numpy(dtype=float),
        rtol=1e-10,
        atol=0,
    )


def evaluator_class() -> type:
    """Select the public evaluator class to instrument in each backend."""
    if be.get_backend() == "torch":
        return evaluators.AutogradEvaluator
    return evaluators.FiniteDiffEvaluator


def test_failure_leaves_everything_untouched_and_keeps_old_results(
    set_test_backend: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fail after a real evaluator write and verify the previous result survives."""
    system = full_system()
    analysis = GradientSensitivityAnalysis(system)
    analysis.run()
    first = analysis.get_results().copy()
    before = surface_state(system.optic)

    def explode(evaluator, x, r0=None):
        shifted = x + 0.0
        shifted[0] += 1.0
        evaluator.write_x(shifted)
        assert surface_state(evaluator.problem.variables[0].optic) != before
        raise RuntimeError("boom")

    monkeypatch.setattr(evaluator_class(), "jacobian", explode)
    if be.get_backend() == "torch":
        monkeypatch.setattr(be.grad_mode, "requires_grad", False)
    with pytest.raises(RuntimeError, match="boom"):
        analysis.run()
    if be.get_backend() == "torch":
        assert not be.grad_mode.requires_grad
    assert surface_state(system.optic) == before
    pd.testing.assert_frame_equal(analysis.get_results(), first)


def test_get_results_before_run_raises(set_test_backend: None) -> None:
    """There is nothing to report before a successful run."""
    analysis = GradientSensitivityAnalysis(full_system())
    with pytest.raises(RuntimeError, match="No results"):
        analysis.get_results()
    with pytest.raises(RuntimeError, match="No results"):
        analysis.view()


def test_rejects_compensator(set_test_backend: None) -> None:
    """Compensated sensitivities need the implicit-function theorem."""
    tolerancing = full_system()
    tolerancing.add_compensator("thickness", surface_number=2)
    with pytest.raises(NotImplementedError, match="SensitivityAnalysis"):
        GradientSensitivityAnalysis(tolerancing)


def test_rejects_quick_focus(set_test_backend: None) -> None:
    """Quick focus is a compensator too."""
    tolerancing = full_system()
    tolerancing.add_compensator("quick_focus")
    with pytest.raises(NotImplementedError, match="SensitivityAnalysis"):
        GradientSensitivityAnalysis(tolerancing)


def test_compensator_added_after_construction_is_caught(set_test_backend: None) -> None:
    """The check repeats, because a compensator can appear later."""
    tolerancing = full_system()
    analysis = GradientSensitivityAnalysis(tolerancing)
    tolerancing.add_compensator("thickness", surface_number=2)
    with pytest.raises(NotImplementedError, match="SensitivityAnalysis"):
        analysis.run()


def test_rejects_duplicate_variable_on_rerun(set_test_backend: None) -> None:
    """Two ranges for the same radius would silently zero the first column."""
    system = full_system()
    analysis = GradientSensitivityAnalysis(system)
    system.add_perturbation("radius", RangeSampler(21, 23, 3), surface_number=1)
    with pytest.raises(ValueError, match="0 and 4"):
        analysis.run()


def test_rejects_nonfinite_endpoint(set_test_backend: None) -> None:
    """An undefined endpoint cannot predict a change."""
    system = full_system()
    system.perturbations[0].sampler = RangeSampler(float("nan"), 23, 3)
    with pytest.raises(ValueError, match="finite range endpoints"):
        GradientSensitivityAnalysis(system)


def test_rejects_drawing_tolerance(set_test_backend: None) -> None:
    """Reject add_tolerance both before construction and before a later run."""
    system = full_system()
    analysis = GradientSensitivityAnalysis(system)
    system.add_tolerance("radius", surface_number=1, limit=0.05)
    with pytest.raises(NotImplementedError, match="add_tolerance.*SensitivityAnalysis"):
        GradientSensitivityAnalysis(system)
    with pytest.raises(NotImplementedError, match="add_tolerance"):
        analysis.run()


@pytest.mark.parametrize("sampler", [ScalarSampler, DistributionSampler])
def test_rejects_sampler_without_a_range(set_test_backend: None, sampler: type) -> None:
    """Neither fixed nor random samples define endpoints."""
    system = full_system()
    analysis = GradientSensitivityAnalysis(system)
    system.perturbations[0].sampler = (
        sampler(1.0) if sampler is ScalarSampler else sampler("uniform")
    )
    with pytest.raises(ValueError, match="Only range samplers"):
        GradientSensitivityAnalysis(system)
    with pytest.raises(ValueError, match="RangeSampler"):
        analysis.run()


def test_rejects_a_range_with_one_point(set_test_backend: None) -> None:
    """Both endpoints cannot be recovered from a single sample."""
    tolerancing = full_system()
    tolerancing.perturbations = []
    tolerancing.add_perturbation(
        "radius", RangeSampler(22.0, 22.0, 1), surface_number=1
    )
    with pytest.raises(ValueError, match="at least 2"):
        GradientSensitivityAnalysis(tolerancing)


def test_rejects_pickup_controlled_variable(set_test_backend: None) -> None:
    """A pickup-driven value is not an independent degree of freedom."""
    tolerancing = full_system()
    tolerancing.optic.pickups.add(
        source_surface_idx=2,
        attr_type="radius",
        target_surface_idx=RADIUS_SURFACE,
        scale=1,
    )
    with pytest.raises(ValueError, match="pickup"):
        GradientSensitivityAnalysis(tolerancing)


def test_validates_empty_systems_like_sensitivity_analysis(
    set_test_backend: None,
) -> None:
    """The same messages as the sweeping analysis."""
    tolerancing = full_system()
    tolerancing.operands = []
    with pytest.raises(
        ValueError, match="No operands found in the tolerancing system."
    ):
        GradientSensitivityAnalysis(tolerancing)

    tolerancing = full_system()
    tolerancing.perturbations = []
    with pytest.raises(
        ValueError, match="No perturbations found in the tolerancing system."
    ):
        GradientSensitivityAnalysis(tolerancing)


@pytest.mark.parametrize("weight", [0.25, 0.0])
def test_value_operand_pins_the_weight_to_one(
    set_test_backend: None, monkeypatch: pytest.MonkeyPatch, weight: float
) -> None:
    """An indexed measurement keeps its slope even at zero effective weight."""
    system = full_system(PERTURBATIONS[:1])
    optic = system.optic
    optic.fields.add(y=0.5, weight=0.25)
    optic.wavelengths.add(0.486, weight=weight)
    lookup = operand_registry.get

    def radius(optic, field, wavelength):
        return optic.surfaces[1].geometry.radius

    monkeypatch.setattr(
        operand_registry,
        "get",
        lambda key: radius if key == "test_radius" else lookup(key),
    )
    system.add_operand(
        "test_radius",
        {
            "optic": optic,
            "field": len(optic.fields.fields) - 1,
            "wavelength": len(optic.wavelengths.wavelengths) - 1,
        },
        weight=7.5,
    )
    assert system.operands[-1].effective_weight() == pytest.approx(7.5 * 0.25 * weight)
    analysis = GradientSensitivityAnalysis(system)
    analysis.run()
    assert_allclose(
        analysis.get_results().iloc[-1].sensitivity, 1.0, rtol=1e-10, atol=0
    )


def test_weights_and_targets_do_not_leak_into_the_sensitivity(
    set_test_backend: None,
) -> None:
    """Zero weight must not drop a row and a target must not offset a value."""
    system = full_system(PERTURBATIONS[:1])
    analysis = GradientSensitivityAnalysis(system)
    analysis.run()
    expected = analysis.get_results()["sensitivity"].to_numpy()
    system.operands[0].target = 999.0
    system.operands[0].weight = 0.0
    system.operands[1].weight = 7.5
    analysis.run()
    actual = analysis.get_results()["sensitivity"].to_numpy()
    assert len(actual) == 2
    assert be.all(be.isfinite(be.asarray(actual)))
    assert_allclose(actual, expected, rtol=1e-10, atol=0)


def test_no_six_entry_limit(set_test_backend: None) -> None:
    """The heatmap has no grid to overflow, so neither does the analysis."""
    optic = CookeTriplet()
    tolerancing = Tolerancing(optic)
    for i in range(7):
        add_spot_operand(tolerancing, height=0.1 * i)
    # Seven independent, small perturbations on real free variables, each
    # straddling its own nominal value.
    variables = [("radius", i) for i in range(1, 7)] + [("thickness", 3)]
    for variable_type, surface_number in variables:
        tolerancing.add_perturbation(
            variable_type,
            sampler_for(optic, variable_type, surface_number),
            surface_number=surface_number,
        )
    analysis = GradientSensitivityAnalysis(tolerancing)
    analysis.run()
    assert len(analysis.get_results()) == 49


def test_backends_agree(set_test_backend: None) -> None:
    """Compare each available backend with an independent NumPy run."""
    analysis = GradientSensitivityAnalysis(full_system())
    analysis.run()
    values = analysis.get_results()["sensitivity"].to_numpy(dtype=float)
    backend = be.get_backend()
    try:
        be.set_backend("numpy")
        reference = GradientSensitivityAnalysis(full_system())
        reference.run()
    finally:
        be.set_backend(backend)
    assert_allclose(
        values, reference.get_results()["sensitivity"].to_numpy(), rtol=1e-5, atol=0
    )


def test_view_plots_the_larger_absolute_change(set_test_backend: None) -> None:
    """Cells show the larger of the two predicted changes, in absolute value."""
    tolerancing = full_system()
    analysis = GradientSensitivityAnalysis(tolerancing)
    analysis.run()
    results = analysis.get_results()

    fig, ax = analysis.view()
    try:
        magnitude = ax.images[0].get_array()
        expected = (
            results[["predicted_change_start", "predicted_change_end"]]
            .abs()
            .max(axis=1)
        )
        assert_allclose(
            magnitude, expected.to_numpy().reshape(4, 2).T, rtol=1e-12, atol=0
        )
        assert len(ax.get_xticks()) == len(tolerancing.perturbations)
        assert len(ax.get_yticks()) == len(analysis.operand_names)
    finally:
        plt.close(fig)


def test_view_keeps_completed_run_labels(set_test_backend: None) -> None:
    """A configuration change affects the next run, not the saved plot."""
    system = full_system()
    analysis = GradientSensitivityAnalysis(system)
    analysis.run()
    labels = [p.label for p in system.perturbations]
    system.perturbations.pop()
    add_spot_operand(system, height=0.4)
    fig, ax = analysis.view()
    try:
        assert [tick.get_text() for tick in ax.get_xticklabels()] == labels
    finally:
        plt.close(fig)
    analysis.run()
    assert len(analysis.get_results()) == 9
