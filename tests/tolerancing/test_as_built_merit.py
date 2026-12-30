"""Tests for the as-built merit and its first-order model."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest

import optiland.backend as be
from optiland.coordinate_system import CoordinateSystem
from optiland.optic import Optic
from optiland.optimization import OptimizationProblem, minimize
from optiland.optimization.block import (
    BlockContext,
    DefaultMeritBlock,
    direct_context,
)
from optiland.optimization.evaluators.finite_difference import FiniteDiffEvaluator
from optiland.optimization.failure import ConfigurationError
from optiland.paraxial_path import UnsupportedParaxialGeometryError
from optiland.samples.objectives import CookeTriplet
from optiland.tolerancing import (
    AsBuiltMeritBlock,
    Distribution,
    MultiConfigTolerancing,
    RangeSampler,
    RayPath,
    ToleranceType,
    Tolerancing,
    tolerance_registry,
)
from optiland.tolerancing.base import Phase
from optiland.tolerancing.monte_carlo import MonteCarlo
from tests.utils import assert_allclose


def _lens(rows, epd, field, finite=False, wavelengths=(0.55,)) -> Optic:
    """Build a lens from keyword arguments per surface."""
    lens = Optic()
    lens.surfaces.add(index=0, thickness=200.0 if finite else be.inf)
    for index, row in enumerate(rows, 1):
        lens.surfaces.add(index=index, **row)
    lens.surfaces.add(index=len(rows) + 1)
    lens.set_aperture("EPD", epd)
    lens.fields.set_type("object_height" if finite else "angle")
    lens.fields.add(y=0)
    lens.fields.add(y=field)
    for index, wavelength in enumerate(wavelengths):
        lens.wavelengths.add(wavelength, is_primary=index == 0)
    return lens


def _asphere() -> Optic:
    glass = "N-BK7"
    front = {"radius": 40.0, "conic": -0.5, "thickness": 5.0, "material": glass}
    front |= {"surface_type": "even_asphere", "coefficients": [0.0, -1e-7]}
    return _lens(
        [
            front | {"is_stop": True},
            {"radius": -60.0, "conic": 0.3, "thickness": 45.2},
        ],
        epd=5.0,
        field=2.0,
        wavelengths=(0.55, 0.65),
    )


def _finite() -> Optic:
    return _lens(
        [
            {"radius": 60.0, "thickness": 4.0, "material": "N-BK7"},
            {"radius": -60.0, "thickness": 3.0},
            {"radius": be.inf, "thickness": 3.0, "is_stop": True},
            {"radius": 80.0, "thickness": 3.0, "material": "SF6"},
            {"radius": 200.0, "thickness": 72.0},
        ],
        epd=4.0,
        field=5.0,
        finite=True,
    )


def _telescope() -> Optic:
    return _lens(
        [
            {
                "radius": -200.0,
                "conic": -1.0,
                "thickness": -60.0,
                "material": "mirror",
                "is_stop": True,
            },
            {
                "radius": -100.0,
                "conic": -2.25,
                "thickness": 200.0,
                "material": "mirror",
            },
        ],
        epd=15.0,
        field=0.2,
    )


def _triplet() -> Optic:
    lens = CookeTriplet()
    lens.set_aperture("EPD", 3.0)
    return lens


LENSES = {
    "triplet": _triplet,
    "asphere": _asphere,
    "finite": _finite,
    "telescope": _telescope,
}


# Rays of one field point and wavelength, by default.
RAYS = 32

# Deviations that a trace refuses, since it finds the pupil by paraxial rays.
# The model has no such limit.
UNTRACEABLE = {"finite": {"Element Tilt X S1-2", "Element Tilt Y S1-2"}}


def _add_everything(tolerancing: Tolerancing) -> None:
    """Add one tolerance of every type and argument to a lens."""
    lens = tolerancing.optic
    last = lens.surfaces.num_surfaces - 2
    curved = [
        k
        for k in range(1, last + 1)
        if np.isfinite(float(lens.surfaces[k].geometry.radius))
    ]
    for k in curved:
        add = tolerancing.add_tolerance
        add("radius", 0.01, surface_number=k)
        add("fringes", 1.0, surface_number=k)
        add("conic", 0.01, surface_number=k)
        add("irregularity", 1.0, surface_number=k, kind="B", angle=20.0)
        add("irregularity", 1.0, surface_number=k, kind="C")
        for axis in "xy":
            add("surface_decenter", 0.02, surface_number=k, axis=axis)
            add("surface_tilt", 0.02, surface_number=k, axis=axis)
    tolerancing.add_tolerance("thickness", 0.02, surface_number=1)
    tolerancing.add_tolerance("thickness", 0.02, surface_number=last)
    tolerancing.add_tolerance("thickness", 0.02, surface_number=1, adjust=last)
    for axis in "xy":
        tolerancing.add_tolerance("element_decenter", 0.02, first=1, last=2, axis=axis)
        for pivot in ("center", "last", 1.5):
            tolerancing.add_tolerance(
                "element_tilt", 0.02, first=1, last=2, axis=axis, pivot=pivot
            )
    tolerancing.add_tolerance("element_roll", 0.05, first=1, last=2)
    if not lens.surfaces[0].is_infinite:
        tolerancing.add_tolerance("thickness", 0.02, surface_number=0)
    if lens.surfaces[1].material_post.n(0.4861) != lens.surfaces[1].material_post.n(
        0.6563
    ):
        tolerancing.add_tolerance("index", 5e-4, surface_number=1)
        tolerancing.add_tolerance("abbe", 0.3, surface_number=1)


def _nominal(block: AsBuiltMeritBlock) -> np.ndarray:
    """The nominal rows by a new trace."""
    rows = be.to_numpy(block.residuals(direct_context([block])))
    return rows[: rows.size // (1 + len(block.tolerancing.perturbations))]


def _tolerance_rows(block: AsBuiltMeritBlock) -> np.ndarray:
    rows = be.to_numpy(block.residuals(direct_context([block])))
    return rows.reshape(1 + len(block.tolerancing.perturbations), -1)[1:]


def _central_difference(block, tolerance, step) -> np.ndarray:
    try:
        tolerance.apply_value(step)
        plus = _nominal(block)
        tolerance.apply_value(-step)
        minus = _nominal(block)
    finally:
        tolerance.reset()
    return (plus - minus) / (2 * step)


def _trace(lens) -> SimpleNamespace:
    """Trace a few rays of the largest field; return them on every surface."""
    Px = be.array([0.0, 0.0, 0.9, -0.5, 0.6])
    Py = be.array([0.0, 0.9, 0.0, -0.8, 0.4])
    zero = be.zeros_like(Px)
    lens.trace_generic(zero, be.ones_like(Px), Px, Py, 0.55)
    group = lens.surfaces
    rays = SimpleNamespace(
        positions=np.array([be.to_numpy(getattr(group, a)) for a in "xyz"]),
        directions=np.array([be.to_numpy(getattr(group, a)) for a in "LMN"]),
        index=np.outer(be.to_numpy(group.n(0.55)), np.ones(5)),
        image=float(np.ravel(be.to_numpy(group[-1].geometry.cs.z))[0]),
    )
    # path from the incident wavefront, not from the plane where the rays start
    launch = np.sum(rays.directions[:, 0] * rays.positions[:, 0], axis=0)
    infinite = lens.surfaces[0].is_infinite
    rays.path = be.to_numpy(group.opd)[-1] + rays.index[0] * launch * infinite
    return rays


def _assert_exact_slope(lens, tolerance, step) -> None:
    """Compare ``path_change`` with traces, with no approximation left.

    The path to the image changes as ``path_change`` says, plus the part from
    the shift of the point where the ray meets the image.
    """
    nominal = _trace(lens)
    path = RayPath(lens, nominal.positions, nominal.directions, nominal.index)
    predicted = be.to_numpy(tolerance.type.path_change(path)) * np.ones(5)
    ends = []
    for sign in (1, -1):
        tolerance.apply_value(sign * step)
        ends.append(_trace(lens))
        tolerance.reset()
    plus, minus = ends
    shift = (plus.positions - minus.positions)[:, -1] / (2 * step)
    shift[2] -= (plus.image - minus.image) / (2 * step)
    momentum = nominal.index[-1] * nominal.directions[:, -1]
    traced = (plus.path - minus.path) / (2 * step) - np.sum(momentum * shift, axis=0)
    # what is lost when two almost equal paths are subtracted
    roundoff = 1e-14 * np.abs(nominal.path).max() / step
    error = np.abs(predicted - traced).max()
    assert error < 1e-4 * np.abs(traced).max() + roundoff, (
        tolerance.label,
        predicted,
        traced,
    )


@pytest.mark.parametrize("name", LENSES)
def test_path_change_of_every_type_is_exact(name):
    be.set_backend("numpy")
    lens = LENSES[name]()
    tolerancing = Tolerancing(lens)
    _add_everything(tolerancing)
    skipped = set()
    for tolerance in tolerancing.perturbations:
        try:
            _assert_exact_slope(lens, tolerance, 0.02 * tolerance.plus)
        except UnsupportedParaxialGeometryError:
            tolerance.reset()
            skipped.add(tolerance.label)
    assert skipped == UNTRACEABLE.get(name, set())


def _tilt_element(lens) -> None:
    cs = lens.surfaces[3].geometry.cs
    cs.rx, cs.ry, cs.y = be.array(0.02), be.array(-0.03), be.array(0.1)
    cs.rz = be.array(0.5)


def test_path_change_is_exact_on_a_tilted_surface():
    """The axes of a surface follow its nominal tilts."""
    be.set_backend("numpy")
    lens = CookeTriplet()
    _tilt_element(lens)
    tolerancing = Tolerancing(lens)
    for axis in "xy":
        tolerancing.add_tolerance("surface_decenter", 0.02, surface_number=3, axis=axis)
        tolerancing.add_tolerance("surface_tilt", 0.02, surface_number=3, axis=axis)
        tolerancing.add_tolerance("element_tilt", 0.02, first=3, last=4, axis=axis)
        tolerancing.add_tolerance("element_decenter", 0.02, first=3, last=4, axis=axis)
    tolerancing.add_tolerance("fringes", 1.0, surface_number=3)
    tolerancing.add_tolerance("irregularity", 1.0, surface_number=3)
    for tolerance in tolerancing.perturbations:
        _assert_exact_slope(lens, tolerance, 0.02 * tolerance.plus)


def test_tilted_lens_needs_its_own_fields():
    be.set_backend("numpy")
    lens = CookeTriplet()
    _tilt_element(lens)
    tolerancing = Tolerancing(lens)
    tolerancing.add_tolerance("surface_tilt", 0.02, surface_number=3, axis="x")
    with pytest.raises(ConfigurationError, match="fields='all'"):
        AsBuiltMeritBlock(tolerancing)
    with pytest.warns(UserWarning, match="mirror image"):
        AsBuiltMeritBlock(tolerancing, fields="all")


@pytest.mark.parametrize("name", LENSES)
def test_wavefront_change_matches_traces(name):
    """The size of the wavefront change of each important tolerance.

    Here the model is not exact: it leaves out a term in proportion to the
    ray aberrations of the nominal lens.
    """
    be.set_backend("numpy")
    tolerancing = Tolerancing(LENSES[name]())
    _add_everything(tolerancing)
    # one of each type is enough: the test above has them all
    first = {
        type(t.type): t
        for t in reversed(tolerancing.perturbations)
        # the exit pupil of a tilted finite system or telescope is not defined
        if name in ("triplet", "asphere") or t.phase != Phase.RIGID_BODY
    }
    tolerancing.perturbations = list(first.values())
    block = AsBuiltMeritBlock(tolerancing)
    sizes = np.linalg.norm(_tolerance_rows(block), axis=1)
    traced = np.zeros_like(sizes)
    for i, tolerance in enumerate(tolerancing.perturbations):
        _, std = tolerance.distribution.moments(*tolerance.limits)
        slope = _central_difference(block, tolerance, 0.02 * tolerance.plus)
        traced[i] = std * np.linalg.norm(slope)
    total = np.linalg.norm(traced)
    important = traced > 0.05 * total
    assert_allclose(sizes[important], traced[important], rtol=0.05)
    assert_allclose(np.linalg.norm(sizes), total, rtol=0.03)


@pytest.mark.parametrize("name", LENSES)
def test_nominal_rows_are_the_default_merit_without_tilt(set_test_backend, name):
    lens = LENSES[name]()
    tolerancing = Tolerancing(lens)
    tolerancing.add_tolerance("thickness", 0.01, surface_number=1)
    block = AsBuiltMeritBlock(tolerancing, fields="all", rings=3, arms=6)
    default = DefaultMeritBlock(lens, "wavefront")
    context = direct_context([default])
    expected = be.to_numpy(default.residuals(context)).reshape(-1, 18)
    root = np.sqrt(be.to_numpy(default._quadrature))
    for row, reference, request in zip(
        _nominal(block).reshape(-1, 18),
        expected,
        default.trace_requests(),
        strict=True,
    ):
        tilts = [be.to_numpy(context.read(request, a))[:18] for a in ("L", "M")]
        basis = root[:, None] * np.stack([np.ones(18), *tilts], axis=1)
        fit = basis @ np.linalg.lstsq(basis, reference, rcond=None)[0]
        assert_allclose(row, reference - fit, atol=2e-6)


def _toleranced_triplet(wavelengths=False) -> Tolerancing:
    lens = CookeTriplet()
    if not wavelengths:
        lens.wavelengths.wavelengths = [lens.wavelengths.wavelengths[1]]
    tolerancing = Tolerancing(lens)
    tolerancing.add_default_tolerances(
        {
            "fringes": 4,
            "thickness": 0.05,
            "index": 5e-4,
            "element_decenter": 0.05,
            "element_tilt": 0.1,
        }
    )
    tolerancing.add_compensator("thickness", surface_number=6)
    return tolerancing


def test_prediction_matches_monte_carlo():
    """Each trial of a real Monte Carlo run, against the linear model."""
    be.set_backend("numpy")
    tolerancing = _toleranced_triplet()
    lens = tolerancing.optic
    fields = [(0.0, 0.0), (0.0, 0.7), (0.0, 1.0), (0.0, -0.7), (0.0, -1.0)]
    for Hx, Hy in fields:
        data = {"optic": lens, "Hx": Hx, "Hy": Hy, "num_rays": 6, "wavelength": 0.55}
        tolerancing.add_operand(
            "rms_wavefront", data | {"remove_tilt": True}, target=0.0
        )
    monte_carlo = MonteCarlo(tolerancing)
    monte_carlo.run(12, seed=5)
    results = monte_carlo.get_results()
    weights = np.array([1.0, 0.5, 0.5, 0.5, 0.5])
    traced = results[monte_carlo.operand_names].to_numpy() ** 2 @ weights / 3

    block = AsBuiltMeritBlock(tolerancing)
    _, changes, nominal, _ = block._wavefronts(direct_context([block]))
    deviations = results[[t.label for t in tolerancing.perturbations]].to_numpy()
    predicted = np.sum((nominal + deviations @ changes) ** 2, axis=1) / 3
    assert_allclose(np.sqrt(predicted), np.sqrt(traced), rtol=0.05)
    assert np.sqrt(predicted.mean() / traced.mean()) == pytest.approx(1, abs=0.02)


def test_estimate_agrees_with_the_rows(set_test_backend):
    tolerancing = _toleranced_triplet(wavelengths=True)
    tolerancing.optic.fields.fields[2].weight = 2.0
    tolerancing.add_tolerance("thickness", minus=0.0, plus=0.1, surface_number=3)
    block = AsBuiltMeritBlock(tolerancing)
    estimate = block.estimate(num_samples=4000)
    total = 4.0 * 3  # field weights times wavelengths
    rows = be.to_numpy(block.residuals(direct_context([block])))
    spread = np.sum(_tolerance_rows(block) ** 2) / total
    table = estimate.contributions
    assert np.sum(table["rms"] ** 2) == pytest.approx(spread, rel=1e-5)
    assert table["share"].sum() == pytest.approx(1.0)
    assert table["rms"].is_monotonic_decreasing
    # the nominal rows keep their focus error, which a trial compensates
    assert estimate.expected**2 <= np.sum(rows**2) / total * (1 + 1e-6)
    assert estimate.median < estimate.expected < estimate.p90
    assert "90th percentile" in str(estimate)


def test_estimate_percentiles_follow_the_expected_square():
    be.set_backend("numpy")
    tolerancing = Tolerancing(_triplet())
    tolerancing.add_tolerance(
        "element_decenter", 0.05, first=3, last=4, axis="y", distribution="end_point"
    )
    estimate = AsBuiltMeritBlock(tolerancing).estimate()
    # one deviation of fixed size: every lens is one of two
    assert estimate.p90 == pytest.approx(estimate.expected, rel=0.02)
    assert estimate.median == pytest.approx(estimate.expected, rel=0.02)


def test_evaluation_leaves_the_lens_alone(set_test_backend):
    tolerancing = Tolerancing(_asphere())
    _add_everything(tolerancing)
    before = tolerancing.optic.to_dict()
    block = AsBuiltMeritBlock(tolerancing)
    block.residuals(direct_context([block]))
    block.estimate(num_samples=10)
    assert tolerancing.optic.to_dict() == before


def test_compensators_remove_what_they_can():
    be.set_backend("numpy")
    lens = _triplet()
    focus = Tolerancing(lens)
    focus.add_tolerance("thickness", 0.05, surface_number=6)
    assert AsBuiltMeritBlock(focus).estimate().contributions["rms"][0] > 1e-3
    focus.add_compensator("thickness", surface_number=6)
    focus.add_compensator("thickness", surface_number=6)  # dependent: no effect
    assert AsBuiltMeritBlock(focus).estimate().contributions["rms"][0] < 1e-9

    coma = Tolerancing(lens)
    coma.add_tolerance("element_decenter", 0.05, first=1, last=2, axis="y")
    alone = AsBuiltMeritBlock(coma).estimate().expected
    coma.add_compensator("decenter", surface_number=3, axis="y")
    coma.add_compensator("tilt", surface_number=3, axis="x")
    coma.add_compensator("reciprocal_radius", surface_number=5)
    assert AsBuiltMeritBlock(coma).estimate().expected < alone


def test_one_sided_fields_hide_the_image_tilt():
    be.set_backend("numpy")
    tolerancing = Tolerancing(CookeTriplet())
    tolerancing.add_tolerance("element_tilt", 0.1, first=3, last=4, axis="x")
    tolerancing.add_compensator("thickness", surface_number=6)
    mirrored = AsBuiltMeritBlock(tolerancing).estimate().contributions["rms"][0]
    with pytest.warns(UserWarning, match="mirror image"):
        block = AsBuiltMeritBlock(tolerancing, fields="all")
    assert block.estimate().contributions["rms"][0] < 0.95 * mirrored


def test_mirrored_field_equals_a_defined_field(set_test_backend):
    """Also with vignetting, which a trace takes from the nearest field."""
    one_sided, both_sides = CookeTriplet(), CookeTriplet()
    for lens in (one_sided, both_sides):
        lens.fields.fields[2].vy = 0.3
    both_sides.fields.fields[1].weight = both_sides.fields.fields[2].weight = 0.5
    both_sides.fields.add(y=-14, weight=0.5)
    both_sides.fields.add(y=-20, vy=0.3, weight=0.5)
    values = []
    for lens in (one_sided, both_sides):
        tolerancing = Tolerancing(lens)
        tolerancing.add_tolerance("surface_tilt", 0.05, surface_number=3, axis="x")
        block = AsBuiltMeritBlock(tolerancing)
        values.append(be.sum(block.residuals(direct_context([block])) ** 2))
    assert_allclose(values[0], values[1], rtol=1e-5)


def _problem(tolerancing, **kwargs) -> OptimizationProblem:
    lens = tolerancing.optic
    problem = OptimizationProblem()
    problem.add_residual_block(AsBuiltMeritBlock(tolerancing, **kwargs))
    for surface in range(1, 7):
        problem.add_variable(lens, "reciprocal_radius", surface_number=surface)
    problem.add_variable(lens, "thickness", surface_number=2)
    problem.add_variable(lens, "thickness", surface_number=6)
    return problem


def test_finite_difference_jacobian_with_partial_traces():
    be.set_backend("numpy")
    problem = _problem(_toleranced_triplet())
    x = np.array([float(v.value) for v in problem.variables])
    evaluator = FiniteDiffEvaluator(problem, rel_step=1e-6)
    jacobian = np.asarray(evaluator.jacobian(x, evaluator.residuals(x)))
    for column in range(x.size):
        rows = []
        for sign in (1, -1):
            for i, variable in enumerate(problem.variables):
                variable.update(x[i] + sign * 1e-5 * (i == column))
            problem.update_optics()
            block = problem.residual_blocks[0]
            rows.append(np.asarray(block.residuals(direct_context([block]))))
        expected = (rows[0] - rows[1]) / 2e-5
        error = np.linalg.norm(jacobian[:, column] - expected)
        assert error < 1e-4 * np.linalg.norm(expected)


def test_torch_gradient_through_toleranced_surfaces():
    torch = pytest.importorskip("torch")
    be.set_backend("torch")
    be.set_precision("float64")
    be.grad_mode.enable()
    try:
        # radii, thicknesses and glass that are optimized are toleranced too
        problem = _problem(_toleranced_triplet())
        start = [float(v.value) for v in problem.variables]

        def merit(values):
            for variable, value in zip(problem.variables, values, strict=True):
                variable.update(value)
            problem.update_optics()
            return be.sum(problem.residual_vector() ** 2)

        x = torch.tensor(start, dtype=torch.float64, requires_grad=True)
        merit(x).backward()
        with torch.no_grad():
            for i in range(len(start)):
                h = torch.zeros(len(start), dtype=torch.float64)
                h[i] = 1e-5
                expected = (merit(x.detach() + h) - merit(x.detach() - h)) / 2e-5
                assert_allclose(x.grad[i], expected, rtol=1e-4)
    finally:
        be.grad_mode.disable()
        be.set_precision("float32")
        be.set_backend("numpy")


def test_optimizing_lowers_the_as_built_error():
    be.set_backend("numpy")
    results = []
    for tolerance_weight in (0.0, 1.0):
        tolerancing = _toleranced_triplet()
        lens = tolerancing.optic
        problem = _problem(tolerancing, tolerance_weight=tolerance_weight)
        for surface in (1, 3, 4, 5):
            problem.add_variable(lens, "thickness", surface_number=surface)
        problem.add_constraint("f2", target=50.0, input_data={"optic": lens})
        problem.add_physical_constraints(
            lens,
            min_center_glass=1.0,
            max_center_glass=6.0,
            min_center_air=1.0,
            min_edge_glass=0.5,
            min_edge_air=0.2,
        )
        result = minimize(problem, "dls", maxiter=1000, rel_step=1e-6)
        assert result.max_constraint_violation < 1e-6
        results.append(problem.residual_blocks[0].estimate())
    nominal_only, as_built = results
    assert as_built.expected < nominal_only.expected
    assert as_built.p90 < 0.95 * nominal_only.p90


def _with_failed_ray(block, group, ray) -> BlockContext:
    """The context of a block with one ray that failed."""
    context = direct_context([block])
    reads = {}
    for index, request in enumerate(block.trace_requests()):
        data = {}
        for name in request.attrs:
            values = np.array(be.to_numpy(context.read_surfaces(request, name)))
            if index == group:
                values[2:, ray] = np.nan
            data[name] = be.array(values)
        reads[request.key] = (SimpleNamespace(**data), 0, request.size)
    return BlockContext(reads)


def test_failed_ray_fails_its_own_rows_only(set_test_backend):
    tolerancing = _toleranced_triplet()
    block = AsBuiltMeritBlock(tolerancing)
    count = len(block.trace_requests()) * RAYS
    context = _with_failed_ray(block, group=1, ray=4)
    rows = be.to_numpy(block.evaluate(context))
    failed = np.flatnonzero(~np.isfinite(rows))
    assert_allclose(failed, RAYS + 4 + count * np.arange(rows.size // count))

    block.drop_rows(failed)
    dropped = be.to_numpy(block.evaluate(context))
    assert np.all(np.isfinite(dropped))
    assert np.all(dropped[failed] == 0)
    good = np.isfinite(rows)
    assert_allclose(dropped[good], rows[good])
    block.restore_rows()
    assert np.all(np.isfinite(be.to_numpy(block.evaluate(direct_context([block])))))


def test_failed_field_leaves_the_others_compensated(set_test_backend):
    """A field without any ray must not switch the compensator off."""
    tolerancing = Tolerancing(_triplet())
    tolerancing.add_tolerance("thickness", 0.05, surface_number=6)
    tolerancing.add_compensator("thickness", surface_number=6)
    block = AsBuiltMeritBlock(tolerancing)
    context = _with_failed_ray(block, group=1, ray=slice(None))
    rows = be.to_numpy(block.evaluate(context))
    count = len(block.trace_requests()) * RAYS
    assert np.isnan(rows).sum() == 2 * RAYS
    block.drop_rows(np.flatnonzero(np.isnan(rows)))
    rows = be.to_numpy(block.evaluate(context))
    assert np.all(np.isfinite(rows))
    assert np.linalg.norm(rows[:count]) > 0.05
    assert np.linalg.norm(rows[count:]) < 1e-4


def test_failed_trace_fails_every_row(set_test_backend):
    block = AsBuiltMeritBlock(_toleranced_triplet())
    context = BlockContext({request.key: None for request in block.trace_requests()})
    assert np.all(np.isnan(be.to_numpy(block.evaluate(context))))


def test_negative_surface_numbers(set_test_backend):
    tolerancing = Tolerancing(_triplet())
    for number in (7, -1):
        tolerancing.add_tolerance("surface_tilt", 0.5, surface_number=number, axis="x")
    for number in (5, -3):
        tolerancing.add_tolerance("index", 0.001, surface_number=number)
    rows = _tolerance_rows(AsBuiltMeritBlock(tolerancing))
    assert np.linalg.norm(rows[0]) > 1e-3
    assert_allclose(rows[1], rows[0])
    assert_allclose(rows[3], rows[2])


def test_index_of_an_air_space(set_test_backend):
    tolerancing = Tolerancing(_triplet())
    tolerancing.add_tolerance("index", 1e-4, surface_number=2)
    estimate = AsBuiltMeritBlock(tolerancing).estimate()
    assert estimate.contributions["rms"][0] > 0


@dataclass
class _Triangular(Distribution):
    """A user's distribution that cannot be hashed."""

    skew: float = 0.0

    def sample(self, rng, minus, plus):
        return float(rng.triangular(minus, minus, plus))


def test_mean_of_a_deviation_shifts_the_nominal_rows():
    be.set_backend("numpy")
    lens = _triplet()
    tolerancing = Tolerancing(lens)
    tolerancing.add_tolerance(
        "thickness", minus=0, plus=0.3, surface_number=2, distribution=_Triangular()
    )
    block = AsBuiltMeritBlock(tolerancing)
    rows = _nominal(block)
    tolerancing.perturbations[0].apply_value(0.1)  # the mean
    centered = Tolerancing(lens)
    centered.add_tolerance("thickness", 0.01, surface_number=2)
    traced = _nominal(AsBuiltMeritBlock(centered))
    tolerancing.reset()
    shift = traced - _nominal(AsBuiltMeritBlock(centered))
    assert np.linalg.norm(rows - traced) < 0.05 * np.linalg.norm(shift)


def test_changes_after_creation_are_refused(set_test_backend):
    tolerancing = _toleranced_triplet()
    lens = tolerancing.optic
    block = AsBuiltMeritBlock(tolerancing)
    lens.pickups.add(1, "conic", 3)  # no tolerance on it
    block.estimate(num_samples=2)
    lens.pickups.add(1, "thickness", 3)
    with pytest.raises(ConfigurationError, match="pickup"):
        block.estimate()
    lens.pickups.clear()
    lens.fields.add(y=5)
    with pytest.raises(ConfigurationError, match="Create a new"):
        block.estimate()


def test_lens_without_half_turn_symmetry_needs_its_own_fields(set_test_backend):
    def build(power):
        coefficients = np.zeros((1, 4))
        coefficients[0, power] = 1e-5
        front = {"surface_type": "polynomial", "coefficients": coefficients}
        front |= {"radius": 50.0, "thickness": 4.0, "material": "N-BK7"}
        lens = _lens(
            [front | {"is_stop": True}, {"radius": -60.0, "thickness": 50.0}], 5.0, 1.0
        )
        tolerancing = Tolerancing(lens)
        tolerancing.add_tolerance("thickness", 0.01, surface_number=1)
        return AsBuiltMeritBlock(tolerancing)

    build(2)
    with pytest.raises(ConfigurationError, match="half a turn"):
        build(3)


def test_default_pupil_sees_the_aberrations_of_a_fast_lens():
    """3 rings do not: the optimizer can hide 5th order errors between them."""
    be.set_backend("numpy")
    front = {"surface_type": "even_asphere", "coefficients": [0.0, 0.0, 2e-9, 3e-11]}
    front |= {"radius": 30.0, "thickness": 6.0, "material": "N-BK7", "is_stop": True}
    lens = _lens([front, {"radius": -200.0, "thickness": 47.0}], epd=20.0, field=1.0)
    tolerancing = Tolerancing(lens)
    tolerancing.add_tolerance("thickness", 0.01, surface_number=1)
    values = [
        AsBuiltMeritBlock(tolerancing, **pupil).estimate().nominal
        for pupil in ({}, {"rings": 8, "arms": 16})
    ]
    assert values[0] == pytest.approx(values[1], rel=0.02)


def test_rear_surface_smaller_than_the_pupil(set_test_backend):
    """Its sag does not exist at the height of the entrance pupil."""
    glass = {"thickness": 5.0, "material": "N-BK7"}
    lens = _lens(
        [
            glass | {"radius": 40.0, "is_stop": True},
            {"radius": -60.0, "thickness": 40.0},
            glass | {"radius": 4.0, "thickness": 1.0},
            {"radius": 5.0, "thickness": 4.0},
        ],
        epd=12.0,
        field=0.5,
    )
    assert np.isnan(be.to_numpy(lens.surfaces[3].geometry.sag(0.0, 6.0))).all()
    tolerancing = Tolerancing(lens)
    tolerancing.add_tolerance("thickness", 0.01, surface_number=1)
    assert AsBuiltMeritBlock(tolerancing).estimate().expected > 0


def test_limits_are_read_live(set_test_backend):
    tolerancing = Tolerancing(_triplet())
    tolerance = tolerancing.add_tolerance("thickness", 0.01, surface_number=2)
    block = AsBuiltMeritBlock(tolerancing)
    before = np.linalg.norm(_tolerance_rows(block))
    tolerance.minus, tolerance.plus = -0.03, 0.03
    assert np.linalg.norm(_tolerance_rows(block)) == pytest.approx(3 * before, rel=1e-5)
    tolerancing.add_tolerance("thickness", 0.01, surface_number=4)
    with pytest.raises(ConfigurationError, match="Create a new"):
        block.estimate()


def _biconic() -> Optic:
    return _lens(
        [
            {
                "surface_type": "biconic",
                "radius_x": 50.0,
                "radius_y": 55.0,
                "thickness": 4.0,
                "material": "N-BK7",
                "is_stop": True,
            },
            {"radius": -60.0, "thickness": 50.0},
        ],
        epd=5.0,
        field=1.0,
    )


class _NoModel(ToleranceType):
    """A user's type without an analytic form."""

    label = "no model"

    def apply(self, delta):
        pass

    def reset(self):
        pass


def _unsupported(case) -> Tolerancing:
    """Return a tolerancing problem the model cannot describe."""
    lens = _biconic() if case == "geometry" else CookeTriplet()
    if case == "afocal":
        plate = {"radius": be.inf, "thickness": 5.0}
        lens = _lens(
            [plate | {"material": "N-BK7", "is_stop": True}, plate], epd=5.0, field=4.0
        )
    elif case == "curved image":
        lens.updater.set_radius(-60.0, 7)
    elif case == "relative":
        lens.surfaces[3].geometry.cs.reference_cs = CoordinateSystem(rz=1.0)
    tolerancing = Tolerancing(lens)
    if case == "nothing":
        return tolerancing
    if case == "perturbation":
        tolerancing.add_perturbation("radius", RangeSampler(1, 2, 2), surface_number=1)
        return tolerancing
    kind = "fringes" if case == "geometry" else "thickness"
    tolerancing.add_tolerance(kind, 0.01, surface_number=1)
    if case == "quick focus":
        tolerancing.add_compensator("quick_focus")
    elif case == "pickup":
        lens.pickups.add(1, "thickness", 3)
    elif case == "solve":
        lens.solves.add("marginal_ray_height", 7, height=0.0)
    return tolerancing


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("nothing", "no tolerances"),
        ("perturbation", "Radius"),
        ("geometry", "Fringes S1.*Biconic"),
        ("quick focus", "quick_focus"),
        ("pickup", "pickup"),
        ("solve", "Solves"),
        ("afocal", "finite distance"),
        ("curved image", "curved image"),
        ("relative", "Surface 3 is placed relative"),
    ],
)
def test_unsupported_problems_are_named(set_test_backend, case, message):
    with pytest.raises(ConfigurationError, match=message):
        AsBuiltMeritBlock(_unsupported(case))


def test_unsupported_compensator_is_named(set_test_backend):
    tolerancing = Tolerancing(_asphere())
    tolerancing.add_tolerance("thickness", 0.01, surface_number=1)
    tolerancing.add_compensator("asphere_coeff", surface_number=1, coeff_number=0)
    with pytest.raises(ConfigurationError, match="Compensator"):
        AsBuiltMeritBlock(tolerancing)


def test_bounded_compensator_warns(set_test_backend):
    tolerancing = Tolerancing(CookeTriplet())
    tolerancing.add_tolerance("thickness", 0.01, surface_number=2)
    tolerancing.add_compensator("thickness", surface_number=6, min_val=40, max_val=44)
    with pytest.warns(UserWarning, match="bounds"):
        AsBuiltMeritBlock(tolerancing)


def test_type_without_a_model_is_named(set_test_backend, monkeypatch):
    monkeypatch.setitem(tolerance_registry._types, "no_model", _NoModel)
    tolerancing = Tolerancing(CookeTriplet())
    tolerancing.add_tolerance("no_model", 1.0)
    with pytest.raises(ConfigurationError, match="no model.*path_change"):
        AsBuiltMeritBlock(tolerancing)


def test_multi_configuration_is_refused(set_test_backend):
    from optiland.multiconfig import MultiConfiguration

    tolerancing = MultiConfigTolerancing(MultiConfiguration(CookeTriplet()))
    tolerancing.add_tolerance("thickness", 0.01, surface_number=2)
    with pytest.raises(ConfigurationError, match="Multi-configuration"):
        AsBuiltMeritBlock(tolerancing)


@pytest.mark.parametrize(
    "arguments",
    [
        {"rings": 1},
        {"arms": 2},
        {"tolerance_weight": -1},
        {"fields": "both"},
    ],
)
def test_invalid_arguments(set_test_backend, arguments):
    with pytest.raises(ConfigurationError):
        AsBuiltMeritBlock(_toleranced_triplet(), **arguments)
