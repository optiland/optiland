"""Tests for one optimization run over several configurations of a lens."""

from __future__ import annotations

import math
import threading

import pytest

import optiland.backend as be
from optiland.materials import IdealMaterial
from optiland.optic import Optic
from optiland.optimization.optimizer.scipy import (
    OptimizerGeneric,
    OrthogonalDescent,
)
from optiland.samples.objectives import CookeTriplet
from optiland_gui.configurations import goals
from optiland_gui.configurations.model import (
    Cell,
    Configuration,
    ConfigurationSet,
    Freedom,
    ParameterKey,
    ParameterRow,
)
from optiland_gui.configurations.parameters import find_parameter
from optiland_gui.services import _optimization_run
from optiland_gui.services._configuration_problem import (
    RunScope,
    build_joint_run,
    plan_variables,
)
from optiland_gui.services.job_records import OpticSnapshot
from optiland_gui.services.optimization_jobs import DampedLeastSquares, optimize
from optiland_gui.services.optimization_service import OptimizationService
from tests.utils import assert_allclose

GAP2 = ParameterKey("surface", "thickness", 2)
GAP4 = ParameterKey("surface", "thickness", 4)
IDS = ("wide", "mid", "tele")
#: Few steps are enough to move a value, which is all these tests need.
SHORT = {"maxiter": 2, "disp": False}
OPTIONS = {
    "DampedLeastSquares": {"maxiter": 8},
    "OrthogonalDescent": {"max_iter": 1},
    "LeastSquares": {"maxiter": 20},
}


def _table(cells, **changes):
    """Three configurations, wide active; ``cells`` maps a key to mid, tele."""
    configurations = [Configuration(i, i.title()) for i in IDS]
    table = ConfigurationSet(
        tuple(configurations),
        "wide",
        tuple(ParameterRow(key, key.name) for key in cells),
        {
            (key, i): cell
            for key, pair in cells.items()
            for i, cell in zip(IDS[1:], pair, strict=True)
        },
    )
    for configuration_id, values in changes.items():
        table = table.update(configuration_id, **values)
    return table


def _goal(kind="f2", target=50.0, **inputs):
    return {
        "type": kind,
        "target": target,
        "min_val": None,
        "max_val": None,
        "weight": 1.0,
        "input_data": inputs,
    }


def _variable(kind="thickness", surface=2, low=None, high=None, **more):
    return {
        "type": kind,
        "surface_number": surface,
        "min_val": low,
        "max_val": high,
        **more,
    }


def _parameters(table, variables, operands, solver=DampedLeastSquares, **options):
    kwargs = OPTIONS.get(solver.__name__, SHORT)
    kwargs = {**kwargs, **options.pop("kwargs", {})}
    return {
        "optimizer": f"{solver.__module__}:{solver.__qualname__}",
        "optimizer_kwargs": kwargs,
        "variables": variables,
        "operands": operands,
        "operand_metadata": OptimizationService.OPERAND_METADATA,
        "configurations": {"set": table.to_dict(), **options},
    }


@pytest.fixture()
def run(monkeypatch):
    """Run a job and return its result with the lenses that it solved."""

    def execute(optic, parameters):
        joints = []

        def build(*args):
            joints.append(build_joint_run(*args))
            return joints[-1]

        monkeypatch.setattr(_optimization_run, "build_joint_run", build)
        messages = []
        result = optimize(
            OpticSnapshot.capture(optic),
            parameters,
            lambda *args, **kwargs: messages.append(kwargs.get("details", {})),
            threading.Event(),
        )
        result["messages"] = messages
        result["lenses"] = joints[0]._lenses if joints else {}
        return result

    return execute


def _solved(result):
    return ConfigurationSet.from_dict(result["configurations"])


def _gap(lens, surface):
    return find_parameter(lens, ParameterKey("surface", "thickness", surface)).read(
        lens
    )


@pytest.fixture()
def asphere():
    """A lens on which every kind of shared variable moves the marginal ray."""
    optic = Optic()
    optic.surfaces.add(index=0, thickness=math.inf)
    optic.surfaces.add(
        index=1,
        surface_type="even_asphere",
        radius=50.0,
        coefficients=[0.0, 1e-6],
        thickness=5.0,
        material=IdealMaterial(1.5),
        is_stop=True,
    )
    optic.surfaces.add(index=2, radius=-60.0, thickness=40.0)
    optic.surfaces.add(index=3)
    optic.set_aperture("EPD", 10.0)
    optic.fields.set_type("angle")
    optic.fields.add(y=0.0)
    optic.fields.add(y=5.0)
    optic.wavelengths.add(0.55, is_primary=True)
    optic.updater.update()
    return optic


SHARED = {
    "radius": (_variable("radius", 1), 40.0, 60.0),
    "thickness": (_variable("thickness", 1), 4.0, 7.0),
    "asphere": (_variable("asphere_coeff", 1, coeff_number=1), -1e-5, 1e-5),
    "tilt": (_variable("tilt", 2, axis="x"), -0.2, 0.2),
    "index": (_variable("index", 1, wavelength="primary"), 1.45, 1.6),
}
KEYS = {
    "radius": ParameterKey("surface", "radius", 1),
    "thickness": ParameterKey("surface", "thickness", 1),
    "asphere": ParameterKey("surface", "coeff:1", 1),
    "tilt": ParameterKey("pose", "tilt_x", 2),
    "index": ParameterKey("surface", "index", 1),
}


def _shared_case(solver, bounds, kind):
    """One case; the solver cannot vary asphere terms on a single lens either."""
    marks = ()
    if solver is OrthogonalDescent and kind == "asphere":
        marks = pytest.mark.xfail(
            raises=AttributeError,
            strict=True,
            reason="Orthogonal Descent needs array values, but the asphere terms "
            "of a restored lens are plain floats",
        )
    return pytest.param(
        solver, bounds, kind, id=f"{solver.__name__}-{kind}", marks=marks
    )


CATALOGUE = [
    _shared_case(solver, bounds, kind)
    for group in OptimizationService.get_optimizer_groups().values()
    for _, solver, bounds in group
    for kind in SHARED
]
#: The native and one derivative-free solver, to keep the Torch runs short.
TORCH = [
    _shared_case(solver, "none", kind)
    for solver in (DampedLeastSquares, OrthogonalDescent)
    for kind in SHARED
]


def _check_shared(run, asphere, solver, bounds, kind):
    definition, low, high = SHARED[kind]
    # Without bounds, the line search of Orthogonal Descent leaves the range in
    # which the lens can be traced.
    if bounds == "required" or solver is OrthogonalDescent:
        definition = {**definition, "min_val": low, "max_val": high}
    table = _table({GAP2: (Cell(45.0), Cell(50.0))})
    ray = {"surface_number": 3, "Hx": 0, "Hy": 0.5, "Px": 0, "Py": 1}
    goal = _goal("real_y_intercept", 1.0, wavelength="primary", **ray)
    key = KEYS[kind]
    before = find_parameter(asphere, key).read(asphere)
    result = run(asphere, _parameters(table, [definition], [goal], solver))
    after = [find_parameter(o, key).read(o) for o in result["lenses"].values()]
    assert len(after) == 3
    assert after[0] == after[1] == after[2]
    assert after[0] != before
    assert result["final_merit"] < result["initial_merit"]
    candidate = result["candidate"].restore()
    assert_allclose(find_parameter(candidate, key).read(candidate), after[0])
    assert _solved(result) == table  # no cell is free
    assert_allclose([_gap(o, 2) for o in result["lenses"].values()], [40, 45, 50])


@pytest.mark.parametrize(("solver", "bounds", "kind"), CATALOGUE)
def test_shared_values_are_the_same_everywhere(run, asphere, solver, bounds, kind):
    _check_shared(run, asphere, solver, bounds, kind)


@pytest.mark.parametrize(
    "set_test_backend",
    [name for name in be.list_available_backends() if name == "torch"],
    indirect=True,
)
@pytest.mark.parametrize(("solver", "bounds", "kind"), TORCH)
def test_shared_values_on_torch(set_test_backend, run, asphere, solver, bounds, kind):
    _check_shared(run, asphere, solver, bounds, kind)


@pytest.fixture()
def triplet(set_test_backend):
    return CookeTriplet()


def _zoom(freedom=None):
    free = freedom or Freedom(1.0, 12.0)
    return _table(
        {
            GAP2: (Cell(6.0, free), Cell(5.0, free)),
            GAP4: (Cell(4.7, free), Cell(6.0, free)),
        }
    )


def test_a_target_per_configuration_is_reached(run, triplet):
    goal = goals.set_override(_goal(target=48.0), "mid", target=50.0)
    goal = goals.set_override(goal, "tele", target=52.0)
    variables = [_variable("radius", 1), _variable(low=1.0, high=12.0)]
    variables.append(_variable(surface=4, low=1.0, high=12.0))
    parameters = _parameters(_zoom(), variables, [goal], kwargs={"maxiter": 200})
    result = run(triplet, parameters)
    focal = [float(lens.paraxial.f2()) for lens in result["lenses"].values()]
    assert_allclose(focal, [48.0, 50.0, 52.0], atol=0.05, rtol=0)
    radii = {float(o.surfaces[1].geometry.radius) for o in result["lenses"].values()}
    assert len(radii) == 1
    # The table and the candidate together rebuild the same three lenses.
    solved = _solved(result)
    assert_allclose(
        solved.column("tele")[GAP2].value, _gap(result["lenses"]["tele"], 2)
    )
    rebuilt = build_joint_run(
        result["candidate"], {**parameters, "configurations": {"set": solved.to_dict()}}
    )
    again = [float(lens.paraxial.f2()) for lens in rebuilt._lenses.values()]
    assert_allclose(again, focal, atol=1e-3, rtol=0)


def test_merits_of_the_configurations_add_up(run, triplet):
    table = _zoom().update("tele", weight=2.0)
    result = run(triplet, _parameters(table, [_variable("radius", 1)], [_goal()]))
    merits = result["configuration_merits"]
    for stage in ("initial", "final"):
        assert list(merits[stage]) == list(IDS)
        total = math.sqrt(sum(m**2 for m in merits[stage].values()))
        assert_allclose(total, result[f"{stage}_merit"], rtol=1e-4)
    assert any("configuration_merits" in m for m in result["messages"])


def test_only_free_cells_move(run, triplet):
    free = Freedom(1.0, 12.0)
    table = _table(
        {
            GAP2: (Cell(6.0), Cell(5.0, free)),
            GAP4: (Cell(4.7, free), Cell(6.0)),
        }
    )
    result = run(triplet, _parameters(table, [_variable()], [_goal(target=53.0)]))
    solved = _solved(result)
    assert solved.cells[GAP2, "mid"] == table.cells[GAP2, "mid"]
    assert solved.cells[GAP4, "tele"] == table.cells[GAP4, "tele"]
    assert solved.cells[GAP2, "tele"].value != 5.0
    assert solved.cells[GAP4, "mid"].value != 4.7
    assert solved.cells[GAP2, "tele"].freedom == free
    lenses = result["lenses"]
    assert _gap(lenses["wide"], 2) != pytest.approx(6.00755, abs=1e-6)
    assert_allclose(_gap(lenses["wide"], 4), 4.75041)  # a fixed active value


def test_bounds_hold_per_cell(run, triplet):
    tight = _table(
        {GAP2: (Cell(6.0, Freedom(5.9, 6.1)), Cell(5.0, Freedom(4.95, 5.05)))}
    )
    variables = [_variable(low=5.0, high=7.0)]
    result = run(triplet, _parameters(tight, variables, [_goal(target=80.0)]))
    solved = _solved(result)
    assert 5.9 <= solved.cells[GAP2, "mid"].value <= 6.1
    assert 4.95 <= solved.cells[GAP2, "tele"].value <= 5.05
    assert 5.0 <= _gap(result["candidate"].restore(), 2) <= 7.0


def test_a_violated_bound_is_reported(run, triplet):
    table = _table({GAP2: (Cell(6.0), Cell(5.0, Freedom(4.99, 5.01)))})
    parameters = _parameters(
        table, [], [_goal(target=60.0)], OptimizerGeneric, kwargs={"method": "BFGS"}
    )
    result = run(triplet, parameters)
    assert not result["converged"]
    assert "bounds for variable(s) 0" in result["message"]


def test_a_goal_that_is_off_has_no_effect(run, triplet):
    goal = goals.set_override(_goal(target=60.0), "mid", enabled=False)
    result = run(triplet, _parameters(_zoom(), [], [goal]))
    solved = _solved(result)
    assert list(result["configuration_merits"]["final"]) == ["wide", "tele"]
    assert_allclose(solved.cells[GAP2, "mid"].value, 6.0)
    assert_allclose(solved.cells[GAP4, "mid"].value, 4.7)
    assert solved.cells[GAP2, "tele"].value != pytest.approx(5.0, abs=1e-4)


def test_own_values_only_leaves_shared_values(run, triplet):
    variables = [_variable("radius", 1), _variable()]
    parameters = _parameters(_zoom(), variables, [_goal(target=55.0)], own_only=True)
    result = run(triplet, parameters)
    for lens in result["lenses"].values():
        for before, after in zip(triplet.surfaces, lens.surfaces, strict=True):
            assert_allclose(after.geometry.radius, before.geometry.radius)
    assert _gap(result["candidate"].restore(), 2) != pytest.approx(6.00755, abs=1e-4)


def test_only_the_active_configuration(run, triplet):
    variables = [_variable("radius", 1), _variable()]
    table = _zoom()
    parameters = _parameters(table, variables, [_goal(target=55.0)], active_only=True)
    result = run(triplet, parameters)
    assert list(result["lenses"]) == ["wide"]
    assert _solved(result) == table


def test_a_disabled_configuration_is_left_out(run, triplet):
    table = _zoom().update("tele", enabled=False)
    result = run(triplet, _parameters(table, [_variable()], [_goal(target=55.0)]))
    assert list(result["lenses"]) == ["wide", "mid"]
    solved = _solved(result)
    assert solved.column("tele") == table.column("tele")
    assert solved.column("mid") != table.column("mid")


def test_a_disabled_active_configuration_still_follows_shared_values(run, triplet):
    table = _zoom().update("wide", enabled=False)
    variables = [_variable("radius", 1), _variable()]
    result = run(triplet, _parameters(table, variables, [_goal(target=55.0)]))
    candidate = result["candidate"].restore()
    radii = [float(o.surfaces[1].geometry.radius) for o in result["lenses"].values()]
    assert radii[0] == radii[1] == radii[2]
    assert radii[0] != pytest.approx(22.01359, abs=1e-4)
    assert_allclose(_gap(candidate, 2), 6.00755)
    assert list(result["configuration_merits"]["final"]) == ["mid", "tele"]


def test_a_pickup_follows_in_every_configuration(run, triplet):
    triplet.pickups.add(1, "radius", 6, scale=-1)
    variables = [_variable("radius", 1)]
    result = run(triplet, _parameters(_zoom(), variables, [_goal(target=45.0)]))
    for lens in result["lenses"].values():
        first, last = lens.surfaces[1].geometry.radius, lens.surfaces[6].geometry.radius
        assert_allclose(last, -first)


def test_a_variable_replaces_its_pickup_in_every_configuration(run, triplet):
    """As in a run on one lens, freeing the target of a pickup removes it."""
    triplet.pickups.add(1, "radius", 6, scale=-1)
    variables = [_variable("radius", 6)]
    result = run(triplet, _parameters(_zoom(), variables, [_goal(target=45.0)]))
    radii = [float(o.surfaces[6].geometry.radius) for o in result["lenses"].values()]
    assert radii[0] == radii[1] == radii[2]
    assert radii[0] != pytest.approx(-22.01359, abs=1e-4)


class TestPlan:
    def test_shared_first_then_by_configuration_and_row(self, triplet):
        variables = [
            _variable(surface=4, low=2.0, high=3.0),
            _variable("radius", 1),
            _variable(),
        ]
        planned = plan_variables(triplet, _zoom(), variables, RunScope())
        order = [(p["configuration"], p["type"], p["surface_number"]) for p in planned]
        assert order == [
            (None, "radius", 1),
            ("wide", "thickness", 2),
            ("wide", "thickness", 4),
            ("mid", "thickness", 2),
            ("mid", "thickness", 4),
            ("tele", "thickness", 2),
            ("tele", "thickness", 4),
        ]
        assert (planned[2]["min_val"], planned[2]["max_val"]) == (2.0, 3.0)
        assert (planned[3]["min_val"], planned[3]["max_val"]) == (1.0, 12.0)

    def test_a_lost_row_adds_no_variable(self, triplet):
        lost = ParameterKey("surface", "coeff:3", 2)
        table = _table({lost: (Cell(1.0, Freedom()), Cell(1.0))})
        assert plan_variables(triplet, table, [], RunScope()) == []


@pytest.mark.parametrize(
    ("table", "variables", "operands", "options", "message"),
    [
        (_zoom(), [_variable("material", 1)], [_goal()], {}, "Glass"),
        (
            _table({}, **{i: {"enabled": False} for i in IDS}),
            [_variable()],
            [_goal()],
            {},
            "No configuration",
        ),
        (_table({}), [_variable()], [_goal()], {"own_only": True}, "No value"),
        (_table({}), [_variable()], [], {}, "No goal"),
        (_table({GAP2: (Cell(math.inf), Cell(1.0))}), [], [_goal()], {}, "Mid"),
    ],
)
def test_a_run_that_cannot_start_says_why(
    minimal_optic, table, variables, operands, options, message
):
    parameters = _parameters(table, variables, operands, **options)
    with pytest.raises(ValueError, match=message):
        build_joint_run(OpticSnapshot.capture(minimal_optic), parameters)


def test_one_configuration_runs_as_before(monkeypatch, minimal_optic):
    """Without the entry the joint code is not even reached."""

    def fail(*args):
        raise AssertionError("not a joint run")

    monkeypatch.setattr(_optimization_run, "build_joint_run", fail)
    parameters = _parameters(_table({}), [_variable()], [_goal("total_track", 60.0)])
    del parameters["configurations"]
    messages = []
    result = optimize(
        OpticSnapshot.capture(minimal_optic),
        parameters,
        lambda *args, **kwargs: messages.append(kwargs.get("details", {})),
        threading.Event(),
    )
    assert set(result) == {
        "candidate",
        "initial_merit",
        "final_merit",
        "converged",
        "message",
        "iterations",
        "evaluations",
        "elapsed",
    }
    assert not any("configuration_merits" in m for m in messages)


def test_an_untraceable_result_names_the_configuration(run, triplet, monkeypatch):
    from optiland_gui.services import _configuration_problem

    monkeypatch.setattr(
        _configuration_problem.ConfigurationProblem,
        "rss",
        lambda self: float("nan"),
    )
    monkeypatch.setattr(
        _configuration_problem.ConfigurationProblem,
        "configuration_merits",
        lambda self: {"wide": 1.0, "tele": None},
    )
    with pytest.raises(ValueError, match="Check configuration Tele"):
        run(triplet, _parameters(_zoom(), [_variable()], [_goal()]))
