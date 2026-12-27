"""Optimization runs over the configurations of the open lens."""

from __future__ import annotations

import pytest
from PySide6.QtWidgets import QApplication

from optiland_gui.configurations import goals
from optiland_gui.configurations.model import Freedom
from optiland_gui.optimization_panel import AddOperandDialog, OptimizationPanel
from optiland_gui.services._configuration_problem import RunScope
from optiland_gui.services.history_service import same_state
from optiland_gui.services.job_records import OpticSnapshot
from optiland_gui.services.optimization_jobs import DampedLeastSquares
from optiland.optimization.optimizer.scipy import DualAnnealing
from tests.gui.configurations_bench import GAP2, GAP4, goal, open_bench, variable
from tests.gui.test_calculation_jobs import wait_for


@pytest.fixture()
def bench(qapp):
    with open_bench(qapp) as opened:
        yield opened


def _submitted(bench, monkeypatch):
    """Start a run without a worker and return the parameters of its job."""
    jobs = []
    monkeypatch.setattr(
        bench.connector.calculation_jobs,
        "submit",
        lambda *args, **_: jobs.append(args[3]),
    )
    bench.optimization.run(DampedLeastSquares, {"maxiter": 3})
    return jobs[0]


def _zoom(bench):
    """Three positions with one free gap each and an own EFL target."""
    ids = bench.add_two(GAP2, GAP4)
    bench.connector.add_optimization_operand(goal("f2", 50.0))
    bench.connector.add_optimization_variable(variable("radius", 1))
    bench.cells.set_freedom(GAP2, Freedom(0.5, 20.0), ids)
    bench.cells.set_values({}, {(0, ids[1]): 51.0, (0, ids[2]): 52.0})
    return ids


def _run(qapp, bench, **settings):
    ends, errors = [], []
    bench.optimization.run(
        DampedLeastSquares,
        settings,
        on_finished=ends.append,
        on_error=errors.append,
    )
    wait_for(qapp, lambda: ends or errors, timeout=60)
    assert not errors, errors
    return ends[0]


def test_one_configuration_starts_the_same_job_as_before(bench, monkeypatch):
    bench.connector.add_optimization_operand(goal())
    bench.connector.add_optimization_variable(variable("thickness", 2))
    parameters = _submitted(bench, monkeypatch)
    assert set(parameters) == {
        "variables",
        "operands",
        "operand_metadata",
        "optimizer",
        "optimizer_kwargs",
        "preview",
    }


def test_a_run_gets_the_table_and_the_options(bench, monkeypatch):
    _zoom(bench)
    bench.service.scope.options = RunScope(active_only=True, own_only=True)
    entry = _submitted(bench, monkeypatch)["configurations"]
    assert entry == {
        "set": bench.table.to_dict(),
        "active_only": True,
        "own_only": True,
    }


def test_a_result_is_one_undo_step_for_lens_and_table(qapp, bench):
    ids = _zoom(bench)
    before = bench.everything()
    summary = _run(qapp, bench, maxiter=60)
    assert "applied" in summary
    after = bench.everything()
    radii = set()
    for member, target in zip(ids, (50.0, 51.0, 52.0), strict=True):
        assert bench.service.activate(member)
        optic = bench.document.optic
        assert float(optic.paraxial.f2()) == pytest.approx(target, abs=0.1)
        radii.add(float(optic.surfaces.radii[1]))
    assert len(radii) == 1
    bench.service.activate(ids[0])
    bench.connector.undo()
    assert same_state(bench.everything(), before)
    bench.connector.redo()
    assert same_state(bench.everything(), after)


def _candidate(bench, radius, **data):
    """Retain a candidate as a run does that did not converge."""
    lens = OpticSnapshot.capture(bench.document.optic).restore()
    lens.updater.set_radius(radius, 1)
    bench.optimization._candidate = {
        "candidate": OpticSnapshot.capture(lens),
        "initial_merit": 2.0,
        "final_merit": 1.0,
        **data,
    }


def _radius(bench):
    return float(bench.document.optic.surfaces.radii[1])


def test_a_stale_candidate_applies_to_its_own_configuration(bench, monkeypatch):
    ids = _zoom(bench)
    bench.cells.set_values({(GAP2, ids[1]): 7.0})
    _submitted(bench, monkeypatch)
    _candidate(bench, 33.0, configurations=bench.table.to_dict())
    bench.optimization._request = None
    bench.service.activate(ids[1])
    bench.service.update(ids[1], name="Middle")
    bench.cells.set_values({(GAP2, ids[1]): 9.0})

    assert bench.optimization.apply_candidate()
    assert bench.table.active_id == ids[0]
    assert _radius(bench) == pytest.approx(33.0)
    assert bench.value(GAP2, ids[1]) == 7.0
    assert bench.names == ["Wide", "Middle", "Tele"]
    bench.connector.undo()
    assert bench.table.active_id == ids[1]
    assert bench.value(GAP2) == 9.0


def test_a_plain_candidate_keeps_configurations_added_since(bench, monkeypatch):
    bench.connector.add_optimization_operand(goal())
    bench.connector.add_optimization_variable(variable("radius", 1))
    _submitted(bench, monkeypatch)
    _candidate(bench, 33.0)
    bench.optimization._request = None
    ids = bench.add_two(GAP2)
    bench.cells.set_values({(GAP2, ids[1]): 7.0})
    bench.service.activate(ids[1])

    assert bench.optimization.apply_candidate()
    assert bench.table.active_id == ids[0]
    assert _radius(bench) == pytest.approx(33.0)
    assert bench.value(GAP2, ids[1]) == 7.0


def test_a_candidate_forgets_goals_of_later_configurations(bench, monkeypatch):
    ids = _zoom(bench)
    _submitted(bench, monkeypatch)
    _candidate(bench, 33.0, configurations=bench.table.to_dict())
    bench.optimization._request = None
    late = bench.service.add(ids[2])
    assert late in bench.optimization.get_operands()[0][goals.KEY]
    assert bench.optimization.apply_candidate()
    assert bench.ids == ids
    assert set(bench.optimization.get_operands()[0][goals.KEY]) == set(ids[1:])


def test_the_preview_follows_the_active_configuration(bench, monkeypatch):
    ids = _zoom(bench)
    _submitted(bench, monkeypatch)
    # The run's vector: the radius, then the gap of Wide, Mid and Tele.
    variables = bench.optimization.get_variables()
    planned = bench.service.scope.planned_variables(variables)
    assert [v["configuration"] for v in planned] == [None, *ids]
    positions = bench.service.scope.positions(variables)
    order = [(v["type"], i) for v, i in zip(variables, positions, strict=True)]
    assert sorted(order) == [("radius", 0), ("thickness", 1)]

    preview = bench.optimization._preview
    scale = [v.variable.scale for v in preview._variables]
    by_type = {
        v["type"]: float(s(value))
        for v, s, value in zip(variables, scale, (0, 0), strict=True)
    }
    x = [by_type["radius"], by_type["thickness"], 99.0, 99.0]
    assert preview.apply(x) == pytest.approx([0.0, 0.0], abs=1e-9)


def test_values_outside_the_run_stay_in_the_preview(bench, monkeypatch):
    _zoom(bench)
    bench.service.scope.options = RunScope(active_only=True, own_only=True)
    _submitted(bench, monkeypatch)
    radius = _radius(bench)
    variables = bench.optimization.get_variables()
    values = bench.optimization._preview.apply([0.0])
    shown = {v["type"]: value for v, value in zip(variables, values, strict=True)}
    assert shown["radius"] == radius


def test_bounds_are_checked_for_every_configuration(bench):
    ids = _zoom(bench)
    bench.connector.remove_optimization_variable(
        next(
            i
            for i, v in enumerate(bench.optimization.get_variables())
            if v["type"] == "radius"
        )
    )
    check = bench.connector.validate_bounds_for_optimizer
    assert check(DualAnnealing) is None
    bench.cells.set_freedom(GAP2, Freedom(None, None), [ids[2]])
    assert "requires bounds" in check(DualAnnealing)
    bench.service.scope.options = RunScope(active_only=True)
    assert check(DualAnnealing) is None


@pytest.fixture()
def panel(bench):
    opened = OptimizationPanel(bench.connector)
    yield opened
    opened.close()


def test_options_exist_only_with_several_configurations(qapp, bench, panel):
    options = panel.runOptions
    assert options.isHidden() and panel.run_action.isEnabled()
    _zoom(bench)
    wait_for(qapp, lambda: not options.isHidden())
    assert options.cmbMembers.itemText(1) == "Only Wide"
    assert options.lblNote.isHidden()

    options.cmbMembers.setCurrentIndex(1)
    assert bench.service.scope.options.active_only
    note = "Shared values also change the other 2 configurations."
    assert options.lblNote.text() == note
    options.cmbValues.setCurrentIndex(1)
    assert options.lblNote.isHidden()


def test_run_is_disabled_with_the_reason_if_nothing_is_free(qapp, bench, panel):
    ids = _zoom(bench)
    panel.runOptions.cmbValues.setCurrentIndex(1)
    assert panel.run_action.isEnabled()
    bench.cells.set_freedom(GAP2, None, ids)
    wait_for(qapp, lambda: not panel.run_action.isEnabled())
    assert "No value is free" in panel.runOptions.lblNote.text()
    assert "No value is free" in panel.run_action.toolTip()
    bench.connector.undo()
    wait_for(qapp, panel.run_action.isEnabled)
    assert panel.run_action.toolTip() == "Run the optimizer"


def test_the_monitor_names_the_configuration_that_limits(qapp, bench, panel):
    ids = _zoom(bench)
    panel.configurationMerits.show_merits({ids[2]: 0.3, ids[0]: 0.1, ids[1]: None})
    text = panel.configurationMerits.text()
    assert "Wide&nbsp;0.1" in text and "<b>Mid&nbsp;no result</b>" in text
    _run(qapp, bench, maxiter=60)
    assert panel.configurationMerits.text().count("·") == 2
    QApplication.processEvents()
    assert panel.run_action.isEnabled()


def test_the_goal_dialog_keeps_the_values_of_configurations(bench):
    _zoom(bench)
    [operand] = bench.optimization.get_operands()
    dialog = AddOperandDialog(bench.connector, initial_od=operand)
    dialog.spnTarget.setValue(48.0)
    edited = dialog.get_operand_dict()
    assert edited["target"] == 48.0
    assert edited[goals.KEY] == operand[goals.KEY]
    plain = AddOperandDialog(bench.connector, initial_od=goal())
    assert goals.KEY not in plain.get_operand_dict()


def test_another_kind_of_goal_drops_the_targets_of_configurations(bench):
    """A focal length is no target for a Seidel sum; weight and on/off stay."""
    ids = _zoom(bench)
    bench.cells.set_goal(0, ids[2], weight=3.0, enabled=False)
    [operand] = bench.optimization.get_operands()
    assert operand[goals.KEY][ids[1]] == {"target": 51.0}
    dialog = AddOperandDialog(bench.connector, initial_od=operand)
    dialog.select_operand("Aberration", "seidel")
    edited = dialog.get_operand_dict()
    assert edited["type"] == "seidel"
    assert edited[goals.KEY] == {ids[2]: {"weight": 3.0, "enabled": False}}
    dialog.select_operand(operand["category"], "f2")
    assert dialog.get_operand_dict()[goals.KEY] == operand[goals.KEY]

    limits = goals.set_override(goal(), ids[1], min_val=1.0, max_val=2.0)
    dialog = AddOperandDialog(bench.connector, initial_od=limits)
    dialog.select_operand("Aberration", "seidel")
    assert goals.KEY not in dialog.get_operand_dict()
