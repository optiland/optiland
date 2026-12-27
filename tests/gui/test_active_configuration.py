"""Panels outside the table show the goals and name of the open configuration."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QComboBox

from optiland_gui.configurations.active import active_goals, goal_note
from optiland_gui.configurations.goals import KEY
from optiland_gui.configurations.model import Freedom
from optiland_gui.file_controller import FileController
from optiland_gui.optimization_panel import OptimizationPanel
from optiland_gui.widgets.configuration_strip import ActiveConfigurationLabel
from tests.gui.configurations_bench import GAP2, goal, open_bench, variable

DETAIL = int(Qt.ItemDataRole.UserRole) + 1


@pytest.fixture()
def bench(qapp):
    with open_bench(qapp) as opened:
        opened.connector.add_optimization_operand(goal("f2", 50.0))
        opened.connector.add_optimization_variable(variable("radius", 1))
        yield opened


@pytest.fixture()
def panel(bench):
    opened = OptimizationPanel(bench.connector)
    yield opened
    opened.close()


def test_one_configuration_changes_nothing(bench, panel):
    view = bench.service.active_view
    operands, variables = bench.optimization.get_operands(), [variable("radius", 1)]
    assert view.name == "" and view.goals() == operands
    assert view.goal_note(0) == "" and view.variable_notes(variables) == [""]
    assert not view.set_goal(0, "target", 1.0)
    panel._on_operand_cell_edited(0, 3, 60.0)
    assert bench.optimization.get_operands() == [{**operands[0], "target": 60.0}]
    assert panel.tblVariables.item(0, 1).text() == "radius"
    label = ActiveConfigurationLabel(bench.service)
    assert label.isHidden()


def test_a_connector_without_configurations_keeps_its_goals():
    plain = SimpleNamespace(get_optimization_operands=lambda: [goal()])
    assert active_goals(plain) == [goal()]
    assert goal_note(plain, 0) == ""


def test_the_goal_table_follows_the_open_configuration(bench, panel):
    ids = bench.add_two(GAP2)
    bench.cells.set_goal(0, ids[1], target=100.0)
    table = panel.tblOperands
    assert table.item(0, 3).text() == "50.000000"
    assert "Other configurations differ." in table.item(0, 1).data(DETAIL)
    bench.service.activate(ids[1])
    assert table.item(0, 3).text() == "100.000000"
    assert "Set for Mid only." in table.item(0, 3).toolTip()
    bench.service.activate(ids[2])
    assert table.item(0, 3).text() == "50.000000"


def test_an_inline_edit_changes_what_the_table_shows(bench, panel):
    """An own target stays own; a shared one stays shared."""
    ids = bench.add_two(GAP2)
    bench.cells.set_goal(0, ids[1], target=100.0)
    bench.service.activate(ids[1])
    panel._on_operand_cell_edited(0, 3, 50.0)
    operand = bench.optimization.get_operands()[0]
    assert operand["target"] == 50.0
    assert operand[KEY][ids[1]]["target"] == 50.0
    panel._on_operand_cell_edited(0, 4, 3.0)
    operand = bench.optimization.get_operands()[0]
    assert operand["weight"] == 3.0 and "weight" not in operand[KEY][ids[1]]

    bench.service.activate(ids[0])
    panel._on_operand_cell_edited(0, 3, 70.0)
    operand = bench.optimization.get_operands()[0]
    assert operand["target"] == 70.0 and operand[KEY][ids[1]]["target"] == 50.0


def test_a_goal_that_is_off_has_no_weight(bench, panel):
    ids = bench.add_two(GAP2)
    bench.cells.set_goal(0, ids[0], enabled=False)
    assert [g["weight"] for g in active_goals(bench.connector)] == [0.0]
    assert "Off in Wide." in panel.tblOperands.item(0, 1).data(DETAIL)
    panel._on_operand_cell_edited(0, 4, 2.0)
    assert [g["weight"] for g in active_goals(bench.connector)] == [2.0]


def test_the_variables_say_whose_value_they_are(bench, panel):
    ids = bench.add_two(GAP2)
    bench.cells.set_freedom(GAP2, Freedom(), ids)
    bench.service.activate(ids[2])
    texts = [
        panel.tblVariables.item(r, 1).text()
        for r in range(panel.tblVariables.rowCount())
    ]
    assert sorted(texts) == ["radius · shared", "thickness · Tele"]


def test_a_switch_keeps_the_optimizer_settings(bench, panel):
    ids = bench.add_two(GAP2)
    bench.cells.set_freedom(GAP2, Freedom(), ids[1:])
    chosen = panel.optimizer_form
    before = chosen.state()
    combo = next(c for c in chosen.findChildren(QComboBox) if c.count() > 1)
    combo.setCurrentIndex((combo.currentIndex() + 1) % combo.count())
    changed = chosen.state()
    assert changed != before
    bench.service.activate(ids[1])
    assert chosen.state() == changed


def test_undo_restores_the_shown_target(bench, panel):
    ids = bench.add_two(GAP2)
    bench.cells.set_goal(0, ids[0], target=100.0)
    assert panel.tblOperands.item(0, 3).text() == "100.000000"
    bench.connector.undo()
    assert panel.tblOperands.item(0, 3).text() == "50.000000"


def test_headers_and_exports_name_the_open_configuration(bench, monkeypatch):
    label = ActiveConfigurationLabel(bench.service)
    titles = []
    monkeypatch.setattr(
        "optiland_gui.file_controller.QFileDialog.getSaveFileName",
        lambda parent, title, *rest: titles.append(title) or ("", ""),
    )
    files = FileController(SimpleNamespace(connector=bench.connector), lambda: None)
    files.export_zemax()
    ids = bench.add_two(GAP2)
    bench.service.activate(ids[2])
    assert label.text() == "Tele" and not label.isHidden()
    files.export_zemax()
    files.export_codev()
    assert titles == [
        "Export to Zemax",
        "Export to Zemax · Exports the configuration Tele only.",
        "Export to CODE V · Exports the configuration Tele only.",
    ]
