"""Set up zoom, through the button and the form."""

from __future__ import annotations

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from optiland.samples.objectives import CookeTriplet
from optiland_gui.configurations.zoom import air_gaps
from optiland_gui.widgets.configuration_forms import ZoomForm
from tests.gui.test_configurations_dock import window  # noqa: F401
from tests.utils import assert_allclose


@pytest.fixture()
def panel(qapp, window):  # noqa: F811
    """The panel of a triplet with one configuration and no goals."""
    connector = window.connector
    connector.load_optic_from_object(CookeTriplet())
    window.panel_manager.activate_workspace("configurations")
    window.resize(1500, 950)
    qapp.processEvents()
    yield window.panel_manager.configurations_panel
    service = connector.configurations
    while not service.configurations.is_single:
        service.remove(service.configurations.configurations[-1].id)


def _open(panel):
    QTest.mouseClick(panel.zoom_button, Qt.MouseButton.LeftButton)
    QApplication.processEvents()
    return panel.findChild(ZoomForm)


def _check(form, *surfaces):
    for row in range(form.gaps.count()):
        item = form.gaps.item(row)
        if item.data(Qt.ItemDataRole.UserRole) in surfaces:
            form.gaps.setFocus()
            form.gaps.setCurrentItem(item)
            QTest.keyClick(form.gaps, Qt.Key.Key_Space)


def _set_up(panel, positions="3", surfaces=(2, 6)):
    form = _open(panel)
    edit = form.edits["positions"]
    edit.selectAll()
    QTest.keyClicks(edit, positions)
    _check(form, *surfaces)
    QTest.mouseClick(form.save_button, Qt.MouseButton.LeftButton)
    QApplication.processEvents()


def test_the_air_gaps_of_a_triplet(panel):
    gaps = air_gaps(panel._connector.get_optic())
    assert [g.surface for g in gaps] == [2, 4, 6]
    assert not any(g.reason for g in gaps)


def test_three_positions_with_free_gaps_and_one_goal(panel):
    connector, service = panel._connector, panel.service
    efl = float(connector.get_optic().paraxial.f2())
    lens = connector.get_optic().to_dict()
    depth = connector.document.undo_stack.depth
    _set_up(panel)

    table = service.configurations
    assert len(table.configurations) == 3 and len(table.rows) == 2
    assert connector.get_optic().to_dict() == lens
    variables = connector.get_optimization_variables()
    assert [v["surface_number"] for v in variables] == [2, 6]
    for configuration in table.configurations:
        cells = service.column(configuration.id).values()
        assert all(cell.freedom is not None for cell in cells)
    (goal,) = connector.get_optimization_operands()
    assert goal["type"] == "f2"
    assert_allclose(goal["target"], efl)

    assert connector.document.undo_stack.depth == depth + 1
    connector.undo()
    assert service.configurations.is_single
    assert connector.get_optimization_variables() == []
    assert connector.get_optimization_operands() == []
    connector.redo()
    assert len(service.configurations.configurations) == 3


def test_a_goal_and_bounds_that_exist_are_kept(panel):
    connector = panel._connector
    goal = {"type": "f2", "category": "Paraxial", "target": 12.0, "weight": 2.0}
    connector.add_optimization_operand(goal)
    connector.add_optimization_variable(
        {"type": "thickness", "surface_number": 2, "min_val": 1.0, "max_val": 9.0}
    )
    _set_up(panel)
    (kept,) = connector.get_optimization_operands()
    assert kept["target"] == 12.0 and kept["weight"] == 2.0
    other = panel.service.configurations.configurations[1].id
    freedoms = [c.freedom for c in panel.service.column(other).values()]
    assert (freedoms[0].min_val, freedoms[0].max_val) == (1.0, 9.0)


@pytest.mark.parametrize(
    "positions, surfaces, field",
    [("1", (2,), "positions"), ("2.5", (2,), "positions"), ("3", (), "gaps")],
)
def test_input_that_cannot_be_used_changes_nothing(panel, positions, surfaces, field):
    _set_up(panel, positions, surfaces)
    form = panel.findChild(ZoomForm)
    assert form.error_for(field)
    assert panel.service.configurations.is_single
    QTest.keyClick(form.edits["positions"], Qt.Key.Key_Escape)


@pytest.mark.parametrize("where", ["positions", "gaps"])
def test_escape_cancels(panel, where):
    form = _open(panel)
    popup = QApplication.activePopupWidget()
    assert popup is not None
    target = form.gaps if where == "gaps" else form.edits["positions"]
    target.setFocus()
    _check(form, 2)
    QTest.keyClick(target, Qt.Key.Key_Escape)
    QApplication.processEvents()
    assert QApplication.activePopupWidget() is None
    assert panel.service.configurations.is_single


def test_an_edit_while_the_form_is_open_refuses(panel):
    form = _open(panel)
    _check(form, 2)
    panel._connector.set_surface_data(1, panel._connector.COL_RADIUS, "30")
    QTest.mouseClick(form.save_button, Qt.MouseButton.LeftButton)
    assert panel.service.configurations.is_single


def test_the_button_is_off_while_an_optimization_runs(panel, monkeypatch):
    monkeypatch.setattr(
        type(panel.service), "blocker", property(lambda _self: "Busy.")
    )
    panel.service.blockerChanged.emit()
    assert not panel.zoom_button.isEnabled()
