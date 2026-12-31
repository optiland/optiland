"""The table of configurations, its results and the strip in the viewer."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QMouseEvent, QPixmap
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog, QLineEdit

from optiland_gui.configurations.model import Freedom
from optiland_gui.configurations.parameters import list_parameters
from optiland_gui.configurations_dock import configuration_actions
from optiland_gui.configurations_panel import ConfigurationsPanel
from optiland_gui.help.registry import get_help
from optiland_gui.services import configuration_tasks
from optiland_gui.services.job_records import OpticSnapshot
from optiland_gui.widgets.configuration_forms import (
    BoundsForm,
    ParameterPicker,
    WeightForm,
)
from optiland_gui.widgets.configuration_cells import GOAL, PARAMETER, RESULT
from optiland_gui.widgets.configuration_strip import ConfigurationStrip
from optiland_gui.widgets.free_gauge import GAUGE_ROLE
from optiland_gui.services.history_service import same_state
from optiland_gui.optimization_panel import AddOperandDialog, OptimizationPanel
from tests.gui.configurations_bench import GAP2, GAP4, RADIUS, goal, open_bench
from tests.gui.test_calculation_jobs import wait_for

EDIT = Qt.ItemDataRole.EditRole
TIP = Qt.ItemDataRole.ToolTipRole


@pytest.fixture()
def bench(qapp):
    with open_bench(qapp) as opened:
        yield opened


@pytest.fixture()
def panel(bench):
    opened = ConfigurationsPanel(bench.connector)
    yield opened
    opened.close()


@pytest.fixture()
def filled(bench, panel):
    """Three configurations with two rows and a focal length goal."""
    bench.add_two(GAP2, GAP4)
    bench.connector.add_optimization_operand(goal("f2", 50.0))
    panel.refresh()
    return panel


def _index(panel, kind, column, number=0):
    model = panel.model
    rows = [r for r in range(model.rowCount()) if model.row(r).kind == kind]
    return model.index(rows[number], column)


def _actions(menu):
    return {action.text(): action for action in menu.actions() if action.text()}


def _undo_steps(bench):
    return bench.document.undo_stack


# ---------------------------------------------------------------- the panel


def test_one_configuration_shows_only_the_way_to_a_second(bench, panel):
    assert panel._pages.currentIndex() == 0
    enabled = [name for name, c in panel.commands.items() if c.isEnabled()]
    assert enabled == ["configuration_add"]
    panel.first_button.click()
    panel.refresh()
    assert panel._pages.currentIndex() == 1 and not panel.hint.isHidden()
    assert panel.model.columnCount() == 2


def test_the_table_has_values_goals_and_results(filled):
    kinds = [filled.model.row(r).kind for r in range(filled.model.rowCount())]
    assert kinds == [
        *("title", PARAMETER, PARAMETER),
        *("title", GOAL),
        *("title", *[RESULT] * 5),
    ]
    header = filled.model.headerData(0, Qt.Orientation.Horizontal)
    assert header == "1 Wide"


def test_a_typed_value_is_one_step_of_one_configuration(bench, filled):
    index = _index(filled, PARAMETER, 1)
    assert filled.model.setData(index, "7.25")
    assert bench.value(GAP2, bench.ids[1]) == 7.25
    assert bench.value(GAP2) != 7.25
    bench.connector.undo()
    filled.refresh()
    assert bench.value(GAP2, bench.ids[1]) == bench.value(GAP2)


def test_looking_at_a_value_is_no_edit(bench, filled):
    index = _index(filled, PARAMETER, 0)
    token = bench.document.state.edit_token
    assert not filled.model.setData(index, index.data(EDIT))
    assert bench.document.state.edit_token == token


def test_a_refused_value_leaves_the_cell_and_says_why(bench, filled):
    index = _index(filled, PARAMETER, 1)
    before = index.data()
    assert not filled.model.setData(index, "wide")
    assert index.data() == before
    assert bench.toasts[-1] == (
        "Thickness, S2 not changed",
        "Enter a number, such as 1.5.",
    )


def test_a_goal_of_its_own_stands_out(bench, filled):
    assert filled.model.setData(_index(filled, GOAL, 2), "100")
    filled.refresh()
    own, shared = _index(filled, GOAL, 2), _index(filled, GOAL, 1)
    assert (own.data(), shared.data()) == ("100", "50")
    color = Qt.ItemDataRole.ForegroundRole
    assert own.data(color) is None and shared.data(color) is not None
    assert "Set for this configuration" in own.data(TIP)


def test_a_click_on_the_marker_frees_and_fixes_one_cell(bench, filled):
    index = _index(filled, PARAMETER, 1)
    filled.resize(700, 400)
    filled.show()
    rect = filled.table.visualRect(index)
    for expected in (Freedom(), None):
        event = QMouseEvent(
            QEvent.Type.MouseButtonRelease,
            QPointF(rect.left() + 5, rect.center().y()),
            QPointF(0, 0),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
        )
        option = SimpleNamespace(rect=rect)
        assert filled.table.values.editorEvent(event, filled.model, option, index)
        assert bench.service.column(bench.ids[1])[GAP2].freedom == expected
        filled.refresh()
        assert (index.data(GAUGE_ROLE) is not None) == (expected is not None)
    assert bench.service.column(bench.ids[0])[GAP2].freedom is None


def test_a_pickup_blocks_the_row_and_gives_the_reason(bench, filled):
    bench.document.optic.pickups.add(1, "thickness", 2)
    bench.document.optic.updater.update()
    filled.refresh()
    index = _index(filled, PARAMETER, 0)
    assert index.data() == "–" and "pickup" in index.data(TIP)
    assert not filled.model.is_editable(_index(filled, PARAMETER, 1))
    assert "Copy value of Wide to all" not in _actions(filled.cell_menu(index))


def test_a_click_on_a_name_opens_it_and_a_double_click_renames(bench, filled):
    filled.table.names.sectionClicked.emit(2)
    assert bench.table.active.name == "Tele"
    filled.refresh()
    filled.table.names.edit(2)
    filled.table.names._editor.setText("Long")
    filled.table.names._editor.editingFinished.emit()
    assert bench.names == ["Wide", "Mid", "Long"]


def _open_name(qapp, panel, column):
    """Double-click a name and return the editor that has the focus."""
    names = panel.table.names
    x = names.sectionViewportPosition(column) + names.sectionSize(column) // 2
    place = QPoint(x, names.height() // 2)
    QTest.mouseDClick(names.viewport(), Qt.MouseButton.LeftButton, pos=place)
    # QTest keeps the button down after a double click, process-wide, and later
    # tests would then see every pointer move as a drag.
    QTest.mouseRelease(names.viewport(), Qt.MouseButton.LeftButton, pos=place)
    qapp.processEvents()
    editor = QApplication.focusWidget()
    assert isinstance(editor, QLineEdit)
    assert editor.geometry().center().x() == pytest.approx(x, abs=2)
    return editor


@pytest.fixture()
def shown(qapp, filled):
    filled.resize(700, 400)
    filled.show()
    # A popup or window that an earlier test left open can keep the focus, and
    # the editors opened here would then get no keys.
    while (popup := QApplication.activePopupWidget()) is not None:
        popup.close()
    filled.activateWindow()
    assert QTest.qWaitForWindowActive(filled)
    return filled


def test_a_second_name_editor_keeps_what_was_typed_in_the_first(qapp, bench, shown):
    QTest.keyClicks(_open_name(qapp, shown, 0), "Typed")
    # The menu, unlike a click, leaves the focus in the first editor.
    _actions(shown.header_menu(1))["Rename"].trigger()
    qapp.processEvents()
    second = QApplication.focusWidget()
    assert bench.names == ["Typed", "Mid", "Tele"]
    assert isinstance(second, QLineEdit) and second.text() == "Mid"
    QTest.keyClicks(second, "Middle")
    QTest.keyClick(second, Qt.Key.Key_Return)
    assert bench.names == ["Typed", "Middle", "Tele"]


def test_escape_leaves_the_name_unchanged(qapp, bench, shown):
    editor = _open_name(qapp, shown, 0)
    depth = bench.document.undo_stack.depth
    QTest.keyClicks(editor, "Typed")
    QTest.keyClick(editor, Qt.Key.Key_Escape)
    shown.table.setFocus()
    qapp.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    qapp.processEvents()
    assert bench.names == ["Wide", "Mid", "Tele"]
    assert bench.document.undo_stack.depth == depth
    assert not shown.table.names.viewport().findChildren(QLineEdit)


def test_menus_edit_rows_goals_and_configurations(bench, filled):
    model, ids = filled.model, bench.ids
    _actions(filled.row_menu(model.row(1)))["Free in all"].trigger()
    assert all(bench.service.column(i)[GAP2].freedom == Freedom() for i in ids)
    model.setData(_index(filled, PARAMETER, 1), "7")
    filled.refresh()
    menu = _actions(filled.cell_menu(_index(filled, PARAMETER, 1)))
    menu["Copy value of Mid to all"].trigger()
    assert {bench.value(GAP2, i) for i in ids} == {7.0}
    _actions(filled.row_menu(model.row(1)))["Same in all configurations"].trigger()
    filled.refresh()
    assert bench.table.keys == (GAP4,)

    _actions(filled.cell_menu(_index(filled, GOAL, 2)))["Off here"].trigger()
    filled.refresh()
    assert _index(filled, GOAL, 2).data() == "off"
    assert not model.is_editable(_index(filled, GOAL, 2))
    _actions(filled.cell_menu(_index(filled, GOAL, 2)))["On here"].trigger()
    filled.refresh()
    assert _index(filled, GOAL, 2).data() == "50"

    _actions(filled.header_menu(2))["Include in optimization"].trigger()
    assert [c.enabled for c in bench.table.configurations] == [True, True, False]
    _actions(filled.header_menu(2))["Move left"].trigger()
    assert bench.names == ["Wide", "Tele", "Mid"]
    filled.refresh()
    _actions(filled.header_menu(1))["Delete"].trigger()
    assert bench.names == ["Wide", "Mid"]


def test_copied_columns_paste_as_one_step_with_every_digit(bench, filled):
    model, table = filled.model, filled.table
    exact = 7.123456789012345
    model.setData(_index(filled, PARAMETER, 1), repr(exact))
    filled.refresh()
    table.setCurrentIndex(_index(filled, PARAMETER, 1))
    table.selectionModel().select(
        _index(filled, PARAMETER, 1, 1), table.selectionModel().SelectionFlag.Select
    )
    filled.copy()
    text = QApplication.clipboard().text()
    assert text.splitlines()[0] == repr(exact)

    before = bench.everything()
    table.setCurrentIndex(_index(filled, PARAMETER, 0))
    assert filled.paste()
    assert bench.value(GAP2) == exact
    bench.connector.undo()
    assert bench.everything() == before

    QApplication.clipboard().setText("1\t2\t3\t4")
    assert not filled.paste()
    assert "do not fit" in bench.toasts[-1][1]
    assert bench.everything() == before


def test_the_picker_lists_blocked_values_with_the_reason(bench, panel):
    optic = bench.document.optic
    optic.pickups.add(1, "radius", 3)
    entries = [(p, p.blocked_by(optic) or "") for p in list_parameters(optic)]
    picker = ParameterPicker(entries)
    picked = []
    picker.picked.connect(picked.append)
    picker.search.setText("surface 3 radius")
    group = next(
        picker.tree.topLevelItem(i)
        for i in range(picker.tree.topLevelItemCount())
        if not picker.tree.topLevelItem(i).isHidden()
    )
    blocked = next(
        group.child(i) for i in range(group.childCount()) if not group.child(i).isHidden()
    )
    assert blocked.isDisabled() and "pickup" in blocked.text(0)
    picker._pick(blocked)
    assert picked == []
    picker.search.setText("surface 1 radius")
    picker._pick_current()
    assert picked == [RADIUS]


def test_forms_refuse_what_cannot_be_used(qapp):
    form = BoundsForm("Thickness, S2", Freedom(1.0, None), "mm")
    accepted = []
    form.submitted.connect(accepted.append)
    form.edits["high"].setText("0.5")
    form.submit()
    assert form.error_for("high") == "Enter more than the minimum."
    form.edits["high"].setText("5")
    form.submit()
    assert accepted == [Freedom(1.0, 5.0)]
    weight = WeightForm("Weight of Tele", 1.0)
    weight.edits["weight"].setText("-1")
    weight.submit()
    assert weight.error_for("weight") == "Enter 0 or more."


def test_every_command_has_help(panel):
    manager = SimpleNamespace(configurations_panel=panel)
    for name, action, _ in configuration_actions(manager):
        assert get_help(f"action.{name}") and action.text()


def test_the_table_paints_in_every_state(bench, filled):
    bench.cells.set_freedom(GAP2, Freedom(1.0, 9.0), bench.ids)
    bench.service.update(bench.ids[1], weight=2.0, enabled=False)
    filled.refresh()
    filled.resize(700, 400)
    canvas = QPixmap(filled.size())
    filled.render(canvas)
    assert not canvas.isNull()


# ---------------------------------------------------------------- results


def _values(panel, column):
    return {
        panel.model.row(r).key: panel.model.index(r, column).data()
        for r in range(panel.model.rowCount())
        if panel.model.row(r).kind == RESULT
    }


def _wait(qapp, bench, panel):
    evaluator = panel.evaluator
    wait_for(
        qapp, lambda: not any(evaluator.is_stale(i) for i in bench.ids), timeout=60
    )


def test_results_follow_edits_and_are_dimmed_until_then(qapp, bench, filled):
    evaluator, ids = filled.evaluator, bench.ids
    evaluator.set_active(True)
    _wait(qapp, bench, filled)
    old = _values(filled, 1)
    assert float(old["efl"]) == pytest.approx(50.0, abs=0.5)

    bench.cells.set_values({(GAP2, ids[1]): 8.0})
    assert all(evaluator.is_stale(i) for i in ids)
    assert _values(filled, 1) == old
    _wait(qapp, bench, filled)
    assert _values(filled, 1)["efl"] != old["efl"]
    assert _values(filled, 0)["efl"] == old["efl"]


def test_a_switch_does_not_make_results_stale(qapp, bench, filled):
    bench.cells.set_values({(GAP2, bench.ids[1]): 8.0})
    filled.evaluator.set_active(True)
    _wait(qapp, bench, filled)
    before = [_values(filled, c) for c in range(3)]
    assert bench.service.activate(bench.ids[1])
    filled.refresh()
    assert not any(filled.evaluator.is_stale(i) for i in bench.ids)
    assert [_values(filled, c) for c in range(3)] == before


def test_a_hidden_table_computes_nothing(qapp, bench, filled):
    submitted = []
    filled.evaluator._timer.timeout.connect(lambda: submitted.append(1))
    bench.cells.set_values({(GAP2, bench.ids[1]): 8.0})
    assert not filled.evaluator._timer.isActive()
    filled.evaluator.set_active(True)
    assert filled.evaluator._timer.isActive()
    filled.evaluator.set_active(False)
    assert not filled.evaluator._timer.isActive() and submitted == []


def test_an_untraceable_configuration_hides_no_other(bench, filled, monkeypatch):
    """The reason is shown where it belongs, the others keep their results."""
    ids = bench.ids
    bench.cells.set_values({(GAP2, ids[2]): 8.0})
    build = configuration_tasks.configuration_lens

    def fail(snapshot, configurations, member):
        if member == ids[2]:
            raise ValueError("No ray reaches the image.")
        return build(snapshot, configurations, member)

    monkeypatch.setattr(configuration_tasks, "configuration_lens", fail)
    optimization = bench.optimization
    results = configuration_tasks.evaluate(
        OpticSnapshot.capture(bench.document.optic),
        {
            "configurations": bench.table.to_dict(),
            "operands": optimization.get_operands(),
            "operand_metadata": optimization.OPERAND_METADATA,
        },
        lambda *args, **kwargs: None,
        SimpleNamespace(is_set=lambda: False),
    )
    filled.evaluator._install(results)
    index = _index(filled, RESULT, 2)
    assert index.data() == "–"
    assert index.data(TIP) == "No ray reaches the image."
    assert all(math.isfinite(float(v)) for v in _values(filled, 0).values())
    assert all(math.isfinite(float(v)) for v in _values(filled, 1).values())


# ---------------------------------------------------------------- the strip


def test_the_strip_switches_and_follows(bench):
    strip = ConfigurationStrip(bench.service)
    assert strip.isHidden()
    ids = bench.add_two(GAP2)
    assert not strip.isHidden()
    assert [strip.tabText(i) for i in range(3)] == ["1 Wide", "2 Mid", "3 Tele"]
    strip.setCurrentIndex(2)
    assert bench.table.active_id == ids[2]
    bench.service.activate(ids[1])
    assert strip.currentIndex() == 1


def test_the_strip_is_blocked_while_the_optimizer_runs(bench):
    strip = ConfigurationStrip(bench.service)
    bench.add_two(GAP2)
    bench.optimization._request = SimpleNamespace(job_id=-1)
    try:
        bench.service.blockerChanged.emit()
        assert not strip.isEnabled()
        assert strip.tabToolTip(1) == bench.service.blocker != ""
        strip.setCurrentIndex(1)
        assert strip.currentIndex() == 0
    finally:
        bench.optimization._request = None
        bench.service.blockerChanged.emit()
    assert strip.isEnabled()


# ---------------------------------------------------------- operand targets


def _show(qapp, panel):
    panel.resize(700, 400)
    panel.show()
    qapp.processEvents()


def test_an_operand_is_added_from_the_table(qapp, bench, panel, monkeypatch):
    bench.add_two(GAP2)
    panel.refresh()
    _show(qapp, panel)
    model = panel.model
    assert not panel.operand_hint.isHidden()
    monkeypatch.setattr(AddOperandDialog, "exec", lambda _: QDialog.Accepted)
    monkeypatch.setattr(
        AddOperandDialog, "get_operand_dict", lambda _: goal("f2", 50.0)
    )
    QTest.mouseClick(panel.table.add_operand, Qt.MouseButton.LeftButton)
    panel.refresh()
    assert len(bench.connector.get_optimization_operands()) == 1
    assert model.data(_index(panel, GOAL, 2)) == "50"
    assert panel.operand_hint.isHidden()
    # The button survives the reset that the new row caused.
    rows = [model.row(r).label for r in range(model.rowCount())]
    holder = panel.table.indexWidget(model.index(rows.index("Operand targets"), 0))
    assert panel.table.add_operand.parent() is holder
    bench.connector.undo()
    panel.refresh()
    assert not bench.connector.get_optimization_operands()
    assert not panel.operand_hint.isHidden()


def test_a_cancelled_operand_dialog_changes_nothing(qapp, bench, panel, monkeypatch):
    bench.add_two(GAP2)
    panel.refresh()
    _show(qapp, panel)
    asked = []
    monkeypatch.setattr(
        AddOperandDialog, "exec", lambda _: asked.append(1) or QDialog.Rejected
    )
    before = bench.everything()
    QTest.mouseClick(panel.table.add_operand, Qt.MouseButton.LeftButton)
    assert asked and same_state(bench.everything(), before)


def test_an_operand_added_from_the_table_shows_in_optimize(qapp, bench, panel):
    bench.add_two(GAP2)
    panel.refresh()
    optimize = OptimizationPanel(bench.connector)
    try:
        bench.connector.add_optimization_operand(goal("f2", 50.0))
        wait_for(qapp, lambda: optimize.tblOperands.rowCount() == 1, timeout=5)
    finally:
        optimize.close()
