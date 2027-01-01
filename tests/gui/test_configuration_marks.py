"""The "varies" mark and its menu in the lens table, the Inspector and Live Tune."""

from __future__ import annotations

import pytest
from PySide6.QtCore import QPoint, Qt, QTimer
from PySide6.QtGui import QColor, QContextMenuEvent, QHelpEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMenu, QToolTip

from optiland.samples.objectives import CookeTriplet
from optiland_gui.configuration_marks import SHARE, VARY, VariesMark
from optiland_gui.configurations.model import ParameterKey
from optiland_gui.theme.engine import current_theme
from tests.gui.test_configurations_dock import window  # noqa: F401

SURFACE = 2
THICKNESS = ParameterKey("surface", "thickness", SURFACE)
TILT_X = ParameterKey("pose", "tilt_x", SURFACE)


@pytest.fixture()
def lens(qapp, window):  # noqa: F811
    """A triplet with two configurations; one is left afterwards."""
    window.connector.load_optic_from_object(CookeTriplet())
    service = window.connector.configurations
    window.resize(1500, 950)
    yield Views(qapp, window, service)
    while not service.configurations.is_single:
        service.remove(service.configurations.configurations[-1].id)
    window.panel_manager.tune_panel.service.clear()


class Views:
    def __init__(self, qapp, window, service):
        self.qapp, self.window, self.service = qapp, window, service
        self.manager = window.panel_manager

    def add(self):
        self.service.add()
        self.qapp.processEvents()

    def menu(self, widget, position):
        """Right-click and return {text: (enabled, tooltip, trigger)}."""
        seen = {}

        def look():
            menu = QApplication.activePopupWidget()
            if not isinstance(menu, QMenu):
                return
            for action in menu.actions():
                if action.text() in (VARY, SHARE):
                    seen[action.text()] = (
                        action.isEnabled(),
                        action.toolTip(),
                        menu.actionGeometry(action).center(),
                    )
            if self.click and seen.get(self.click, (False,))[0]:
                QTest.mouseClick(
                    menu, Qt.MouseButton.LeftButton, pos=seen[self.click][2]
                )
            menu.close()

        QTimer.singleShot(0, look)
        event = QContextMenuEvent(
            QContextMenuEvent.Reason.Mouse, position, widget.mapToGlobal(position)
        )
        QApplication.sendEvent(widget, event)
        self.qapp.processEvents()
        return seen

    click = ""

    def lens_cell(self, surface, column):
        editor = self.manager.lens_editor
        table = editor.tableWidget
        self.manager.activate_workspace("design")
        self.manager.lens_editor_dock.show()
        self.manager.lens_editor_dock.raise_()
        self.qapp.processEvents()
        row = editor.map_surface_index_to_ui_row(surface)
        item = table.item(row, column)
        table.scrollToItem(item)
        return table.viewport(), table.visualItemRect(item)

    def inspector_table(self):
        self.manager.activate_workspace("design")
        inspector = self.manager.surface_inspector
        dock = self.manager.dock_registry()["inspector"]
        dock.show()
        dock.raise_()
        inspector.set_surface(SURFACE)
        self.qapp.processEvents()
        return next(
            t
            for t in inspector.tables.values()
            if any(d.key == "thickness" for d in t.descriptors)
        )

    def thickness_row(self, table):
        row = next(i for i, d in enumerate(table.descriptors) if d.key == "thickness")
        return table.viewport(), table.visualItemRect(table.item(row, 0))


def _mark_color():
    return current_theme().color("varies-marker").name()


def _has_mark(widget, corner):
    image = widget.grab().toImage()
    ratio = image.devicePixelRatio()
    point = (corner + QPoint(2, 2)) * ratio
    return QColor(image.pixel(point)).name() == _mark_color()


def _tooltip(widget, position):
    QToolTip.hideText()
    event = QHelpEvent(QHelpEvent.Type.ToolTip, position, widget.mapToGlobal(position))
    QApplication.sendEvent(widget, event)
    return QToolTip.text()


def test_one_configuration_has_no_mark_and_no_entry(lens):
    column = lens.window.connector.COL_THICKNESS
    viewport, rect = lens.lens_cell(SURFACE, column)
    assert not _has_mark(viewport, rect.topLeft())
    assert lens.menu(viewport, rect.center()) == {}
    table = lens.inspector_table()
    viewport, rect = lens.thickness_row(table)
    assert not _has_mark(viewport, rect.topLeft())
    assert lens.menu(viewport, rect.center()) == {}


def test_the_lens_table_varies_and_shares_a_value_by_menu(lens):
    lens.add()
    column = lens.window.connector.COL_THICKNESS
    viewport, rect = lens.lens_cell(SURFACE, column)
    entries = lens.menu(viewport, rect.center())
    assert entries[VARY][0] and not entries[SHARE][0]
    assert "same in all" in entries[SHARE][1]

    lens.click = VARY
    lens.menu(viewport, rect.center())
    assert THICKNESS in lens.service.configurations.keys
    assert _has_mark(viewport, rect.topLeft())
    name = lens.service.configurations.active.name
    assert f"Differs per configuration. Editing {name}." in _tooltip(
        viewport, rect.center()
    )

    lens.window.connector.undo()
    lens.qapp.processEvents()
    viewport, rect = lens.lens_cell(SURFACE, column)
    assert not _has_mark(viewport, rect.topLeft())
    lens.window.connector.redo()
    lens.qapp.processEvents()
    viewport, rect = lens.lens_cell(SURFACE, column)
    assert _has_mark(viewport, rect.topLeft())

    lens.click = SHARE
    entries = lens.menu(viewport, rect.center())
    assert not entries[VARY][0] and "already differs" in entries[VARY][1]
    assert THICKNESS not in lens.service.configurations.keys
    assert not _has_mark(viewport, rect.topLeft())


def test_a_glass_index_says_why_it_cannot_vary(lens):
    lens.add()
    viewport, rect = lens.lens_cell(1, lens.window.connector.COL_MATERIAL)
    enabled, reason, _ = lens.menu(viewport, rect.center())[VARY]
    assert not enabled and "glass sets the index" in reason


def test_no_entry_applies_during_a_run(lens, monkeypatch):
    lens.add()
    monkeypatch.setattr(type(lens.service), "blocker", property(lambda _self: "Busy."))
    column = lens.window.connector.COL_THICKNESS
    viewport, rect = lens.lens_cell(SURFACE, column)
    entries = lens.menu(viewport, rect.center())
    assert not entries[VARY][0] and entries[VARY][1] == "Busy."


def test_the_inspector_varies_a_value_by_menu(lens):
    lens.add()
    table = lens.inspector_table()
    lens.click = VARY
    viewport, rect = lens.thickness_row(table)
    lens.menu(viewport, rect.center())
    assert THICKNESS in lens.service.configurations.keys
    table = lens.inspector_table()
    viewport, rect = lens.thickness_row(table)
    assert _has_mark(viewport, rect.topLeft())
    assert "Differs per configuration." in _tooltip(viewport, rect.center())


def _inspector_row(table, key):
    row = next(i for i, d in enumerate(table.descriptors) if d.key == key)
    return table.viewport(), table.visualItemRect(table.item(row, 0))


def test_the_inspector_varies_a_tilt_as_its_pose_parameter(lens):
    lens.add()
    lens.click = VARY
    viewport, rect = _inspector_row(lens.inspector_table(), "tilt_x")
    lens.menu(viewport, rect.center())
    keys = lens.service.configurations.keys
    assert TILT_X in keys
    assert ParameterKey("surface", "tilt_x", SURFACE) not in keys
    viewport, rect = _inspector_row(lens.inspector_table(), "tilt_x")
    assert _has_mark(viewport, rect.topLeft())
    assert "Differs per configuration." in _tooltip(viewport, rect.center())


def test_the_inspector_shows_a_varying_pose_parameter(lens):
    lens.add()
    lens.service.cells.add_row(TILT_X)
    viewport, rect = _inspector_row(lens.inspector_table(), "tilt_x")
    assert _has_mark(viewport, rect.topLeft())
    viewport, rect = _inspector_row(lens.inspector_table(), "tilt_y")
    assert not _has_mark(viewport, rect.topLeft())


def test_tilt_z_cannot_differ_per_configuration(lens):
    lens.add()
    viewport, rect = _inspector_row(lens.inspector_table(), "tilt_z")
    entries = lens.menu(viewport, rect.center())
    assert entries[VARY][:2] == (False, "This value cannot differ per configuration.")


def test_live_tune_marks_a_row_and_shares_it_by_menu(lens):
    lens.add()
    tune = lens.manager.tune_panel
    lens.manager.activate_workspace("design")
    dock = lens.manager.dock_registry()["tune"]
    dock.show()
    dock.raise_()
    tune.service.add(SURFACE, "thickness")
    lens.qapp.processEvents()
    mark = tune.rows[0].findChild(VariesMark)
    assert mark.isHidden()
    lens.click = VARY
    row = tune.rows[0]
    lens.menu(row, row.label.geometry().center())
    lens.qapp.processEvents()
    row = tune.rows[0]
    mark = row.findChild(VariesMark)
    assert not mark.isHidden()
    assert "Differs per configuration." in row.label.toolTip()
    assert _has_mark(mark, QPoint(0, 0))
    lens.click = SHARE
    lens.menu(row, row.label.geometry().center())
    lens.qapp.processEvents()
    assert tune.rows[0].findChild(VariesMark).isHidden()


def test_deleting_down_to_one_configuration_removes_the_marks(lens):
    lens.add()
    lens.service.cells.add_row(THICKNESS)
    column = lens.window.connector.COL_THICKNESS
    viewport, rect = lens.lens_cell(SURFACE, column)
    assert _has_mark(viewport, rect.topLeft())
    lens.service.remove(lens.service.configurations.active_id)
    lens.qapp.processEvents()
    viewport, rect = lens.lens_cell(SURFACE, column)
    assert not _has_mark(viewport, rect.topLeft())


def test_the_hue_is_its_own_in_both_themes():
    from optiland_gui.theme.tokens import resolve_tokens

    for mode in ("dark", "light"):
        tokens = resolve_tokens(mode)
        others = ("accent", "selection-bg", "variable-marker", "link-marker")
        assert tokens["varies-marker"] not in {tokens[name] for name in others}
