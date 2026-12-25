"""Links in the lens table and the Inspector: marks, menus and the popover."""

from __future__ import annotations

import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QPoint, QRect
from PySide6.QtWidgets import QMenu, QTableWidget, QWidget

from optiland.samples.objectives import CookeTriplet
from optiland_gui.lens_editor import LensEditor
from optiland_gui.optiland_connector import OptilandConnector
from optiland_gui.services.surface_links import FollowSpec, SolveSpec
from optiland_gui.surface_inspector import SurfaceInspector
from optiland_gui.theme import tokens
from optiland_gui.theme.engine import current_theme
from optiland_gui.widgets.link_marker import RESERVE
from optiland_gui.widgets.link_popover import (
    FollowForm,
    LinkInfo,
    SolveForm,
    open_link_editor,
)


@pytest.fixture
def connector(qapp):
    connector = OptilandConnector()
    connector.load_optic_from_object(CookeTriplet())
    return connector


@pytest.fixture
def editor(connector):
    editor = LensEditor(connector)
    editor.resize(900, 420)
    editor.show()
    QCoreApplication.processEvents()
    yield editor
    editor.close()
    editor.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def menu_entries(editor, row, column):
    menu = QMenu(editor)
    linked = editor.links.add_actions(menu, row, column)
    texts = {}
    for action in menu.actions():
        if action.menu() is not None:
            texts[action.text()] = [a.text() for a in action.menu().actions()]
        elif action.text():
            texts[action.text()] = action
    return linked, texts


def open_form(editor, *args):
    editor.links.open(*args)
    return editor.links.popover.content


# ----------------------------------------------------------------------
# Menu
# ----------------------------------------------------------------------


def test_menu_offers_only_the_solves_of_the_column(editor, connector):
    _, radius = menu_entries(editor, 2, connector.COL_RADIUS)
    _, thickness = menu_entries(editor, 2, connector.COL_THICKNESS)
    _, conic = menu_entries(editor, 2, connector.COL_CONIC)
    assert radius["Solve for"] == [
        "Marginal ray angle\u2026",
        "Chief ray angle\u2026",
    ]
    assert thickness["Solve for"] == [
        "Marginal ray height\u2026",
        "Chief ray height\u2026",
    ]
    assert list(conic) == ["Follow another surface\u2026"]


@pytest.mark.parametrize("row", [0, 7])
def test_menu_offers_nothing_for_object_and_image(editor, connector, row):
    for column in (connector.COL_RADIUS, connector.COL_THICKNESS, connector.COL_CONIC):
        assert menu_entries(editor, row, column) == (False, {})


def test_menu_of_a_linked_cell(editor, connector):
    connector.link_service.apply(FollowSpec(4, "radius", 3, scale=-1))
    linked, entries = menu_entries(editor, 4, connector.COL_RADIUS)
    assert linked
    assert list(entries) == [
        "Edit link\u2026",
        "Remove link",
        "Replace link with a free variable",
    ]
    entries["Remove link"].trigger()
    assert connector.link_service.link(4, "radius") is None


# ----------------------------------------------------------------------
# Table
# ----------------------------------------------------------------------


def test_linked_cell_opens_the_link_editor_instead_of_a_text_editor(editor, connector):
    connector.link_service.apply(FollowSpec(4, "radius", 3, scale=-1))
    table = editor.tableWidget
    table.editItem(table.item(4, connector.COL_RADIUS))
    assert table.state() != QTableWidget.State.EditingState
    QCoreApplication.processEvents()
    form = editor.links.popover.content
    assert isinstance(form, FollowForm)
    assert form.build() == FollowSpec(4, "radius", 3, -1.0, 0.0)
    # The hover tracker of the table must not watch the popover.
    assert editor.links.popover not in table.findChildren(QWidget)


def test_tooltip_says_what_the_link_does(editor, connector):
    connector.link_service.apply(FollowSpec(4, "radius", 3, scale=-1))
    text = editor.links.tooltip(4, connector.COL_RADIUS)
    assert text.startswith("Follows surface 3 radius \u00d7 \u22121")
    assert editor.links.tooltip(4, connector.COL_CONIC) == ""


def test_link_without_a_column_shows_on_the_type_cell(editor, connector):
    optic = CookeTriplet()
    optic.pickups.add(1, "surfaces[i].comment", 4)
    connector.load_optic_from_object(optic)
    widget = editor.tableWidget.cellWidget(4, connector.COL_TYPE)
    assert "Follows surface 1" in widget.type_edit.toolTip()


@pytest.mark.parametrize("selected", [False, True])
def test_mark_is_visible_in_every_row_state(editor, connector, selected):
    connector.link_service.apply(FollowSpec(4, "radius", 3, scale=-1))
    table = editor.tableWidget
    table.setCurrentCell(4 if selected else 1, connector.COL_THICKNESS)
    area = table.visualItemRect(table.item(4, connector.COL_RADIUS))
    image = table.viewport().grab(area).toImage()
    mark = current_theme().color("link-marker")

    def distance(x, y):
        color = image.pixelColor(x, y)
        return max(
            abs(color.red() - mark.red()),
            abs(color.green() - mark.green()),
            abs(color.blue() - mark.blue()),
        )

    marked = [
        (x, y)
        for x in range(image.width() - RESERVE, image.width())
        for y in range(image.height())
        if distance(x, y) < 25
    ]
    assert len(marked) >= 8


@pytest.mark.parametrize("mode", tokens.MODES)
def test_mark_has_a_hue_of_its_own(mode):
    colors = tokens.resolve_tokens(mode, "A")
    others = ("accent", "selection-bg", "variable-marker")
    assert colors["link-marker"] not in {colors[name] for name in others}


def test_selecting_or_hovering_a_linked_cell_tints_its_source(editor, connector):
    connector.link_service.apply(FollowSpec(4, "radius", 3, scale=-1))
    connector.link_service.apply(SolveSpec(6, "marginal_ray_height", 0))
    links, column = editor.links, connector.COL_RADIUS
    editor.interaction_state.set_hover()  # an earlier test may leave the pointer here
    assert links.source_tint(3, column) is None
    editor.tableWidget.setCurrentCell(4, column)
    source = links.source_tint(3, column)
    assert source.alpha() > links.source_tint(3, connector.COL_CONIC).alpha()
    assert links.source_tint(2, column) is None
    # The pointer wins over the current cell. A solve looks at the next surface.
    editor.interaction_state.set_hover(6, connector.COL_THICKNESS)
    assert links.source_tint(7, column) is not None
    assert links.source_tint(3, column) is None


def test_source_stays_tinted_when_the_table_reloads(editor, connector):
    connector.link_service.apply(FollowSpec(4, "radius", 3, scale=-1))
    editor.interaction_state.set_hover()
    editor.tableWidget.setCurrentCell(4, connector.COL_RADIUS)
    connector.set_surface_data(3, connector.COL_RADIUS, "-30")
    assert editor.links.source_tint(3, connector.COL_RADIUS) is not None


def test_linked_value_refreshes_in_the_table(editor, connector):
    connector.link_service.apply(FollowSpec(4, "radius", 3, scale=-1))
    connector.set_surface_data(3, connector.COL_RADIUS, "-30")
    item = editor.tableWidget.item(4, connector.COL_RADIUS)
    assert float(item.text()) == 30


# ----------------------------------------------------------------------
# Popover
# ----------------------------------------------------------------------


def test_follow_form_creates_a_symmetric_pair(editor, connector):
    form = open_form(editor, 4, "radius")
    assert form.source_box.currentData() == 3
    form.opposite_box.click()
    assert form.edits["scale"].text() == "-1"
    assert "22.2133 mm" in form.preview_label.text()
    form.save_button.click()
    assert connector.link_service.link(4, "radius").spec.scale == -1


def test_opposite_sign_is_offered_for_a_radius_only(editor):
    assert open_form(editor, 4, "radius").opposite_box.isVisible()
    assert not open_form(editor, 4, "thickness").opposite_box.isVisible()


def test_solve_form_starts_in_focus_at_the_image(editor, connector):
    form = open_form(editor, 6, "thickness", "marginal_ray_height")
    assert isinstance(form, SolveForm)
    assert form.edits["target"].text() == "0"
    assert form._fields["target"].caption.text() == "Height at surface 7"
    form.submit()
    assert connector.link_service.link(6, "thickness").spec.target == 0


def test_errors_show_next_to_the_input_and_block_saving(editor, connector):
    form = open_form(editor, 3, "thickness", "chief_ray_height")
    form.edits["target"].setText("3")
    form.submit()
    assert "Surface 4 is the stop" in form.error_for("target")
    assert not form.save_button.isEnabled()
    assert connector.link_service.link(3, "thickness") is None
    form.edits["target"].setText("abc")
    form.update_preview()
    assert "number" in form.error_for("target")


def test_replacing_a_variable_is_announced(editor, connector):
    connector.add_optimization_variable({"type": "radius", "surface_number": 4})
    form = open_form(editor, 4, "radius")
    assert form.note.isVisible()
    assert form.save_button.text() == "Replace variable"
    form.submit()
    assert connector.get_optimization_variables() == []


def test_link_that_cannot_be_edited_can_be_seen_and_removed(editor, connector):
    optic = CookeTriplet()
    optic.solves.add("quick_focus")
    connector.load_optic_from_object(optic)
    info = open_form(editor, 6, "thickness")
    assert isinstance(info, LinkInfo)
    info.remove_button.click()
    assert connector.link_service.link(6, "thickness") is None


def test_inputs_are_not_clipped(editor, qapp):
    previous = qapp.styleSheet()
    qapp.setStyleSheet(current_theme().render_qss())
    try:
        form = open_form(editor, 4, "radius")
        QCoreApplication.processEvents()
        for edit in form.edits.values():
            bottom = edit.mapTo(edit.parentWidget(), QPoint(0, edit.height())).y()
            assert bottom <= edit.parentWidget().height()
        editor.links.popover.close()
    finally:
        qapp.setStyleSheet(previous)


# ----------------------------------------------------------------------
# Inspector
# ----------------------------------------------------------------------


def test_inspector_shows_a_linked_value_as_linked(connector):
    inspector = SurfaceInspector(connector)
    try:
        inspector.set_surface(4)
        connector.link_service.apply(FollowSpec(4, "radius", 3, scale=-1))
        table = inspector.tables["shape"]
        assert "Follows surface 3" in table.item(0, 1).toolTip()
        assert not table.cellWidget(0, 4).isEnabled()
        connector.link_service.remove(4, "radius")
        assert inspector.tables["shape"].cellWidget(0, 4).isEnabled()
    finally:
        inspector.close()
        inspector.deleteLater()


def test_popover_stays_on_the_screen(editor, connector):
    screen = editor.screen().availableGeometry()
    corner = QRect(screen.bottomRight() - QPoint(40, 20), screen.bottomRight())
    popover = open_link_editor(connector.link_service, (4, "radius"), editor, corner)
    assert screen.contains(popover.geometry())
    popover.close()
