"""Help registry, rich tooltip filter and shortcut sheet."""

from __future__ import annotations

import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QPoint, QRect, QSettings, Qt
from PySide6.QtGui import QAction
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QComboBox, QLabel, QPushButton, QTableWidgetItem

from optiland.aperture.base import BaseSystemAperture
from optiland.optimization.operand import operand_registry
from optiland_gui.help import (
    HELP_ROLE,
    HelpTooltipFilter,
    ShortcutSheet,
    analysis_key,
    apply_help_keys,
    collect_shortcuts,
    get_help,
    lde_key,
)
from optiland_gui.help import tooltip as tooltip_mod
from optiland_gui.help.registry import all_keys, slug
from optiland_gui.main_window import MainWindow
from optiland_gui.registry import ANALYSIS_REGISTRY
from optiland_gui.widgets.context_bar import CONTEXT_LAYOUTS, SEPARATOR
from optiland_gui.widgets.sidebar import SidebarWidget

BANNED = ("simply", "just ")


@pytest.fixture(scope="module")
def main_window(qapp, tmp_path_factory):
    """One real window shared by the tests in this module."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("OPTILAND_GUI_NO_WEBENGINE", "1")
        path = tmp_path_factory.mktemp("help") / "settings.ini"
        QSettings.setDefaultFormat(QSettings.Format.IniFormat)
        QSettings.setPath(
            QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(path.parent)
        )
        window = MainWindow()
        window.settings = QSettings(str(path), QSettings.Format.IniFormat)
        window.layouts._store = None
        window.show()
        qapp.processEvents()
        yield window
        window.panel_manager.python_terminal.shutdown_kernel()
        window.connector.calculation_jobs.shutdown()
        tolerancing = getattr(window.connector, "tolerancing_lane", None)
        if tolerancing is not None:
            tolerancing.shutdown()
        window._calculation_shutdown_complete = True
        window.close()
        window.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


# ------------------------------------------------------------- registry


def test_voice_rules():
    for key in all_keys():
        entry = get_help(key)
        assert entry.body.endswith("."), key
        assert entry.body[0].isupper(), key
        assert not any(w in entry.body.lower() for w in BANNED), key
        assert entry.body.count(". ") <= 1, key


def test_every_lde_column_has_help(main_window):
    headers = set(main_window.connector.get_column_headers())
    for row in range(main_window.connector.get_surface_count()):
        headers |= set(main_window.connector.get_column_headers(row))
    headers |= {"Focal Length", "Radius YZ", "Radius Y", "Conic YZ", "Conic Y", "N/A"}
    for header in headers:
        assert get_help(lde_key(header)), header


def test_every_system_property_has_help():
    for key in BaseSystemAperture._registry:
        assert get_help(f"sysprops.aperture.{key.lower()}"), key
    for key in ("angle", "object_height", "paraxial_image_height", "real_image_height"):
        assert get_help(f"sysprops.fields.{key}"), key
    for key in ("epd", "fno", "na_image", "na_object", "efl", "xpd"):
        assert get_help(f"sysprops.derived.{key}"), key
    for key in (
        "aperture.type", "aperture.value", "fields.type", "fields.table",
        "fields.add", "fields.remove", "wavelengths.table", "wavelengths.add",
        "wavelengths.remove", "wavelengths.primary", "polarization.mode",
        "polarization.ex", "polarization.ey", "polarization.phase_x",
        "polarization.phase_y",
    ):  # fmt: skip
        assert get_help(f"sysprops.{key}"), key


def test_every_analysis_has_help():
    for _cat, name, _path in ANALYSIS_REGISTRY:
        assert get_help(analysis_key(name)), name


def test_every_rail_item_has_help():
    for name, *_ in SidebarWidget.BUTTONS:
        assert get_help(f"rail.{name}"), name
    assert get_help("rail.layout") and get_help("rail.settings")


def test_every_context_bar_action_has_help():
    for items in CONTEXT_LAYOUTS.values():
        for item in items:
            if item.action != SEPARATOR:
                assert get_help(f"action.{item.action}"), item.action


def test_operand_hand_written_and_docstring_fallback():
    assert get_help("operand.rms_spot_size").units == "mm"
    assert "rms_spot_size" in operand_registry
    fallback = get_help("operand.seidel")
    assert fallback is not None and fallback.body
    assert get_help("operand.not_an_operand") is None


def test_handwritten_operands_exist():
    for key in all_keys():
        if key.startswith("operand."):
            assert key.split(".", 1)[1] in operand_registry, key


def test_apply_help_keys_tags_widgets(main_window):
    apply_help_keys(main_window)
    am = main_window.action_manager
    assert am.get_action("undo").property("helpKey") == "action.undo"
    rail = main_window.findChildren(QPushButton.__mro__[1], "sidebar-btn-design")
    assert rail and rail[0].property("helpKey") == "rail.design"
    combos = main_window.findChildren(QComboBox, "AnalysisTypeCombo")
    assert combos
    names = [combos[0].itemData(i, HELP_ROLE) for i in range(combos[0].count())]
    assert any(n == "analysis.spot_diagram" for n in names)


# ------------------------------------------------------------- tooltip


@pytest.fixture()
def flt(qapp):
    f = HelpTooltipFilter(delay_ms=10)
    yield f
    f.popover.hide_now()


def test_popover_shows_entry_with_all_parts(qapp, flt):
    flt.show_key("lde.radius", QRect(0, 0, 10, 10), QPoint(50, 50))
    pop = flt.popover
    assert pop.isVisible() and pop.key == "lde.radius"
    assert pop._title.text() == "Radius"
    assert "Units: mm" in pop._units.text()
    assert "Docs" in pop._link.text()
    assert pop._formula.text()


def test_unknown_key_shows_nothing(qapp, flt):
    assert not flt.show_key("nope.nothing", QRect(), QPoint())
    assert not flt.popover.isVisible()


def test_hover_on_keyed_widget_shows_popover_after_delay(qapp, flt, monkeypatch):
    label = QLabel("hover me")
    label.setProperty("helpKey", "lde.thickness")
    label.resize(80, 20)
    label.move(100, 100)
    label.show()
    qapp.processEvents()
    monkeypatch.setattr(
        tooltip_mod.QCursor,
        "pos",
        staticmethod(lambda: label.mapToGlobal(QPoint(5, 5))),
    )
    label.installEventFilter(flt)
    QCoreApplication.sendEvent(label, QEvent(QEvent.Type.Enter))
    assert not flt.popover.isVisible()
    QTest.qWait(80)
    assert flt.popover.isVisible() and flt.popover.key == "lde.thickness"
    label.close()


def test_leave_cancels_pending_popover(qapp, flt, monkeypatch):
    label = QLabel("x")
    label.setProperty("helpKey", "lde.conic")
    label.show()
    qapp.processEvents()
    monkeypatch.setattr(
        tooltip_mod.QCursor,
        "pos",
        staticmethod(lambda: label.mapToGlobal(QPoint(2, 2))),
    )
    label.installEventFilter(flt)
    QCoreApplication.sendEvent(label, QEvent(QEvent.Type.Enter))
    QCoreApplication.sendEvent(label, QEvent(QEvent.Type.Leave))
    QTest.qWait(60)
    assert not flt.popover.isVisible()
    label.close()


def test_plain_tooltip_untouched(qapp, flt):
    label = QLabel("x")
    label.setToolTip("plain")
    from PySide6.QtGui import QHelpEvent

    ev = QHelpEvent(QEvent.Type.ToolTip, QPoint(1, 1), QPoint(1, 1))
    assert flt.eventFilter(label, ev) is False
    label.setProperty("helpKey", "lde.radius")
    assert flt.eventFilter(label, ev) is True  # swallowed, popover shown
    assert flt.popover.isVisible()


def test_header_cell_and_model_role(qapp, flt):
    from PySide6.QtWidgets import QTableWidget

    table = QTableWidget(1, 2)
    table.setHorizontalHeaderLabels(["Radius", "Thickness"])
    table.setItem(0, 0, QTableWidgetItem("1"))
    table.item(0, 0).setData(HELP_ROLE, "lde.conic")
    table.resize(300, 120)
    table.show()
    qapp.processEvents()
    header = table.horizontalHeader()
    header.setProperty("helpPrefix", "lde")
    assert flt.resolve(header, QPoint(5, 5))[0] == "lde.radius"
    cell = table.visualRect(table.model().index(0, 0)).center()
    assert flt.resolve(table.viewport(), cell)[0] == "lde.conic"
    table.close()


def test_docs_link_opens_url(qapp, flt, monkeypatch):
    opened = []
    monkeypatch.setattr(
        tooltip_mod.QDesktopServices,
        "openUrl",
        staticmethod(lambda u: opened.append(u.toString())),
    )
    flt.show_key("lde.radius", QRect(0, 0, 10, 10), QPoint(50, 50))
    flt.popover._link.linkActivated.emit(get_help("lde.radius").docs_url)
    assert opened == ["https://docs.optiland.org/gui_quickstart.html"]


def test_popover_stays_while_hovered_then_hides(qapp, flt, monkeypatch):
    flt.show_key("lde.radius", QRect(0, 0, 10, 10), QPoint(500, 500))
    pop = flt.popover
    monkeypatch.setattr(
        tooltip_mod.QCursor, "pos", staticmethod(lambda: pop.geometry().center())
    )
    pop._check_hover()
    assert pop.isVisible()
    monkeypatch.setattr(
        tooltip_mod.QCursor, "pos", staticmethod(lambda: QPoint(-900, -900))
    )
    pop._check_hover()
    assert not pop.isVisible()


# ------------------------------------------------------------- shortcuts


def test_sheet_lists_every_shortcut_and_filters(main_window, qapp):
    from PySide6.QtGui import QKeySequence

    rows = collect_shortcuts(main_window)
    names = {r.name for r in rows}
    shown_keys = {r.keys for r in rows}
    for action in main_window.action_manager.actions.values():
        if isinstance(action, QAction) and not action.shortcut().isEmpty():
            native = action.shortcut().toString(QKeySequence.SequenceFormat.NativeText)
            assert native in shown_keys
    for cmd in main_window.command_registry.all_commands():
        if cmd.shortcut:
            assert cmd.shortcut in shown_keys
    assert ("Command palette", "Ctrl+K") in {(r.name, r.keys) for r in rows}
    assert any(r.keys == "?" for r in rows)
    assert len(shown_keys) == len(rows)
    sheet = ShortcutSheet(rows, main_window)
    assert set(sheet.visible_names()) == names
    sheet.search.setText("save")
    shown = sheet.visible_names()
    assert shown and all("save" in n.lower() for n in shown)
    assert len(shown) < len(names)
    sheet.search.setText("zzzz-none")
    assert sheet.visible_names() == []
    sheet.deleteLater()


def test_help_menu_entry_opens_sheet(main_window, qapp):
    action = main_window.action_manager.get_action("shortcuts")
    assert action.isEnabled()
    action.trigger()
    assert main_window._shortcut_sheet.isVisible()
    main_window._shortcut_sheet.close()


def test_question_mark_opens_sheet_unless_typing(main_window, qapp, monkeypatch):
    from PySide6.QtGui import QKeyEvent

    from optiland_gui.help import shortcuts as sc

    flt = main_window._shortcut_key_filter
    opened = []
    monkeypatch.setattr(flt, "_opener", lambda: opened.append(1))
    monkeypatch.setattr(main_window, "isActiveWindow", lambda: True)

    def press(mods=Qt.KeyboardModifier.ShiftModifier):
        ev = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Question, mods, "?")
        return flt.eventFilter(main_window, ev)

    monkeypatch.setattr(sc, "_is_text_input", lambda w: True)
    assert press() is False and not opened
    monkeypatch.setattr(sc, "_is_text_input", lambda w: False)
    assert press() is True and opened == [1]
    assert slug("A b") == "a_b"


def test_panel_help_keys_attach_to_rewritten_system_properties(main_window):
    """Every PANEL_KEYS attribute exists on its editor and carries its key."""
    from PySide6.QtWidgets import QWidget

    from optiland_gui.help.keys import PANEL_KEYS

    found = {}
    for widget in main_window.findChildren(QWidget):
        found.setdefault(type(widget).__name__, widget)
    for cls, attrs in PANEL_KEYS.items():
        editor = found.get(cls)
        assert editor is not None, cls
        for attr, key in attrs.items():
            target = getattr(editor, attr, None)
            assert target is not None, f"{cls}.{attr} no longer exists"
            assert target.property("helpKey") == key, f"{cls}.{attr}"
