"""Window chrome: menus, gallery names, context bar, layouts, splash, title bar."""

from __future__ import annotations

import inspect
import re

import pytest
from PySide6.QtCore import QByteArray, QCoreApplication, QEvent, QSettings, Qt
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import QMenuBar, QToolBar, QToolButton

import optiland.samples
from optiland.optic import Optic
from optiland_gui.layout_store import LayoutStore, clean_layout_name
from optiland_gui.main_window import GALLERY_NAME_OVERRIDES, MainWindow, _display_name
from optiland_gui.theme.engine import current_theme
from optiland_gui.widgets.context_bar import CONTEXT_LAYOUTS, PRIMARY, SEPARATOR
from optiland_gui.widgets.custom_title_bar import CustomTitleBar
from optiland_gui.widgets.layout_popover import LayoutPopover
from optiland_gui.widgets.splash import SHOW_AFTER_MS, STAGES, StartupSplash


def _sample_classes() -> list[type]:
    return [
        cls
        for _, cls in inspect.getmembers(optiland.samples, inspect.isclass)
        if issubclass(cls, Optic) and cls is not Optic
    ]


@pytest.fixture(scope="module")
def main_window(qapp, tmp_path_factory):
    """One real window shared by the tests in this module."""
    from optiland_gui.services import preferences as prefs
    from optiland_gui.services import recent_files as recents

    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("OPTILAND_GUI_NO_WEBENGINE", "1")
        settings_path = tmp_path_factory.mktemp("chrome") / "settings.ini"
        QSettings.setDefaultFormat(QSettings.Format.IniFormat)
        QSettings.setPath(
            QSettings.Format.IniFormat,
            QSettings.Scope.UserScope,
            str(settings_path.parent),
        )
        isolated_settings = QSettings(str(settings_path), QSettings.Format.IniFormat)
        prev_prefs = prefs._instance
        prev_recents = recents._instance
        prefs.set_preferences(prefs.Preferences(isolated_settings))
        recents.set_recent_files(recents.RecentFiles(isolated_settings))
        window = MainWindow()
        window.settings = isolated_settings
        window.layouts._store = None
        window.show()
        qapp.processEvents()
        yield window
        _KEEP.clear()
        window.panel_manager.python_terminal.shutdown_kernel()
        window.connector.calculation_jobs.shutdown()
        tolerancing = getattr(window.connector, "tolerancing_lane", None)
        if tolerancing is not None:
            tolerancing.shutdown()
        window._calculation_shutdown_complete = True
        window.close()
        window.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        prefs.set_preferences(prev_prefs)
        recents.set_recent_files(prev_recents)


# ----------------------------------------------------------------- gallery


@pytest.mark.parametrize("cls", _sample_classes(), ids=lambda c: c.__name__)
def test_gallery_names_have_no_run_together_words(cls):
    name = _display_name(cls)
    assert name and not re.search(r"[a-z][A-Z]", name), name
    if cls.__name__ in GALLERY_NAME_OVERRIDES:
        assert name == GALLERY_NAME_OVERRIDES[cls.__name__]


def test_gallery_names_split_camel_case_and_digits():
    def named(label: str) -> str:
        return _display_name(type(label, (), {}))

    assert named("CookeTriplet") == "Cooke triplet"
    assert named("DoubleGauss") == "Double Gauss"
    assert named("UVProjectionLens") == "UV projection lens"
    assert named("Microscope20x") == "Microscope 20x"
    assert named("TelescopeObjective48Inch") == "Telescope objective 48 inch"


# ------------------------------------------------------------------- menus


_KEEP: list = []


def menu_of(action: QAction):
    """Return ``action.menu()``, keeping the wrapper alive.

    PySide deletes the C++ menu when a wrapper that ``QAction.menu()`` created
    is garbage collected, which would take the window's real menus with it.
    """
    menu = action.menu()
    _KEEP.append(menu)
    return menu


def _menus(window) -> dict[str, QAction]:
    """Top-level menu actions by title (call ``.menu()`` on the one you need)."""
    bar = window._actual_menu_bar_instance
    actions = bar.actions()
    _KEEP.extend(actions)  # see menu_of: wrappers must outlive the test
    return {a.text().replace("&", ""): a for a in actions}


def test_menus_are_filled_and_gallery_moved_under_file(main_window):
    menus = _menus(main_window)
    assert list(menus) == ["File", "Edit", "View", "Run", "Help"]
    for title, entry in menus.items():
        assert [a for a in menu_of(entry).actions() if not a.isSeparator()], title
    file_items = {
        a.text().replace("&", ""): a for a in menu_of(menus["File"]).actions()
    }
    sample = menu_of(file_items["Open sample"])
    assert sample is not None and sample.actions()
    categories = [a for a in sample.actions() if a.menu() is not None]
    _KEEP.extend(a.menu() for a in categories)
    assert categories and all(a.menu().actions() for a in categories)
    assert not file_items["Open recent"].isEnabled()
    help_items = [a.text().replace("&", "") for a in menu_of(menus["Help"]).actions()]
    assert help_items == [
        "Documentation",
        "Keyboard shortcuts",
        "Report an issue",
        "",
        "GitHub repository",
        "About Optiland",
    ]
    shortcuts = main_window.action_manager.get_action("shortcuts")
    assert shortcuts.isEnabled()  # opens the cheat sheet (WP2.3)


def test_run_menu_shortcuts_exist_and_do_not_clash(main_window):
    run = main_window.action_manager
    expected = {
        "run_analysis": "F5",
        "run_optimize": "F6",
        "run_tolerancing": "F7",
        "stop_all": "Shift+F5",
    }
    for key, sequence in expected.items():
        assert run.get_action(key).shortcut() == QKeySequence(sequence)
    seen: dict[str, str] = {}
    for key, action in run.actions.items():
        if not isinstance(action, QAction):
            continue
        for shortcut in action.shortcuts():
            text = shortcut.toString()
            assert text not in seen, (text, key, seen.get(text))
            seen[text] = key


def test_quick_actions_toolbar_is_gone(main_window):
    names = {bar.objectName() for bar in main_window.findChildren(QToolBar)}
    assert "QuickActionsToolbar" not in names
    assert {"CustomTitleBarToolbar", "ContextBar"} <= names
    assert not hasattr(main_window, "quick_actions_toolbar")


# -------------------------------------------------------------- context bar


@pytest.mark.parametrize("workspace", sorted(CONTEXT_LAYOUTS))
def test_context_bar_swaps_per_workspace(main_window, workspace, qapp):
    manager = main_window.panel_manager
    manager.activate_workspace(workspace)
    qapp.processEvents()
    bar = main_window.context_bar
    assert bar.workspace == workspace
    manager_actions = main_window.action_manager
    wanted = [
        manager_actions.get_action(item.action)
        for item in CONTEXT_LAYOUTS[workspace]
        if item.action != SEPARATOR
    ]
    shown = bar.content_actions()
    assert shown == wanted
    primaries = [
        bar.widgetForAction(a)
        for a in shown
        if isinstance(bar.widgetForAction(a), QToolButton)
        and bar.widgetForAction(a).property("variant") == "primary"
    ]
    expected_primary = sum(1 for i in CONTEXT_LAYOUTS[workspace] if i.role == PRIMARY)
    assert len(primaries) == expected_primary <= 1


def test_context_bar_contents_differ_between_workspaces(main_window, qapp):
    manager = main_window.panel_manager
    manager.activate_workspace("design")
    design = [a.text() for a in main_window.context_bar.content_actions()]
    manager.activate_workspace("optimization")
    optimization = [a.text() for a in main_window.context_bar.content_actions()]
    assert design != optimization
    assert "Add surface" in design and "Run" in optimization


def test_stop_is_neutral_idle_and_danger_while_running(main_window, qapp):
    main_window.panel_manager.activate_workspace("optimization")
    panel = main_window.panel_manager.optimization_panel
    bar = main_window.context_bar
    stop = panel.stop_action
    button = bar.widgetForAction(stop)
    panel.stop_action.setEnabled(False)
    assert button.property("variant") != "danger" and not stop.isEnabled()
    stop.setEnabled(True)
    qapp.processEvents()
    assert button.property("variant") == "danger"
    stop.setEnabled(False)
    assert button.property("variant") == "secondary"


def test_every_registered_action_glyph_resolves(main_window):
    from optiland_gui.theme.icons import icon

    glyphs = main_window.action_manager._glyphs
    assert glyphs
    for key, glyph in glyphs.items():
        assert not icon(glyph).isNull(), (key, glyph)
        assert not main_window.action_manager.get_action(key).icon().isNull(), key


def test_in_panel_buttons_are_replaced_by_actions(main_window):
    manager = main_window.panel_manager
    for attribute in ("btnAddSurface", "btnRemoveSurface"):
        assert not hasattr(manager.lens_editor, attribute)
    for attribute in ("btnRun", "btnStop"):
        assert not hasattr(manager.optimization_panel, attribute)
    am = main_window.action_manager
    assert am.get_action("surface_add") is manager.lens_editor.add_surface_action
    assert am.get_action("optimization_stop") is manager.optimization_panel.stop_action


# --------------------------------------------------------- layouts and store


def test_legacy_slots_are_migrated_once_into_named_layouts(tmp_path):
    settings = QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat)
    geometry, state, terminal = QByteArray(b"g1"), QByteArray(b"s1"), QByteArray(b"t1")
    settings.setValue("Layouts/Config1Geometry", geometry)
    settings.setValue("Layouts/Config1State", state)
    settings.setValue("Layouts/Config1TerminalState", terminal)
    settings.setValue("Layouts/Config1Name", "Review")
    settings.setValue("Layouts/Config2Geometry", QByteArray(b"g2"))
    settings.setValue("Layouts/Config2State", QByteArray(b"s2"))
    settings.setValue("Layouts/Config2Version", 3)
    store = LayoutStore(settings)
    assert store.migrate_legacy_slots(3) == ["Review", "Workspace 2"]
    assert store.names() == ["Review", "Workspace 2"]
    first = store.read("Review")
    assert first.geometry == geometry and first.state == state
    assert first.terminal_state == terminal and first.version == 3
    assert store.read("Workspace 2").version == 3
    # Legacy keys stay; running again changes nothing (even if one is deleted).
    assert settings.contains("Layouts/Config1Geometry")
    store.delete("Workspace 2")
    assert store.migrate_legacy_slots(3) == []
    assert store.names() == ["Review"]


def test_store_round_trip_rename_delete_and_unsafe_names(tmp_path):
    settings = QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat)
    store = LayoutStore(settings)
    assert clean_layout_name("  a/b\\c ") == "a-b-c"
    store.write("One", QByteArray(b"g"), QByteArray(b"s"), None, 3)
    assert store.exists("One") and store.read("One").terminal_state is None
    assert store.rename("One", "Two") and store.names() == ["Two"]
    store.write("Zed", QByteArray(b"g"), QByteArray(b"s"), QByteArray(b"t"), 3)
    assert not store.rename("Two", "Zed")
    store.delete("Zed")
    assert store.names() == ["Two"] and store.read("Zed") is None


def test_named_layouts_save_restore_rename_delete(main_window, monkeypatch, qapp):
    main_window.toast_manager = None
    assert main_window.save_named_layout("  Review / A ")
    assert "Review - A" in main_window.named_layout_names()
    assert main_window.load_named_layout("Review - A")
    assert not main_window.load_named_layout("Missing")
    assert main_window.rename_named_layout("Review - A", "Optics review")
    assert main_window.named_layout_names().count("Optics review") == 1
    popover = main_window.layout_popover
    popover.rebuild()
    assert "Optics review" in popover.layout_rows
    assert set(popover.command_buttons) == {"reset", "dock_all", "save_as"}
    monkeypatch.setattr(
        "optiland_gui.layout_controller.QInputDialog.getText",
        lambda *a, **k: ("Second", True),
    )
    main_window.prompt_save_named_layout()
    assert {"Optics review", "Second"} <= set(main_window.named_layout_names())
    main_window.delete_named_layout("Optics review")
    main_window.delete_named_layout("Second")
    assert "Optics review" not in main_window.named_layout_names()


def test_palette_layout_ids_map_to_migrated_workspace_names(main_window):
    am = main_window.action_manager
    main_window.toast_manager = None
    name = main_window.layouts.slot_name(1)
    main_window.save_named_layout(name)
    assert am.get_action("load_layout_1").isEnabled()
    assert main_window.layouts.load_layout_slot(1)
    main_window.delete_named_layout(name)
    assert not am.get_action("load_layout_1").isEnabled()


def test_layout_popover_commands_call_the_host(qapp):
    calls: list[str] = []

    class Host:
        def reset_workspace_action(self):
            calls.append("reset")

        def reset_windows_action(self):
            calls.append("dock")

        def prompt_save_named_layout(self):
            calls.append("save")

        def named_layout_names(self):
            return ["B", "A"]

        def load_named_layout(self, name):
            calls.append(f"load {name}")
            return True

        def prompt_rename_named_layout(self, name):
            calls.append(f"rename {name}")

        def delete_named_layout(self, name):
            calls.append(f"delete {name}")

    popover = LayoutPopover(Host())
    for key in ("reset", "dock_all", "save_as"):
        popover.command_buttons[key].click()
    popover.layout_rows["A"].click()
    popover.findChildren(QToolButton, "layout-rename")[0].click()
    popover.findChildren(QToolButton, "layout-delete")[0].click()
    assert calls == ["reset", "dock", "save", "load A", "rename B", "delete B"]
    popover.deleteLater()


# ------------------------------------------------------------------ splash


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def test_splash_not_shown_when_startup_is_fast(qapp):
    clock = FakeClock()
    splash = StartupSplash(clock=clock, pump=lambda: None)
    for index, stage in enumerate(STAGES):
        clock.now = 0.05 * (index + 1)  # all stages finish within 400 ms
        splash.report(stage, (index + 1) / len(STAGES))
    splash.finish()
    assert splash.card is None and not splash.visible


def test_splash_appears_when_startup_is_slow_and_fades_out(qapp):
    clock = FakeClock()
    splash = StartupSplash(clock=clock, pump=lambda: None, version="9.9.9")
    splash.report(STAGES[0], 0.1)
    assert splash.card is None
    clock.now = SHOW_AFTER_MS / 1000 + 0.1
    splash.report(STAGES[1], 0.5)
    card = splash.card
    assert card is not None and card.isVisible()
    assert card.stage == STAGES[1] and card.fraction == 0.5
    assert (card.width(), card.height()) == (640, 360)
    assert not card.windowFlags() & Qt.WindowType.WindowStaysOnTopHint
    assert not card.grab().isNull()
    splash.finish()
    qapp.processEvents()
    assert splash._animation is not None  # motion is on: it fades
    splash._animation.stop()
    card.close()


def test_splash_closes_at_once_with_reduced_motion(qapp):
    engine = current_theme()
    was = engine.reduce_motion
    engine.set_reduce_motion(True)
    try:
        clock = FakeClock()
        splash = StartupSplash(clock=clock, pump=lambda: None)
        clock.now = 1.0
        splash.report(STAGES[3], 0.9)
        assert splash.visible
        splash.finish()
        assert not splash.visible and splash._animation is None
    finally:
        engine.set_reduce_motion(was)


# --------------------------------------------------------------- title bar


def test_title_bar_has_file_buttons_and_no_link_buttons(qapp):
    bar = CustomTitleBar(QMenuBar())
    bar.resize(1000, 40)
    bar.show()
    open_action = QAction("Open", bar)
    open_action.setShortcut(QKeySequence("Ctrl+O"))
    save_action = QAction("Save", bar)
    save_action.setShortcut(QKeySequence("Ctrl+S"))
    bar.set_file_actions(open_action, save_action)
    assert not hasattr(bar, "github_button") and not hasattr(bar, "help_button")
    assert "Ctrl+O" in bar.open_button.toolTip()
    assert "Ctrl+S" in bar.save_button.toolTip()
    assert not bar.open_button.icon().isNull() and not bar.save_button.icon().isNull()
    bar.set_project_name("lens.json")
    qapp.processEvents()
    center = bar.project_label.geometry().center().x()
    assert abs(center - bar.width() / 2) <= 2
    assert bar.project_label.text() == "lens.json"
    bar.close()
    bar.deleteLater()
