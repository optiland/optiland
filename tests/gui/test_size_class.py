"""Tests for adaptive size-class classification, preferences and per-class layouts."""

from __future__ import annotations

import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QObject, QRect, QSettings, Qt

from optiland_gui.services import preferences as prefs
from optiland_gui.services.preference_apply import PreferenceApplier
from optiland_gui.services.size_class import classify, resolve_size_class
from optiland_gui.settings_dialog import SettingsDialog
from tests.gui import test_workspace_layouts

workspace = test_workspace_layouts.workspace


@pytest.mark.parametrize(
    ("width", "height", "expected"),
    [
        (1280, 720, "compact"),
        (1366, 768, "compact"),
        (1439, 900, "compact"),
        (1920, 859, "compact"),
        (1440, 860, "regular"),
        (1920, 1080, "regular"),
        (2399, 1440, "regular"),
        (2400, 860, "wide"),
        (2560, 1440, "wide"),
    ],
)
def test_classify_thresholds(width, height, expected):
    assert classify(QRect(0, 0, width, height)) == expected


def test_resolve_size_class_auto_and_override():
    compact_rect = QRect(0, 0, 1366, 768)
    wide_rect = QRect(0, 0, 2560, 1440)
    assert resolve_size_class("auto", compact_rect) == "compact"
    assert resolve_size_class("auto", wide_rect) == "wide"
    assert resolve_size_class("regular", compact_rect) == "regular"
    assert resolve_size_class("compact", wide_rect) == "compact"
    assert resolve_size_class("wide", compact_rect) == "wide"
    assert resolve_size_class(None, compact_rect) == "compact"


def test_size_class_pref_is_enabled_and_applies_live(tmp_path, qapp):
    assert prefs.SIZE_CLASS.unavailable_reason is None
    settings = QSettings(str(tmp_path / "prefs.ini"), QSettings.Format.IniFormat)
    service = prefs.Preferences(settings)
    previous = prefs._instance
    prefs.set_preferences(service)
    try:
        dialog = SettingsDialog(service)
        combo = dialog.control("layout/size_class")
        assert combo.isEnabled()
        dialog.deleteLater()

        calls: list[str] = []

        class _DummyWindow(QObject):
            def reapply_size_class(self) -> None:
                calls.append(service.get("layout/size_class"))

        window = _DummyWindow()
        applier = PreferenceApplier(window, service)  # type: ignore[arg-type]
        service.set("layout/size_class", "compact")
        service.set("layout/size_class", "wide")
        assert calls == ["compact", "wide"]
        applier.deleteLater()
        window.deleteLater()
    finally:
        prefs.set_preferences(previous)
        # Destroy the objects now, not during a later test's teardown.
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def test_panel_manager_specs_adapt_per_size_class(qapp, workspace):
    manager = workspace.panel_manager
    compact_design = manager.spec_for("design", "compact")
    wide_design = manager.spec_for("design", "wide")
    # Compact stacks viewer above lens in the left column; wide uses 3 columns.
    assert compact_design.layout.children[0][1].orientation == "v"
    assert [
        manager._leaf(child)
        for _, child in compact_design.layout.children[0][1].children
    ] == ["viewer", "lens"]
    assert len(wide_design.layout.children) == 3

    wide_analysis = manager.spec_for("analysis", "wide")
    assert len(wide_analysis.layout.children) == 3
    assert "properties" in manager._keys(wide_analysis.layout)


def test_auto_layout_saves_and_restores_per_size_class(qapp, workspace):
    manager = workspace.panel_manager
    manager.set_size_class("regular")
    manager.activate_workspace("design", use_saved=False)
    qapp.processEvents()

    # Simulate user tweaking a dock width in regular class.
    workspace.resizeDocks([manager.lens_editor_dock], [720], Qt.Orientation.Horizontal)
    qapp.processEvents()
    manager.save_current_auto_layout()
    assert workspace.settings.contains("layouts/auto/design/regular/state")
    assert not workspace.settings.contains("layouts/auto/design/compact/state")

    # Switching to compact uses compact default without overwriting regular.
    manager.set_size_class("compact")
    qapp.processEvents()
    assert manager.size_class == "compact"
    assert manager.viewer_dock.y() < manager.lens_editor_dock.y()

    # Switching back to regular restores the saved regular layout.
    manager.set_size_class("regular")
    qapp.processEvents()
    assert manager.size_class == "regular"

    # Clearing all saved auto layouts removes both classes.
    manager.clear_saved_auto_layouts()
    assert not workspace.settings.contains("layouts/auto/design/regular/state")
