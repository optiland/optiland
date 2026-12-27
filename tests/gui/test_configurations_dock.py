"""Configurations in the main window: workspace, commands and viewer header."""

from __future__ import annotations

import sys

import pytest
from PySide6 import QtCore
from PySide6.QtCore import QCoreApplication, QEvent, QSettings, Qt

from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QAbstractButton,
    QAbstractItemView,
    QAbstractSpinBox,
    QComboBox,
    QLineEdit,
    QPlainTextEdit,
    QTabBar,
    QTextEdit,
)

from optiland_gui.main_window import MainWindow
from optiland_gui.widgets.configuration_strip import ConfigurationStrip
from tests.gui.test_calculation_jobs import wait_for


@pytest.fixture(scope="module")
def window(qapp, tmp_path_factory):
    # Nothing that the window saves may reach the settings of the user.
    path = str(tmp_path_factory.mktemp("settings") / "gui.ini")
    ini = QSettings.Format.IniFormat

    class Settings(QSettings):
        def __init__(self, *args):
            super().__init__(*(args if ini in args else (path, ini)))

    patch = pytest.MonkeyPatch()
    modules = [m for n, m in sys.modules.items() if n.startswith("optiland_gui")]
    for module in (QtCore, *modules):
        if getattr(module, "QSettings", None) is QSettings:
            patch.setattr(module, "QSettings", Settings)
    window = MainWindow()
    window.show()
    qapp.processEvents()
    yield window
    window.panel_manager.python_terminal.shutdown_kernel()
    jobs = window.connector.calculation_jobs
    jobs.shutdown()
    wait_for(qapp, lambda: jobs._process is None)
    window._calculation_shutdown_complete = True
    window.close()
    window.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    patch.undo()


@pytest.fixture()
def service(window):
    """The service with three configurations; one is left afterwards."""
    service = window.connector.configurations
    service.add()
    service.add()
    yield service
    while not service.configurations.is_single:
        service.remove(service.configurations.configurations[-1].id)


def _run(window, name):
    command = window.command_registry.find(name)
    command.callback()


@pytest.mark.parametrize("size", ["compact", "regular", "wide"])
def test_every_window_size_has_viewer_and_table(window, size):
    spec = window.panel_manager._workspace_variants["configurations"][size]
    layout = repr(spec.layout)
    assert spec.focus == "configurations"
    assert "'viewer'" in layout and "'configurations'" in layout


def test_results_are_computed_only_while_the_table_is_shown(qapp, window):
    manager = window.panel_manager
    evaluator = manager.configurations_panel.evaluator
    manager.activate_workspace("design")
    qapp.processEvents()
    assert not evaluator._active
    _run(window, "Configurations")
    qapp.processEvents()
    assert manager.current_workspace == "configurations"
    assert evaluator._active
    manager.dock_registry()["lens"].raise_()
    qapp.processEvents()
    assert not evaluator._active


def test_the_commands_switch_and_stay_quiet_without_configurations(
    qapp, window, service
):
    ids = [c.id for c in service.configurations.configurations]
    qapp.processEvents()
    for name, expected in (
        ("Next configuration", ids[1]),
        ("Next configuration", ids[2]),
        ("Next configuration", ids[0]),
        ("Previous configuration", ids[2]),
    ):
        _run(window, name)
        qapp.processEvents()
        assert service.configurations.active_id == expected


def test_the_strip_is_in_the_viewer_header_only_with_configurations(
    qapp, window, service
):
    manager = window.panel_manager
    strip = manager.viewer_dock.titleBarWidget().findChild(ConfigurationStrip)
    assert strip.count() == 3 and not strip.isHidden()
    for item in service.configurations.configurations[1:]:
        service.remove(item.id)
    assert strip.isHidden()
    qapp.processEvents()
    commands = manager.configurations_panel.commands
    assert [n for n, c in commands.items() if c.isEnabled()] == ["configuration_add"]


def test_an_older_saved_layout_keeps_the_table_hidden(qapp, window):
    manager = window.panel_manager
    manager.activate_workspace("design")
    dock = manager.dock_registry()["configurations"]
    name = dock.objectName()
    dock.setObjectName("AnotherDock")  # a layout saved before this dock existed
    state = window.saveState()
    dock.setObjectName(name)
    window.removeDockWidget(dock)
    dock.show()
    window.restoreState(state)
    manager.adopt_new_docks(state)
    qapp.processEvents()
    assert dock.isHidden()
    assert not manager.dock_registry()["lens"].isHidden()


def test_the_keys_switch_in_every_workspace(qapp, window, service):
    """No focused widget keeps the keys for itself."""
    ids = [c.id for c in service.configurations.configurations]
    kinds = (QTabBar, QAbstractItemView, QLineEdit, QAbstractSpinBox, QComboBox)
    kinds += (QPlainTextEdit, QTextEdit, QAbstractButton)
    refused, tried = [], set()
    for name in window.panel_manager.workspaces:
        window.panel_manager.activate_workspace(name)
        qapp.processEvents()
        # The first glass map makes Qt replace the native window, without focus.
        window.activateWindow()
        qapp.processEvents()
        for kind in kinds:
            widget = next(
                (
                    w
                    for w in window.findChildren(kind)
                    if w.isVisible() and w.isEnabled() and w.focusPolicy()
                ),
                None,
            )
            if widget is None:
                continue
            tried.add(kind)
            service.activate(ids[0])
            qapp.processEvents()
            seen = []
            for key in (Qt.Key.Key_PageDown, Qt.Key.Key_PageUp):
                widget.setFocus()
                QTest.keyClick(widget, key, Qt.KeyboardModifier.ControlModifier)
                qapp.processEvents()
                seen.append(service.configurations.active_id)
            if seen != [ids[1], ids[0]]:
                refused.append((name, kind.__name__, widget.objectName()))
    assert refused == []
    assert {QTabBar, QAbstractItemView, QLineEdit} <= tried
