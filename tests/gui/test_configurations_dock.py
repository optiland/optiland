"""Configurations in the main window: workspace, commands and viewer header."""

from __future__ import annotations

import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QSettings

from optiland_gui.main_window import MainWindow
from optiland_gui.widgets.configuration_strip import ConfigurationStrip
from tests.gui.test_calculation_jobs import wait_for


@pytest.fixture(scope="module")
def window(qapp, tmp_path_factory):
    window = MainWindow()
    # Layouts that the tests save must not reach the settings of the user.
    path = tmp_path_factory.mktemp("settings") / "gui.ini"
    window.settings = QSettings(str(path), QSettings.Format.IniFormat)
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
