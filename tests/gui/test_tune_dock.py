"""Live Tune in the main window: its dock, its command and saved layouts."""

from __future__ import annotations

import pytest
from PySide6.QtCore import QCoreApplication, QEvent

from optiland_gui.main_window import MainWindow
from optiland_gui.panel_manager import DEFAULT_WORKSPACE_VARIANTS, DEFAULT_WORKSPACES
from optiland_gui.tune_dock import show_live_tune
from tests.gui.test_calculation_jobs import wait_for


@pytest.fixture(scope="module")
def window(qapp):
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


def test_live_tune_is_in_every_design_layout():
    specs = [DEFAULT_WORKSPACES["design"]]
    specs += DEFAULT_WORKSPACE_VARIANTS["design"].values()
    assert len(specs) > 1
    for spec in specs:
        assert "'tune'" in repr(spec.layout)


def test_the_command_brings_the_panel_to_the_front(qapp, window):
    manager = window.panel_manager
    manager.activate_workspace("dash")
    show_live_tune(manager)
    qapp.processEvents()
    dock = manager.dock_registry()["tune"]
    assert manager.current_workspace == "design"
    assert dock in window.tabifiedDockWidgets(manager.dock_registry()["properties"])
    assert not dock.visibleRegion().isEmpty()
    assert manager.tune_panel.service._active
    manager.dock_registry()["properties"].raise_()
    qapp.processEvents()
    assert not manager.tune_panel.service._active


def test_an_older_saved_layout_gets_the_new_tab(qapp, window):
    manager = window.panel_manager
    manager.activate_workspace("design")
    dock = manager.dock_registry()["tune"]
    dock.setObjectName("AnotherDock")  # a layout saved before this dock existed
    state = window.saveState()
    dock.setObjectName("TuneDock")
    window.removeDockWidget(dock)
    window.restoreState(state)
    manager.adopt_new_docks(state)
    qapp.processEvents()
    assert dock in window.tabifiedDockWidgets(manager.dock_registry()["properties"])
