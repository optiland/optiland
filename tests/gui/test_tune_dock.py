"""Live Tune in the main window: its dock, its command and saved layouts."""

from __future__ import annotations

import pytest
from PySide6.QtCore import QCoreApplication, QEvent, Qt
from PySide6.QtWidgets import QDockWidget, QMainWindow, QTabBar

from optiland_gui.dock_adoption import show_tab_bars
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


def _two_docks(window):
    """Tab two docks together and return them."""
    docks = []
    for title in ("System Properties", "Live Tune"):
        dock = QDockWidget(title, window)
        window.addDockWidget(Qt.LeftDockWidgetArea, dock)
        docks.append(dock)
    window.tabifyDockWidget(*docks)
    return docks


def _leftover_bar(window):
    """Return a hidden tab bar like the one Qt keeps after a rearrangement."""
    bar = QTabBar(window)
    bar.addTab("System Properties")
    bar.addTab("Live Tune")
    bar.hide()
    return bar


def test_only_the_newest_bar_of_a_tab_group_is_shown(qapp):
    """Showing the bar that a restored layout left behind crashes Qt."""
    window = QMainWindow()
    window.show()
    _two_docks(window)
    qapp.processEvents()
    bars = [_leftover_bar(window) for _ in range(2)]
    try:
        show_tab_bars(window)
        assert [bar.isHidden() for bar in bars] == [True, False]
    finally:
        window.close()
        window.deleteLater()


def test_the_bar_of_a_group_that_is_gone_stays_hidden(qapp):
    """A workspace that parks one dock of a pair leaves their bar behind."""
    window = QMainWindow()
    window.show()
    _, parked = _two_docks(window)
    qapp.processEvents()
    parked.hide()
    qapp.processEvents()
    bar = _leftover_bar(window)
    try:
        show_tab_bars(window)
        assert bar.isHidden()
    finally:
        window.close()
        window.deleteLater()
