"""The main window fits laptop screens in every workspace."""

from __future__ import annotations

import time

import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QRect, QSize
from PySide6.QtWidgets import QDockWidget

from optiland_gui.main_window import MainWindow, _fit_rect

#: The smallest window every workspace must accept.
MINIMUM_FIT = QSize(1024, 640)
#: Common laptop resolutions the window is resized to.
LAPTOP_SIZES = [(1280, 720), (1366, 768)]


@pytest.fixture(scope="module")
def window(qapp):
    window = MainWindow()
    window.show()
    qapp.processEvents()
    yield window
    window.panel_manager.python_terminal.shutdown_kernel()
    window.connector.calculation_jobs.shutdown()
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and window.connector.calculation_jobs._process:
        qapp.processEvents()
    window._calculation_shutdown_complete = True
    window.close()
    window.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def docked_visible_docks(window):
    return [
        dock
        for dock in window.findChildren(QDockWidget)
        if dock.isVisible() and not dock.isFloating() and dock.parent() is window
    ]


@pytest.mark.parametrize("size", LAPTOP_SIZES, ids=lambda s: f"{s[0]}x{s[1]}")
def test_every_workspace_fits_a_laptop_screen(qapp, window, size):
    manager = window.panel_manager
    assert manager.workspaces, "no workspaces registered"
    for name in manager.workspaces:
        manager.activate_workspace(name)
        window.resize(*size)
        qapp.processEvents()
        hint = window.minimumSizeHint()
        assert hint.width() <= MINIMUM_FIT.width(), (name, hint)
        assert hint.height() <= MINIMUM_FIT.height(), (name, hint)
        assert window.size() == QSize(*size), name
        docks = docked_visible_docks(window)
        assert docks, name
        for dock in docks:
            area = QRect(dock.mapTo(window, dock.rect().topLeft()), dock.size())
            assert window.rect().contains(area), (name, dock.objectName())
            title = dock.titleBarWidget()
            title_height = title.height() if title is not None else 0
            row = dock.fontMetrics().lineSpacing()
            assert dock.height() >= title_height + row, (name, dock.objectName())


def test_window_shrinks_to_the_minimum_fit_size(qapp, window):
    for name in window.panel_manager.workspaces:
        window.panel_manager.activate_workspace(name)
        window.resize(MINIMUM_FIT)
        qapp.processEvents()
        assert window.size() == MINIMUM_FIT, name


def test_tall_panels_scroll_instead_of_growing_the_window(window):
    manager = window.panel_manager
    for dock in (
        manager.system_properties_dock,
        manager.optimization_dock,
        manager.analysis_dock,
    ):
        assert dock.widget().objectName() == "DockScrollArea"
        assert dock.widget().widgetResizable()


def test_restored_geometry_is_clamped_to_the_screen(qapp, window):
    window.panel_manager.activate_workspace("design")
    available = window.screen().availableGeometry()
    window.setGeometry(available.x() - 50, available.y() - 50, 4000, 3000)
    qapp.processEvents()
    window._fit_to_screen()
    qapp.processEvents()
    minimum = window.minimumSizeHint()
    assert window.width() == max(minimum.width(), available.width())
    assert window.height() == max(minimum.height(), available.height())
    assert window.x() >= available.x()
    assert window.y() >= available.y()


@pytest.mark.parametrize(
    ("rectangle", "expected"),
    [
        # Already inside: unchanged.
        (QRect(100, 20, 1100, 700), QRect(100, 20, 1100, 700)),
        # Too tall and too wide: shrunk to the available area.
        (QRect(0, 0, 2500, 1600), QRect(0, 0, 1366, 728)),
        # Off the bottom-right edge: moved back inside.
        (QRect(1000, 600, 1200, 700), QRect(166, 28, 1200, 700)),
        # Off the top-left edge: moved back inside.
        (QRect(-300, -200, 1100, 700), QRect(0, 0, 1100, 700)),
    ],
)
def test_fit_rect(rectangle, expected):
    available = QRect(0, 0, 1366, 728)
    assert _fit_rect(rectangle, available, QSize(940, 624)) == expected


def test_fit_rect_keeps_the_minimum_size():
    available = QRect(0, 0, 800, 600)
    fitted = _fit_rect(QRect(0, 0, 1200, 900), available, QSize(940, 624))
    assert fitted == QRect(0, 0, 940, 624)
