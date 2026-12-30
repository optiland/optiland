"""The window buttons stand at the left end on macOS, at the right elsewhere."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from PySide6.QtCore import QCoreApplication, QEvent, Qt
from PySide6.QtGui import QFont, QFontDatabase
from PySide6.QtTest import QSignalSpy, QTest
from PySide6.QtWidgets import QMenuBar, QWidget

from optiland_gui.theme import render_mode_qss
from optiland_gui.widgets import custom_title_bar

ELSEWHERE = [
    "mark",
    "menus",
    "open",
    "save",
    "title",
    "gear",
    "minimize",
    "maximize",
    "close",
]
MACOS = [
    "close",
    "minimize",
    "maximize",
    "mark",
    "menus",
    "open",
    "save",
    "title",
    "gear",
]
ORDERS = [("win32", ELSEWHERE), ("linux", ELSEWHERE), ("darwin", MACOS)]
WINDOW_BUTTONS = ("close", "minimize", "maximize")


@pytest.fixture
def make_bar(qapp, monkeypatch):
    """Return a factory for a shown title bar that believes in a platform."""
    font = Path("C:/Windows/Fonts/segoeui.ttf")
    if not QFontDatabase.families() and font.exists():
        assert QFontDatabase.addApplicationFont(str(font)) >= 0
        qapp.setFont(QFont("Segoe UI", 9))
    bars = []

    def make(platform):
        menus = QMenuBar()
        menus.addMenu("File")
        with monkeypatch.context() as patch:
            patch.setattr(custom_title_bar, "sys", SimpleNamespace(platform=platform))
            bar = custom_title_bar.CustomTitleBar(menus)
        # A real Mac then shows the menus in the bar, as other systems do. Called
        # before the bar takes the menu bar in, it stays hidden there.
        menus.setNativeMenuBar(False)
        bar.setStyleSheet(render_mode_qss("dark"))
        bar.resize(1000, bar.height())
        bar.show()
        qapp.processEvents()
        assert bar.width() == 1000
        bars.append(bar)
        return bar

    yield make
    for bar in bars:
        bar.close()
        bar.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def names_of(bar):
    return {
        bar.title_label: "mark",
        bar.main_menu_bar: "menus",
        bar.open_button: "open",
        bar.save_button: "save",
        bar.project_label: "title",
        bar.settings_button: "gear",
        bar.minimize_button: "minimize",
        bar.maximize_button: "maximize",
        bar.close_button: "close",
    }


def left_to_right(bar):
    children = bar.findChildren(QWidget, options=Qt.FindDirectChildrenOnly)
    return sorted(
        (child for child in children if child.isVisible()),
        key=lambda child: child.geometry().left(),
    )


@pytest.mark.parametrize(("platform", "order"), ORDERS)
def test_widgets_stand_in_the_order_of_the_platform(make_bar, platform, order):
    bar = make_bar(platform)
    names = names_of(bar)
    widgets = left_to_right(bar)
    assert [names[widget] for widget in widgets] == order
    for a, b in zip(widgets, widgets[1:], strict=False):
        assert a.geometry().right() < b.geometry().left()
    assert widgets[0].geometry().left() == 12
    assert bar.width() - 1 - widgets[-1].geometry().right() == 5

    gaps = {
        (names[a], names[b]): b.geometry().left() - a.geometry().right() - 1
        for a, b in zip(widgets, widgets[1:], strict=False)
    }
    between = [gap for pair, gap in gaps.items() if set(pair) <= set(WINDOW_BUTTONS)]
    assert between == [4, 4]
    neighbour = ("maximize", "mark") if platform == "darwin" else ("gear", "minimize")
    # The spacer of 12 px and the spacing of the layout.
    assert gaps[neighbour] == 16


@pytest.mark.parametrize(("platform", "order"), ORDERS)
def test_tab_goes_through_the_window_buttons_left_to_right(make_bar, platform, order):
    bar = make_bar(platform)
    names = names_of(bar)
    visited = []
    widget = bar.nextInFocusChain()
    while widget != bar:
        if names.get(widget) in WINDOW_BUTTONS:
            visited.append(names[widget])
        widget = widget.nextInFocusChain()
    assert visited == [name for name in order if name in WINDOW_BUTTONS]


@pytest.mark.parametrize("platform", ["win32", "darwin"])
def test_title_is_centred_and_stays_between_the_buttons(make_bar, platform):
    bar = make_bar(platform)
    title = bar.project_label
    bar.set_project_name("lens.json")
    assert abs(title.geometry().center().x() - bar.width() / 2) <= 2
    bar.set_project_name("a long name of a lens file " * 20)
    assert title.fontMetrics().horizontalAdvance(title.text()) > bar.width()
    assert title.geometry().left() >= bar.save_button.geometry().right() + 16
    assert bar.settings_button.geometry().left() - title.geometry().right() >= 16


def test_macos_buttons_do_what_their_tooltips_say(make_bar):
    bar = make_bar("darwin")
    signals = {
        "Close": bar.close_requested,
        "Minimize": bar.minimize_requested,
        "Maximize": bar.maximize_restore_requested,
    }
    buttons = left_to_right(bar)[:3]
    assert [button.toolTip() for button in buttons] == list(signals)
    spies = {name: QSignalSpy(signal) for name, signal in signals.items()}
    expected = dict.fromkeys(signals, 0)
    for name, button in zip(signals, buttons, strict=True):
        place = button.geometry().center()
        target = bar.childAt(place)
        assert target is not None
        QTest.mouseClick(target, Qt.MouseButton.LeftButton)
        expected[name] = 1
        assert {key: spy.count() for key, spy in spies.items()} == expected
