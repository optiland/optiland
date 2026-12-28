"""Docks: scrollable content, old saved layouts, and tab bars that Qt hides."""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDockWidget, QFrame, QScrollArea, QTabBar

if TYPE_CHECKING:
    from PySide6.QtCore import QByteArray
    from PySide6.QtWidgets import QMainWindow, QWidget


#: Object name of the scroll area that wraps tall or wide dock content, so a
#: dock can shrink below its panel's minimum size on small screens.
DOCK_SCROLL_NAME = "DockScrollArea"


#: Docks that saved layouts may not know, the dock to put each one behind, and
#: whether it stays hidden there.
NEWER_DOCKS = {
    "requirements": ("dash", False),
    "tune": ("properties", False),
    "configurations": ("lens", True),
}


def scroll_wrapped(widget: QWidget) -> QScrollArea:
    """Return a frameless scroll area that resizes ``widget`` to fill it.

    Args:
        widget: The panel to embed.

    Returns:
        The scroll area, named :data:`DOCK_SCROLL_NAME`.
    """
    scroll = QScrollArea()
    scroll.setObjectName(DOCK_SCROLL_NAME)
    scroll.setFrameShape(QFrame.Shape.NoFrame)
    scroll.setWidgetResizable(True)
    scroll.setWidget(widget)
    # setWidget turns the fill on; the panel keeps the dock background.
    widget.setAutoFillBackground(False)
    return scroll


def tab_if_unknown(
    window: QMainWindow,
    state: QByteArray | bytes | bytearray,
    dock: QDockWidget | None,
    partner: QDockWidget | None,
    hide: bool = False,
) -> None:
    """Tab a dock behind its partner if a restored state does not contain it.

    Qt leaves such a dock wherever it was, so that a panel added in an update
    would open on its own beside every saved layout.

    Args:
        window: The main window, after ``restoreState(state)``.
        state: The restored state.
        dock: The dock that may be missing from it.
        partner: The dock to share an area with; its visibility is copied.
            Nothing happens if the window does not have both.
        hide: Keep the new dock hidden even if the partner is visible.
    """
    if dock is None or partner is None:
        return
    # QMainWindow writes object names as UTF-16 in network byte order.
    if dock.objectName().encode("utf-16-be") in bytes(state):
        return
    hidden = partner.isHidden()
    window.tabifyDockWidget(partner, dock)
    dock.setHidden(hidden or hide)
    if not hidden:
        partner.raise_()


def _tab_groups(window: QMainWindow) -> set[frozenset[str]]:
    """Return the titles of every group of docks that are tabbed together now."""
    direct = Qt.FindChildOption.FindDirectChildrenOnly
    docks = window.findChildren(QDockWidget, options=direct)
    shown = [d for d in docks if not d.isHidden() and not d.isFloating()]
    groups = set()
    for dock in shown:
        tabbed = [dock, *window.tabifiedDockWidgets(dock)]
        groups.add(frozenset(d.windowTitle() for d in tabbed if d in shown))
    return {group for group in groups if len(group) > 1}


def show_tab_bars(window: QMainWindow) -> None:
    """Show the tab bar of every tab group.

    Qt leaves a new tab bar hidden until the window is resized if its group is
    built while other docks are removed. The tabs behind could not be reached.

    Args:
        window: The main window, after its docks are arranged.
    """
    direct = Qt.FindChildOption.FindDirectChildrenOnly
    groups = _tab_groups(window)
    newest = {}
    for bar in window.findChildren(QTabBar, options=direct):
        titles = frozenset(bar.tabText(i) for i in range(bar.count()))
        if titles in groups:
            newest[titles] = bar
    # Qt keeps the bars it no longer uses, hidden and with their old tabs, and
    # showing one crashes. That is a bar of a group that is gone, or an older
    # bar of a group that a restored layout rebuilt.
    for bar in newest.values():
        if bar.isHidden():
            bar.show()
