"""Tab groups of docks: old saved layouts, and tab bars that Qt leaves hidden."""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QTabBar

if TYPE_CHECKING:
    from PySide6.QtCore import QByteArray
    from PySide6.QtWidgets import QDockWidget, QMainWindow


def tab_if_unknown(
    window: QMainWindow,
    state: QByteArray | bytes | bytearray,
    dock: QDockWidget | None,
    partner: QDockWidget | None,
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
    """
    if dock is None or partner is None:
        return
    # QMainWindow writes object names as UTF-16 in network byte order.
    if dock.objectName().encode("utf-16-be") in bytes(state):
        return
    hidden = partner.isHidden()
    window.tabifyDockWidget(partner, dock)
    dock.setHidden(hidden)
    if not hidden:
        partner.raise_()


def show_tab_bars(window: QMainWindow) -> None:
    """Show the tab bar of every tab group.

    Qt leaves a new tab bar hidden until the window is resized if its group is
    built while other docks are removed. The tabs behind could not be reached.

    Args:
        window: The main window, after its docks are arranged.
    """
    direct = Qt.FindChildOption.FindDirectChildrenOnly
    for bar in window.findChildren(QTabBar, options=direct):
        if bar.count() > 1 and bar.isHidden():
            bar.show()
