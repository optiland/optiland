"""Popover that manages window layouts, opened from the rail's Layout button."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

from PySide6.QtCore import QPoint, Qt
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from optiland_gui.theme.icons import icon

if TYPE_CHECKING:
    from collections.abc import Callable


class LayoutHost(Protocol):
    """What the popover needs from the window that owns the layouts."""

    def reset_workspace_action(self) -> None:
        """Re-dock and re-size the current workspace."""

    def reset_windows_action(self) -> None:
        """Dock every window back into the default arrangement."""

    def prompt_save_named_layout(self) -> None:
        """Ask for a name and save the current layout under it."""

    def named_layout_names(self) -> list[str]:
        """Return the saved layout names."""

    def load_named_layout(self, name: str) -> bool:
        """Restore the layout called *name*."""

    def prompt_rename_named_layout(self, name: str) -> None:
        """Ask for a new name for the layout called *name*."""

    def delete_named_layout(self, name: str) -> None:
        """Delete the layout called *name*."""


class LayoutPopover(QFrame):
    """A popup listing layout commands and the saved named layouts.

    Args:
        host: The window that owns the layouts.
        parent: Optional parent widget (normally the same window).
    """

    def __init__(self, host: LayoutHost, parent: QWidget | None = None) -> None:
        super().__init__(parent, Qt.WindowType.Popup)
        self.setObjectName("LayoutPopover")
        self.setFrameShape(QFrame.Shape.NoFrame)
        self._host = host
        self._root = QVBoxLayout(self)
        self._root.setContentsMargins(8, 8, 8, 8)
        self._root.setSpacing(2)
        self.command_buttons: dict[str, QPushButton] = {}
        self.layout_rows: dict[str, QPushButton] = {}
        self.rebuild()

    def _command(
        self, key: str, text: str, glyph: str, slot: Callable[[], None]
    ) -> None:
        button = QPushButton(icon(glyph), text)
        button.setObjectName(f"layout-cmd-{key}")
        button.setProperty("variant", "ghost")
        button.setFlat(True)
        button.clicked.connect(lambda _=False: self._run(slot))
        self._root.addWidget(button)
        self.command_buttons[key] = button

    def _run(self, slot: Callable[[], None]) -> None:
        self.hide()
        slot()

    @classmethod
    def _clear(cls, layout) -> None:
        """Remove and delete every widget of *layout*, including nested rows."""
        while layout.count():
            item = layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()
                continue
            child = item.layout()
            if child is not None:
                cls._clear(child)
                child.deleteLater()

    def rebuild(self) -> None:
        """Rebuild the contents from the host's current layouts."""
        self._clear(self._root)
        self.command_buttons = {}
        self.layout_rows = {}
        host = self._host
        self._command(
            "reset", "Reset this workspace", "rotate-ccw", host.reset_workspace_action
        )
        self._command(
            "dock_all", "Dock all windows", "layout-grid", host.reset_windows_action
        )
        self._command(
            "save_as", "Save layout as…", "save", host.prompt_save_named_layout
        )
        names = host.named_layout_names()
        header = QLabel("Saved layouts")
        header.setObjectName("LayoutPopoverHeader")
        self._root.addWidget(header)
        if not names:
            empty = QLabel("None yet")
            empty.setObjectName("LayoutPopoverEmpty")
            self._root.addWidget(empty)
        for name in names:
            self._root.addLayout(self._row(name))

    def _row(self, name: str) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(2)
        open_button = QPushButton(name.replace("&", "&&"))
        open_button.setProperty("variant", "ghost")
        open_button.setFlat(True)
        open_button.setObjectName("layout-open")
        open_button.setToolTip(f"Restore {name}")
        open_button.clicked.connect(
            lambda _=False, n=name: self._run(lambda: self._host.load_named_layout(n))
        )
        rename = QToolButton()
        rename.setObjectName("layout-rename")
        rename.setIcon(icon("pencil"))
        rename.setToolTip(f"Rename {name}")
        rename.clicked.connect(
            lambda _=False, n=name: self._run(
                lambda: self._host.prompt_rename_named_layout(n)
            )
        )
        delete = QToolButton()
        delete.setObjectName("layout-delete")
        delete.setIcon(icon("close"))
        delete.setToolTip(f"Delete {name}")
        delete.clicked.connect(
            lambda _=False, n=name: self._run(lambda: self._host.delete_named_layout(n))
        )
        row.addWidget(open_button, 1)
        row.addWidget(rename)
        row.addWidget(delete)
        self.layout_rows[name] = open_button
        return row

    def popup_above(self, anchor: QWidget) -> None:
        """Show the popover beside *anchor*, growing upward from its bottom.

        Args:
            anchor: The widget (the rail's Layout button) to open next to.
        """
        self.rebuild()
        self.adjustSize()
        origin = anchor.mapToGlobal(QPoint(anchor.width() + 4, anchor.height()))
        self.move(origin.x(), origin.y() - self.sizeHint().height())
        self.show()
