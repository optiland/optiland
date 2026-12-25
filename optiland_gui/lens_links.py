"""Links in the lens table: marks, tooltips, menu entries and highlighting."""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import QModelIndex, QObject, QRect, QTimer

from .services.surface_links import (
    PARAMETERS,
    SOLVE_KINDS,
    Link,
    find_links,
    linkable_sources,
    unlinkable_reason,
)
from .theme.engine import current_theme
from .widgets.link_popover import LinkPopover, open_link_editor

if TYPE_CHECKING:
    from PySide6.QtGui import QColor
    from PySide6.QtWidgets import QMenu

    from .lens_editor import LensEditor


class LensLinkCells(QObject):
    """Connects the links of the lens with the cells of a :class:`LensEditor`.

    Args:
        editor: The lens table. Its optic and interaction state are the source of
            everything shown here.
    """

    def __init__(self, editor: LensEditor) -> None:
        super().__init__(editor)
        self.editor = editor
        self.table = editor.tableWidget
        self.popover: LinkPopover | None = None
        self._links: dict[tuple[int, str], Link] | None = None
        self._related: tuple[int, str] | None = None
        c = editor.connector
        self._columns = {
            c.COL_RADIUS: "radius",
            c.COL_THICKNESS: "thickness",
            c.COL_CONIC: "conic",
        }
        c.document_state.committed.connect(self._on_committed)
        editor.interaction_state.changed.connect(self.update_source)
        self.table.currentCellChanged.connect(self.update_source)

    # ------------------------------------------------------------------
    # Reading
    # ------------------------------------------------------------------

    def refresh(self) -> None:
        """Read the links again when they are needed next."""
        self._links = None
        self._related = None

    def _on_committed(self, _change: object) -> None:
        self.refresh()
        self.update_source()

    def links(self) -> dict[tuple[int, str], Link]:
        """Return the links of the open lens by cell."""
        if self._links is None:
            self._links = find_links(self.editor.connector.get_optic())
        return self._links

    def _cell(self, ui_row: int, column: int) -> tuple[int, str] | None:
        """Return surface and parameter of a table cell that could have a link."""
        parameter = self._columns.get(column)
        if ui_row < 0 or parameter is None or self.editor.is_properties_row(ui_row):
            return None
        return self.editor.map_ui_row_to_surface_index(ui_row), parameter

    def at(self, ui_row: int, column: int) -> Link | None:
        """Return the link of a table cell.

        Args:
            ui_row: Row of the table, which counts open property rows.
            column: Column of the table.
        """
        cell = self._cell(ui_row, column)
        return None if cell is None else self.links().get(cell)

    def tooltip(self, ui_row: int, column: int) -> str:
        """Return what the links of a table cell do, or an empty string.

        Links to values without a column show up on the type cell.
        """
        if column == self.editor.connector.COL_TYPE:
            row = self.editor.map_ui_row_to_surface_index(ui_row)
            return "\n".join(
                link.description
                for link in self.links().values()
                if link.row == row and link.parameter not in PARAMETERS
            )
        link = self.at(ui_row, column)
        return f"{link.description}\nDouble-click to edit the link" if link else ""

    # ------------------------------------------------------------------
    # Highlighting
    # ------------------------------------------------------------------

    def update_source(self, *_args: object) -> None:
        """Find the source of the hovered link, or else of the current cell."""
        state = self.editor.interaction_state
        hovered = state.index_of(state.hovered_surface)
        link = None
        if hovered >= 0:
            link = self.links().get(
                (hovered, self._columns.get(state.hovered_column, ""))
            )
        if link is None:
            link = self.at(self.table.currentRow(), self.table.currentColumn())
        related = None
        if link is not None and link.source_row is not None:
            related = link.source_row, link.parameter if link.follows else ""
        if related != self._related:
            self._related = related
            self.table.viewport().update()

    def source_tint(self, ui_row: int, column: int) -> QColor | None:
        """Return the tint of a cell in the row that the active link looks at."""
        if self._related is None or self.editor.is_properties_row(ui_row):
            return None
        row, parameter = self._related
        if self.editor.map_ui_row_to_surface_index(ui_row) != row:
            return None
        color = current_theme().color("link-marker")
        color.setAlpha(70 if self._columns.get(column) == parameter else 28)
        return color

    # ------------------------------------------------------------------
    # Editing
    # ------------------------------------------------------------------

    def intercept(self, index: QModelIndex) -> bool:
        """Open the link editor in place of the cell editor of a linked cell."""
        link = self.at(index.row(), index.column())
        if link is None:
            return False
        # Qt is inside its edit call now, and a popup has to wait for that.
        QTimer.singleShot(0, self, lambda: self.open(link.row, link.parameter))
        return True

    def open(self, row: int, parameter: str, kind: str | None = None) -> None:
        """Open the link editor beside a cell.

        Args:
            row: Surface index.
            parameter: The linked parameter, or the one to link.
            kind: The solve to create; None follows another surface.
        """
        column = next(c for c, name in self._columns.items() if name == parameter)
        ui_row = self.editor.map_surface_index_to_ui_row(row)
        area = self.table.visualRect(self.table.model().index(ui_row, column))
        origin = self.table.viewport().mapToGlobal(area.topLeft())
        self.popover = open_link_editor(
            self.editor.connector.link_service,
            (row, parameter),
            # Not the table: it tracks the pointer on every child widget.
            self.editor,
            QRect(origin, area.size()),
            kind,
        )

    def add_actions(self, menu: QMenu, row: int, column: int) -> bool:
        """Add the link entries for a cell to the context menu.

        Args:
            menu: The menu.
            row: Surface index.
            column: Column of the table.

        Returns:
            True if the cell is linked, so it cannot be a variable as well.
        """
        parameter = self._columns.get(column)
        optic = self.editor.connector.get_optic()
        if parameter is None:
            return False
        link = self.links().get((row, parameter))
        if link is not None:
            self._add_linked_actions(menu, link)
            return True
        if row == 0 or unlinkable_reason(optic, row, parameter) is not None:
            return False
        menu.addSeparator()
        follow = menu.addAction("Follow another surface\u2026")
        follow.setEnabled(bool(linkable_sources(optic, row, parameter)))
        follow.triggered.connect(lambda _=False: self.open(row, parameter))
        kinds = [k for k in SOLVE_KINDS.values() if k.parameter == parameter]
        if kinds:
            solves = menu.addMenu("Solve for")
            for kind in kinds:
                action = solves.addAction(f"{kind.label}\u2026")
                action.triggered.connect(
                    lambda _=False, key=kind.key: self.open(row, parameter, key)
                )
        menu.addSeparator()
        return False

    def _add_linked_actions(self, menu: QMenu, link: Link) -> None:
        service = self.editor.connector.link_service
        cell = link.row, link.parameter
        menu.addSeparator()
        edit = menu.addAction("Edit link\u2026" if link.spec else "Show link\u2026")
        edit.triggered.connect(lambda _=False: self.open(*cell))
        menu.addAction("Remove link").triggered.connect(
            lambda _=False: service.remove(*cell)
        )
        if service.can_free(*cell):
            menu.addAction("Replace link with a free variable").triggered.connect(
                lambda _=False: service.replace_with_variable(*cell)
            )
        menu.addSeparator()
