"""The "varies" mark: a value that differs per configuration, where it is edited.

The lens table, the Surface Inspector and Live Tune show the same mark, tooltip
and menu entries. A value is named by its surface and its parameter key.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import QEvent, QObject, QPointF, QRect, Qt
from PySide6.QtGui import QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QMenu, QStyledItemDelegate, QToolTip, QWidget

from .configurations.model import ParameterKey
from .configurations.parameters import find_parameter, usable_parameter
from .theme.engine import current_theme

if TYPE_CHECKING:
    from PySide6.QtGui import QPaintEvent

    from .lens_editor import LensEditor
    from .optiland_connector import OptilandConnector
    from .surface_inspector import ParameterTable

VARY = "Vary per configuration"
SHARE = "Same in all configurations"
#: Edge of the corner triangle.
_SIZE = 8


def paint_varies_mark(painter: QPainter, rect: QRect) -> None:
    """Draw the mark, a triangle in the top left corner of ``rect``."""
    theme = current_theme()
    x, y = rect.x() + 0.5, rect.y() + 0.5
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    # The outline keeps the hue readable on the selection fill.
    painter.setPen(QPen(theme.color("surface-2"), 1.0))
    painter.setBrush(theme.color("varies-marker"))
    painter.drawPolygon(
        QPolygonF([QPointF(x, y), QPointF(x + _SIZE, y), QPointF(x, y + _SIZE)])
    )
    painter.restore()


class VariesMark(QWidget):
    """The mark for a row of widgets."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("VariesMark")
        self.setFixedSize(_SIZE + 1, _SIZE + 1)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802 - Qt API
        """Paint the triangle."""
        painter = QPainter(self)
        paint_varies_mark(painter, self.rect())
        painter.end()


class VariesMarks:
    """Says which surface values differ per configuration, and changes it.

    Args:
        connector: The connector of the application.
    """

    def __init__(self, connector: OptilandConnector) -> None:
        self._connector = connector

    def tooltip(self, surface: int, name: str | None, kind: str = "surface") -> str:
        """Return what the mark of a value means, ``""`` if it has none.

        ``kind`` is the kind of configuration parameter that holds the value.
        """
        service = self._connector.configurations
        table = service.configurations
        if ParameterKey(kind, name or "", surface) not in table.keys:
            return ""
        return f"Differs per configuration. Editing {service.active_view.name}."

    def add_actions(
        self, menu: QMenu, surface: int, name: str, kind: str = "surface"
    ) -> None:
        """Add both menu entries; the one that cannot apply says why.

        A lens with one configuration gets no entries.
        """
        service = self._connector.configurations
        table = service.configurations
        if table.is_single:
            return
        key = ParameterKey(kind, name, surface)
        if key in table.keys:
            vary, share = "It already differs per configuration.", ""
        else:
            optic = self._connector.get_optic()
            vary = "This value cannot differ per configuration."
            if find_parameter(optic, key) is not None:
                vary = usable_parameter(optic, key)[1]
            share = "It is the same in all configurations already."
        menu.addSeparator()
        menu.setToolTipsVisible(True)
        for text, reason, edit in (
            (VARY, vary, service.cells.add_row),
            (SHARE, share, service.cells.remove_row),
        ):
            reason = reason or service.blocker
            action = menu.addAction(text)
            action.setEnabled(not reason)
            action.setToolTip(reason or text)
            action.triggered.connect(lambda _=False, e=edit: e(key))


class LensVariesCells(QObject):
    """The marks of the lens table.

    Args:
        editor: The lens table.
    """

    def __init__(self, editor: LensEditor) -> None:
        super().__init__(editor)
        self.editor = editor
        self.marks = VariesMarks(editor.connector)
        c = editor.connector
        self._columns = {
            c.COL_RADIUS: "radius",
            c.COL_THICKNESS: "thickness",
            c.COL_CONIC: "conic",
            c.COL_SEMI_DIAMETER: "semi_diameter",
            c.COL_MATERIAL: "index",
        }
        c.configurations.changed.connect(editor.tableWidget.viewport().update)

    def tooltip(self, ui_row: int, column: int) -> str:
        """Return what the mark of a table cell means, ``""`` if it has none."""
        if column not in self._columns or self.editor.is_properties_row(ui_row):
            return ""
        surface = self.editor.map_ui_row_to_surface_index(ui_row)
        return self.marks.tooltip(surface, self._columns[column])

    def paint(self, painter: QPainter, rect: QRect, ui_row: int, column: int) -> None:
        """Draw the mark of a table cell that has one."""
        if self.tooltip(ui_row, column):
            paint_varies_mark(painter, rect)

    def add_actions(self, menu: QMenu, surface: int, column: int) -> None:
        """Add the menu entries for a value cell of ``surface``."""
        if column in self._columns:
            self.marks.add_actions(menu, surface, self._columns[column])


class _InspectorVaries(QStyledItemDelegate):
    """Marks the names of a parameter table and serves its context menu."""

    def __init__(self, table: ParameterTable) -> None:
        super().__init__(table)
        self.table = table
        self.marks = VariesMarks(table.connector)

    def _tooltip(self, row: int) -> str:
        item = self.table.descriptors[row]
        return self.marks.tooltip(item.surface_index, item.key, item.configuration_kind)

    def paint(self, painter, option, index) -> None:  # noqa: N802 - Qt API
        """Draw the name, and the mark if the value differs."""
        super().paint(painter, option, index)
        if self._tooltip(index.row()):
            paint_varies_mark(painter, option.rect)

    def helpEvent(self, event, view, option, index) -> bool:  # noqa: N802
        """Add what the mark means to the tooltip."""
        mark = self._tooltip(index.row()) if index.isValid() else ""
        if event.type() == QEvent.Type.ToolTip and mark:
            name = index.data(Qt.ItemDataRole.ToolTipRole)
            text = "\n\n".join(filter(None, (name, mark)))
            QToolTip.showText(event.globalPos(), text, view)
            return True
        return super().helpEvent(event, view, option, index)

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 - Qt API
        """Offer the menu entries on a right-click on a row."""
        # Qt calls this while the table is destroyed, when it must not be read.
        # The names have no editor, so the delegate filters nothing else.
        if event.type() != QEvent.Type.ContextMenu:
            return False
        row = self.table.rowAt(event.pos().y())
        if row < 0:
            return False
        menu = QMenu(self.table)
        item = self.table.descriptors[row]
        self.marks.add_actions(
            menu, item.surface_index, item.key, item.configuration_kind
        )
        if not menu.isEmpty():
            menu.exec(event.globalPos())
        return True


def mark_parameter_table(table: ParameterTable) -> ParameterTable:
    """Show the marks in a table of the Surface Inspector, and return it."""
    delegate = _InspectorVaries(table)
    table.setItemDelegateForColumn(0, delegate)
    table.viewport().installEventFilter(delegate)
    changed = table.connector.configurations.changed
    changed.connect(table.viewport().update)
    return table
