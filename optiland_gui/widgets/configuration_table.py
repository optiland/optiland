"""The view of the configuration table: header, cells and inline editors."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from PySide6.QtCore import QEvent, QModelIndex, QObject, QRect, QRectF, Qt, Signal
from PySide6.QtGui import QFontMetrics, QKeySequence, QPainter, QPen
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QHeaderView,
    QLineEdit,
    QPushButton,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QTableView,
    QWidget,
)

from optiland_gui.theme.engine import current_theme

from .configuration_cells import FREEABLE_ROLE, GOAL, TITLE
from .free_gauge import (
    GAUGE_ROLE,
    PILL_INSET,
    PILL_WIDTH,
    paint_gauge,
    paint_value_text,
)

if TYPE_CHECKING:
    from .configuration_model import ConfigurationTableModel

ROW_HEIGHT = 26
COLUMN_WIDTH = 112
_LABEL_WIDTH = (120, 220)
#: Width at the left edge of a cell where a click frees or fixes the value.
MARKER_WIDTH = 16
_MARKED = 2


class ConfigurationHeader(QHeaderView):
    """The names of the configurations; the open one is underlined.

    Args:
        parent: The table.

    Signals:
        renamed: Column and new name, after a double click on a name.
    """

    renamed = Signal(int, str)

    def __init__(self, parent: QWidget) -> None:
        super().__init__(Qt.Orientation.Horizontal, parent)
        self.setSectionsClickable(True)
        self.setHighlightSections(False)
        self.setDefaultSectionSize(COLUMN_WIDTH)
        self.setMinimumSectionSize(72)
        self.setFixedHeight(ROW_HEIGHT + 2)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.sectionDoubleClicked.connect(self.edit)
        self._editor: QLineEdit | None = None
        self._edited = (-1, "")

    def paintSection(self, painter: QPainter, rect: QRect, logical: int) -> None:
        """Draw one name, muted if the configuration is not optimized."""
        configuration = self.model().headerData(
            logical, Qt.Orientation.Horizontal, Qt.ItemDataRole.UserRole
        )
        if configuration is None:
            return
        theme = current_theme()
        active = configuration.id == self.model().active_id
        painter.save()
        painter.fillRect(rect, theme.color("surface-1"))
        painter.setPen(theme.color("border"))
        painter.drawLine(rect.bottomLeft(), rect.bottomRight())
        font = self.font()
        font.setBold(active)
        painter.setFont(font)
        tone = "text-primary" if active else "text-secondary"
        painter.setPen(theme.color(tone if configuration.enabled else "text-muted"))
        area = rect.adjusted(8, 0, -8, 0)
        text = self.model().headerData(logical, Qt.Orientation.Horizontal)
        if not configuration.enabled:
            text += " (off)"
        elif configuration.weight != 1.0:
            text += f" ×{configuration.weight:g}"
        text = QFontMetrics(font).elidedText(
            text, Qt.TextElideMode.ElideRight, area.width()
        )
        painter.drawText(
            area, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, text
        )
        if active:
            painter.fillRect(
                rect.left(),
                rect.bottom() - _MARKED + 1,
                rect.width(),
                _MARKED,
                theme.color("accent"),
            )
        painter.restore()

    def edit(self, section: int) -> None:
        """Edit the name of a configuration in place.

        A name that is still being edited is accepted first.
        """
        if self._editor is not None:
            if section == self._edited[0]:
                self._editor.setFocus()
                return
            self._finish(self._editor)
        configuration = self.model().configuration(section)
        self._edited = (section, configuration.name)
        editor = self._editor = QLineEdit(configuration.name, self.viewport())
        editor.setObjectName("ConfigurationNameEdit")
        editor.setAccessibleName("Name of the configuration")
        editor.setGeometry(
            self.sectionViewportPosition(section),
            0,
            self.sectionSize(section),
            self.height(),
        )
        editor.selectAll()
        editor.installEventFilter(self)
        editor.editingFinished.connect(lambda: self._finish(editor))
        editor.show()
        editor.setFocus()

    def _finish(self, editor: QLineEdit, accept: bool = True) -> None:
        """Close an editor; one that is closed already is left alone."""
        if editor is not self._editor:
            return
        self._editor = None
        section, before = self._edited
        name = editor.text().strip()
        editor.deleteLater()
        if accept and name and name != before:
            self.renamed.emit(section, name)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        """Close the name editor on Escape without a change."""
        keys = (QEvent.Type.ShortcutOverride, QEvent.Type.KeyPress)
        if (
            watched is not self._editor
            or event.type() not in keys
            or event.key() != Qt.Key.Key_Escape
        ):
            return super().eventFilter(watched, event)
        # Accepting the override keeps Escape from the shortcuts of the window.
        event.accept()
        if event.type() == QEvent.Type.KeyPress:
            self._finish(watched, accept=False)
        return True


class RowLabels(QHeaderView):
    """The labels in front of the rows; group titles stand out.

    Args:
        parent: The table.
    """

    def __init__(self, parent: QWidget) -> None:
        super().__init__(Qt.Orientation.Vertical, parent)
        self.setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        self.setDefaultSectionSize(ROW_HEIGHT)
        self.setHighlightSections(False)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)

    def paintSection(self, painter: QPainter, rect: QRect, logical: int) -> None:
        """Draw one label, muted if the lens cannot use the value now."""
        row = self.model().row(logical)
        theme = current_theme()
        title = row.kind == TITLE
        painter.save()
        painter.fillRect(rect, theme.color("surface-1"))
        if title and logical:
            painter.setPen(theme.color("border"))
            painter.drawLine(rect.topLeft(), rect.topRight())
        font = self.font()
        font.setBold(title)
        painter.setFont(font)
        tone = "text-primary" if title else "text-secondary"
        painter.setPen(theme.color("text-muted" if row.reason else tone))
        area = rect.adjusted(8 if title else 16, 0, -6, 0)
        text = QFontMetrics(font).elidedText(
            row.label, Qt.TextElideMode.ElideRight, area.width()
        )
        painter.drawText(
            area, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, text
        )
        painter.restore()

    def fit(self) -> None:
        """Take the width of the longest label, within limits."""
        metrics = self.fontMetrics()
        rows = range(self.model().rowCount())
        widest = max(
            (metrics.horizontalAdvance(self.model().row(r).label) for r in rows),
            default=0,
        )
        low, high = _LABEL_WIDTH
        self.setFixedWidth(max(low, min(high, widest + 28)))


class ValueDelegate(QStyledItemDelegate):
    """Draws the free marker of a value and edits its number.

    Signals:
        markerClicked: The cell whose marker was clicked.
    """

    markerClicked = Signal(QModelIndex)

    def paint(
        self, painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex
    ) -> None:
        """Draw the cell; a fixed value that can be free has a hollow marker."""
        gauge = index.data(GAUGE_ROLE)
        cell = QStyleOptionViewItem(option)
        self.initStyleOption(cell, index)
        text, cell.text = cell.text, ""
        style = cell.widget.style()
        style.drawControl(
            QStyle.ControlElement.CE_ItemViewItem, cell, painter, cell.widget
        )
        paint_value_text(painter, cell, gauge, text)
        if gauge is not None:
            value = float(index.data(Qt.ItemDataRole.EditRole))
            paint_gauge(painter, cell.rect, gauge, value, option=cell)
        elif index.data(FREEABLE_ROLE):
            self._paint_fixed(painter, QRectF(cell.rect))

    @staticmethod
    def _paint_fixed(painter: QPainter, rect: QRectF) -> None:
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        color = current_theme().color("text-muted")
        color.setAlphaF(0.55)
        painter.setPen(QPen(color, 1.0))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(
            QRectF(
                rect.left() + PILL_INSET,
                rect.top() + 6.0,
                PILL_WIDTH,
                rect.height() - 12.0,
            ),
            1.5,
            1.5,
        )
        painter.restore()

    def editorEvent(
        self,
        event: QEvent,
        model: Any,
        option: QStyleOptionViewItem,
        index: QModelIndex,
    ) -> bool:
        """Free or fix a value with a click on its marker."""
        if (
            event.type() == QEvent.Type.MouseButtonRelease
            and event.button() == Qt.MouseButton.LeftButton
            and index.data(FREEABLE_ROLE)
            and event.position().x() < option.rect.left() + MARKER_WIDTH
        ):
            self.markerClicked.emit(index)
            return True
        return super().editorEvent(event, model, option, index)

    def createEditor(
        self, parent: QWidget, option: QStyleOptionViewItem, index: QModelIndex
    ) -> QWidget:
        """Create a line edit, which keeps every digit of a value."""
        editor = QLineEdit(parent)
        editor.setAlignment(Qt.AlignmentFlag.AlignRight)
        return editor

    def setEditorData(self, editor: QLineEdit, index: QModelIndex) -> None:
        """Show the exact number."""
        editor.setText(index.data(Qt.ItemDataRole.EditRole))

    def setModelData(self, editor: QLineEdit, model: Any, index: QModelIndex) -> None:
        """Pass the text on; a refused one leaves the cell as it was."""
        model.setData(index, editor.text(), Qt.ItemDataRole.EditRole)


class ConfigurationTable(QTableView):
    """The table; its row labels stay in place while it scrolls sideways.

    Args:
        model: The content.

    Signals:
        copyRequested: Copy the selected cells.
        pasteRequested: Paste into the cells from the current one on.
        addOperandRequested: Add an operand to the optimization setup.

    Attributes:
        add_operand: The button in the title row of the operand targets.
    """

    copyRequested = Signal()
    pasteRequested = Signal()
    addOperandRequested = Signal()

    def __init__(self, model: ConfigurationTableModel) -> None:
        super().__init__()
        self.setObjectName("ConfigurationTable")
        self.setProperty("helpKey", "configurations.table")
        self.setAccessibleName("Configurations")
        self.names = ConfigurationHeader(self)
        self.setHorizontalHeader(self.names)
        self.labels = RowLabels(self)
        self.setVerticalHeader(self.labels)
        self.setModel(model)
        self.values = ValueDelegate(self)
        self.setItemDelegate(self.values)
        self.setShowGrid(False)
        self.setWordWrap(False)
        self.setCornerButtonEnabled(False)
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setEditTriggers(
            QAbstractItemView.EditTrigger.DoubleClicked
            | QAbstractItemView.EditTrigger.EditKeyPressed
            | QAbstractItemView.EditTrigger.AnyKeyPressed
        )
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.setMinimumHeight(4 * ROW_HEIGHT)
        model.modelReset.connect(self.labels.fit)
        self.labels.fit()
        # Connected after setModel: a reset first drops the spans and widgets.
        model.modelReset.connect(self._place_add_operand)
        self._place_add_operand()

    def _place_add_operand(self) -> None:
        model = self.model()
        self.clearSpans()
        rows = (model.row(r) for r in range(model.rowCount()))
        found = (i for i, r in enumerate(rows) if r.kind == TITLE and r.key == GOAL)
        row = next(found, None)
        if row is None or not model.columnCount():
            return
        if model.columnCount() > 1:
            self.setSpan(row, 0, 1, model.columnCount())
        self.add_operand = QPushButton("Add operand…")
        self.add_operand.clicked.connect(self.addOperandRequested)
        holder = QWidget()
        box = QHBoxLayout(holder)
        box.setContentsMargins(4, 1, 4, 1)
        box.addWidget(self.add_operand)
        box.addStretch(1)
        self.setIndexWidget(model.index(row, 0), holder)
        # The styled button is taller than a row of numbers.
        self.setRowHeight(row, holder.sizeHint().height())

    def keyPressEvent(self, event: Any) -> None:
        """Copy and paste cells with the usual keys."""
        if event.matches(QKeySequence.StandardKey.Copy):
            self.copyRequested.emit()
        elif event.matches(QKeySequence.StandardKey.Paste):
            self.pasteRequested.emit()
        else:
            super().keyPressEvent(event)

    def cells(self) -> list[QModelIndex]:
        """Return the selected cells, without group titles, in reading order."""
        found = [
            i for i in self.selectedIndexes() if self.model().row(i.row()).kind != TITLE
        ]
        return sorted(found, key=lambda i: (i.row(), i.column()))
