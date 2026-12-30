"""The operand table of the Optimization panel and its live preview values."""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import Qt, QTimer, Signal, Slot
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHeaderView,
    QTableWidget,
    QTableWidgetItem,
    QWidget,
)

from optiland_gui.configurations.active import active_goals, goal_note
from optiland_gui.theme.engine import current_theme

from .merit_table import (
    NumberEditDelegate,
    OperandTypeDelegate,
    ShareBarDelegate,
    category_color,
    operand_display_name,
    operand_field_summary,
    order_by_share,
)

if TYPE_CHECKING:
    from optiland_gui.optiland_connector import OptilandConnector
    from optiland_gui.services.operand_previews import OperandPreviews

# The Variables and Operands tables show at least this many rows (header plus
# four 30 px rows); the live monitor scrolls instead of squeezing them.
_SETUP_TABLE_MIN_HEIGHT = 150


def style_setup_table(table: QTableWidget) -> None:
    """Apply the shared dense look to the Variables and Operands tables."""
    table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
    table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
    table.setShowGrid(False)
    table.setAlternatingRowColors(True)
    table.setWordWrap(False)
    table.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
    table.verticalHeader().setVisible(False)
    table.verticalHeader().setDefaultSectionSize(26)
    table.horizontalHeader().setHighlightSections(False)
    table.setMinimumHeight(_SETUP_TABLE_MIN_HEIGHT)


def set_number_item(
    table: QTableWidget, row: int, col: int, text: str
) -> QTableWidgetItem:
    """Set a right-aligned, read-only numeric cell."""
    item = QTableWidgetItem(text)
    item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
    item.setFlags(item.flags() & ~Qt.ItemIsEditable)
    table.setItem(row, col, item)
    return item


class OperandTable(QTableWidget):
    """Merit-function operands in definition order or sorted by contribution.

    A row shows its operand's definition at once; value and share follow when
    the preview job delivers them, a bounded number of rows per paint update.

    Signals:
        numberEdited: ``(row, column, value)`` of an inline Target (column 3)
            or Weight (column 4) edit.
        summaryChanged: Definitions or preview rows changed.

    Args:
        connector: The document facade the operands are read from.
        previews: Calculates the current values and shares.
        parent: Parent widget.
    """

    numberEdited = Signal(int, int, float)
    summaryChanged = Signal()

    def __init__(
        self,
        connector: OptilandConnector,
        previews: OperandPreviews,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.connector = connector
        self._previews = previews
        # Table row -> operand index (identity unless sorted by contribution).
        self._order: list[int] = []
        self._row_of: dict[int, int] = {}
        self._sort_by_share = False
        self._pending_rows: set[int] = set()
        self._install_timer = QTimer(self)
        self._install_timer.setSingleShot(True)
        self._install_timer.timeout.connect(self.install_rows)
        previews.rowsChanged.connect(self.queue_rows)
        self._init_columns()

    def _init_columns(self) -> None:
        """Set up the columns, their visual order and their delegates."""
        self.setObjectName("OptOperandsTable")
        self.setColumnCount(7)
        self.setHorizontalHeaderLabels(
            [
                "Category",
                "Type",
                "Current Value",
                "Target",
                "Weight",
                "Parameters",
                "% of Merit",
            ]
        )
        style_setup_table(self)
        header = self.horizontalHeader()
        header.setStretchLastSection(False)
        header.setSectionsMovable(False)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Interactive)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(5, QHeaderView.ResizeMode.Interactive)
        for col, width in (
            (0, 84),
            (2, 92),
            (3, 78),
            (4, 50),
            (5, 160),
            (6, 76),
        ):
            if col not in (0, 5):
                header.setSectionResizeMode(col, QHeaderView.ResizeMode.Fixed)
            self.setColumnWidth(col, width)
        header.setSectionsClickable(True)
        header.setToolTip("Click % of Merit to sort by contribution.")
        # Visual order puts what matters first; logical columns are unchanged.
        for logical, visual in ((1, 0), (2, 1), (3, 2), (4, 3), (6, 4)):
            header.moveSection(header.visualIndex(logical), visual)
        self._type_delegate = OperandTypeDelegate(self)
        self._share_delegate = ShareBarDelegate(self)
        self._target_delegate = NumberEditDelegate(6, parent=self)
        self._weight_delegate = NumberEditDelegate(4, 0.0, 1e9, self)
        self.setItemDelegateForColumn(1, self._type_delegate)
        self.setItemDelegateForColumn(3, self._target_delegate)
        self.setItemDelegateForColumn(4, self._weight_delegate)
        self.setItemDelegateForColumn(6, self._share_delegate)
        self._target_delegate.valueCommitted.connect(self.numberEdited)
        self._weight_delegate.valueCommitted.connect(self.numberEdited)

    @property
    def order(self) -> list[int]:
        """The operand index of every table row."""
        return list(self._order)

    def row_of(self, index: int) -> int | None:
        """Return the table row that shows operand ``index``."""
        return self._row_of.get(index)

    def set_sorted_by_share(self, checked: bool) -> None:
        """Order rows by contribution (largest first) or by definition.

        Args:
            checked: Sort by contribution.
        """
        self._sort_by_share = checked
        self.reload()

    def set_theme(self, theme_name: str) -> None:
        """Repaint the cells whose delegates use theme colours.

        Args:
            theme_name: ``"dark"`` or ``"light"``.
        """
        self._type_delegate.theme = theme_name
        self._share_delegate.theme = theme_name
        self.viewport().update()

    def operand_at(self, row: int) -> int:
        """Return the operand index shown on a table row (``-1`` if none)."""
        if 0 <= row < len(self._order):
            return self._order[row]
        return -1

    def _compute_order(self, count: int) -> list[int]:
        rows = self._previews.rows
        if self._sort_by_share and len(rows) == count:
            return order_by_share(rows, count)
        return list(range(count))

    @Slot()
    def reload(self) -> None:
        """Rebuild changed definitions without calculating any operand on Qt."""
        operands = active_goals(self.connector)
        self._previews.refresh()
        self._order = self._compute_order(len(operands))
        self._row_of = {index: row for row, index in enumerate(self._order)}
        self.setRowCount(len(operands))
        for row, index in enumerate(self._order):
            self._decorate_row(row, operands[index])
            self._mark_row(row, goal_note(self.connector, index))
        self.queue_rows(list(range(len(operands))))
        self.summaryChanged.emit()

    def _decorate_row(self, row: int, od: dict) -> None:
        """Create the static cells of one operand row."""
        table = self
        category = od.get("category", "")
        type_key = od.get("type", "")
        params = od.get("input_data", {}) or {}
        param_str = ", ".join(f"{k}={v}" for k, v in params.items())
        target = od.get("target")

        cat_item = QTableWidgetItem(category)
        cat_item.setForeground(category_color(category))
        cat_item.setFlags(cat_item.flags() & ~Qt.ItemIsEditable)
        table.setItem(row, 0, cat_item)

        type_item = QTableWidgetItem(operand_display_name(type_key))
        type_item.setData(Qt.UserRole, category)
        type_item.setData(Qt.UserRole + 1, operand_field_summary(od) or type_key)
        type_item.setToolTip(
            f"{type_key} · {category}" + (f"\n{param_str}" if param_str else "")
        )
        type_item.setFlags(type_item.flags() & ~Qt.ItemIsEditable)
        table.setItem(row, 1, type_item)

        value_item = set_number_item(table, row, 2, "—")
        value_item.setFlags(value_item.flags() & ~Qt.ItemIsEditable)

        target_item = QTableWidgetItem(f"{target:.6f}" if target is not None else "—")
        target_item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
        target_item.setToolTip("Double-click to edit")
        table.setItem(row, 3, target_item)

        weight = od.get("weight", 1.0)
        weight_item = QTableWidgetItem(str(weight))
        weight_item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
        weight_item.setToolTip("Double-click to edit")
        table.setItem(row, 4, weight_item)

        param_item = QTableWidgetItem(param_str)
        param_item.setToolTip(param_str)
        param_item.setFlags(param_item.flags() & ~Qt.ItemIsEditable)
        table.setItem(row, 5, param_item)
        share_item = QTableWidgetItem("—")
        share_item.setFlags(share_item.flags() & ~Qt.ItemIsEditable)
        table.setItem(row, 6, share_item)

    def _mark_row(self, row: int, note: str) -> None:
        """Say that a goal is not the same in every configuration."""
        if not note:
            return
        detail = int(Qt.UserRole) + 1
        kind, target = self.item(row, 1), self.item(row, 3)
        kind.setData(detail, f"{note} {kind.data(detail)}")
        kind.setToolTip(f"{note}\n{kind.toolTip()}")
        target.setToolTip(f"{note} {target.toolTip()}")

    @Slot(list)
    def queue_rows(self, indices: list[int]) -> None:
        """Show the previews of these operands with the next paint updates."""
        self._pending_rows.update(indices)
        self._install_timer.start(0)

    @Slot()
    def install_rows(self) -> None:
        """Bound each paint update and preserve selection, scroll and definitions."""
        previews = self._previews
        operands = active_goals(self.connector)
        if not previews.matches(operands):
            self._pending_rows.clear()
            self.reload()
            return
        for index in sorted(self._pending_rows)[:128]:
            self._pending_rows.discard(index)
            table_row = self._row_of.get(index)
            if not self._row_installable(index, table_row):
                continue
            row = previews.rows[index]
            self._install_value_cell(table_row, row)
            self._install_share_cell(table_row, row)
        if self._pending_rows:
            self._install_timer.start(0)
            return
        self.summaryChanged.emit()
        if self._sort_by_share:
            new_order = self._compute_order(len(operands))
            if new_order != self._order:
                self.reload()

    def _row_installable(self, index: int, table_row: int | None) -> bool:
        """Whether preview ``index`` still maps onto an existing table row."""
        return (
            table_row is not None
            and index < len(self._previews.rows)
            and table_row < self.rowCount()
        )

    def _install_value_cell(self, table_row: int, row: dict) -> None:
        """Write the value, colour and tooltip of one operand preview."""
        value, state, error = row["value"], row["state"], row["error"]
        if value is None:
            text = {"pending": "Pending…", "error": "Error"}.get(state, "—")
        else:
            suffix = {
                "pending": " (updating)",
                "stale": " (stale)",
                "error": " (stale; error)",
            }.get(state, "")
            text = f"{value:.6f}{suffix}"
        item = self.item(table_row, 2)
        if item is None:
            item = QTableWidgetItem()
            item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            self.setItem(table_row, 2, item)
        item.setText(text)
        if state == "error":
            item.setForeground(current_theme().color("danger-text"))
        elif state == "current":
            item.setData(Qt.ForegroundRole, None)
        else:
            item.setForeground(current_theme().color("text-muted"))
        item.setToolTip(
            error
            or (
                "Previous value; awaiting an update"
                if state in {"pending", "stale"}
                else "Current optical revision"
            )
        )

    def _install_share_cell(self, table_row: int, row: dict) -> None:
        """Write the merit-function share of one operand preview."""
        share = row.get("share")
        current_share = (
            share if share is not None and row["state"] == "current" else None
        )
        share_item = self.item(table_row, 6)
        if share_item is None:
            share_item = QTableWidgetItem()
            self.setItem(table_row, 6, share_item)
        share_item.setText(
            f"{share:.2f}" if share is not None and row["state"] == "current" else "—"
        )
        share_item.setData(
            Qt.UserRole,
            None if current_share is None else current_share / 100.0,
        )
        share_item.setToolTip(
            ""
            if current_share is None
            else f"{current_share:.2f}% of the merit function"
        )

    def fit_columns(self, width: int) -> None:
        """Show Category only when the dock is wide enough.

        The raw Parameters column stays hidden: the Type cell already names
        the field and wavelength, and its tooltip lists every parameter.

        Args:
            width: Width of the panel in pixels.
        """
        wide = width >= 640
        self.setColumnHidden(0, not wide)
        self.setColumnHidden(5, True)
