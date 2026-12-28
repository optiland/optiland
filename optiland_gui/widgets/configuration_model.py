"""The configurations of the open lens as a Qt table model.

One column per configuration, and three groups of rows: the parameters that
differ, the goals and the results.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt

from optiland_gui.configurations import goals
from optiland_gui.configurations.parameters import usable_parameter
from optiland_gui.services import requirements_text as wording
from optiland_gui.theme.engine import current_theme

from .configuration_cells import (
    GOAL,
    PARAMETER,
    RESULT,
    RESULTS,
    TITLE,
    Look,
    TableRow,
    column_look,
    goal_look,
    label_look,
    parameter_look,
    result_look,
)
from .merit_table import operand_label

if TYPE_CHECKING:
    from PySide6.QtGui import QColor

    from optiland_gui.configurations.model import Cell, Configuration, ParameterKey
    from optiland_gui.optiland_connector import OptilandConnector
    from optiland_gui.services.configuration_results import ConfigurationEvaluator


def parse_value(text: str) -> float:
    """Read a typed value; ``inf`` stands for a plane or a distant object.

    Raises:
        ValueError: With a sentence for the user.
    """
    plain = text.strip().lower()
    if plain in ("inf", "+inf", "infinity", "-inf"):
        return -math.inf if plain[0] == "-" else math.inf
    return wording.parse_number(text)


class ConfigurationTableModel(QAbstractTableModel):
    """Shows the configurations and passes edits on to the service.

    Args:
        connector: The connector of the application.
        evaluator: Computes the results.
    """

    def __init__(
        self, connector: OptilandConnector, evaluator: ConfigurationEvaluator
    ) -> None:
        super().__init__(connector)
        self._connector = connector
        self._service = connector.configurations
        self._evaluator = evaluator
        self._table = self._service.configurations
        self._operands: list[dict] = []
        self._rows: list[TableRow] = []
        self._columns: dict[str, dict[ParameterKey, Cell]] = {}
        self.refresh()

    # ------------------------------------------------------------------
    # Content
    # ------------------------------------------------------------------

    def refresh(self) -> None:
        """Read lens, table and goals again.

        Selection and scroll position stay if the table keeps its rows and
        columns.
        """
        table = self._service.configurations
        rows = self._list_rows()
        same = [c.id for c in table.configurations] == [
            c.id for c in self._table.configurations
        ] and [(r.kind, r.key) for r in rows] == [(r.kind, r.key) for r in self._rows]
        if not same:
            self.beginResetModel()
        self._table, self._rows = table, rows
        self._operands = self._connector.optimization_service.get_operands()
        self._columns = {c.id: self._service.column(c.id) for c in table.configurations}
        if not same:
            self.endResetModel()
        elif rows and self._columns:
            last = self.index(self.rowCount() - 1, self.columnCount() - 1)
            self.dataChanged.emit(self.index(0, 0), last)
            self.headerDataChanged.emit(
                Qt.Orientation.Horizontal, 0, self.columnCount() - 1
            )
            self.headerDataChanged.emit(Qt.Orientation.Vertical, 0, self.rowCount() - 1)

    def _list_rows(self) -> list[TableRow]:
        optic = self._connector.get_optic()
        rows = [TableRow(TITLE, "Parameters")]
        for row in self._service.configurations.rows:
            found, reason = usable_parameter(optic, row.key)
            unit = "" if found is None else found.unit
            freeable = found is not None and found.variable() is not None
            rows.append(TableRow(PARAMETER, row.place, row.key, reason, unit, freeable))
        rows.append(TableRow(TITLE, "Operand targets", GOAL))
        operands = self._connector.optimization_service.get_operands()
        rows += [TableRow(GOAL, operand_label(o), i) for i, o in enumerate(operands)]
        rows.append(TableRow(TITLE, "Results"))
        rows += [TableRow(RESULT, label, name) for name, label, _ in RESULTS]
        return rows

    def refresh_results(self) -> None:
        """Show new results; nothing else has changed."""
        first = self.rowCount() - len(RESULTS)
        last = self.index(self.rowCount() - 1, self.columnCount() - 1)
        self.dataChanged.emit(self.index(first, 0), last)

    @property
    def active_id(self) -> str:
        """The configuration that is open in the document."""
        return self._table.active_id

    def row(self, row: int) -> TableRow:
        """Return what a row shows."""
        return self._rows[row]

    def configuration(self, column: int) -> Configuration:
        """Return the configuration of a column."""
        return self._table.configurations[column]

    def cell(self, index: QModelIndex) -> Cell | None:
        """Return the cell of a parameter, None if the lens has no such value."""
        row = self._rows[index.row()]
        if row.kind != PARAMETER:
            return None
        return self._columns[self.configuration(index.column()).id].get(row.key)

    def goal(self, index: QModelIndex) -> dict | None:
        """Return the goal as the configuration of a cell sees it, None if off."""
        operand = self._operands[self._rows[index.row()].key]
        return goals.goal_in(operand, self.configuration(index.column()).id)

    def has_override(self, index: QModelIndex) -> bool:
        """Whether the configuration has a goal value of its own."""
        operand = self._operands[self._rows[index.row()].key]
        member = self.configuration(index.column()).id
        return bool(operand.get(goals.KEY, {}).get(member))

    # ------------------------------------------------------------------
    # Qt interface
    # ------------------------------------------------------------------

    def rowCount(self, parent: QModelIndex | None = None) -> int:
        """Return the number of rows."""
        return 0 if parent is not None and parent.isValid() else len(self._rows)

    def columnCount(self, parent: QModelIndex | None = None) -> int:
        """Return the number of configurations."""
        if parent is not None and parent.isValid():
            return 0
        return len(self._table.configurations)

    def flags(self, index: QModelIndex) -> Qt.ItemFlag:
        """Return what the user can do with a cell."""
        if not index.isValid() or self._rows[index.row()].kind == TITLE:
            return Qt.ItemFlag.NoItemFlags
        flags = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
        if self.is_editable(index):
            flags |= Qt.ItemFlag.ItemIsEditable
        return flags

    def is_editable(self, index: QModelIndex) -> bool:
        """Whether a number can be typed into a cell."""
        row = self._rows[index.row()]
        if row.kind == PARAMETER:
            return not row.reason and self.cell(index) is not None
        return row.kind == GOAL and self.goal(index) is not None

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole) -> Any:
        """Return the content or the look of a cell."""
        if not index.isValid():
            return None
        if role == Qt.ItemDataRole.TextAlignmentRole:
            return int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        row = self._rows[index.row()]
        if role == Qt.ItemDataRole.BackgroundRole:
            return self._background(row, index)
        return self._look(row, index).get(role)

    def _look(self, row: TableRow, index: QModelIndex) -> Look:
        if row.kind == PARAMETER:
            return parameter_look(row, self.cell(index))
        if row.kind == GOAL:
            return goal_look(self.goal(index), self.has_override(index))
        if row.kind == TITLE:
            return {}
        member, known = self.configuration(index.column()).id, self._evaluator
        return result_look(
            row.key, known.result(member, row.key), known.is_stale(member)
        )

    def _background(self, row: TableRow, index: QModelIndex) -> QColor | None:
        if self.configuration(index.column()).id != self._table.active_id:
            return None
        color = current_theme().color("accent")
        color.setAlphaF(0.12 if row.kind != TITLE else 0.06)
        return color

    def headerData(
        self,
        section: int,
        orientation: Qt.Orientation,
        role: int = Qt.ItemDataRole.DisplayRole,
    ) -> Any:
        """Return the name of a configuration or the label of a row."""
        if orientation == Qt.Orientation.Vertical:
            known = 0 <= section < len(self._rows)
            return label_look(self._rows[section]).get(role) if known else None
        if not 0 <= section < self.columnCount():
            return None
        item = self.configuration(section)
        return column_look(section + 1, item, item.id == self.active_id).get(role)

    def setData(
        self, index: QModelIndex, value: Any, role: int = Qt.ItemDataRole.EditRole
    ) -> bool:
        """Accept a typed number as one undo step.

        Unchanged text is no edit, so that a look at the exact value of a cell
        leaves no undo step.
        """
        text = str(value)
        if role != Qt.ItemDataRole.EditRole or text == self.data(index, role):
            return False
        return self.set_texts({(index.row(), index.column()): text})

    def set_texts(self, texts: dict[tuple[int, int], str]) -> bool:
        """Type several cells as one undo step.

        Args:
            texts: The text by row and column. All cells must be editable.

        Returns:
            Whether all of them were accepted. If one is refused, none is set.
        """
        values, targets = {}, {}
        for (row, column), text in texts.items():
            entry, member = self._rows[row], self.configuration(column).id
            try:
                number = parse_value(text)
                if entry.kind == GOAL and not math.isfinite(number):
                    raise ValueError("Enter a number, such as 1.5.")
            except ValueError as error:
                return self._service.refuse(f"{entry.label} not changed", str(error))
            if entry.kind == GOAL:
                targets[entry.key, member] = number
            else:
                values[entry.key, member] = number
        return self._service.cells.set_values(values, targets)
