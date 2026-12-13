"""Table of performance criteria."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QHeaderView,
    QTableWidget,
    QTableWidgetItem,
    QWidget,
)

from ..services.tolerancing_model import LIMIT_OPERATORS

if TYPE_CHECKING:
    from ..services.tolerancing_model import Criterion

_HEADERS = ("", "Label", "Operand", "Nominal", "Limit", "Yield value", "Inverse Δ")
_ON, _LABEL, _OPERAND, _NOMINAL, _OP, _LIMIT, _BUDGET = range(7)
_SELECTABLE = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable


class CriteriaTable(QTableWidget):
    """Editable list of criteria that never writes to the setup itself.

    Signals:
        editRequested (str, str, object): Criterion uid, attribute and value.
        editRejected (str): Why typed text was not accepted.
    """

    editRequested = Signal(str, str, object)
    editRejected = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(0, len(_HEADERS), parent)
        self.setObjectName("TolCriteriaTable")
        self.setHorizontalHeaderLabels(list(_HEADERS))
        self.horizontalHeaderItem(_BUDGET).setToolTip(
            "Allowed change of the criterion for inverse sensitivity"
        )
        self.verticalHeader().setVisible(False)
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        header = self.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(_LABEL, QHeaderView.ResizeMode.Stretch)
        self._uids: list[str] = []
        self.itemChanged.connect(self._on_item_changed)

    def set_content(
        self, criteria: list[Criterion], nominals: dict[str, float]
    ) -> None:
        """Show criteria.

        Args:
            criteria: The setup's criteria.
            nominals: Criterion uid to nominal value from the last run.
        """
        selected = set(self.selected_uids())
        self.blockSignals(True)
        self.setRowCount(0)
        self._uids = [c.uid for c in criteria]
        self.setRowCount(len(criteria))
        for row, criterion in enumerate(criteria):
            check = QTableWidgetItem()
            check.setFlags(_SELECTABLE | Qt.ItemFlag.ItemIsUserCheckable)
            check.setCheckState(
                Qt.CheckState.Checked if criterion.enabled else Qt.CheckState.Unchecked
            )
            self.setItem(row, _ON, check)
            self._set_text(row, _LABEL, criterion.label or criterion.operand_type)
            self._set_text(row, _OPERAND, criterion.operand_type, editable=False)
            nominal = nominals.get(criterion.uid)
            text = "—" if nominal is None else f"{nominal:.5g}"
            self._set_text(row, _NOMINAL, text, editable=False)
            combo = QComboBox()
            combo.addItem("—", None)
            for op in LIMIT_OPERATORS:
                combo.addItem(op, op)
            combo.setCurrentIndex(max(0, combo.findData(criterion.limit_op)))
            combo.activated.connect(
                lambda _, c=combo, uid=criterion.uid: self.editRequested.emit(
                    uid, "limit_op", c.currentData()
                )
            )
            self.setCellWidget(row, _OP, combo)
            self._set_text(row, _LIMIT, _number(criterion.limit))
            self._set_text(row, _BUDGET, _number(criterion.budget))
            if criterion.uid in selected:
                self.selectRow(row)
        self.blockSignals(False)

    def _set_text(
        self, row: int, column: int, text: str, editable: bool = True
    ) -> None:
        item = QTableWidgetItem(text)
        flags = _SELECTABLE
        if editable:
            flags |= Qt.ItemFlag.ItemIsEditable
        item.setFlags(flags)
        self.setItem(row, column, item)

    def _on_item_changed(self, item: QTableWidgetItem) -> None:
        uid, column = self._uids[item.row()], item.column()
        if column == _ON:
            checked = item.checkState() == Qt.CheckState.Checked
            self.editRequested.emit(uid, "enabled", checked)
        elif column == _LABEL:
            self.editRequested.emit(uid, "label", item.text().strip())
        elif column in (_LIMIT, _BUDGET):
            attribute = "limit" if column == _LIMIT else "budget"
            text = item.text().strip().replace("−", "-")
            value = None
            if text and text != "—":
                try:
                    value = float(text)
                    if not math.isfinite(value):
                        raise ValueError
                except ValueError:
                    self.editRejected.emit(f"'{item.text()}' is not a number.")
                    return
            self.editRequested.emit(uid, attribute, value)

    def selected_uids(self) -> list[str]:
        """Return the uids of the selected criteria."""
        rows = sorted({i.row() for i in self.selectedIndexes()})
        return [self._uids[r] for r in rows if r < len(self._uids)]


def _number(value: float | None) -> str:
    return "" if value is None else f"{value:.6g}"
