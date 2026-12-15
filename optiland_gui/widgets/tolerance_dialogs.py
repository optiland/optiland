"""Dialogs of the tolerancing setup: add, bulk edit, tables and merge preview."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..services import tolerance_tables as tables
from ..services.tolerancing_model import DISTRIBUTIONS, ToleranceRow, new_uid
from ..services.tolerancing_units import (
    UNITS,
    family_of,
    is_available,
    to_core,
    to_display,
    unit_for,
)
from .tolerance_table import DIST_LABELS

if TYPE_CHECKING:
    from PySide6.QtCore import QSettings


def _buttons(dialog: QDialog, accept: str = "OK") -> QDialogButtonBox:
    box = QDialogButtonBox(
        QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
    )
    box.button(QDialogButtonBox.StandardButton.Ok).setText(accept)
    box.accepted.connect(dialog.accept)
    box.rejected.connect(dialog.reject)
    return box


def _parse(text: str) -> float | None:
    try:
        return float(text.strip().replace("−", "-"))
    except ValueError:
        return None


def _distribution_combo(keep: bool = False) -> QComboBox:
    combo = QComboBox()
    if keep:
        combo.addItem("Keep", None)
    for key in DISTRIBUTIONS:
        combo.addItem(DIST_LABELS[key], key)
    return combo


class AddToleranceDialog(QDialog):
    """Add one symmetric tolerance to one or all valid targets.

    Args:
        optic: The lens, read for targets and nominals.
        tolerance_type: A tolerance registry key.
        display_units: Column family to unit key.
        parent: Parent widget.
    """

    def __init__(
        self,
        optic: Any,
        tolerance_type: str,
        display_units: dict[str, str],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("TolDialog")
        label = tables.TYPE_LABELS.get(tolerance_type, tolerance_type)
        self.setWindowTitle(f"Add {label.lower()} tolerance")
        self.setMinimumWidth(360)
        self._optic = optic
        self._type = tolerance_type
        self._family = family_of(tolerance_type) or "conic"
        self._targets = tables.valid_targets(optic, tolerance_type)

        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.cmbTarget = QComboBox()
        if len(self._targets) > 1:
            self.cmbTarget.addItem(f"All {len(self._targets)} targets", -1)
        for index, (text, _) in enumerate(self._targets):
            self.cmbTarget.addItem(text, index)
        self.cmbUnit = QComboBox()
        for unit in UNITS[self._family]:
            nominal = tables.nominal_value(
                optic, tolerance_type, self._targets[0][1] if self._targets else {}
            )
            if is_available(unit, nominal):
                self.cmbUnit.addItem(unit.label, unit.key)
        default = unit_for(self._family, display_units.get(self._family)).key
        self.cmbUnit.setCurrentIndex(max(0, self.cmbUnit.findData(default)))
        self.txtLimit = QLineEdit()
        self.txtLimit.setPlaceholderText("symmetric limit, e.g. 0.05")
        self.cmbDist = _distribution_combo()
        form.addRow("Target:", self.cmbTarget)
        form.addRow("Limit ±:", self.txtLimit)
        form.addRow("Unit:", self.cmbUnit)
        form.addRow("Distribution:", self.cmbDist)
        layout.addLayout(form)
        if not self._targets:
            layout.addWidget(QLabel("This lens has no valid target for this type."))
        self.buttons = _buttons(self, "Add")
        layout.addWidget(self.buttons)
        self.txtLimit.textChanged.connect(self._update)
        self._update()

    def _update(self) -> None:
        value = _parse(self.txtLimit.text())
        ok = self.buttons.button(QDialogButtonBox.StandardButton.Ok)
        ok.setEnabled(bool(self._targets) and value is not None and value != 0)

    def rows(self) -> list[ToleranceRow]:
        """Return the new manual rows."""
        limit = abs(_parse(self.txtLimit.text()) or 0.0)
        chosen = self.cmbTarget.currentData()
        targets = self._targets if chosen == -1 else [self._targets[chosen]]
        key = self.cmbUnit.currentData()
        rows = []
        for _, target in targets:
            nominal = tables.nominal_value(self._optic, self._type, target)
            unit = unit_for(self._family, key)
            if not is_available(unit, nominal):
                continue
            core = to_core(limit, self._family, key, nominal)
            rows.append(
                ToleranceRow(
                    uid=new_uid(),
                    type=self._type,
                    target=dict(target),
                    minus=-core,
                    plus=core,
                    distribution=self.cmbDist.currentData(),
                )
            )
        return rows


class BulkEditDialog(QDialog):
    """Set enabled state, limits or distribution of several rows.

    Empty fields keep the current values. Limits are typed in each column
    family's display unit, so they are only offered for a single family.

    Args:
        count: Number of selected rows.
        unit_label: Display unit shared by all rows, or None if they differ.
        parent: Parent widget.
    """

    def __init__(
        self, count: int, unit_label: str | None, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self.setObjectName("TolDialog")
        self.setWindowTitle(f"Edit {count} tolerances")
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.cmbEnabled = QComboBox()
        for text, value in (("Keep", None), ("Enabled", True), ("Disabled", False)):
            self.cmbEnabled.addItem(text, value)
        self.txtMinus = QLineEdit()
        self.txtPlus = QLineEdit()
        for line in (self.txtMinus, self.txtPlus):
            line.setPlaceholderText("keep")
            line.setEnabled(unit_label is not None)
        self.cmbDist = _distribution_combo(keep=True)
        suffix = f" [{unit_label}]" if unit_label else " (mixed units)"
        form.addRow("Enabled:", self.cmbEnabled)
        form.addRow(f"Lower limit{suffix}:", self.txtMinus)
        form.addRow(f"Upper limit{suffix}:", self.txtPlus)
        form.addRow("Distribution:", self.cmbDist)
        layout.addLayout(form)
        layout.addWidget(QLabel("Typing only one limit mirrors it on symmetric rows."))
        layout.addWidget(_buttons(self, "Apply"))

    def changes(self) -> dict:
        """Return the fields to change; limits are in display units."""
        result = {}
        if self.cmbEnabled.currentData() is not None:
            result["enabled"] = self.cmbEnabled.currentData()
        for key, line in (("minus", self.txtMinus), ("plus", self.txtPlus)):
            value = _parse(line.text())
            if line.isEnabled() and value is not None:
                result[key] = value
        if self.cmbDist.currentData() is not None:
            result["distribution"] = self.cmbDist.currentData()
        return result


class TableEditorDialog(QDialog):
    """Edit one user grade table.

    Args:
        table: The table to start from.
        taken: Names of the other tables, which cannot be reused.
        parent: Parent widget.
    """

    def __init__(
        self,
        table: tables.GradeTable,
        taken: set[str],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("TolDialog")
        self.setWindowTitle("Grade table")
        self.setMinimumSize(520, 460)
        self._taken = taken
        self._table = table
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.txtName = QLineEdit(table.name)
        self.txtDescription = QLineEdit(table.description)
        form.addRow("Name:", self.txtName)
        form.addRow("Description:", self.txtDescription)
        layout.addLayout(form)

        self.grid = QTableWidget(len(tables.TYPE_LABELS), 4)
        self.grid.setHorizontalHeaderLabels(["Type", "Limit ±", "Unit", "Distribution"])
        self.grid.verticalHeader().setVisible(False)
        self.grid.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )
        for row, (key, label) in enumerate(tables.TYPE_LABELS.items()):
            item = QTableWidgetItem(label)
            item.setFlags(Qt.ItemFlag.ItemIsEnabled)
            self.grid.setItem(row, 0, item)
            self._fill_row(row, key, table.values.get(key))
        layout.addWidget(self.grid, 1)
        layout.addWidget(QLabel("Leave a limit empty to skip that type."))
        self.lblError = QLabel()
        self.lblError.setObjectName("TolError")
        layout.addWidget(self.lblError)
        layout.addWidget(_buttons(self, "Save"))

    def _fill_row(self, row: int, key: str, entry: Any) -> None:
        family = family_of(key) or "conic"
        units = QComboBox()
        for unit in UNITS[family]:
            units.addItem(unit.label, unit.key)
        dist = _distribution_combo()
        text = ""
        if entry is not None:
            data = entry if isinstance(entry, dict) else {"limit": entry}
            unit = unit_for(family, data.get("display_unit"))
            value = data.get("limit", data.get("plus"))
            if value is not None:
                shown = (
                    value if unit.of_nominal else to_display(value, family, unit.key)
                )
                text = f"{shown:.6g}"
            units.setCurrentIndex(units.findData(unit.key))
            dist.setCurrentIndex(dist.findData(data.get("distribution", "normal")))
        line = QLineEdit(text)
        if isinstance(entry, dict) and "limit" not in entry:
            line.setEnabled(False)  # asymmetric entries are kept as imported
            line.setToolTip("Asymmetric entry; edit it in the JSON file.")
        self.grid.setCellWidget(row, 1, line)
        self.grid.setCellWidget(row, 2, units)
        self.grid.setCellWidget(row, 3, dist)

    def table(self) -> tables.GradeTable:
        """Return the edited table.

        Raises:
            ValueError: If a name or a number is unusable.
        """
        name = self.txtName.text().strip()
        if name in self._taken:
            raise ValueError(f"A table named {name!r} already exists.")
        values = {}
        for row, key in enumerate(tables.TYPE_LABELS):
            line = self.grid.cellWidget(row, 1)
            if not line.isEnabled():
                values[key] = self._table.values[key]
                continue
            if not line.text().strip():
                continue
            number = _parse(line.text())
            if number is None:
                raise ValueError(f"'{line.text()}' is not a number.")
            family = family_of(key) or "conic"
            unit = unit_for(family, self.grid.cellWidget(row, 2).currentData())
            value = abs(number)
            if not unit.of_nominal:
                value = to_core(value, family, unit.key)
            values[key] = {
                "limit": value,
                "distribution": self.grid.cellWidget(row, 3).currentData(),
                "display_unit": unit.key,
            }
        return tables.parse_table(
            {
                "name": name,
                "description": self.txtDescription.text(),
                "values": values,
            }
        )

    def accept(self) -> None:
        """Close only when the table is valid."""
        try:
            self.table()
        except ValueError as exc:
            self.lblError.setText(str(exc))
            return
        super().accept()


class ApplyTableDialog(QDialog):
    """Pick a grade table to apply, and manage the user's own tables.

    Args:
        settings: Store of the user tables.
        parent: Parent widget.
    """

    def __init__(self, settings: QSettings, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("TolDialog")
        self.setWindowTitle("Apply grade table")
        self.setMinimumSize(520, 420)
        self._settings = settings
        self._examples = tables.load_example_tables()
        self._user = tables.load_user_tables(settings)

        layout = QVBoxLayout(self)
        self.list = QListWidget()
        layout.addWidget(self.list, 1)
        self.lblBanner = QLabel()
        self.lblBanner.setObjectName("TolBanner")
        self.lblBanner.setWordWrap(True)
        self.lblBanner.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        layout.addWidget(self.lblBanner)
        self.lblDetail = QLabel()
        self.lblDetail.setWordWrap(True)
        layout.addWidget(self.lblDetail)

        row = QHBoxLayout()
        self.btnNew = QPushButton("New…")
        self.btnDuplicate = QPushButton("Duplicate…")
        self.btnEdit = QPushButton("Edit…")
        self.btnDelete = QPushButton("Delete")
        self.btnImport = QPushButton("Import…")
        self.btnExport = QPushButton("Export…")
        for button, slot in (
            (self.btnNew, self._new),
            (self.btnDuplicate, self._duplicate),
            (self.btnEdit, self._edit),
            (self.btnDelete, self._delete),
            (self.btnImport, self._import),
            (self.btnExport, self._export),
        ):
            button.setAutoDefault(False)
            button.clicked.connect(lambda _=False, s=slot: s())
            row.addWidget(button)
        row.addStretch(1)
        layout.addLayout(row)
        self.buttons = _buttons(self, "Preview…")
        layout.addWidget(self.buttons)
        self.list.currentRowChanged.connect(self._show_current)
        self.list.itemDoubleClicked.connect(lambda _: self.accept())
        self._reload()

    def _all(self) -> list[tables.GradeTable]:
        return [*self._examples, *self._user]

    def selected_table(self) -> tables.GradeTable | None:
        """Return the highlighted table."""
        row = self.list.currentRow()
        return self._all()[row] if 0 <= row < len(self._all()) else None

    def _reload(self, select: str | None = None) -> None:
        self.list.clear()
        for table in self._all():
            self.list.addItem(table.name)
        names = [t.name for t in self._all()]
        self.list.setCurrentRow(names.index(select) if select in names else 0)

    def _show_current(self, *_: object) -> None:
        table = self.selected_table()
        own = table is not None and not table.builtin
        self.btnEdit.setEnabled(own)
        self.btnDelete.setEnabled(own)
        self.btnDuplicate.setEnabled(table is not None)
        self.btnExport.setEnabled(table is not None)
        if table is None:
            return
        self.lblBanner.setText(table.banner)
        self.lblBanner.setToolTip((table.source or {}).get("url", ""))
        self.lblBanner.setVisible(bool(table.banner))
        lines = [table.description] if table.description else []
        for key, entry in table.values.items():
            data = entry if isinstance(entry, dict) else {"limit": entry}
            family = family_of(key) or "conic"
            unit = unit_for(family, data.get("display_unit"))

            def show(value, unit=unit, family=family):
                if unit.of_nominal:
                    return f"{value:g}"
                return f"{to_display(value, family, unit.key):g}"

            size = (
                f"±{show(data['limit'])}"
                if "limit" in data
                else f"{show(data['minus'])} / {show(data['plus'])}"
            )
            lines.append(f"• {tables.TYPE_LABELS.get(key, key)}: {size} {unit.label}")
        self.lblDetail.setText("\n".join(lines))

    def _store(self, select: str | None) -> None:
        tables.save_user_tables(self._settings, self._user)
        self._reload(select)

    def _unique(self, name: str) -> str:
        names = {t.name for t in self._all()}
        candidate, number = name, 2
        while candidate in names:
            candidate, number = f"{name} {number}", number + 1
        return candidate

    def _open_editor(
        self, table: tables.GradeTable, replace: tables.GradeTable | None
    ) -> None:
        taken = {t.name for t in self._all() if t is not replace}
        dialog = TableEditorDialog(table, taken, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        edited = dialog.table()
        if replace is None:
            self._user.append(edited)
        else:
            self._user[self._user.index(replace)] = edited
        self._store(edited.name)

    def _new(self) -> None:
        self._open_editor(tables.GradeTable(self._unique("My table")), None)

    def _duplicate(self) -> None:
        source = self.selected_table()
        name = self._unique(f"{source.name} copy")
        copy = tables.GradeTable(name, dict(source.values), source.description)
        self._open_editor(copy, None)

    def _edit(self) -> None:
        table = self.selected_table()
        self._open_editor(table, table)

    def _delete(self) -> None:
        table = self.selected_table()
        if table is not None and not table.builtin:
            self._user.remove(table)
            self._store(None)

    def import_file(self, path: str) -> None:
        """Add the table in a JSON file to the user tables.

        Args:
            path: File with one table.
        """
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            table = tables.parse_table(data)
        except (OSError, ValueError) as exc:
            self.lblDetail.setText(f"Could not import: {exc}")
            return
        table.name = self._unique(table.name)
        self._user.append(table)
        self._store(table.name)

    def _import(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Import grade table", "", "JSON (*.json)"
        )
        if path:
            self.import_file(path)

    def _export(self) -> None:
        table = self.selected_table()
        path, _ = QFileDialog.getSaveFileName(
            self, "Export grade table", f"{table.name}.json", "JSON (*.json)"
        )
        if not path:
            return
        try:
            Path(path).write_text(
                json.dumps(table.to_dict(), indent=2), encoding="utf-8"
            )
        except OSError as exc:
            self.lblDetail.setText(f"Could not export: {exc}")


_BUCKET_LABELS = {
    tables.ADD: "Add",
    tables.UPDATE: "Update",
    tables.CONFLICT: "Conflict",
    tables.UNCHANGED: "Unchanged",
}


class MergeDialog(QDialog):
    """Preview a bulk set of tolerances before it is applied.

    Args:
        existing: Rows of the setup.
        incoming: The new rows.
        source: Source kind of the new set.
        source_name: Table or drawing name.
        display_units: Column family to unit key.
        skipped: Messages about entries the source could not provide.
        parent: Parent widget.
    """

    def __init__(
        self,
        existing: list[ToleranceRow],
        incoming: list[ToleranceRow],
        source: str,
        source_name: str,
        display_units: dict[str, str] | None = None,
        skipped: list[str] | None = None,
        parent: QWidget | None = None,
        notes_title: str = "Skipped",
    ) -> None:
        super().__init__(parent)
        self.setObjectName("TolDialog")
        self.setWindowTitle(f"Review changes — {source_name or source}")
        self.setMinimumSize(640, 460)
        self.source, self.source_name = source, source_name
        self._existing = existing
        self._units = display_units or {}
        self.entries = tables.compute_merge(existing, incoming)

        layout = QVBoxLayout(self)
        counts = {b: sum(e.bucket == b for e in self.entries) for b in tables.BUCKETS}
        filters = QHBoxLayout()
        self.filters: dict[str, QCheckBox] = {}
        for bucket in tables.BUCKETS:
            box = QCheckBox(f"{_BUCKET_LABELS[bucket]} ({counts[bucket]})")
            box.setChecked(bucket != tables.UNCHANGED)  # collapsed by default
            box.toggled.connect(lambda _: self._apply_filter())
            self.filters[bucket] = box
            filters.addWidget(box)
        filters.addStretch(1)
        layout.addLayout(filters)

        self.grid = QTableWidget(len(self.entries), 6)
        self.grid.setObjectName("TolMergeTable")
        self.grid.setHorizontalHeaderLabels(
            ["Status", "Type", "Target", "Current", "Incoming", "Take incoming"]
        )
        self.grid.verticalHeader().setVisible(False)
        header = self.grid.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        for row, entry in enumerate(self.entries):
            self._fill(row, entry)
        layout.addWidget(self.grid, 1)

        self.chkTakeAll = QCheckBox("Take all incoming")
        self.chkTakeAll.setToolTip("Replace every conflicting row with the new limits")
        self.chkTakeAll.setVisible(bool(counts[tables.CONFLICT]))
        self.chkTakeAll.toggled.connect(self._take_all)
        layout.addWidget(self.chkTakeAll)

        missing = tables.rows_missing_from(existing, self.entries, source, source_name)
        self.chkRemove = QCheckBox(
            f"Remove {len(missing)} rows from the previous "
            f"“{source_name or source}” that are not in this set"
        )
        self.chkRemove.setEnabled(bool(missing))
        layout.addWidget(self.chkRemove)
        if skipped:
            layout.addWidget(QLabel(f"{notes_title} ({len(skipped)}):"))
            notes = QListWidget()
            notes.addItems(skipped)
            notes.setMaximumHeight(90)
            layout.addWidget(notes)
        layout.addWidget(_buttons(self, "Apply"))
        self._apply_filter()

    def _limits(self, row: ToleranceRow | None) -> str:
        if row is None:
            return "—"
        family = family_of(row.type) or "conic"
        unit = unit_for(family, self._units.get(family))
        if unit.of_nominal:
            unit = unit_for(family)
        low = to_display(row.minus, family, unit.key)
        high = to_display(row.plus, family, unit.key)
        return f"{low:+.4g} / {high:+.4g} {unit.label}"

    def _fill(self, row: int, entry: tables.MergeEntry) -> None:
        new = entry.incoming
        cells = (
            _BUCKET_LABELS[entry.bucket],
            tables.TYPE_LABELS.get(new.type, new.type),
            tables.target_label(new.target),
            self._limits(entry.existing),
            self._limits(new),
        )
        for column, text in enumerate(cells):
            item = QTableWidgetItem(text)
            item.setFlags(Qt.ItemFlag.ItemIsEnabled)
            self.grid.setItem(row, column, item)
        if entry.bucket == tables.CONFLICT:
            box = QCheckBox("Take incoming")
            box.setToolTip("Unchecked keeps your value.")
            box.toggled.connect(lambda on, e=entry: setattr(e, "take_incoming", on))
            self.grid.setCellWidget(row, 5, box)

    def _take_all(self, take: bool) -> None:
        for row in range(self.grid.rowCount()):
            box = self.grid.cellWidget(row, 5)
            if box is not None:
                box.setChecked(take)

    def _apply_filter(self) -> None:
        for row, entry in enumerate(self.entries):
            self.grid.setRowHidden(row, not self.filters[entry.bucket].isChecked())

    @property
    def remove_missing(self) -> bool:
        """Whether rows absent from the new set should be removed."""
        return self.chkRemove.isEnabled() and self.chkRemove.isChecked()

    @property
    def has_changes(self) -> bool:
        """Whether applying would change anything."""
        return self.remove_missing or any(
            e.bucket in (tables.ADD, tables.UPDATE) or e.take_incoming
            for e in self.entries
        )
