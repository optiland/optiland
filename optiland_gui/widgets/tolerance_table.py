"""Table of tolerances: a model, its delegates and the view."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import (
    QAbstractItemModel,
    QAbstractTableModel,
    QModelIndex,
    Qt,
    Signal,
)
from PySide6.QtGui import QAction, QBrush, QColor, QFont, QLinearGradient, QPainter
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QHeaderView,
    QMenu,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QTableView,
    QWidget,
)

from ..services.tolerance_tables import (
    TYPE_LABELS,
    group_of,
    group_title,
    nominal_value,
    phase_of,
    target_label,
)
from ..services.tolerancing_model import DISTRIBUTIONS
from ..services.tolerancing_units import (
    UNITS,
    family_of,
    is_available,
    to_core,
    to_display,
    unit_for,
)

if TYPE_CHECKING:
    from ..services.tolerancing_model import ToleranceRow, ToleranceSetup

(
    COL_ENABLED,
    COL_TYPE,
    COL_TARGET,
    COL_LINK,
    COL_MINUS,
    COL_PLUS,
    COL_UNIT,
    COL_DIST,
    COL_SOURCE,
    COL_SENS,
) = range(10)

HEADERS = (
    "",
    "Type",
    "Target",
    "±",
    "−",
    "+",
    "Unit",
    "Distribution",
    "Source",
    "Sensitivity",
)
DIST_LABELS = {
    "normal": "Normal",
    "uniform": "Uniform",
    "parabolic": "Parabolic",
    "end_point": "End point",
}
SOURCE_LABELS = {
    "manual": "Manual",
    "table": "Table",
    "drawing": "Drawing",
    "inverse": "Inverse",
}
#: Amber to red; deliberately not the selection blue.
HEAT_LOW, HEAT_HIGH = QColor("#F5A623"), QColor("#E5484D")
ERROR_BRUSH = QBrush(QColor(229, 72, 77, 90))
ShareRole = Qt.ItemDataRole.UserRole + 1
UidRole = Qt.ItemDataRole.UserRole + 2
StaleRole = Qt.ItemDataRole.UserRole + 3


def _desaturated(color: QColor) -> QColor:
    hue, saturation, value, _ = color.getHsv()
    return QColor.fromHsv(hue, saturation // 5, value * 3 // 4)


@dataclass
class _Group:
    key: tuple[int, int]
    title: str


def is_symmetric(row: ToleranceRow) -> bool:
    """Return whether the limits mirror each other.

    Args:
        row: A tolerance.
    """
    return math.isclose(row.minus, -row.plus, rel_tol=1e-9, abs_tol=1e-15)


class ToleranceTableModel(QAbstractTableModel):
    """Rows of a ``ToleranceSetup``, optionally under surface headers.

    The model never writes to the setup; edits are emitted as signals.

    Signals:
        editRequested (str, str, object): Row uid, field name (``enabled``,
            ``minus``, ``plus``, ``distribution``) and new core value.
        editRejected (str): Why typed text was not accepted.
    """

    editRequested = Signal(str, str, object)
    editRejected = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._optic: Any = None
        self._rows: list[ToleranceRow] = []
        self._units: dict[str, str] = {}
        self._errors: dict[str, str] = {}
        self._shares: dict[str, float] = {}
        self._stale = False
        self._items: list[_Group | ToleranceRow] = []
        self.grouped = True
        self.collapsed: set[tuple[int, int]] = set()
        #: Uids the user unlocked although their limits are still symmetric.
        self.unlocked: set[str] = set()

    def set_content(
        self,
        optic: Any,
        setup: ToleranceSetup,
        errors: dict[str, str],
        shares: dict[str, float],
        stale: bool = False,
    ) -> None:
        """Show a setup.

        Args:
            optic: The lens, read for labels and nominals.
            setup: The setup.
            errors: Row uid to reason for rows that will not run.
            shares: Row uid to relative sensitivity, 0 to 1.
            stale: Whether the sensitivity result is out of date.
        """
        self.beginResetModel()
        self._optic = optic
        self._rows = list(setup.rows)
        self._units = dict(setup.display_units)
        self._errors = dict(errors)
        self._shares = dict(shares)
        self._stale = stale
        self._rebuild()
        self.endResetModel()

    def set_grouped(self, grouped: bool) -> None:
        """Switch between grouped and flat view."""
        self.beginResetModel()
        self.grouped = grouped
        self._rebuild()
        self.endResetModel()

    def set_shares(self, shares: dict[str, float], stale: bool = False) -> None:
        """Update only the sensitivity column.

        Args:
            shares: Row uid to relative sensitivity, 0 to 1.
            stale: Whether the sensitivity result is out of date.
        """
        self._shares = dict(shares)
        self._stale = stale
        if self._items:
            self.dataChanged.emit(
                self.index(0, COL_SENS), self.index(len(self._items) - 1, COL_SENS)
            )

    def toggle_group(self, row: int) -> None:
        """Collapse or expand the group header at ``row``."""
        item = self._items[row]
        if isinstance(item, _Group):
            self.beginResetModel()
            self.collapsed ^= {item.key}
            self._rebuild()
            self.endResetModel()

    def _rebuild(self) -> None:
        types = list(TYPE_LABELS)

        def order(row: ToleranceRow) -> tuple:
            return (
                group_of(row.target),
                phase_of(row.type),
                types.index(row.type) if row.type in types else len(types),
                str(row.target.get("axis", "")),
            )

        ordered = sorted(self._rows, key=order)
        if not self.grouped:
            self._items = list(ordered)
            return
        groups: dict[tuple[int, int], list[ToleranceRow]] = {}
        for row in ordered:
            groups.setdefault(group_of(row.target), []).append(row)
        self._items = []
        for key, members in groups.items():
            marker = "▸" if key in self.collapsed else "▾"
            title = group_title(self._optic, key, len(members))
            self._items.append(_Group(key, f"{marker}  {title}"))
            if key not in self.collapsed:
                self._items.extend(members)

    # -- lookup ---------------------------------------------------------
    def is_group(self, row: int) -> bool:
        """Return whether a model row is a group header."""
        return isinstance(self._items[row], _Group)

    def row_at(self, row: int) -> ToleranceRow | None:
        """Return the tolerance shown at a model row, or None."""
        if not 0 <= row < len(self._items) or self.is_group(row):
            return None
        return self._items[row]

    def row_of(self, uid: str) -> int | None:
        """Return the model row that shows a tolerance, or None."""
        return next(
            (
                i
                for i, item in enumerate(self._items)
                if not isinstance(item, _Group) and item.uid == uid
            ),
            None,
        )

    def reveal(self, uid: str) -> None:
        """Expand the group that holds a tolerance."""
        row = next((r for r in self._rows if r.uid == uid), None)
        if row is not None and group_of(row.target) in self.collapsed:
            self.beginResetModel()
            self.collapsed.discard(group_of(row.target))
            self._rebuild()
            self.endResetModel()

    def error_of(self, uid: str) -> str | None:
        """Return why a row is invalid, or None."""
        return self._errors.get(uid)

    def is_linked(self, row: ToleranceRow) -> bool:
        """Return whether typing one limit mirrors the other."""
        return is_symmetric(row) and row.uid not in self.unlocked

    def unit_and_context(self, row: ToleranceRow) -> tuple[str, str, float | None]:
        """Return ``(family, unit key, nominal)`` used to show a row."""
        family = family_of(row.type) or "conic"
        nominal = nominal_value(self._optic, row.type, row.target)
        unit = unit_for(family, self._units.get(family))
        if not is_available(unit, nominal):
            unit = unit_for(family)
        return family, unit.key, nominal

    # -- Qt model -------------------------------------------------------
    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:  # noqa: B008, N802
        """Return the number of visible rows."""
        return 0 if parent.isValid() else len(self._items)

    def columnCount(self, parent: QModelIndex = QModelIndex()) -> int:  # noqa: B008, N802
        """Return the number of columns."""
        return 0 if parent.isValid() else len(HEADERS)

    def headerData(  # noqa: N802
        self, section: int, orientation: Qt.Orientation, role: int = Qt.DisplayRole
    ) -> Any:
        """Return column titles."""
        if orientation != Qt.Orientation.Horizontal:
            return None
        if role == Qt.ItemDataRole.DisplayRole:
            return HEADERS[section]
        unit_columns = (COL_MINUS, COL_PLUS, COL_UNIT)
        if role == Qt.ItemDataRole.ToolTipRole and section in unit_columns:
            return "Right-click to change display units"
        return None

    def flags(self, index: QModelIndex) -> Qt.ItemFlag:
        """Return which cells are editable or checkable."""
        if not index.isValid():
            return Qt.ItemFlag.NoItemFlags
        flags = Qt.ItemFlag.ItemIsEnabled
        if self.is_group(index.row()):
            return flags
        flags |= Qt.ItemFlag.ItemIsSelectable
        if index.column() == COL_ENABLED:
            flags |= Qt.ItemFlag.ItemIsUserCheckable
        if index.column() in (COL_MINUS, COL_PLUS, COL_DIST):
            flags |= Qt.ItemFlag.ItemIsEditable
        return flags

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole) -> Any:
        """Return cell contents."""
        if not index.isValid():
            return None
        item, column = self._items[index.row()], index.column()
        if isinstance(item, _Group):
            if role == Qt.ItemDataRole.DisplayRole and column == COL_ENABLED:
                return item.title
            if role == Qt.ItemDataRole.FontRole:
                font = QFont()
                font.setBold(True)
                return font
            return None
        if role == UidRole:
            return item.uid
        if role == ShareRole:
            return self._shares.get(item.uid) if column == COL_SENS else None
        if role == StaleRole:
            return self._stale
        if role == Qt.ItemDataRole.BackgroundRole:
            flagged = column in (COL_TARGET, COL_MINUS, COL_PLUS)
            return ERROR_BRUSH if flagged and item.uid in self._errors else None
        if role == Qt.ItemDataRole.ToolTipRole:
            return self._tooltip(item, column)
        if role == Qt.ItemDataRole.CheckStateRole and column == COL_ENABLED:
            return Qt.CheckState.Checked if item.enabled else Qt.CheckState.Unchecked
        if role == Qt.ItemDataRole.TextAlignmentRole:
            if column in (COL_MINUS, COL_PLUS):
                return int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            return int(Qt.AlignmentFlag.AlignCenter) if column == COL_LINK else None
        if role in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.EditRole):
            return self._text(item, column, role)
        return None

    def _tooltip(self, row: ToleranceRow, column: int) -> str | None:
        if row.uid in self._errors:
            return self._errors[row.uid]
        if column == COL_LINK:
            return (
                "Symmetric: typing one limit sets both. Click to unlock."
                if self.is_linked(row)
                else "Asymmetric limits. Click to mirror them."
            )
        if column == COL_SOURCE and row.source_name:
            return row.source_name
        share = self._shares.get(row.uid)
        if column == COL_SENS and share is not None:
            old = " (out of date)" if self._stale else ""
            return f"{share:.0%} of the most sensitive tolerance{old}"
        return None

    def _text(self, row: ToleranceRow, column: int, role: int) -> str | None:
        if column == COL_TYPE:
            return TYPE_LABELS.get(row.type, row.type)
        if column == COL_TARGET:
            return target_label(row.target)
        if column == COL_LINK:
            return "±" if self.is_linked(row) else "≠"
        if column in (COL_MINUS, COL_PLUS):
            family, key, nominal = self.unit_and_context(row)
            value = row.minus if column == COL_MINUS else row.plus
            shown = to_display(value, family, key, nominal)
            if role == Qt.ItemDataRole.EditRole:
                return f"{shown:.6g}"
            sign = "+" if column == COL_PLUS and shown > 0 else ""
            return f"{sign}{shown:.5g}"
        if column == COL_UNIT:
            family, key, _ = self.unit_and_context(row)
            return unit_for(family, key).label
        if column == COL_DIST:
            if role == Qt.ItemDataRole.EditRole:
                return row.distribution
            return DIST_LABELS.get(row.distribution, row.distribution)
        if column == COL_SOURCE:
            label = SOURCE_LABELS.get(row.source, row.source)
            return f"{label} *" if row.edited else label
        return None

    def setData(  # noqa: N802
        self, index: QModelIndex, value: Any, role: int = Qt.ItemDataRole.EditRole
    ) -> bool:
        """Turn a typed value or check state into an edit request."""
        row = self.row_at(index.row()) if index.isValid() else None
        if row is None:
            return False
        column = index.column()
        if role == Qt.ItemDataRole.CheckStateRole and column == COL_ENABLED:
            checked = Qt.CheckState(value) == Qt.CheckState.Checked
            self.editRequested.emit(row.uid, "enabled", checked)
            return True
        if role != Qt.ItemDataRole.EditRole:
            return False
        if column == COL_DIST:
            if value not in DISTRIBUTIONS or value == row.distribution:
                return False
            self.editRequested.emit(row.uid, "distribution", value)
            return True
        if column not in (COL_MINUS, COL_PLUS):
            return False
        if str(value).strip() == self._text(row, column, Qt.ItemDataRole.EditRole):
            return False  # unchanged; do not round the stored value
        try:
            number = float(str(value).strip().replace("−", "-"))
            if not math.isfinite(number):
                raise ValueError
        except ValueError:
            self.editRejected.emit(f"'{value}' is not a number.")
            return False
        family, key, nominal = self.unit_and_context(row)
        core = to_core(number, family, key, nominal)
        field = "minus" if column == COL_MINUS else "plus"
        self.editRequested.emit(row.uid, field, core)
        return True


class InvalidCellDelegate(QStyledItemDelegate):
    """Overlays flagged cells; a stylesheet would hide ``BackgroundRole``."""

    def paint(
        self, painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex
    ) -> None:
        """Paint the cell, then the error tint and underline."""
        super().paint(painter, option, index)
        brush = index.data(Qt.ItemDataRole.BackgroundRole)
        if brush is None:
            return
        painter.fillRect(option.rect, brush)
        underline = option.rect.adjusted(0, option.rect.height() - 2, 0, 0)
        painter.fillRect(underline, HEAT_HIGH)


class SensitivityBarDelegate(QStyledItemDelegate):
    """Amber-to-red bar on a dark track, readable on selected rows."""

    def paint(
        self, painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex
    ) -> None:
        """Paint the cell background, then the bar."""
        super().paint(painter, option, index)
        share = index.data(ShareRole)
        if share is None:
            return
        share = min(max(float(share), 0.0), 1.0)
        track = option.rect.adjusted(6, 6, -6, -6)
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        # translucent grey reads on light, dark and selected rows alike
        painter.setPen(QColor(128, 128, 128, 140))
        painter.setBrush(QColor(128, 128, 128, 45))
        painter.drawRoundedRect(track, 3, 3)
        if share > 0:
            fill = track.adjusted(1, 1, -1, -1)
            fill.setWidth(max(3, int(fill.width() * share)))
            gradient = QLinearGradient(track.left(), 0, track.right(), 0)
            stale = bool(index.data(StaleRole))
            for position, color in ((0.0, HEAT_LOW), (1.0, HEAT_HIGH)):
                gradient.setColorAt(position, _desaturated(color) if stale else color)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(gradient)
            painter.drawRoundedRect(fill, 2, 2)
            if stale:
                hatch = QBrush(QColor(0, 0, 0, 160), Qt.BrushStyle.BDiagPattern)
                painter.setBrush(hatch)
                painter.drawRoundedRect(fill, 2, 2)
        painter.restore()


class DistributionDelegate(QStyledItemDelegate):
    """Edits the distribution column with a combo box."""

    def createEditor(  # noqa: N802
        self, parent: QWidget, option: QStyleOptionViewItem, index: QModelIndex
    ) -> QComboBox:
        """Return the combo box."""
        combo = QComboBox(parent)
        for key in DISTRIBUTIONS:
            combo.addItem(DIST_LABELS[key], key)
        combo.activated.connect(lambda _: self._commit(combo))
        return combo

    def _commit(self, combo: QComboBox) -> None:
        self.commitData.emit(combo)
        self.closeEditor.emit(combo)

    def setEditorData(self, editor: QComboBox, index: QModelIndex) -> None:  # noqa: N802
        """Select the current distribution."""
        editor.setCurrentIndex(editor.findData(index.data(Qt.ItemDataRole.EditRole)))

    def setModelData(  # noqa: N802
        self, editor: QComboBox, model: QAbstractItemModel, index: QModelIndex
    ) -> None:
        """Store the chosen key."""
        model.setData(index, editor.currentData(), Qt.ItemDataRole.EditRole)


class ToleranceTableView(QTableView):
    """View of a ``ToleranceTableModel``.

    Signals:
        unitRequested (str, str): Column family and unit key chosen from the
            header context menu.
        linkToggled (str): Uid whose symmetry lock was clicked.
        deleteRequested (): The Delete key was pressed.
    """

    unitRequested = Signal(str, str)
    linkToggled = Signal(str)
    deleteRequested = Signal()

    def __init__(self, model: ToleranceTableModel, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("TolTable")
        self.setModel(model)
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setAlternatingRowColors(True)
        self.setShowGrid(False)
        self.setWordWrap(False)
        self.verticalHeader().setVisible(False)
        self.verticalHeader().setDefaultSectionSize(26)
        header = self.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        header.setMinimumSectionSize(24)
        header.setStretchLastSection(True)
        header.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        header.customContextMenuRequested.connect(self._show_unit_menu)
        for column, width in enumerate((30, 118, 66, 28, 66, 66, 76, 92, 70, 80)):
            self.setColumnWidth(column, width)
        self.setItemDelegate(InvalidCellDelegate(self))
        self.setItemDelegateForColumn(COL_DIST, DistributionDelegate(self))
        self.setItemDelegateForColumn(COL_SENS, SensitivityBarDelegate(self))
        model.modelReset.connect(self._apply_spans)
        self.clicked.connect(self._on_clicked)

    def _apply_spans(self) -> None:
        self.clearSpans()
        model = self.model()
        for row in range(model.rowCount()):
            if model.is_group(row):
                self.setSpan(row, 0, 1, model.columnCount())

    def _on_clicked(self, index: QModelIndex) -> None:
        model = self.model()
        if model.is_group(index.row()):
            model.toggle_group(index.row())
        elif index.column() == COL_LINK:
            self.linkToggled.emit(index.data(UidRole))

    def unit_menu(self) -> QMenu:
        """Return the display unit menu, one submenu per column family shown."""
        menu = QMenu(self)
        model = self.model()
        current: dict[str, str] = {}
        for index in range(model.rowCount()):
            row = model.row_at(index)
            if row is not None:
                family, key, _ = model.unit_and_context(row)
                current[family] = key
        for family, key in current.items():
            if len(UNITS[family]) < 2:
                continue
            submenu = menu.addMenu(f"{family.capitalize()} unit")
            for unit in UNITS[family]:
                action = QAction(unit.label, submenu)
                action.setCheckable(True)
                action.setChecked(unit.key == key)
                action.triggered.connect(
                    lambda _=False, f=family, k=unit.key: self.unitRequested.emit(f, k)
                )
                submenu.addAction(action)
        return menu

    def _show_unit_menu(self, position) -> None:
        menu = self.unit_menu()
        if menu.actions():
            menu.exec(self.horizontalHeader().mapToGlobal(position))

    def keyPressEvent(self, event) -> None:  # noqa: N802
        """Delete removes the selected rows."""
        if event.key() == Qt.Key.Key_Delete:
            self.deleteRequested.emit()
            return
        super().keyPressEvent(event)

    def selected_uids(self) -> list[str]:
        """Return the uids of the selected tolerances."""
        rows = sorted({i.row() for i in self.selectionModel().selectedIndexes()})
        model = self.model()
        return [model.row_at(r).uid for r in rows if model.row_at(r) is not None]

    def select_uid(self, uid: str) -> None:
        """Select and scroll to a tolerance, expanding its group."""
        model = self.model()
        model.reveal(uid)
        row = model.row_of(uid)
        if row is not None:
            self.selectRow(row)
            self.scrollTo(model.index(row, COL_TYPE))
