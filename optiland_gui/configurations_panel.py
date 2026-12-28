"""The Configurations panel: one table with values, goals and results."""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import (
    QEvent,
    QItemSelectionModel,
    QModelIndex,
    QPoint,
    QRect,
    Qt,
    QTimer,
)
from PySide6.QtGui import QAction, QCursor
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QStackedLayout,
    QVBoxLayout,
    QWidget,
)

from .configurations.model import Freedom
from .configurations.parameters import list_parameters
from .optimization_panel import AddOperandDialog
from .services.configuration_results import ConfigurationEvaluator
from .utils.variants import set_variant
from .widgets.configuration_cells import GOAL, PARAMETER
from .widgets.configuration_forms import (
    BoundsForm,
    ParameterPicker,
    WeightForm,
    ZoomButton,
    open_form,
)
from .widgets.configuration_model import ConfigurationTableModel
from .widgets.configuration_table import ConfigurationTable

if TYPE_CHECKING:
    from .configurations.model import ParameterKey
    from .optiland_connector import OptilandConnector
    from .widgets.configuration_cells import TableRow

_PURPOSE = (
    "Use configurations for zoom positions, scan angles or conjugates of one lens."
)
_NO_ROWS = (
    "All values are the same in every configuration. "
    "Add a parameter, such as a thickness, to let it differ."
)
_NO_OPERANDS = "Add an operand to give each configuration its own target."
_WEIGHT_NOTE = (
    "Multiplies the weight of every operand of this configuration. "
    "Weight 2 counts four times in the merit, because the merit adds squares."
)


def _table_page(table: ConfigurationTable) -> tuple[QWidget, QLabel, QLabel]:
    """Return the page of the table, with its two hints above it."""
    page = QWidget()
    column = QVBoxLayout(page)
    column.setContentsMargins(4, 4, 4, 4)
    column.setSpacing(6)
    hints = [QLabel(_NO_ROWS), QLabel(_NO_OPERANDS)]
    for hint in hints:
        hint.setObjectName("OptMonitorMuted")
        hint.setWordWrap(True)
        column.addWidget(hint)
    column.addWidget(table, 1)
    return page, *hints


def _ask_operand(connector: OptilandConnector, parent: QWidget) -> None:
    """Add the operand that the user describes, unless they cancel."""
    dialog = AddOperandDialog(connector, parent=parent)
    if dialog.exec() == QDialog.DialogCode.Accepted:
        connector.add_optimization_operand(dialog.get_operand_dict())


class ConfigurationsPanel(QWidget):
    """Edits the configurations of the open lens.

    Args:
        connector: The connector of the application.

    Attributes:
        commands: The actions of the context bar, the menus and the command
            palette, by name.
        evaluator: Computes the results while the panel is visible.
    """

    def __init__(self, connector: OptilandConnector) -> None:
        super().__init__()
        self.setObjectName("ConfigurationsPanel")
        self._connector = connector
        self.service = connector.configurations
        self.evaluator = ConfigurationEvaluator(connector)
        self.model = ConfigurationTableModel(connector, self.evaluator)
        self.table = ConfigurationTable(self.model)
        self.commands = self._create_commands()
        self._popup: QWidget | None = None
        self._build()

        self.evaluator.changed.connect(self.model.refresh_results)
        self.table.names.sectionClicked.connect(self._activate_column)
        self.table.names.renamed.connect(self._rename)
        self.table.names.customContextMenuRequested.connect(self._open_header_menu)
        self.table.verticalHeader().customContextMenuRequested.connect(
            self._open_row_menu
        )
        self.table.customContextMenuRequested.connect(self._open_cell_menu)
        self.table.values.markerClicked.connect(self._toggle_free)
        self.table.copyRequested.connect(self.copy)
        self.table.pasteRequested.connect(self.paste)
        self.table.addOperandRequested.connect(
            lambda: _ask_operand(self._connector, self)
        )

        # An undo step restores lens, table and variables one after the other,
        # so the table is read once after all of them.
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.refresh)
        for signal in (
            self.service.changed,
            self.service.blockerChanged,
            connector.document_state.committed,
            connector.optimizationVariablesChanged,
            connector.optimization_service.definitionsRestored,
        ):
            signal.connect(lambda *_: self._timer.start())
        self.refresh()

    def _build(self) -> None:
        empty = QWidget()
        purpose = QLabel(_PURPOSE)
        purpose.setWordWrap(True)
        purpose.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.first_button = QPushButton("Add configuration")
        set_variant(self.first_button, "primary")
        self.first_button.clicked.connect(self.commands["configuration_add"].trigger)
        self.zoom_button = ZoomButton(self._connector)
        column = QVBoxLayout(empty)
        column.addStretch(1)
        column.addWidget(purpose)
        column.addSpacing(8)
        buttons = QHBoxLayout()
        buttons.setAlignment(Qt.AlignmentFlag.AlignCenter)
        buttons.addWidget(self.first_button)
        buttons.addWidget(self.zoom_button)
        column.addLayout(buttons)
        column.addStretch(1)

        content, self.hint, self.operand_hint = _table_page(self.table)
        self._pages = QStackedLayout(self)
        self._pages.addWidget(empty)
        self._pages.addWidget(content)

    def _create_commands(self) -> dict[str, QAction]:
        entries = (
            ("configuration_add", "Add configuration", "", self._add),
            ("configuration_duplicate", "Duplicate", "", self._duplicate),
            ("configuration_delete", "Delete", "", self._delete),
            ("configuration_parameter", "Add parameter", "", self.pick_parameter),
            ("configuration_next", "Next configuration", "Ctrl+PgDown", self._next),
            (
                "configuration_previous",
                "Previous configuration",
                "Ctrl+PgUp",
                self._previous,
            ),
        )
        commands = {}
        for name, text, shortcut, slot in entries:
            command = commands[name] = QAction(text, self)
            command.setShortcut(shortcut)
            command.triggered.connect(lambda _checked=False, run=slot: run())
        return commands

    # ------------------------------------------------------------------
    # State
    # ------------------------------------------------------------------

    def refresh(self) -> None:
        """Show the present table."""
        table = self.service.configurations
        self.model.refresh()
        self._pages.setCurrentIndex(int(not table.is_single))
        self.hint.setVisible(not table.rows)
        operands = self._connector.optimization_service.get_operands()
        self.operand_hint.setVisible(not operands)
        if not table.is_single:
            self.table.add_operand.setEnabled(not self.service.blocker)
        for name, command in self.commands.items():
            command.setEnabled(name == "configuration_add" or not table.is_single)
        self.table.names.viewport().update()

    def changeEvent(self, event: QEvent) -> None:
        """Repaint the header, which takes its colours from the theme."""
        super().changeEvent(event)
        if event.type() == QEvent.Type.StyleChange:
            self.table.names.viewport().update()

    # ------------------------------------------------------------------
    # Configurations
    # ------------------------------------------------------------------

    def _add(self) -> None:
        self.service.add()

    def _duplicate(self) -> None:
        self.service.add(self.service.configurations.active_id)

    def _delete(self) -> None:
        self.service.remove(self.service.configurations.active_id)

    def _next(self) -> None:
        self.service.activate_neighbour(1)

    def _previous(self) -> None:
        self.service.activate_neighbour(-1)

    def _activate_column(self, column: int) -> None:
        self.service.activate(self.model.configuration(column).id)

    def _rename(self, column: int, name: str) -> None:
        self.service.update(self.model.configuration(column).id, name=name)

    def _open_header_menu(self, position: QPoint) -> None:
        column = self.table.names.logicalIndexAt(position)
        if column >= 0:
            self._popup_menu(self.header_menu(column))

    def header_menu(self, column: int) -> QMenu:
        """Return the menu of a configuration."""
        service, item = self.service, self.model.configuration(column)
        menu = QMenu(self)
        menu.setToolTipsVisible(True)
        menu.addAction("Rename", lambda: self.table.names.edit(column))
        weight = menu.addAction("Weight…", lambda: self._edit_weight(column))
        weight.setToolTip(_WEIGHT_NOTE)
        include = menu.addAction("Include in optimization")
        include.setCheckable(True)
        include.setChecked(item.enabled)
        include.triggered.connect(lambda on: service.update(item.id, enabled=on))
        menu.addSeparator()
        left = menu.addAction("Move left", lambda: service.move(item.id, -1))
        left.setEnabled(column > 0)
        right = menu.addAction("Move right", lambda: service.move(item.id, 1))
        right.setEnabled(column < self.model.columnCount() - 1)
        menu.addSeparator()
        menu.addAction("Duplicate", lambda: service.add(item.id))
        menu.addAction("Delete", lambda: service.remove(item.id))
        return menu

    def _edit_weight(self, column: int) -> None:
        item, names = self.model.configuration(column), self.table.names
        form = WeightForm(f"Weight of {item.name}", item.weight)
        form.setToolTip(_WEIGHT_NOTE)
        form.submitted.connect(
            lambda weight: self.service.update(item.id, weight=weight)
        )
        area = QRect(
            names.sectionViewportPosition(column),
            0,
            names.sectionSize(column),
            names.height(),
        )
        self._show_form(form, names.viewport(), area)

    # ------------------------------------------------------------------
    # Rows
    # ------------------------------------------------------------------

    def pick_parameter(self) -> None:
        """Open the list of values that can differ."""
        optic, known = self._connector.get_optic(), self.service.configurations.keys
        entries = [
            (p, "Already in the table" if p.key in known else p.blocked_by(optic) or "")
            for p in list_parameters(optic)
        ]
        picker = self._popup = ParameterPicker(entries, self)
        picker.picked.connect(self._add_row)
        picker.open_at(QCursor.pos())

    def _add_row(self, key: ParameterKey) -> None:
        if self.service.cells.add_row(key):
            self.refresh()
            row = next(
                r for r in range(self.model.rowCount()) if self.model.row(r).key == key
            )
            self.table.setCurrentIndex(self.model.index(row, 0))

    def _toggle_free(self, index: QModelIndex) -> None:
        cell = self.model.cell(index)
        freedom = Freedom() if cell.freedom is None else None
        self._set_freedom(index, freedom)

    def _set_freedom(self, index: QModelIndex, freedom: Freedom | None) -> None:
        key = self.model.row(index.row()).key
        member = self.model.configuration(index.column()).id
        self.service.cells.set_freedom(key, freedom, (member,))

    def _open_row_menu(self, position: QPoint) -> None:
        index = self.model.index(
            self.table.verticalHeader().logicalIndexAt(position), 0
        )
        menu = self.row_menu(self.model.row(index.row())) if index.isValid() else None
        if menu is not None:
            self._popup_menu(menu)

    def row_menu(self, row: TableRow) -> QMenu | None:
        """Return the menu of a row label, None if it has none."""
        menu = QMenu(self)
        if row.kind == PARAMETER:
            self._add_row_actions(menu, row, self.service.configurations.active_id)
        elif row.kind == GOAL:
            self._add_share_goal(menu, row, self.service.configurations.active_id)
        return None if menu.isEmpty() else menu

    def _add_row_actions(self, menu: QMenu, row: TableRow, source: str) -> None:
        cells, name = (
            self.service.cells,
            self.service.configurations.configuration(source).name,
        )
        if row.freeable:
            menu.addAction(
                "Free in all", lambda: cells.set_free_everywhere(row.key, True)
            )
            menu.addAction(
                "Fix in all", lambda: cells.set_free_everywhere(row.key, False)
            )
        if not row.reason:
            menu.addAction(
                f"Copy value of {name} to all",
                lambda: cells.copy_value(row.key, source),
            )
        menu.addAction("Same in all configurations", lambda: cells.remove_row(row.key))

    # ------------------------------------------------------------------
    # Cells
    # ------------------------------------------------------------------

    def _open_cell_menu(self, position: QPoint) -> None:
        index = self.table.indexAt(position)
        menu = self.cell_menu(index) if index.isValid() else None
        if menu is not None:
            self._popup_menu(menu)

    def cell_menu(self, index: QModelIndex) -> QMenu | None:
        """Return the menu of a cell, None if it has none."""
        row = self.model.row(index.row())
        menu = QMenu(self)
        if row.kind == PARAMETER:
            self._fill_parameter_menu(menu, index, row)
        elif row.kind == GOAL:
            self._fill_goal_menu(menu, index, row)
        return None if menu.isEmpty() else menu

    def _fill_parameter_menu(
        self, menu: QMenu, index: QModelIndex, row: TableRow
    ) -> None:
        cell = self.model.cell(index)
        if row.freeable and cell is not None:
            free = cell.freedom is not None
            menu.addAction(
                "Fix" if free else "Free for optimization",
                lambda: self._toggle_free(index),
            )
            menu.addAction("Bounds…", lambda: self._edit_bounds(index))
            menu.addSeparator()
        self._add_row_actions(menu, row, self.model.configuration(index.column()).id)

    def _edit_bounds(self, index: QModelIndex) -> None:
        row, cell = self.model.row(index.row()), self.model.cell(index)
        name = self.model.configuration(index.column()).name
        form = BoundsForm(f"{row.label}, {name}", cell.freedom or Freedom(), row.unit)
        form.submitted.connect(lambda freedom: self._set_freedom(index, freedom))
        self._show_form(form, self.table.viewport(), self.table.visualRect(index))

    def _fill_goal_menu(self, menu: QMenu, index: QModelIndex, row: TableRow) -> None:
        cells = self.service.cells
        member = self.model.configuration(index.column()).id
        off = self.model.goal(index) is None
        if not off:
            menu.addAction("Weight…", lambda: self._edit_goal_weight(index))
        menu.addAction(
            "On here" if off else "Off here",
            lambda: cells.set_goal(row.key, member, enabled=off),
        )
        self._add_share_goal(menu, row, member)

    def _add_share_goal(self, menu: QMenu, row: TableRow, member: str) -> None:
        menu.addAction(
            "Same in all configurations",
            lambda: self.service.cells.share_goal(row.key, member),
        )

    def _edit_goal_weight(self, index: QModelIndex) -> None:
        row = self.model.row(index.row())
        item = self.model.configuration(index.column())
        weight = self.model.goal(index).get("weight", 1.0)
        form = WeightForm(f"{row.label}, {item.name}", weight)
        form.submitted.connect(
            lambda value: self.service.cells.set_goal(row.key, item.id, weight=value)
        )
        self._show_form(form, self.table.viewport(), self.table.visualRect(index))

    # ------------------------------------------------------------------
    # Clipboard
    # ------------------------------------------------------------------

    def copy(self) -> None:
        """Copy the selected cells as tab-separated text, with every digit."""
        cells = {(i.row(), i.column()): i for i in self.table.cells()}
        if not cells:
            return
        columns = sorted({column for _, column in cells})
        lines = [
            "\t".join(
                self._exact_text(cells[row, c]) if (row, c) in cells else ""
                for c in columns
            )
            for row in sorted({row for row, _ in cells})
        ]
        QApplication.clipboard().setText("\n".join(lines))

    @staticmethod
    def _exact_text(index: QModelIndex) -> str:
        exact = index.data(Qt.ItemDataRole.EditRole)
        return str(exact or index.data(Qt.ItemDataRole.DisplayRole))

    def paste(self) -> bool:
        """Paste tab-separated numbers from the current cell on, in one step.

        Returns:
            Whether the cells were changed. If one of them is refused, none is.
        """
        start = self.table.selectionModel().currentIndex()
        lines = QApplication.clipboard().text().rstrip("\r\n").splitlines()
        if not start.isValid() or not lines:
            return False
        texts, chosen = {}, []
        for r, line in enumerate(lines, start.row()):
            for c, text in enumerate(line.split("\t"), start.column()):
                index = self.model.index(r, c)
                if not index.isValid():
                    return self.service.refuse(
                        "Nothing pasted", "The copied cells do not fit in the table."
                    )
                if not text.strip():
                    continue
                if not self.model.is_editable(index):
                    label = self.model.row(r).label
                    return self.service.refuse(
                        "Nothing pasted", f"{label} cannot be changed here."
                    )
                texts[r, c] = text
                chosen.append(index)
        if not self.model.set_texts(texts):
            return False
        for index in chosen:
            self.table.selectionModel().select(
                index, QItemSelectionModel.SelectionFlag.Select
            )
        return True

    # ------------------------------------------------------------------
    # Popups
    # ------------------------------------------------------------------

    def _popup_menu(self, menu: QMenu) -> None:
        menu.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        menu.popup(QCursor.pos())

    def _show_form(self, form: QWidget, surface: QWidget, area: QRect) -> None:
        where = QRect(surface.mapToGlobal(area.topLeft()), area.size())
        self._popup = open_form(form, self, where)
