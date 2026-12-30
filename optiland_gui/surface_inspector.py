"""Surface Inspector: shape, position, material and aperture of one surface.

The inspector follows the selection of the Lens Data Editor. Every editable
value is a row of a compact table (value, optional bounds, free toggle), so
asphere, polynomial and Zernike coefficients are real fields instead of a
Python list in a line edit. Values are written through the connector, so
every edit is undoable and both views stay identical.

A value is either *fixed* or *free*. Free values carry the range gauge of
:mod:`optiland_gui.widgets.free_gauge`; the bounds are edited in the same row.
The connector's optimization variable list is the single source of truth.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from PySide6.QtCore import QModelIndex, QSize, Qt, Signal, Slot
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QScrollArea,
    QSizePolicy,
    QStackedLayout,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from optiland.surfaces.factories.geometry_configs import descriptor_for_type

from .configuration_marks import mark_parameter_table
from .services.surface_links import value_link
from .services.surface_parameters import (
    SECTION_APERTURE,
    SECTION_MATERIAL,
    SECTION_POSITION,
    SECTION_SHAPE,
    ParameterDescriptor,
    free_state,
    set_bounds,
    set_free,
    supports_terms,
)
from .services.surface_position import frame_name
from .services.tolerancing_heat import heat_color
from .widgets.free_gauge import (
    ACCENT,
    GAUGE_ROLE,
    FreeToggle,
    GaugeCell,
    LiveValueTracker,
    paint_gauge,
    parse_number,
    text_padding,
)
from .widgets.link_marker import paint_marked_value
from .widgets.link_popover import open_link_editor

if TYPE_CHECKING:
    from .optiland_connector import OptilandConnector
    from .services.tolerancing_heat import ToleranceHeat

_SECTION_TITLES = {
    SECTION_SHAPE: "Shape",
    SECTION_POSITION: "Position",
    SECTION_MATERIAL: "Material",
    SECTION_APERTURE: "Aperture",
}


def type_display_name(surface_type: str) -> str:
    """Human readable name of a surface type key for the type dropdown."""
    return descriptor_for_type(surface_type).label


_COL_LABEL, _COL_VALUE, _COL_MIN, _COL_MAX, _COL_FREE = range(5)
_ROW_HEIGHT = 26
_LINK_ROLE = GAUGE_ROLE + 1


def format_value(value: float | None) -> str:
    """Format a parameter value for display (``"Auto"`` when unknown)."""
    if value is None:
        return "Auto"
    if value in (float("inf"), float("-inf")):
        return "inf" if value > 0 else "-inf"
    if value != 0 and (abs(value) < 1e-3 or abs(value) >= 1e5):
        return f"{value:.4g}"
    return f"{value:.6g}" if abs(value) < 1e3 else f"{value:.4f}"


class _ValueDelegate(QStyledItemDelegate):
    """Paints the free-parameter marker under a value cell."""

    def __init__(self, table: ParameterTable) -> None:
        super().__init__(table)
        self._table = table
        self._blank_text = False

    def initStyleOption(self, option: QStyleOptionViewItem, index: QModelIndex) -> None:
        super().initStyleOption(option, index)
        cell = index.data(GAUGE_ROLE)
        live = self._table.tracker.live
        if isinstance(cell, GaugeCell) and (cell.surface, cell.key) in live:
            option.text = format_value(live[(cell.surface, cell.key)])
        if self._blank_text:
            option.text = ""

    def updateEditorGeometry(  # noqa: N802 - Qt API
        self, editor: Any, option: QStyleOptionViewItem, index: QModelIndex
    ) -> None:
        """Keep the editor clear of the variable marker."""
        super().updateEditorGeometry(editor, option, index)
        cell = index.data(GAUGE_ROLE)
        if isinstance(cell, GaugeCell):
            left, right = text_padding(cell)
            editor.setGeometry(editor.geometry().adjusted(left, 0, -right, 0))

    def paint(
        self, painter: Any, option: QStyleOptionViewItem, index: QModelIndex
    ) -> None:
        cell, link = index.data(GAUGE_ROLE), index.data(_LINK_ROLE)
        if cell is None and link is None:
            super().paint(painter, option, index)
            return
        probe = QStyleOptionViewItem(option)
        self.initStyleOption(probe, index)
        text = probe.text
        self._blank_text = True
        try:
            super().paint(painter, option, index)
        finally:
            self._blank_text = False
        if text:
            paint_marked_value(painter, option, cell, link, text)
        if cell is None:
            return
        tracker = self._table.tracker
        ident = (cell.surface, cell.key)
        value = tracker.live.get(ident, parse_number(index.data(Qt.DisplayRole)))
        paint_gauge(
            painter,
            option.rect,
            cell,
            value,
            tracker.tint.get(ident, 0.0),
            ACCENT,
            option=option,
        )


class ParameterTable(QTableWidget):
    """Compact table of parameters: label, value, bounds and a free toggle.

    Args:
        connector: The ``OptilandConnector`` that owns document and variables.
        tracker: Shared live-value tracker.
        parent: Optional parent widget.
    """

    def __init__(
        self,
        connector: OptilandConnector,
        tracker: LiveValueTracker,
        parent: Any = None,
        *,
        show_header: bool = True,
    ) -> None:
        super().__init__(0, 5, parent)
        self._show_header = show_header
        self.connector = connector
        self.tracker = tracker
        self.descriptors: list[ParameterDescriptor] = []
        self.setObjectName("ParameterTable")
        self.setHorizontalHeaderLabels(["Parameter", "Value", "Min", "Max", ""])
        self.verticalHeader().hide()
        self.horizontalHeader().setVisible(show_header)
        self.verticalHeader().setDefaultSectionSize(_ROW_HEIGHT)
        self.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.setShowGrid(False)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setItemDelegateForColumn(_COL_VALUE, _ValueDelegate(self))
        header = self.horizontalHeader()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(_COL_LABEL, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(_COL_VALUE, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(_COL_MIN, QHeaderView.ResizeMode.Interactive)
        header.setSectionResizeMode(_COL_MAX, QHeaderView.ResizeMode.Interactive)
        header.setSectionResizeMode(_COL_FREE, QHeaderView.ResizeMode.Fixed)
        header.setHighlightSections(False)
        header.setMinimumSectionSize(40)
        self.setColumnWidth(_COL_VALUE, 92)
        self.setColumnWidth(_COL_MIN, 62)
        self.setColumnWidth(_COL_MAX, 62)
        self.setColumnWidth(_COL_FREE, 38)
        self.itemChanged.connect(self._on_item_changed)
        self.cellDoubleClicked.connect(self._open_link)
        tracker.changed.connect(self.viewport().update)

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt API
        header = self.horizontalHeader().height() if self._show_header else 0
        height = header + _ROW_HEIGHT * self.rowCount() + 2
        return QSize(320, height)

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt API
        return QSize(260, self.sizeHint().height())

    def resizeEvent(self, event: Any) -> None:  # noqa: N802 - Qt API
        """Drop the bound columns in a very narrow dock; labels keep priority."""
        super().resizeEvent(event)
        narrow = event.size().width() < 300
        self.setColumnHidden(_COL_MIN, narrow)
        self.setColumnHidden(_COL_MAX, narrow)

    def _fit_height(self) -> None:
        height = self.sizeHint().height()
        self.setFixedHeight(height)

    def set_descriptors(
        self, descriptors: list[ParameterDescriptor], optic: Any, variables: list[dict]
    ) -> None:
        """Fill the table from descriptors and the current variable list."""
        self.descriptors = list(descriptors)
        self.blockSignals(True)
        try:
            self.setRowCount(len(descriptors))
            for row, descriptor in enumerate(descriptors):
                self._fill_row(row, descriptor, optic, variables)
        finally:
            self.blockSignals(False)
        self._fit_height()
        self.updateGeometry()

    def refresh_values(self, optic: Any) -> None:
        """Update displayed values in place, leaving a cell being edited alone."""
        editing = self.state() == QAbstractItemView.State.EditingState
        current = self.currentIndex()
        self.blockSignals(True)
        try:
            for row, descriptor in enumerate(self.descriptors):
                if editing and current.row() == row and current.column() == _COL_VALUE:
                    continue
                item = self.item(row, _COL_VALUE)
                if item is not None:
                    text = format_value(descriptor.value(optic))
                    if item.text() != text:
                        item.setText(text)
        finally:
            self.blockSignals(False)
        self.viewport().update()

    def _fill_row(
        self,
        row: int,
        descriptor: ParameterDescriptor,
        optic: Any,
        variables: list[dict],
    ) -> None:
        state = free_state(variables, descriptor)
        self._fill_label_cell(row, descriptor)
        self._fill_value_cell(row, descriptor, optic, state)
        self._fill_bound_cells(row, state)
        self._fill_free_cell(row, descriptor, state)
        link = value_link(optic, descriptor.surface_index, descriptor.key)
        if link is not None:
            value, toggle = self.item(row, _COL_VALUE), self.cellWidget(row, _COL_FREE)
            value.setFlags(Qt.ItemFlag.ItemIsEnabled)
            value.setData(_LINK_ROLE, link)
            value.setToolTip(f"{link.description}\nDouble-click to edit the link")
            toggle.setEnabled(state is not None)
            toggle.setToolTip("Linked, so the optimizer cannot vary it")

    def _open_link(self, row: int, column: int) -> None:
        """Open the link editor of a linked value."""
        item = self.item(row, _COL_VALUE)
        link = item.data(_LINK_ROLE) if column == _COL_VALUE else None
        if link is not None:
            area = self.visualItemRect(item)
            area.moveTo(self.viewport().mapToGlobal(area.topLeft()))
            cell = link.row, link.parameter
            open_link_editor(self.connector.link_service, cell, self, area)

    def _fill_label_cell(self, row: int, descriptor: ParameterDescriptor) -> None:
        """Install the read-only label cell of one parameter row."""
        label = QTableWidgetItem(descriptor.label)
        label.setFlags(Qt.ItemFlag.ItemIsEnabled)
        unit = f"{descriptor.label} ({descriptor.unit})" if descriptor.unit else ""
        if tip := "\n".join(filter(None, (unit, descriptor.tooltip))):
            label.setToolTip(tip)
        self.setItem(row, _COL_LABEL, label)

    def _fill_value_cell(
        self, row: int, descriptor: ParameterDescriptor, optic: Any, state: Any
    ) -> None:
        """Install the value cell, with its range gauge for a free parameter."""
        value = QTableWidgetItem(format_value(descriptor.value(optic)))
        value.setTextAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        flags = Qt.ItemFlag.ItemIsEnabled
        if descriptor.editable:
            flags |= Qt.ItemFlag.ItemIsEditable | Qt.ItemFlag.ItemIsSelectable
        value.setFlags(flags)
        if state is not None:
            cell = GaugeCell(
                descriptor.surface_index, descriptor.key, state.min_val, state.max_val
            )
            value.setData(GAUGE_ROLE, cell)
            value.setToolTip(cell.tooltip)
        self.setItem(row, _COL_VALUE, value)

    def _fill_bound_cells(self, row: int, state: Any) -> None:
        """Install the minimum and maximum bound cells of one parameter row."""
        for column, bound in ((_COL_MIN, None), (_COL_MAX, None)):
            item = QTableWidgetItem()
            item.setTextAlignment(
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
            )
            if state is not None:
                bound = state.min_val if column == _COL_MIN else state.max_val
                item.setFlags(
                    Qt.ItemFlag.ItemIsEnabled
                    | Qt.ItemFlag.ItemIsEditable
                    | Qt.ItemFlag.ItemIsSelectable
                )
                item.setText("" if bound is None else format_value(bound))
                item.setToolTip("Leave empty for no bound")
            else:
                item.setFlags(Qt.ItemFlag.NoItemFlags)
            self.setItem(row, column, item)

    def _fill_free_cell(
        self, row: int, descriptor: ParameterDescriptor, state: Any
    ) -> None:
        """Install the free/fixed toggle of one parameter row."""
        toggle = FreeToggle()
        toggle.setEnabled(descriptor.can_free)
        toggle.setChecked(state is not None)
        toggle.set_bounded(state is not None and state.bounded)
        if not descriptor.can_free:
            toggle.setToolTip("The optimizer has no variable for this value")
        elif state is None:
            toggle.setToolTip("Fixed · click to free for optimization")
        else:
            toggle.setToolTip(state.tooltip + " · click to fix")
        toggle.toggled.connect(lambda on, d=descriptor: set_free(self.connector, d, on))
        self.setCellWidget(row, _COL_FREE, toggle)

    @Slot(QTableWidgetItem)
    def _on_item_changed(self, item: QTableWidgetItem) -> None:
        row, column = item.row(), item.column()
        if not 0 <= row < len(self.descriptors) or column == _COL_LABEL:
            return
        descriptor = self.descriptors[row]
        text = item.text().strip()
        if column == _COL_VALUE:
            number = parse_number(text)
            if number is None:
                self.connector.notify_change("presentation")
                return
            self.connector.set_surface_parameter(
                descriptor.surface_index, descriptor.key, number
            )
            return
        # A bound changed: re-read both and store them on the variable.
        lo = parse_number(self.item(row, _COL_MIN).text())
        hi = parse_number(self.item(row, _COL_MAX).text())
        if lo is not None and hi is not None and hi <= lo:
            return
        set_bounds(self.connector, descriptor, lo, hi)


QWIDGETSIZE_MAX = 16777215


class SurfaceInspector(QWidget):
    """Dockable inspector for the selected surface.

    Args:
        connector: The application's ``OptilandConnector``.
        interaction_state: Shared selection state of the lens editor. Without
            it the inspector shows surface ``0`` until :meth:`set_surface` is
            called.
        parent: Optional parent widget.
    """

    emptyChanged = Signal(bool)
    """Emitted with True when nothing is shown, False when a surface is."""

    def __init__(
        self,
        connector: OptilandConnector,
        interaction_state: Any = None,
        parent: Any = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("SurfaceInspector")
        self._is_empty: bool | None = None
        self.setWindowTitle("Surface Inspector")
        self.connector = connector
        self.interaction_state = interaction_state
        self.tracker = LiveValueTracker.for_connector(connector)
        self.row: int | None = None
        self._signature: tuple | None = None
        self.tables: dict[str, ParameterTable] = {}
        self.tolerance_heat: ToleranceHeat | None = None
        self.heat_label: QLabel | None = None

        self._stack = QStackedLayout(self)
        self._stack.setContentsMargins(0, 0, 0, 0)
        self._empty = QLabel("Select a surface in the Lens Editor to inspect it.")
        self._empty.setObjectName("InspectorEmptyState")
        self._empty.setAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        )
        self._empty.setWordWrap(True)
        self._empty.setContentsMargins(12, 4, 12, 4)
        self._stack.addWidget(self._empty)

        self._scroll = QScrollArea()
        self._scroll.setObjectName("InspectorScroll")
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._body = QWidget()
        self._body.setObjectName("InspectorBody")
        self._body_layout = QVBoxLayout(self._body)
        self._body_layout.setContentsMargins(12, 10, 12, 12)
        self._body_layout.setSpacing(8)
        self._scroll.setWidget(self._body)
        self._stack.addWidget(self._scroll)

        self.connector.optimizationVariablesChanged.connect(self.refresh)
        self.connector.document_state.committed.connect(self._on_document_change)
        if interaction_state is not None:
            interaction_state.changed.connect(self._on_selection_changed)
            self._on_selection_changed()
        else:
            self.set_surface(0)

    # ------------------------------------------------------------------
    # Selection
    # ------------------------------------------------------------------

    @Slot()
    def _on_selection_changed(self) -> None:
        state = self.interaction_state
        selected = getattr(state, "selected_surfaces", ())
        if selected:
            index = state.index_of(selected[0])
            if index >= 0 and index != self.row:
                self.set_surface(index)
        elif self.row is None:
            self.set_surface(None)

    def set_surface(self, row: int | None) -> None:
        """Show the surface at index *row* (``None`` shows the empty state)."""
        self.row = row
        self._signature = None
        self.refresh()

    # ------------------------------------------------------------------
    # Content
    # ------------------------------------------------------------------

    @Slot()
    def refresh(self) -> None:
        """Re-read parameters and the variable list, rebuilding when needed."""
        optic = self.connector.get_optic()
        count = self.connector.get_surface_count()
        if self.row is None or not 0 <= self.row < count:
            self._stack.setCurrentWidget(self._empty)
            self._set_empty(True)
            return
        descriptors = self.connector.get_surface_parameters(self.row)
        variables = self.connector.get_optimization_variables()
        surface = optic.surfaces.surfaces[self.row]
        signature = (
            self.row,
            id(optic),
            surface.surface_type,
            type(surface.geometry).__name__,
            tuple((d.key, d.label) for d in descriptors),
            tuple(
                (s.min_val, s.max_val) if s else None
                for s in (free_state(variables, d) for d in descriptors)
            ),
            tuple(value_link(optic, self.row, d.key) for d in descriptors),
            frame_name(optic, self.row),
        )
        if signature != self._signature:
            self._rebuild(descriptors, optic, variables)
            self._signature = signature
        else:
            for table in self.tables.values():
                table.refresh_values(optic)
        self._stack.setCurrentWidget(self._scroll)
        self._set_empty(False)

    def _set_empty(self, empty: bool) -> None:
        """Shrink to a one-line hint strip when nothing is selected.

        The height cap is released again on selection, and ``emptyChanged``
        lets the dock layout give the space back.
        """
        if empty == self._is_empty:
            return
        self._is_empty = empty
        if empty:
            self.setMaximumHeight(self._empty.fontMetrics().height() + 14)
        else:
            self.setMaximumHeight(QWIDGETSIZE_MAX)
        self.emptyChanged.emit(empty)

    def is_empty(self) -> bool:
        """Return True while the inspector shows only the hint strip."""
        return bool(self._is_empty)

    def focus_content(self) -> None:
        """Move keyboard focus into the inspector (first table, if any)."""
        tables = list(self.tables.values())
        target = tables[0] if tables else self._scroll
        target.setFocus(Qt.FocusReason.OtherFocusReason)
        if tables and tables[0].rowCount():
            tables[0].setCurrentCell(0, 1)

    def _rebuild(
        self, descriptors: list[ParameterDescriptor], optic: Any, variables: list[dict]
    ) -> None:
        layout = self._body_layout
        while layout.count():
            item = layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()
        self.tables.clear()
        row = self.row
        assert row is not None
        layout.addWidget(self._build_header(row))

        sections: dict[str, list[ParameterDescriptor]] = {}
        for descriptor in descriptors:
            sections.setdefault(descriptor.section, []).append(descriptor)
        for section in (
            SECTION_SHAPE,
            SECTION_POSITION,
            SECTION_MATERIAL,
            SECTION_APERTURE,
        ):
            members = sections.get(section)
            if not members:
                continue
            layout.addWidget(self._build_section_header(section))
            if section == SECTION_MATERIAL:
                layout.addWidget(self._build_material_row(row))
            table = ParameterTable(
                self.connector, self.tracker, show_header=not self.tables
            )
            table.set_descriptors(members, optic, variables)
            self.tables[section] = mark_parameter_table(table)
            layout.addWidget(table)
        layout.addStretch(1)

    def set_tolerance_heat(self, heat: ToleranceHeat) -> None:
        """Show the surface's sensitivity heat in the header.

        Args:
            heat: Per-surface heat of the tolerancing setup.
        """
        self.tolerance_heat = heat
        heat.changed.connect(self._update_heat)
        self._update_heat()

    def _update_heat(self) -> None:
        label = self.heat_label
        if label is None:
            return
        heat = None
        if self.tolerance_heat is not None and self.row is not None:
            heat = self.tolerance_heat.surface(self.row)
        label.setVisible(heat is not None)
        if heat is None:
            return
        share = "" if heat.percent is None else f" {heat.percent:.0f}% of RSS"
        label.setText(f"\u00b1{share}" + (" (old)" if heat.stale else ""))
        color = heat_color(heat.level or 0.0, heat.stale)
        label.setStyleSheet(f"color: {color.name()}; font-weight: 600;")
        label.setToolTip(heat.tooltip())

    def _build_header(self, row: int) -> QWidget:
        info = self.connector.get_surface_type_info(row)
        box = QWidget()
        box.setObjectName("InspectorHeader")
        lay = QHBoxLayout(box)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        title = QLabel(f"Surface {row}")
        title.setObjectName("InspectorTitle")
        lay.addWidget(title)
        kind = QLabel(info.get("display_text", "").replace("_", " "))
        kind.setObjectName("InspectorSubtitle")
        lay.addWidget(kind)
        self.heat_label = QLabel()
        self.heat_label.setObjectName("InspectorToleranceHeat")
        lay.addWidget(self.heat_label)
        self._update_heat()
        lay.addStretch(1)
        if info.get("is_changeable"):
            combo = QComboBox()
            combo.setObjectName("InspectorTypeCombo")
            types = self.connector.get_available_surface_types()
            combo.addItems([type_display_name(t) for t in types])
            current = (
                self.connector.get_optic().surfaces.surfaces[row].surface_type
                or "standard"
            )
            if current in types:
                combo.setCurrentIndex(types.index(current))
            combo.setToolTip("Surface type")
            combo.setMinimumWidth(140)
            combo.activated.connect(
                lambda i, t=types, r=row: self._change_type(r, t[i])
            )
            lay.addWidget(combo)
        return box

    def _change_type(self, row: int, new_type: str) -> None:
        """Change the surface type and rebuild, even if the change was refused."""
        self.connector.set_surface_type(row, new_type)
        # A refused change leaves the document alone, so the dropdown would keep
        # showing the rejected type; rebuilding puts the real one back.
        self._signature = None
        self.refresh()

    def _build_section_header(self, section: str) -> QWidget:
        box = QWidget()
        lay = QHBoxLayout(box)
        lay.setContentsMargins(0, 6, 0, 0)
        lay.setSpacing(4)
        title = QLabel(_SECTION_TITLES[section].upper())
        title.setObjectName("InspectorSectionTitle")
        lay.addWidget(title)
        lay.addStretch(1)
        row = self.row
        optic = self.connector.get_optic()
        if section == SECTION_POSITION and (frame := frame_name(optic, row)):
            note = QLabel(frame)
            note.setObjectName("InspectorSubtitle")
            lay.addWidget(note)
        if section == SECTION_SHAPE and row is not None and supports_terms(optic, row):
            remove = self._small_button(
                "\u2212 Term", "Remove the last coefficient term"
            )
            remove.clicked.connect(lambda: self.connector.remove_coefficient_term(row))
            add = self._small_button("+ Term", "Add a coefficient term")
            add.clicked.connect(lambda: self.connector.add_coefficient_term(row))
            self.remove_term_button = remove
            self.add_term_button = add
            lay.addWidget(remove)
            lay.addWidget(add)
        return box

    @staticmethod
    def _small_button(text: str, tooltip: str) -> QToolButton:
        button = QToolButton()
        button.setObjectName("InspectorTermButton")
        button.setText(text)
        button.setToolTip(tooltip)
        button.setAutoRaise(True)
        button.setFixedHeight(22)
        button.setMinimumWidth(52)
        return button

    def _build_material_row(self, row: int) -> QWidget:
        box = QWidget()
        lay = QHBoxLayout(box)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        label = QLabel("Material")
        label.setObjectName("InspectorFieldLabel")
        lay.addWidget(label)
        edit = QLineEdit(
            str(self.connector.get_surface_data(row, self.connector.COL_MATERIAL))
        )
        edit.setObjectName("InspectorMaterialEdit")
        edit.setToolTip("Catalog glass name, e.g. N-BK7, or Air / Mirror")
        edit.editingFinished.connect(
            lambda e=edit, r=row: self._apply_material(r, e.text())
        )
        lay.addWidget(edit, 1)
        self.material_edit = edit
        self._attach_glass_picker(edit, row)
        return box

    def _attach_glass_picker(self, edit: QLineEdit, row: int) -> None:
        from .widgets.glass_picker import attach_glass_picker, make_shared_picker

        if getattr(self, "_glass_picker", None) is None:
            self._glass_picker = make_shared_picker(self)

        def apply(ref: Any) -> None:
            self.connector.set_surface_glass(row, ref)
            edit.setText(
                str(self.connector.get_surface_data(row, self.connector.COL_MATERIAL))
            )

        attach_glass_picker(
            edit,
            self._glass_picker,
            lambda: row,
            lambda: self.connector.get_surface_glass(row),
            apply,
        )

    def _apply_material(self, row: int, text: str) -> None:
        current = str(self.connector.get_surface_data(row, self.connector.COL_MATERIAL))
        if text.strip() and text.strip() != current:
            self.connector.set_surface_data(
                row, self.connector.COL_MATERIAL, text.strip()
            )

    # ------------------------------------------------------------------
    # Document changes
    # ------------------------------------------------------------------

    def _on_document_change(self, change: Any) -> None:
        if change.categories <= {"polarization", "presentation", "gui"}:
            return
        if self.row is None:
            return
        self.refresh()
