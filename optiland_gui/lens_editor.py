"""Defines the LensEditor widget for displaying and editing optical system data.

This module contains the `LensEditor` class, a QWidget that provides a spreadsheet-like
interface (QTableWidget) for modifying the properties of an optical system's surfaces,
such as radius, thickness, and material.

Author: Manuel Fragata Mendes, 2025
"""

from __future__ import annotations

import contextlib
import logging
from time import perf_counter
from typing import TYPE_CHECKING

from PySide6.QtCore import (
    QEvent,
    QItemSelectionModel,
    QModelIndex,
    QPointF,
    QRect,
    QRectF,
    QSize,
    Qt,
    QTimer,
    Signal,
    Slot,
)
from PySide6.QtGui import (
    QAction,
    QBrush,
    QColor,
    QFont,
    QHelpEvent,
    QPainter,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QAbstractSpinBox,
    QApplication,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMenu,
    QProgressBar,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionTabWidgetFrame,
    QStyleOptionViewItem,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QToolButton,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from optiland_gui.theme.engine import current_theme
from optiland_gui.theme.icons import icon

from .config import DEFAULT_TAB_POSITION
from .configuration_marks import LensVariesCells
from .editor_hover_presentation import EditorHoverPresentation
from .lens_links import LensLinkCells
from .services.surface_parameters import (
    free_descriptors,
    get_descriptor,
    set_free,
)
from .services.tolerancing_heat import column_attribute, heat_color, paint_heat_bar
from .surface_interaction import EditorHoverTracker, SurfaceInteractionState
from .widgets.free_gauge import (
    GAUGE_ROLE,
    GaugeCell,
    LiveValueTracker,
    paint_gauge,
    paint_value_text,
    parse_number,
    text_padding,
)
from .widgets.link_marker import elide_for_marker, paint_link_marker
from .widgets.spinbox_hit_areas import protect_spinbox_editor

if TYPE_CHECKING:
    from .optiland_connector import OptilandConnector
    from .services.tolerancing_heat import SurfaceHeat, ToleranceHeat

logger = logging.getLogger(__name__)

#: Width of the heat bar in the row header.
_GUTTER = 4


class _SurfacePropertiesTabs(QTabWidget):
    """Align the close control with the tab tops and outer pane border."""

    def event(self, event):
        handled = super().event(event)
        if event.type() in (
            QEvent.Resize,
            QEvent.Show,
            QEvent.LayoutRequest,
            QEvent.StyleChange,
            QEvent.FontChange,
        ):
            button = self.cornerWidget(Qt.TopRightCorner)
            if button is not None:
                option = QStyleOptionTabWidgetFrame()
                self.initStyleOption(option)
                pane = self.style().subElementRect(
                    QStyle.SE_TabWidgetTabPane, option, self
                )
                button.move(
                    pane.right() + 1 - button.width(), self.tabBar().geometry().top()
                )
        return handled


class SurfacePropertiesWidget(QWidget):
    """A widget to display and edit specific parameters of a surface geometry."""

    closeRequested = Signal()

    def __init__(self, row, connector, parent=None):
        super().__init__(parent)
        self.row = row
        self.connector = connector
        self.setObjectName("SurfacePropertiesWidget")
        self.setMinimumWidth(420)

        self.input_widgets = {}
        self._populate_properties_form()

    def _create_parameter_input(self, name, value):
        """Creates a configured QLineEdit for a given surface parameter."""
        line_edit = QLineEdit()
        line_edit.setMaximumWidth(60)

        if isinstance(value, (list | tuple)) or hasattr(value, "tolist"):
            list_val = value.tolist() if hasattr(value, "tolist") else value
            line_edit.setText(str(list_val))
            line_edit.setPlaceholderText("e.g., [0.1, -0.2]")
        else:
            line_edit.setText(f"{value:.6f}")

        line_edit.editingFinished.connect(self.apply_changes)
        self.input_widgets[name] = line_edit
        return line_edit

    def _populate_properties_form(self):
        """Creates and populates the form layout with surface parameter widgets."""
        outer_layout = QVBoxLayout(self)
        outer_layout.setContentsMargins(6, 3, 6, 3)
        self.tabs = _SurfacePropertiesTabs()
        self.tabs.setTabPosition(DEFAULT_TAB_POSITION)
        outer_layout.addWidget(self.tabs)
        self.close_button = QToolButton(self.tabs)
        self.close_button.setObjectName("CloseSurfacePropertiesButton")
        self.close_button.setText("\u00d7")
        self.close_button.setFixedSize(24, 24)
        self.close_button.setFocusPolicy(Qt.StrongFocus)
        label = f"Close surface properties (surface {self.row})"
        self.close_button.setToolTip(label)
        self.close_button.setAccessibleName(label)
        self.close_button.clicked.connect(self.closeRequested.emit)
        self.tabs.setCornerWidget(self.close_button, Qt.TopRightCorner)
        shape = QWidget()
        self.tabs.addTab(shape, "Shape")
        main_layout = QVBoxLayout(shape)
        main_layout.setContentsMargins(15, 8, 15, 8)
        columns_layout = QHBoxLayout()
        columns_layout.setSpacing(20)
        main_layout.addLayout(columns_layout)

        params = self.connector.get_surface_geometry_params(self.row)

        if not params:
            form_layout = QFormLayout()
            form_layout.addRow(
                QLabel("No additional properties for this surface type.")
            )
            columns_layout.addLayout(form_layout)
            return

        items_per_column = 2
        param_items = list(params.items())
        num_columns = (len(param_items) + items_per_column - 1) // items_per_column

        for col in range(num_columns):
            form_layout = QFormLayout()
            form_layout.setHorizontalSpacing(15)
            form_layout.setVerticalSpacing(5)

            start_idx = col * items_per_column
            end_idx = min((col + 1) * items_per_column, len(param_items))

            for i in range(start_idx, end_idx):
                name, value = param_items[i]
                label_text = name + ":"
                line_edit = self._create_parameter_input(name, value)
                form_layout.addRow(label_text, line_edit)

            columns_layout.addLayout(form_layout)

        columns_layout.addStretch(1)

    @Slot()
    def apply_changes(self):
        """Collects data from input fields and sends it to the connector."""
        params_to_set = {}
        for name, widget in self.input_widgets.items():
            params_to_set[name] = widget.text()
        self.connector.set_surface_geometry_params(self.row, params_to_set)

    def refresh_values(self):
        """Refresh derived values without discarding a focused parameter draft."""
        params = self.connector.get_surface_geometry_params(self.row)
        for name, widget in self.input_widgets.items():
            if widget.hasFocus() or name not in params:
                continue
            value = params[name]
            if isinstance(value, (list, tuple)) or hasattr(value, "tolist"):
                values = value.tolist() if hasattr(value, "tolist") else value
                widget.setText(str(values))
            else:
                widget.setText(f"{value:.6f}")


KIND_GLYPH_PX = 14
SURFACE_KINDS = ("object", "stop", "standard", "asphere", "mirror", "image", "other")
_KIND_ICONS = {
    "stop": "stop-surface",
    "asphere": "asphere",
    "mirror": "mirror",
    "image": "image-plane",
}


def surface_kind(display_text: str, is_reflective: bool = False) -> str:
    """Classify a surface row for its Type-cell glyph.

    Args:
        display_text: The type text of the row (``"Object"``, ``"Stop (Standard)"``,
            ``"Even_Asphere"`` ...).
        is_reflective: Whether the surface reflects.

    Returns:
        One of ``SURFACE_KINDS``. Object, image and stop rows win over the
        geometry; a reflective surface is a mirror whatever its shape.
    """
    text = display_text.strip().lower()
    if text == "object":
        return "object"
    if text == "image":
        return "image"
    if text.startswith("stop"):
        return "stop"
    if is_reflective:
        return "mirror"
    if "asphere" in text:
        return "asphere"
    if text == "standard":
        return "standard"
    return "other"


def kind_pixmap(kind: str) -> QPixmap:
    """Return the 14 px glyph of a surface kind in the current theme.

    Kinds with a shipped optics glyph use the theme ``icon()``; the plain
    object, standard and other glyphs are drawn in the same stroke and colour.
    """
    screen = QApplication.primaryScreen()
    ratio = max(1.0, screen.devicePixelRatio()) if screen is not None else 1.0
    name = _KIND_ICONS.get(kind)
    if name is not None:
        pixmap = icon(name).pixmap(QSize(KIND_GLYPH_PX, KIND_GLYPH_PX))
        return pixmap
    side = int(KIND_GLYPH_PX * ratio)
    pixmap = QPixmap(side, side)
    pixmap.setDevicePixelRatio(ratio)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    pen = QPen(current_theme().color("text-secondary"), 1.5)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    painter.setPen(pen)
    box = QRectF(2.0, 2.0, KIND_GLYPH_PX - 4.0, KIND_GLYPH_PX - 4.0)
    if kind == "object":
        painter.drawEllipse(box)
        painter.drawPoint(QPointF(KIND_GLYPH_PX / 2, KIND_GLYPH_PX / 2))
    elif kind == "standard":
        mid = KIND_GLYPH_PX / 2
        painter.drawArc(QRectF(-2.0, 1.0, 9.0, 12.0), -60 * 16, 120 * 16)
        painter.drawLine(QPointF(mid + 2, 2), QPointF(mid + 2, KIND_GLYPH_PX - 2))
    else:
        for x in (3.0, 7.0, 11.0):
            painter.drawPoint(QPointF(x, KIND_GLYPH_PX / 2))
    painter.end()
    return pixmap


def _type_label(text: str) -> str:
    """Readable label for a surface type key or display text."""
    return text.replace("_", " ").title()


class SurfaceTypeWidget(QWidget):
    """A custom widget for the 'Type' column, allowing text edit and dropdown."""

    surfaceTypeChanged = Signal(str)
    inspectorRequested = Signal()
    """The user asked for this surface in the Inspector (Enter / double-click)."""
    propertiesIconClicked = Signal()
    """Deprecated compatibility alias for :attr:`inspectorRequested`."""

    def __init__(self, row, current_type_info, connector, parent=None):
        super().__init__(parent)
        self.row = row
        self.connector = connector
        self.layout = QHBoxLayout(self)
        self.layout.setContentsMargins(2, 0, 2, 0)
        self.layout.setSpacing(4)
        self.type_button = QToolButton()
        self.type_button.setObjectName("SurfaceTypeButton")
        self.type_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.type_button.setFixedSize(18, 18)
        self.type_button.setAutoRaise(True)
        self.type_button.setArrowType(Qt.DownArrow)

        # Kind glyph: what sort of surface this is, at a glance.
        self.kind_label = QLabel()
        self.kind_label.setObjectName("SurfaceKindGlyph")
        self.kind_label.setFixedSize(KIND_GLYPH_PX, KIND_GLYPH_PX)
        self.layout.addWidget(self.kind_label)
        current_theme().themeChanged.connect(self._refresh_kind_glyph)

        self.type_edit = QLineEdit()
        self.type_edit.setObjectName("SurfaceTypeLineEdit")
        self._show_type_text(current_type_info["display_text"])
        self.type_edit.editingFinished.connect(self.text_changed)
        # Enter or a double-click hands the surface to the Inspector.
        self.type_edit.returnPressed.connect(self.inspectorRequested.emit)
        self.inspectorRequested.connect(self.propertiesIconClicked.emit)
        self.type_edit.installEventFilter(self)
        self.kind_label.installEventFilter(self)
        self.layout.addWidget(self.type_edit, 1)
        self.layout.addWidget(self.type_button)
        self.surface_menu = QMenu(self)
        self.surface_menu.setObjectName("SurfaceTypeMenu")
        self.surface_menu.aboutToShow.connect(self._populate_surface_menu)
        self.type_button.setMenu(self.surface_menu)
        is_editable = current_type_info["is_changeable"]
        self.type_button.setEnabled(is_editable)
        self.type_button.setVisible(is_editable)
        self.type_edit.setReadOnly(not is_editable)

        self._free_types: list[str] = []
        self.kind = "other"
        self.set_kind(self._detect_kind(current_type_info["display_text"]))

    def eventFilter(self, obj, event) -> bool:  # noqa: N802 - Qt API
        """Turn a double-click on the type text or glyph into a request."""
        if event.type() == QEvent.Type.MouseButtonDblClick and obj in (
            self.type_edit,
            self.kind_label,
        ):
            self.inspectorRequested.emit()
            return True
        return super().eventFilter(obj, event)

    def _detect_kind(self, display_text: str) -> str:
        """Classify this row, asking the optic whether it is a mirror."""
        reflective = False
        try:
            surface = self.connector.get_optic().surfaces.surfaces[self.row]
            reflective = bool(getattr(surface, "is_reflective", False))
        except (AttributeError, IndexError):
            pass
        return surface_kind(display_text, reflective)

    def set_kind(self, kind: str) -> None:
        """Show the glyph of ``kind`` (one of ``SURFACE_KINDS``)."""
        self.kind = kind
        self.kind_label.setPixmap(kind_pixmap(kind))
        self.kind_label.setToolTip(kind.title())

    def _refresh_kind_glyph(self) -> None:
        """Re-tint the glyph after a theme change."""
        self.set_kind(self.kind)

    def _populate_surface_menu(self):
        if self.surface_menu.actions():
            return
        for surf_type in self.connector.get_available_surface_types():
            action = self.surface_menu.addAction(_type_label(surf_type))
            action.triggered.connect(
                lambda checked=False, t=surf_type: self.type_selected(t)
            )

    def setHasVariables(self, types: list[str], links: str = "") -> None:
        """Record which non-standard parameters of this surface are free.

        Free values are shown by the range gauge on the value itself rather
        than by a marker on the type cell, so this only adds a tooltip.

        Args:
            types: List of non-standard variable type strings registered for
                this surface (e.g. ``["asphere_coeff", "index"]``).
            links: What links to other parameters of this surface do.
        """
        self._free_types = list(types)
        free = "Free for optimization: " + ", ".join(types) if types else ""
        self.type_edit.setToolTip("\n".join(filter(None, (free, links))))

    def refresh_type_info(self):
        """Update the stop/type label while retaining the existing controls."""
        info = self.connector.get_surface_type_info(self.row)
        if not self.type_edit.hasFocus():
            self._show_type_text(info["display_text"])
        self.set_kind(self._detect_kind(info["display_text"]))

    def type_selected(self, new_type):
        self._show_type_text(new_type)
        self.surfaceTypeChanged.emit(new_type)

    def _show_type_text(self, text: str) -> None:
        """Show a readable type label from its start, even when it is clipped."""
        self.type_edit.setText(_type_label(text))
        self.type_edit.setCursorPosition(0)

    def text_changed(self):
        new_type = self.type_edit.text()
        key = new_type.lower().strip().replace(" ", "_")
        if key in self.connector.get_available_surface_types():
            self.surfaceTypeChanged.emit(key)
        else:
            type_info = self.connector.get_surface_type_info(self.row)
            self._show_type_text(type_info["display_text"])


class _HeatHeader(QHeaderView):
    """Row header with the tolerance heat gutter left of the row number."""

    def __init__(self, editor: LensEditor) -> None:
        super().__init__(Qt.Orientation.Vertical, editor.tableWidget)
        self.editor = editor
        self.setSectionsClickable(True)
        self.setHighlightSections(True)

    def paintSection(  # noqa: N802
        self, painter: QPainter, rect: QRect, logical_index: int
    ) -> None:
        """Draw the header cell, then the heat bar."""
        painter.save()
        super().paintSection(painter, rect, logical_index)
        painter.restore()
        heat = self.editor.row_heat(logical_index)
        if heat is not None and heat.level is not None:
            bar = QRect(rect.left(), rect.top() + 1, _GUTTER, rect.height() - 2)
            paint_heat_bar(painter, bar, heat.level, heat.stale)

    def viewportEvent(self, event: QEvent) -> bool:  # noqa: N802
        """Show the row's tolerances as its tooltip."""
        if event.type() == QEvent.Type.ToolTip:
            heat = self.editor.row_heat(self.logicalIndexAt(event.pos()))
            if heat is not None:
                QToolTip.showText(event.globalPos(), heat.tooltip(), self)
                return True
        return super().viewportEvent(event)


class _AccentFocusDelegate(QStyledItemDelegate):
    """Item delegate that draws an accent-coloured border around the focused cell.

    Replaces Qt's default dotted focus rectangle with a clean 1.5 px accent
    border so the active cell is clearly visible without visual noise.
    """

    def __init__(self, editor: LensEditor) -> None:
        super().__init__(editor.tableWidget)
        self.editor = editor
        self._blank_text = False

    def createEditor(
        self, parent: QWidget, option: QStyleOptionViewItem, index: QModelIndex
    ) -> QWidget | None:
        if self.editor.links.intercept(index):
            return None
        widget = super().createEditor(parent, option, index)
        if isinstance(widget, QAbstractSpinBox):
            protect_spinbox_editor(widget)
        if widget is not None:
            self.editor.hover_presentation.register_editor(widget, index)
        if isinstance(widget, QLineEdit) and (
            index.column() == self.editor.connector.COL_MATERIAL
        ):
            self.editor.attach_glass_picker(widget, index, self)
        return widget

    def destroyEditor(self, editor: QWidget, index: QModelIndex) -> None:
        self.editor.hover_presentation.unregister_editor(editor)
        super().destroyEditor(editor, index)

    def updateEditorGeometry(
        self, editor: QWidget, option: QStyleOptionViewItem, index: QModelIndex
    ) -> None:
        super().updateEditorGeometry(editor, option, index)
        cell = index.data(GAUGE_ROLE)
        if isinstance(cell, GaugeCell):
            left, right = text_padding(cell)
            editor.setGeometry(editor.geometry().adjusted(left, 0, -right, 0))

    def _live_text(self, index: QModelIndex) -> str | None:
        """Live candidate text of a free cell during a run, else ``None``."""
        cell = index.data(GAUGE_ROLE)
        live = self.editor.free_tracker.live
        if isinstance(cell, GaugeCell) and (cell.surface, cell.key) in live:
            return f"{live[(cell.surface, cell.key)]:.4f}"
        return None

    def initStyleOption(self, option: QStyleOptionViewItem, index: QModelIndex) -> None:
        super().initStyleOption(option, index)
        if self._blank_text or self.editor.hover_presentation.is_editing(index):
            # The editor is transparent over the row tint. Drawing the stored
            # display text here would show it behind the user's current draft.
            option.text = ""
        else:
            live = self._live_text(index)
            if live is not None:
                option.text = live
            if self.editor.links.at(index.row(), index.column()) is not None:
                option.text = elide_for_marker(option, index.data(GAUGE_ROLE))

    def paint(
        self,
        painter: QPainter,
        option: QStyleOptionViewItem,
        index: QModelIndex,
    ) -> None:
        base = QStyleOptionViewItem(option)
        # The table-wide QSS hover rule must not compete with shared row state.
        base.state &= ~QStyle.State_MouseOver
        cell = index.data(GAUGE_ROLE)
        free = isinstance(cell, GaugeCell)
        if free:
            # Free cells draw their own text so it can clear the marker/meter.
            probe = QStyleOptionViewItem(base)
            self.initStyleOption(probe, index)
            text = probe.text
            self._blank_text = True
            try:
                super().paint(painter, base, index)
            finally:
                self._blank_text = False
            self._paint_cell(painter, base, index)
            if text:
                paint_value_text(painter, option, cell, text)
        else:
            super().paint(painter, base, index)
        tint = self.editor.hover_presentation.tint(index.row(), index.column())
        if tint is not None:
            painter.fillRect(option.rect.adjusted(0, 0, -1, -1), tint)

        if free:
            tracker = self.editor.free_tracker
            ident = (cell.surface, cell.key)
            value = tracker.live.get(ident, parse_number(index.data(Qt.DisplayRole)))
            paint_gauge(
                painter,
                option.rect,
                cell,
                value,
                tracker.tint.get(ident, 0.0),
                option=option,
            )

        link = self.editor.links.at(index.row(), index.column())
        if link is not None:
            paint_link_marker(painter, option, link, cell)
        self._paint_heat(painter, option, index)
        self.editor.varies.paint(painter, option.rect, index.row(), index.column())

        if option.state & QStyle.State_HasFocus:
            painter.save()
            pen = QPen(current_theme().color("accent"), 1.5)
            painter.setPen(pen)
            painter.drawRect(option.rect.adjusted(1, 1, -1, -1))
            painter.restore()

    def _paint_heat(
        self, painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex
    ) -> None:
        """Tint toleranced rows and mark the toleranced cells with a ``±``."""
        heat = self.editor.row_heat(index.row())
        if heat is None:
            return
        color = heat_color(heat.level or 0.0, heat.stale)
        painter.save()
        if heat.level is not None:
            tint = QColor(color)
            tint.setAlpha(22 + round(26 * heat.level))
            painter.fillRect(option.rect.adjusted(0, 0, -1, -1), tint)
        if self.editor.cell_is_toleranced(heat, index.column()):
            font = QFont(option.font)
            font.setPixelSize(11)
            font.setBold(True)
            painter.setFont(font)
            painter.setPen(color)
            painter.drawText(
                option.rect.adjusted(0, 0, -3, 0),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop,
                "\u00b1",
            )
        painter.restore()

    def helpEvent(  # noqa: N802
        self,
        event: QHelpEvent,
        view: QAbstractItemView,
        option: QStyleOptionViewItem,
        index: QModelIndex,
    ) -> bool:
        """Add the link and the tolerances of a marked cell to its tooltip."""
        if event.type() == QEvent.Type.ToolTip and index.isValid():
            row, column = index.row(), index.column()
            parts = [self.editor.links.tooltip(row, column)]
            parts.append(self.editor.varies.tooltip(row, column))
            heat = self.editor.row_heat(row)
            if heat is not None and self.editor.cell_is_toleranced(heat, column):
                parts.append(heat.tooltip())
            if any(parts):
                parts.insert(0, index.data(Qt.ItemDataRole.ToolTipRole))
                text = "\n\n".join(part for part in parts if part)
                QToolTip.showText(event.globalPos(), text, view)
                return True
        return super().helpEvent(event, view, option, index)

    def _paint_cell(
        self, painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex
    ) -> None:
        """Paint the flash marker of a cell (see ``LensEditor._flash_cell``)."""
        background = index.data(Qt.BackgroundRole)
        if isinstance(background, QBrush) and background.style() != Qt.NoBrush:
            marker = option.rect.adjusted(2, 3, -2, -3)
            marker.setWidth(3)
            color = background.color()
            color.setAlpha(255)
            painter.fillRect(marker, color)


class LensEditor(QWidget):
    """A widget for editing the properties of an optical system's surfaces."""

    loadingFinished = Signal()
    loadingFailed = Signal(str)
    #: Emitted with a surface index when the user asks for the Surface Inspector.
    inspectorRequested = Signal(int)
    _SYNCHRONOUS_ROWS = 64
    _BATCH_SECONDS = 0.008

    def __init__(
        self, connector: OptilandConnector, parent=None, *, interaction_state=None
    ):
        super().__init__(parent)
        self.connector = connector
        self.setWindowTitle("Lens Editor")
        self.open_prop_source_rows: set[int] = set()
        self.interaction_state = interaction_state or SurfaceInteractionState(self)
        self._table_loading = False
        self._table_failed = False
        self._pending_table_state = None
        self._load_timer = QTimer(self)
        self._load_timer.setSingleShot(True)
        self._load_timer.timeout.connect(self._load_table_batch)

        self._free_map = None
        self.tolerance_heat = None
        self.free_tracker = LiveValueTracker.for_connector(connector)
        self.free_tracker.changed.connect(self._on_live_values_changed)
        self._init_ui()
        self.links = LensLinkCells(self)
        self.varies = LensVariesCells(self)
        self.hover_presentation = EditorHoverPresentation(self)
        self.setup_table()
        self.load_data()
        self.connect_signals()
        self.hover_tracker = EditorHoverTracker(self)

    def _init_ui(self):
        """Initializes the main UI components of the editor."""
        self.layout = QVBoxLayout(self)
        self.tableWidget = QTableWidget()
        self.tableWidget.setObjectName("LensDataTable")
        self.tableWidget.installEventFilter(self)
        self.tableWidget.setContextMenuPolicy(Qt.CustomContextMenu)

        # ScrollPerPixel for smooth scrolling
        self.tableWidget.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.tableWidget.setHorizontalScrollMode(QAbstractItemView.ScrollPerPixel)

        self.tableWidget.setVerticalHeader(_HeatHeader(self))

        # Accent focus delegate
        self._focus_delegate = _AccentFocusDelegate(self)
        self.tableWidget.setItemDelegate(self._focus_delegate)

        self.layout.addWidget(self.tableWidget)
        self._load_progress = QProgressBar(self)
        self._load_progress.setFormat("Updating lens data — %v of %m rows")
        self._load_progress.setAccessibleName("Lens data update progress")
        self._load_progress.hide()
        self.layout.addWidget(self._load_progress)

        # Add / Insert / Remove live in the Design context bar; the editor owns
        # the actions and disables them while the table reloads.
        self.add_surface_action = QAction(icon("plus"), "Add surface", self)
        self.add_surface_action.setToolTip("Add a surface after the selection (Insert)")
        self.insert_surface_action = QAction(
            icon("between-horizontal-start"), "Insert before", self
        )
        self.insert_surface_action.setToolTip("Insert a surface before the selection")
        self.remove_surface_action = QAction(icon("minus"), "Remove surface", self)
        self.remove_surface_action.setToolTip("Remove the selected surface (Delete)")
        self.add_surface_action.triggered.connect(lambda: self.add_surface_handler())
        self.insert_surface_action.triggered.connect(self.insert_surface_before_handler)
        self.remove_surface_action.triggered.connect(
            lambda: self.remove_surface_handler()
        )

    def _surface_actions(self) -> tuple[QAction, QAction, QAction]:
        return (
            self.add_surface_action,
            self.insert_surface_action,
            self.remove_surface_action,
        )

    def connect_signals(self):
        self.tableWidget.itemChanged.connect(self.on_item_changed_handler)
        self.tableWidget.customContextMenuRequested.connect(self.show_context_menu)
        self.tableWidget.itemSelectionChanged.connect(self.update_headers_on_selection)
        self.tableWidget.itemSelectionChanged.connect(self._update_surface_selection)
        self.connector.optimizationVariablesChanged.connect(
            self.full_refresh_from_optic
        )
        self.connector.document_state.committed.connect(self._on_document_change)

    def setup_table(self):
        self.tableWidget.blockSignals(True)
        self._updating_column_widths = False
        self._user_resized_columns = False
        self.tableWidget.setColumnCount(len(self.connector.get_column_headers()))
        self.tableWidget.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        # Prevent excessive column resizing
        header = self.tableWidget.horizontalHeader()
        header.setMinimumSectionSize(40)
        header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        # The last column absorbs spare width so a wide dock has no empty strip
        # beside the columns.
        header.setMaximumSectionSize(100000)
        header.setStretchLastSection(True)
        header.setDefaultSectionSize(80)
        self._fit_columns_to_viewport()
        header.sectionResized.connect(self._on_header_section_resized)

        # Prevent excessive row resizing
        self.tableWidget.verticalHeader().setMinimumSectionSize(30)
        self.tableWidget.verticalHeader().setMaximumSectionSize(70)
        self.tableWidget.verticalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Interactive
        )
        self.tableWidget.verticalHeader().setDefaultSectionSize(30)
        self.tableWidget.blockSignals(False)

    def _default_column_specs(self) -> list[tuple[int, int, bool]]:
        """Return ``(default_width, min_width, shrink_first)`` per column."""
        c = self.connector
        specs = {
            c.COL_TYPE: (125, 105, False),
            c.COL_COMMENT: (75, 40, True),
            c.COL_RADIUS: (80, 65, False),
            c.COL_THICKNESS: (80, 65, False),
            c.COL_MATERIAL: (85, 70, False),
            c.COL_CONIC: (65, 40, True),
            c.COL_SEMI_DIAMETER: (80, 65, False),
        }
        return [
            specs.get(col, (80, 50, False))
            for col in range(self.tableWidget.columnCount())
        ]

    def _fit_columns_to_viewport(self) -> None:
        """Fit columns into the viewport, shrinking Comment and Conic first."""
        specs = self._default_column_specs()
        if not specs:
            return
        widths = [default for default, _, _ in specs]
        avail = self.tableWidget.viewport().width()
        if avail > 0 and avail < sum(widths):
            deficit = sum(widths) - avail
            for phase_shrink_first in (True, False):
                if deficit <= 0:
                    break
                indices = [
                    i
                    for i, (_, _, shrink_first) in enumerate(specs)
                    if shrink_first == phase_shrink_first
                ]
                room = sum(widths[i] - specs[i][1] for i in indices)
                if room <= 0:
                    continue
                take = min(deficit, room)
                for i in indices:
                    col_room = widths[i] - specs[i][1]
                    cut = min(col_room, round(take * col_room / room))
                    widths[i] -= cut
                    deficit -= cut
        header = self.tableWidget.horizontalHeader()
        self._updating_column_widths = True
        try:
            for col, width in enumerate(widths):
                header.resizeSection(col, width)
        finally:
            self._updating_column_widths = False

    def _on_header_section_resized(self, *_args) -> None:
        if (
            not getattr(self, "_updating_column_widths", False)
            and QApplication.mouseButtons() != Qt.MouseButton.NoButton
        ):
            self._user_resized_columns = True

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        if not getattr(self, "_user_resized_columns", False):
            self._fit_columns_to_viewport()

    def eventFilter(self, source, event):
        if source is self.tableWidget and event.type() == QEvent.KeyPress:
            if event.key() == Qt.Key_Insert:
                self.add_surface_handler()
                return True
            if event.key() == Qt.Key_Delete:
                self.remove_surface_handler()
                return True
            if event.key() == Qt.Key_V and event.modifiers() == (
                Qt.ControlModifier | Qt.ShiftModifier
            ):
                self._request_add_optimization_variable()
                return True
        return super().eventFilter(source, event)

    def set_tolerance_heat(self, heat: ToleranceHeat) -> None:
        """Paint the sensitivity heat of ``heat`` on the rows.

        Args:
            heat: Per-surface heat of the tolerancing setup.
        """
        self.tolerance_heat = heat
        heat.changed.connect(self._repaint_heat)
        self._repaint_heat()

    def row_heat(self, ui_row: int) -> SurfaceHeat | None:
        """Return the heat of a table row, or None.

        Args:
            ui_row: Table row; inline property rows have none.
        """
        if self.tolerance_heat is None or ui_row < 0 or self.is_properties_row(ui_row):
            return None
        return self.tolerance_heat.surface(self.map_ui_row_to_surface_index(ui_row))

    def cell_is_toleranced(self, heat: SurfaceHeat, column: int) -> bool:
        """Return whether a column of a row carries a tolerance.

        Args:
            heat: Heat of the row.
            column: Table column.
        """
        return any(
            getattr(self.connector, column_attribute(kind), None) == column
            for kind, _ in heat.entries
        )

    def _repaint_heat(self) -> None:
        self.tableWidget.viewport().update()
        self.tableWidget.verticalHeader().viewport().update()

    def _free_keys(self) -> dict[int, str]:
        """Map LDE columns that can hold a free value to descriptor keys."""
        c = self.connector
        return {
            c.COL_RADIUS: "radius",
            c.COL_THICKNESS: "thickness",
            c.COL_CONIC: "conic",
            c.COL_MATERIAL: "index",
        }

    def _compute_free_map(self) -> dict:
        try:
            return free_descriptors(
                self.connector.get_optic(), self.connector.get_optimization_variables()
            )
        except Exception:
            logger.debug("No free-parameter marks.", exc_info=True)
            return {}

    @Slot()
    def _on_live_values_changed(self) -> None:
        """Repaint free cells while a run streams candidate values."""
        self.tableWidget.viewport().update()

    def _request_add_optimization_variable(self) -> None:
        """Emit requestAddOptimizationVariable for the currently focused cell."""
        ui_row = self.tableWidget.currentRow()
        ui_col = self.tableWidget.currentColumn()
        if ui_row < 0:
            return
        surface_index = self.map_ui_row_to_surface_index(ui_row)
        self.connector.requestAddOptimizationVariable.emit(
            surface_index, self._suggested_variable_type(ui_col)
        )

    def _suggested_variable_type(self, ui_col: int) -> str:
        """The variable type the Add Variable dialog starts with for a column."""
        return {
            self.connector.COL_THICKNESS: "thickness",
            self.connector.COL_CONIC: "conic",
        }.get(ui_col, "radius")

    def attach_glass_picker(
        self, widget: QLineEdit, index: QModelIndex, delegate: QStyledItemDelegate
    ) -> None:
        """Attach the smart glass picker to a material cell editor."""
        from .widgets.glass_picker import attach_glass_picker, make_shared_picker

        if getattr(self, "_glass_picker", None) is None:
            self._glass_picker = make_shared_picker(self)
        surface = self.map_ui_row_to_surface_index(index.row())

        def apply(ref) -> None:
            self.connector.set_surface_glass(surface, ref)

            def close() -> None:
                with contextlib.suppress(RuntimeError):
                    delegate.closeEditor.emit(
                        widget, QStyledItemDelegate.EndEditHint.RevertModelCache
                    )

            QTimer.singleShot(0, close)

        attach_glass_picker(
            widget,
            self._glass_picker,
            lambda: surface,
            lambda: self.connector.get_surface_glass(surface),
            apply,
        )

    def map_ui_row_to_surface_index(self, ui_row):
        return ui_row - sum(
            ui_row > surface_index + offset
            for offset, surface_index in enumerate(sorted(self.open_prop_source_rows))
        )

    def is_properties_row(self, ui_row):
        owner = self.map_ui_row_to_surface_index(ui_row)
        return (
            owner in self.open_prop_source_rows
            and ui_row == self.map_surface_index_to_ui_row(owner) + 1
        )

    def _update_surface_selection(self):
        indices = (
            self.map_ui_row_to_surface_index(index.row())
            for index in self.tableWidget.selectionModel().selectedRows()
        )
        self.interaction_state.set_selected_indices(indices)

    def map_surface_index_to_ui_row(self, surface_index):
        return surface_index + sum(
            owner < surface_index for owner in self.open_prop_source_rows
        )

    @Slot()
    def full_refresh_from_optic(self):
        self.load_data()
        self.update_headers_on_selection()

    def _on_document_change(self, change):
        """Keep local data updates from replacing active editors or selection."""
        if change.categories <= {"polarization", "presentation", "gui"}:
            if "presentation" in change.categories:
                self.tableWidget.viewport().update()
            return
        if self._table_loading:
            self.load_data()
            return
        if change.structural:
            self._refresh_structure()
            return
        self._apply_local_data_change(change)

    def _apply_local_data_change(self, change):
        """Update only the changed cells, sparing the active editor and selection."""
        table = self.tableWidget
        current = table.currentIndex()
        editing = table.state() == QAbstractItemView.State.EditingState
        rows = change.surface_indices or range(self.connector.get_surface_count())
        columns = change.columns or range(table.columnCount())
        display_rows = self.connector.get_surface_display_rows(rows, columns)
        edited_cell = (current.row(), current.column()) if editing else None
        previous = table.blockSignals(True)
        try:
            for surface_index in rows:
                row = self.map_surface_index_to_ui_row(surface_index)
                self._refresh_row_widgets(row, surface_index, columns)
                self._refresh_row_items(
                    row, columns, display_rows[surface_index], edited_cell
                )
        finally:
            table.blockSignals(previous)
        self.update_headers_on_selection()

    def _refresh_row_widgets(self, row, surface_index, columns):
        """Refresh the type and property-panel widgets of one surface row."""
        table = self.tableWidget
        if self.connector.COL_TYPE in columns:
            widget = table.cellWidget(row, self.connector.COL_TYPE)
            if isinstance(widget, SurfaceTypeWidget):
                widget.refresh_type_info()
        if surface_index in self.open_prop_source_rows:
            widget = table.cellWidget(row + 1, 0)
            if isinstance(widget, SurfacePropertiesWidget):
                widget.refresh_values()

    def _refresh_row_items(self, row, columns, display_row, edited_cell):
        """Rewrite changed item texts of one row, skipping the cell being edited."""
        table = self.tableWidget
        for column in columns:
            if (row, column) == edited_cell:
                continue
            item = table.item(row, column)
            if item is None:
                continue
            value = display_row[column]
            text = str(value) if value is not None else ""
            if item.text() != text:
                item.setText(text)

    def _refresh_structure(self):
        """Reload with surviving surface identities, including deferred batches."""
        self.full_refresh_from_optic()

    def _capture_table_state(self):
        if self._table_loading or self._table_failed:
            return self._pending_table_state
        table = self.tableWidget
        old_surfaces = getattr(self, "_displayed_surfaces", ())
        current_index = self.map_ui_row_to_surface_index(table.currentRow())
        current_id = (
            id(old_surfaces[current_index])
            if 0 <= current_index < len(old_surfaces)
            else None
        )
        properties = {}
        for owner in self.open_prop_source_rows:
            panel = table.cellWidget(self.map_surface_index_to_ui_row(owner) + 1, 0)
            if 0 <= owner < len(old_surfaces) and isinstance(
                panel, SurfacePropertiesWidget
            ):
                properties[id(old_surfaces[owner])] = panel.tabs.currentIndex()
        return {
            "current_id": current_id,
            "current_column": table.currentColumn(),
            "properties": properties,
            "horizontal": table.horizontalScrollBar().value(),
            "vertical": table.verticalScrollBar().value(),
        }

    def _restore_table_state(self):
        state = self._pending_table_state
        table = self.tableWidget
        selected_ids = {
            id(surface) for surface in self.interaction_state.selected_surfaces
        }
        table.clearSelection()
        for index, surface in enumerate(self._displayed_surfaces):
            row = self.map_surface_index_to_ui_row(index)
            if id(surface) in selected_ids:
                table.selectionModel().select(
                    table.model().index(row, 0),
                    QItemSelectionModel.Select | QItemSelectionModel.Rows,
                )
            if id(surface) == state["current_id"]:
                table.setCurrentCell(
                    row, state["current_column"], QItemSelectionModel.NoUpdate
                )
        table.horizontalScrollBar().setValue(state["horizontal"])
        table.verticalScrollBar().setValue(state["vertical"])

    def _process_table_cell(self, row, col_idx, header, display_row=None):
        """Creates and configures the appropriate widget or item for a
        single table cell."""
        if col_idx == self.connector.COL_TYPE:
            self._install_type_cell(row, col_idx)
        else:
            self._install_data_cell(row, col_idx, header, display_row)

    def _install_type_cell(self, row, col_idx):
        """Install the surface type widget of one row."""
        type_info = self.connector.get_surface_type_info(row)
        params = self.connector.get_surface_geometry_params(row)
        type_info["has_extra_params"] = bool(params)

        widget = SurfaceTypeWidget(row, type_info, self.connector)
        widget.surfaceTypeChanged.connect(
            lambda nt, r=row: self.connector.set_surface_type(r, nt)
        )
        # Enter or a double-click on the type cell opens the Surface Inspector,
        # which edits every parameter of the surface.
        widget.inspectorRequested.connect(lambda r=row: self.inspectorRequested.emit(r))
        self.tableWidget.setCellWidget(row, col_idx, widget)

        # Badge for non-standard variable types (asphere_coeff, index, …)
        _standard_types = {"radius", "thickness", "conic"}
        extra_var_types = [
            vd["type"]
            for vd in self.connector.get_optimization_variables()
            if vd.get("surface_number") == row and vd.get("type") not in _standard_types
        ]
        widget.setHasVariables(extra_var_types, self.links.tooltip(row, col_idx))

    def _install_data_cell(self, row, col_idx, header, display_row):
        """Install the text item (and range gauge) of one data cell."""
        item_data = (
            display_row[col_idx]
            if display_row is not None
            else self.connector.get_surface_data(row, col_idx)
        )
        item = QTableWidgetItem(str(item_data) if item_data is not None else "")
        if not self._cell_is_editable(row, header):
            item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
        self._attach_gauge(item, row, col_idx)
        self.tableWidget.setItem(row, col_idx, item)

    def _cell_is_editable(self, row, header):
        """Whether the data cell at ``row`` / ``header`` accepts edits."""
        num_surfaces = self.connector.get_surface_count()
        # Finite-conjugate systems need the object distance, medium
        # (immersion) and shape. The object's semi-diameter stays locked:
        # ObjectSurface does not serialize an aperture, so one set here
        # would be lost on save and break background layout snapshots. The
        # image radius and conic stay editable, for a curved image surface.
        is_image = row == num_surfaces - 1
        is_object_semi_diameter = row == 0 and header == "Semi-Diameter"
        is_non_editable_header = header in ["Thickness", "Material", "Semi-Diameter"]
        return not ((is_image and is_non_editable_header) or is_object_semi_diameter)

    def _attach_gauge(self, item, row, col_idx):
        """Free parameters carry a range gauge, painted by the delegate."""
        key = self._free_keys().get(col_idx)
        if key is None:
            return
        if self._free_map is None:
            self._free_map = self._compute_free_map()
        entry = self._free_map.get((row, key))
        if entry is None:
            return
        state = entry[1]
        cell = GaugeCell(row, key, state.min_val, state.max_val)
        item.setData(GAUGE_ROLE, cell)
        item.setToolTip(cell.describe(parse_number(item.text())))

    def _process_table_row(self, row_index, display_row=None):
        """Populates a single row in the lens data editor table."""
        self.tableWidget.setVerticalHeaderItem(
            row_index, QTableWidgetItem(str(row_index))
        )
        for col_idx, header in enumerate(self.connector.get_column_headers()):
            self._process_table_cell(row_index, col_idx, header, display_row)

    @Slot()
    def load_data(self):
        self._load_timer.stop()
        self._free_map = None
        self.links.refresh()
        self._pending_table_state = self._capture_table_state()
        if not self._table_loading:
            self._table_was_enabled = self.tableWidget.isEnabled()
            self._buttons_were_enabled = tuple(
                action.isEnabled() for action in self._surface_actions()
            )
        self._table_loading = True
        self._displayed_surfaces = tuple(self.connector.get_optic().surfaces)
        self.interaction_state.sync_document(self.connector.get_optic())
        self.interaction_state.set_hover()
        self.open_prop_source_rows = {
            index
            for index, surface in enumerate(self._displayed_surfaces)
            if id(surface) in self._pending_table_state["properties"]
        }
        if hasattr(self, "hover_tracker"):
            self.hover_tracker.set_suspended(True)
        self.tableWidget.blockSignals(True)
        self.tableWidget.setEnabled(False)
        for action in self._surface_actions():
            action.setEnabled(False)
        num_surfaces = self.connector.get_surface_count()
        old_count = self.tableWidget.rowCount()
        self._load_phase = "clear"
        self._display_rows = None
        self._next_load_row = 0
        self._pending_properties = iter(sorted(self.open_prop_source_rows))
        self._load_progress.setRange(0, 0)
        self._load_progress.setFormat("Updating lens data — %v of %m rows")
        if max(num_surfaces, old_count) <= self._SYNCHRONOUS_ROWS:
            self._load_table_batch(synchronous=True)
        else:
            self._load_progress.show()
            self._load_timer.start(0)

    @Slot()
    def _load_table_batch(self, *, synchronous=False):
        if not self._table_loading:
            return
        try:
            self._advance_table_batch(synchronous=synchronous)
        except Exception as exc:
            logger.debug("Lens table batch failed.", exc_info=True)
            self._finish_table_loading(str(exc) or type(exc).__name__)

    def _advance_table_batch(self, *, synchronous):
        """Advance one bounded widget batch, including property-panel restoration."""
        deadline = perf_counter() + self._BATCH_SECONDS
        count = len(self._displayed_surfaces)
        if self._load_phase == "clear" and self._run_clear_phase(
            count, synchronous, deadline
        ):
            return
        if self._load_phase == "capture" and self._run_capture_phase(
            count, synchronous
        ):
            return
        if self._run_populate_phase(count, synchronous, deadline):
            return
        if self._restore_property_panels(synchronous, deadline):
            return
        self._restore_table_state()
        self._finish_table_loading()

    def _run_clear_phase(self, count, synchronous, deadline):
        """Remove old rows; return True when the batch must yield to the timer."""
        while self.tableWidget.rowCount():
            self.tableWidget.removeRow(self.tableWidget.rowCount() - 1)
            if not synchronous and perf_counter() >= deadline:
                self._load_timer.start(0)
                return True
        self.tableWidget.setRowCount(count)
        self.tableWidget.setHorizontalHeaderLabels(self.connector.get_column_headers())
        self._load_phase = "capture"
        if not synchronous:
            self._load_timer.start(0)
            return True
        return False

    def _run_capture_phase(self, count, synchronous):
        """Capture display rows; return True when the batch must yield."""
        self._display_rows = self.connector.get_surface_display_rows()
        self._load_phase = "populate"
        self._load_progress.setRange(0, count)
        self._load_progress.setValue(0)
        if not synchronous:
            self._load_timer.start(0)
            return True
        return False

    def _run_populate_phase(self, count, synchronous, deadline):
        """Populate rows; return True when rows remain and the batch must yield."""
        while self._next_load_row < count:
            row = self._next_load_row
            self._process_table_row(row, self._display_rows[row])
            self._next_load_row += 1
            if not synchronous and perf_counter() >= deadline:
                break
        self._load_progress.setValue(self._next_load_row)
        if self._next_load_row < count:
            self._load_timer.start(0)
            return True
        return False

    def _restore_property_panels(self, synchronous, deadline):
        """Reopen property panels; return True when the batch must yield."""
        for owner in self._pending_properties:
            self._insert_properties_widget(owner)
            panel = self.tableWidget.cellWidget(
                self.map_surface_index_to_ui_row(owner) + 1, 0
            )
            panel.tabs.setCurrentIndex(
                self._pending_table_state["properties"][
                    id(self._displayed_surfaces[owner])
                ]
            )
            if not synchronous and perf_counter() >= deadline:
                self._load_timer.start(0)
                return True
        return False

    def _finish_table_loading(self, error=None):
        self._load_timer.stop()
        self._display_rows = None
        self._table_loading = False
        self._table_failed = error is not None
        if error:
            self.tableWidget.setRowCount(0)
        self.tableWidget.blockSignals(False)
        self.links.update_source()  # the current cell was restored without a signal
        self.tableWidget.setEnabled(self._table_was_enabled)
        for action, was_enabled in zip(
            self._surface_actions(), self._buttons_were_enabled, strict=True
        ):
            action.setEnabled(was_enabled)
        if error:
            self._load_progress.setRange(0, 1)
            self._load_progress.setValue(1)
            self._load_progress.setFormat(f"Unable to display lens data: {error}")
            self._load_progress.show()
        else:
            self._load_progress.hide()
        if hasattr(self, "hover_tracker"):
            self.hover_tracker.set_suspended(False)
            self.hover_tracker.refresh()
        self.hover_presentation.refresh()
        self.update_headers_on_selection()
        if error:
            self.loadingFailed.emit(error)
        else:
            self.loadingFinished.emit()

    def _insert_properties_widget(self, source_row):
        prop_row_index = self.map_surface_index_to_ui_row(source_row) + 1
        self.tableWidget.insertRow(prop_row_index)
        self.tableWidget.setVerticalHeaderItem(prop_row_index, QTableWidgetItem(""))
        prop_widget = SurfacePropertiesWidget(source_row, self.connector)
        prop_widget.closeRequested.connect(
            lambda: self.close_properties_widget(source_row)
        )
        self.tableWidget.setCellWidget(prop_row_index, 0, prop_widget)
        self.tableWidget.setSpan(prop_row_index, 0, 1, self.tableWidget.columnCount())
        default_props_height = prop_widget.sizeHint().height()
        self.tableWidget.verticalHeader().setMaximumSectionSize(
            max(
                default_props_height,
                self.tableWidget.verticalHeader().maximumSectionSize(),
            )
        )
        self.tableWidget.setRowHeight(prop_row_index, default_props_height)
        self.tableWidget.verticalHeader().setSectionResizeMode(
            prop_row_index, QHeaderView.ResizeMode.Fixed
        )

    @Slot()
    def update_headers_on_selection(self):
        selected_items = self.tableWidget.selectedItems()
        row = (
            self.tableWidget.currentRow()
            if not selected_items
            else selected_items[0].row()
        )
        surface_index = self.map_ui_row_to_surface_index(row)
        headers = self.connector.get_column_headers(surface_index)
        self.tableWidget.setHorizontalHeaderLabels(headers)

    def _flash_cell(
        self, row: int, col: int, valid: bool, duration_ms: int = 300
    ) -> None:
        """Briefly flash a cell green (valid) or red (invalid) after an edit.

        Args:
            row: Table row index.
            col: Table column index.
            valid: If ``True`` flash green, else red.
            duration_ms: How long the flash lasts in milliseconds.
        """
        item = self.tableWidget.item(row, col)
        if item is None:
            return
        flash_color = QColor(76, 175, 80, 120) if valid else QColor(244, 67, 54, 120)
        original_bg = item.background()

        def set_bg(color):
            if self.tableWidget.item(row, col) is not item:
                return
            previous = self.tableWidget.blockSignals(True)
            item.setBackground(QBrush(color))
            self.tableWidget.blockSignals(previous)

        set_bg(flash_color)
        timer = QTimer(self.tableWidget)
        timer.setSingleShot(True)
        timer.timeout.connect(lambda: set_bg(original_bg))
        timer.timeout.connect(timer.deleteLater)
        timer.start(duration_ms)

    @Slot(QTableWidgetItem)
    def on_item_changed_handler(self, item: QTableWidgetItem):
        if not self.tableWidget.signalsBlocked():
            row = item.row()
            col = item.column()
            text = item.text()
            surface_index = self.map_ui_row_to_surface_index(row)
            try:
                self.connector.set_surface_data(surface_index, col, text)
                self._flash_cell(row, col, valid=True)
            except Exception:
                logger.debug("Cell edit rejected.", exc_info=True)
                self._flash_cell(row, col, valid=False)

    @Slot()
    def add_surface_handler(self, surface_index_to_add_before=None):
        if surface_index_to_add_before is not None and not isinstance(
            surface_index_to_add_before, bool
        ):
            self.connector.add_surface(index=surface_index_to_add_before)
        else:
            ui_row = self.tableWidget.currentRow()
            surface_index = self.map_ui_row_to_surface_index(ui_row)
            insert_pos = (
                surface_index + 1
                if ui_row != -1
                else self.connector.get_surface_count() - 1
            )
            self.connector.add_surface(index=insert_pos)

    @Slot()
    def insert_surface_before_handler(self) -> None:
        """Insert a surface before the selected row (at the end if none)."""
        ui_row = self.tableWidget.currentRow()
        if ui_row == -1:
            self.add_surface_handler()
            return
        self.connector.add_surface(index=self.map_ui_row_to_surface_index(ui_row))

    @Slot()
    def remove_surface_handler(self, surface_index_to_remove=None):
        if surface_index_to_remove is None:
            ui_row = self.tableWidget.currentRow()
            if ui_row == -1:
                return
            surface_index_to_remove = self.map_ui_row_to_surface_index(ui_row)

        self.connector.remove_surface(surface_index_to_remove)

    def close_properties_widget(self, source_row):
        """Dismiss only this panel, leaving the other controls and drafts intact."""
        if source_row not in self.open_prop_source_rows:
            return
        table = self.tableWidget
        row = self.map_surface_index_to_ui_row(source_row) + 1
        panel = table.cellWidget(row, 0)
        focus = QApplication.focusWidget()
        focused = focus is panel or (focus is not None and panel.isAncestorOf(focus))
        previous = table.blockSignals(True)
        try:
            self.open_prop_source_rows.remove(source_row)
            table.removeRow(row)
            self._restore_property_spans()
            if focused:
                table.setCurrentCell(
                    self.map_surface_index_to_ui_row(source_row),
                    self.connector.COL_TYPE,
                    QItemSelectionModel.NoUpdate,
                )
                table.setFocus(Qt.OtherFocusReason)
        finally:
            table.blockSignals(previous)
        self._properties_changed()

    def _restore_property_spans(self):
        self.tableWidget.clearSpans()
        for owner in self.open_prop_source_rows:
            row = self.map_surface_index_to_ui_row(owner) + 1
            self.tableWidget.setSpan(row, 0, 1, self.tableWidget.columnCount())

    def _properties_changed(self):
        self._update_surface_selection()
        self.update_headers_on_selection()
        self.hover_tracker.refresh()
        self.hover_presentation.refresh()

    def _scroll_to_properties(self, source_row, scroll_position=None):
        """Keep the viewport anchored, revealing only the clipped part of a panel."""
        table = self.tableWidget
        horizontal = table.horizontalScrollBar()
        vertical = table.verticalScrollBar()
        if scroll_position is None:
            scroll_position = horizontal.value(), vertical.value()
        # Inserting a row changes the scroll range and can introduce a scrollbar.
        # Measure only after Qt has installed that geometry, without processing
        # unrelated events or letting scrollTo move horizontally to the span.
        table.doItemsLayout()
        horizontal.setValue(scroll_position[0])
        vertical.setValue(scroll_position[1])
        row = self.map_surface_index_to_ui_row(source_row) + 1
        top = table.rowViewportPosition(row)
        height = table.rowHeight(row)
        available = table.viewport().height()
        if height > available or top < 0:
            # A panel taller than the viewport cannot fit; keep its tabs/close
            # control accessible and allow normal scrolling through the rest.
            adjustment = top
        else:
            adjustment = max(0, top + height - available)
        vertical.setValue(vertical.value() + adjustment)

    @Slot()
    def toggle_properties_widget(self, source_row):
        if not 0 <= source_row < len(self._displayed_surfaces):
            return
        if source_row in self.open_prop_source_rows:
            self.close_properties_widget(source_row)
            return
        table = self.tableWidget
        scroll_position = (
            table.horizontalScrollBar().value(),
            table.verticalScrollBar().value(),
        )
        previous = table.blockSignals(True)
        try:
            self.open_prop_source_rows.add(source_row)
            self._insert_properties_widget(source_row)
            self._restore_property_spans()
        finally:
            table.blockSignals(previous)
        self._properties_changed()
        self._scroll_to_properties(source_row, scroll_position)

    def _add_free_action(self, menu: QMenu, surface_index: int, ui_col: int) -> None:
        """Add "Free for optimization" / "Fix" for the clicked value cell."""
        key = self._free_keys().get(ui_col)
        if key is None:
            return
        descriptor = get_descriptor(self.connector.get_optic(), surface_index, key)
        if descriptor is None or not descriptor.can_free:
            return
        is_free = (surface_index, key) in self._compute_free_map()
        action = menu.addAction("Fix" if is_free else "Free for optimization")
        action.triggered.connect(
            lambda _=False, d=descriptor, f=not is_free: set_free(self.connector, d, f)
        )

    @Slot("QPoint")
    def show_context_menu(self, pos):
        ui_row = self.tableWidget.rowAt(pos.y())
        if ui_row < 0:
            return

        is_prop_widget_row = self.is_properties_row(ui_row)

        surface_index = self.map_ui_row_to_surface_index(ui_row)

        menu = QMenu(self)
        menu.setObjectName("LDEContextMenu")

        if not is_prop_widget_row:
            add_above = menu.addAction("Add Surface Above")
            add_above.triggered.connect(lambda: self.add_surface_handler(surface_index))
            remove_action = menu.addAction("Remove Current Surface")
            remove_action.triggered.connect(
                lambda: self.remove_surface_handler(surface_index)
            )
            menu.addSeparator()
            props_action = menu.addAction("Toggle Surface Properties")
            props_action.setCheckable(True)
            props_action.setChecked(surface_index in self.open_prop_source_rows)
            props_action.triggered.connect(
                lambda: self.toggle_properties_widget(surface_index)
            )

            is_obj_or_img = (surface_index == 0) or (
                surface_index == self.connector.get_surface_count() - 1
            )

            menu.addSeparator()
            make_stop_action = menu.addAction("Make Stop Surface")
            make_stop_action.triggered.connect(
                lambda _=False, si=surface_index: self.connector.set_stop_surface(si)
            )

            if is_obj_or_img:
                if surface_index == 0:
                    add_above.setEnabled(False)
                remove_action.setEnabled(False)
                make_stop_action.setEnabled(False)

            menu.addSeparator()
            inspect_action = menu.addAction("Open in Surface Inspector")
            inspect_action.triggered.connect(
                lambda _=False, si=surface_index: self.inspectorRequested.emit(si)
            )
            ui_col = self.tableWidget.columnAt(pos.x())
            linked = self.links.add_actions(menu, surface_index, ui_col)
            if not linked:
                self._add_free_action(menu, surface_index, ui_col)
            self.varies.add_actions(menu, surface_index, ui_col)
            suggested_type = self._suggested_variable_type(ui_col)
            add_var_action = menu.addAction(
                "Add as Optimization Variable...  Ctrl+Shift+V"
            )
            add_var_action.triggered.connect(
                lambda _=False, si=surface_index, st=suggested_type: (
                    self.connector.requestAddOptimizationVariable.emit(si, st)
                )
            )
            if is_obj_or_img or linked:
                add_var_action.setEnabled(False)

        menu.exec(self.tableWidget.viewport().mapToGlobal(pos))
