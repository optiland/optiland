"""
Provides the GUI panel for editing system-wide optical properties.

This module defines the `SystemPropertiesPanel` which contains editors for
aperture, fields, wavelengths, and other system settings. A navigation list
with a live one-line summary per page switches between the editors.

@author: Manuel Fragata Mendes, 2025
"""

from __future__ import annotations

import contextlib
import logging
import math
from typing import TYPE_CHECKING

from PySide6.QtCore import Property as QtProperty
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QTimer, Slot
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontMetrics,
    QIcon,
    QPainter,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMenu,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QTableWidget,
    QTableWidgetItem,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from optiland.fields import (
    AngleField,
    ObjectHeightField,
    ParaxialImageHeightField,
    RealImageHeightField,
)

from .property_summaries import (
    FIELD_PRESETS,
    WAVELENGTH_PRESETS,
    aperture_derived,
    aperture_summary,
    field_unit,
    fields_summary,
    format_number,
    is_rotationally_symmetric,
    polarization_summary,
    wavelengths_summary,
)
from .services.history_service import same_state
from .services.surface_links import LinkError
from .theme.engine import current_theme
from .widgets.field_map import FieldMap
from .widgets.ray_aiming_section import RayAimingSection
from .widgets.spectrum_strip import SpectrumStrip, wavelength_swatch
from .widgets.spinbox_hit_areas import DoubleSpinBox

if TYPE_CHECKING:
    from .optiland_connector import OptilandConnector

logger = logging.getLogger(__name__)

_FIELD_TYPE_MAP: dict[type, str] = {
    AngleField: "angle",
    ObjectHeightField: "object_height",
    ParaxialImageHeightField: "paraxial_image_height",
    RealImageHeightField: "real_image_height",
}


# Fixed width of the navigation list, and widest form field, in pixels.
NAV_WIDTH = 140
FIELD_MAX_WIDTH = 240

#: Height of one table row, shared by every table on these pages.
TABLE_ROW_HEIGHT = 26

#: Item-data roles used by the navigation list.
SUMMARY_ROLE = int(Qt.ItemDataRole.UserRole) + 1
GLYPH_ROLE = int(Qt.ItemDataRole.UserRole) + 2
#: Item-data role holding the text a table cell was loaded with.
BASELINE_ROLE = int(Qt.ItemDataRole.UserRole) + 3

_APERTURE_HELP = {
    "EPD": "Entrance pupil diameter",
    "imageFNO": "Image-space F-number",
    "objectNA": "Object-space numerical aperture",
    "float_by_stop_size": "Aperture set by the stop's physical size",
}
_FIELD_UNIT_HELP = {"°": "degrees", "mm": "millimetres"}


def _style_form(form: QFormLayout) -> None:
    """Give a form right-aligned labels and fields that do not sprawl."""
    form.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    form.setFormAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
    form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
    form.setHorizontalSpacing(12)
    form.setVerticalSpacing(8)


def _style_table(table: QTableWidget) -> None:
    """Apply the shared row height and look to a property table."""
    table.verticalHeader().setDefaultSectionSize(TABLE_ROW_HEIGHT)
    table.verticalHeader().setMinimumSectionSize(TABLE_ROW_HEIGHT)
    table.setAlternatingRowColors(True)
    table.setObjectName("SysPropTable")


def draw_glyph(painter: QPainter, kind: str, box: QRectF, color: QColor) -> None:
    """Draw a small line glyph for a property page.

    Args:
        painter: Active painter.
        kind: One of ``"aperture"``, ``"fields"``, ``"wavelengths"`` or
            ``"polarization"``; anything else draws a dot.
        box: Square target rectangle.
        color: Stroke colour.
    """
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    pen = QPen(color, 1.4)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    c = box.center()
    r = min(box.width(), box.height()) / 2.0 - 1.5
    if kind == "aperture":
        painter.drawEllipse(c, r, r)
        painter.drawEllipse(c, r * 0.42, r * 0.42)
        for k in range(6):
            a = math.radians(60 * k + 30)
            painter.drawLine(
                QPointF(c.x() + r * 0.42 * math.cos(a), c.y() + r * 0.42 * math.sin(a)),
                QPointF(c.x() + r * math.cos(a), c.y() + r * math.sin(a)),
            )
    elif kind == "fields":
        painter.drawEllipse(c, r, r)
        painter.setBrush(color)
        for dx, dy in ((0.0, 0.0), (0.0, -0.5), (0.45, 0.35)):
            painter.drawEllipse(QPointF(c.x() + dx * r, c.y() + dy * r), 1.5, 1.5)
    elif kind == "wavelengths":
        steps = 24
        points = [
            QPointF(
                box.left() + 1 + (box.width() - 2) * i / steps,
                c.y() - math.sin(i / steps * 2 * math.pi * 1.5) * r * 0.62,
            )
            for i in range(steps + 1)
        ]
        for a, b in zip(points[:-1], points[1:], strict=True):
            painter.drawLine(a, b)
    elif kind == "polarization":
        painter.drawEllipse(c, r, r * 0.55)
        painter.drawLine(
            QPointF(c.x() - r, c.y() + r * 0.8), QPointF(c.x() + r, c.y() - r * 0.8)
        )
    else:
        painter.setBrush(color)
        painter.drawEllipse(c, 2.0, 2.0)
    painter.restore()


class _NavDelegate(QStyledItemDelegate):
    """Paints a glyph, a title and a muted live summary for each page."""

    ROW_HEIGHT = 44

    def sizeHint(self, option, index) -> QSize:  # noqa: N802, ANN001
        """Return a fixed two-line row size."""
        return QSize(option.rect.width(), self.ROW_HEIGHT)

    def paint(self, painter, option, index) -> None:  # noqa: ANN001
        """Paint one navigation row."""
        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        opt.text = ""
        opt.icon = QIcon()
        widget = option.widget
        style = widget.style() if widget is not None else None
        if style is not None:
            style.drawControl(
                QStyle.ControlElement.CE_ItemViewItem, opt, painter, widget
            )
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        nav = widget if isinstance(widget, _NavTree) else None
        text = (nav.item_color if nav else None) or option.palette.text().color()
        muted = (nav.muted_color if nav else None) or QColor(text)
        if nav is None or not nav.muted_color.isValid():
            muted = QColor(text)
            muted.setAlphaF(0.62)
        if selected and nav is not None and nav.selected_text_color.isValid():
            text = nav.selected_text_color
            muted = QColor(text)
            muted.setAlphaF(0.78)
        accent = (
            nav.accent_color if nav is not None else current_theme().color("accent")
        )

        rect = QRectF(option.rect)
        painter.save()
        if selected:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(accent)
            painter.drawRoundedRect(
                QRectF(rect.left() + 1, rect.top() + 8, 3, rect.height() - 16), 1.5, 1.5
            )
        glyph_box = QRectF(rect.left() + 10, rect.center().y() - 9, 18, 18)
        draw_glyph(painter, index.data(GLYPH_ROLE) or "", glyph_box, text)
        x = rect.left() + 38
        width = rect.width() - 38 - 6
        title_font = QFont(painter.font())
        title_font.setWeight(QFont.Weight.DemiBold)
        painter.setFont(title_font)
        painter.setPen(text)
        painter.drawText(
            QRectF(x, rect.top() + 6, width, 18),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            index.data(Qt.ItemDataRole.DisplayRole) or "",
        )
        small = QFont(painter.font())
        small.setWeight(QFont.Weight.Normal)
        small.setPointSizeF(max(small.pointSizeF() - 1.0, 7.0))
        painter.setFont(small)
        painter.setPen(muted)
        summary = index.data(SUMMARY_ROLE) or ""
        elided = QFontMetrics(small).elidedText(
            summary, Qt.TextElideMode.ElideRight, int(width)
        )
        painter.drawText(
            QRectF(x, rect.top() + 23, width, 16),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            elided,
        )
        painter.restore()


class _NavTree(QTreeWidget):
    """Navigation list whose delegate colours can be themed by a style sheet."""

    def __init__(self, parent: QWidget | None = None) -> None:
        """Initialise with unset (palette-derived) colours."""
        super().__init__(parent)
        self._item = QColor()
        self._muted = QColor()
        self._selected_text = QColor()
        self._accent = current_theme().color("accent")
        current_theme().themeChanged.connect(self._refresh_accent)

    def _refresh_accent(self) -> None:
        """Re-read the accent token after a theme change and repaint."""
        self._accent = current_theme().color("accent")
        self.viewport().update()

    def _get_item(self) -> QColor:
        return self._item

    def _set_item(self, color: QColor) -> None:
        self._item = QColor(color)
        self.viewport().update()

    def _get_muted(self) -> QColor:
        return self._muted

    def _set_muted(self, color: QColor) -> None:
        self._muted = QColor(color)
        self.viewport().update()

    def _get_selected_text(self) -> QColor:
        return self._selected_text

    def _set_selected_text(self, color: QColor) -> None:
        self._selected_text = QColor(color)
        self.viewport().update()

    def _get_accent(self) -> QColor:
        return self._accent

    def _set_accent(self, color: QColor) -> None:
        self._accent = QColor(color)
        self.viewport().update()

    itemColor = QtProperty(QColor, _get_item, _set_item)  # noqa: N815
    mutedColor = QtProperty(QColor, _get_muted, _set_muted)  # noqa: N815
    selectedTextColor = QtProperty(  # noqa: N815
        QColor, _get_selected_text, _set_selected_text
    )
    accentColor = QtProperty(QColor, _get_accent, _set_accent)  # noqa: N815

    @property
    def item_color(self) -> QColor | None:
        """QColor | None: Title colour, or ``None`` to use the palette."""
        return self._item if self._item.isValid() else None

    @property
    def muted_color(self) -> QColor:
        """QColor: Summary colour (invalid when unset)."""
        return self._muted

    @property
    def selected_text_color(self) -> QColor:
        """QColor: Title colour of the selected row (invalid when unset)."""
        return self._selected_text

    @property
    def accent_color(self) -> QColor:
        """QColor: Colour of the selected-row indicator bar."""
        return self._accent


class SystemPropertiesPanel(QWidget):
    """
    A widget that provides a user interface for editing system properties.

    This panel uses a navigation list (each entry with a glyph and a live
    summary) and a QStackedWidget to display the corresponding editor for
    each property (e.g., Aperture, Fields).

    Attributes:
        connector (OptilandConnector): The connector to the main application logic.
        navTree (QTreeWidget): The navigation list for selecting property editors.
        stackedWidget (QStackedWidget): The widget that holds the different editor
        pages.
        apertureEditor (ApertureEditor): The editor for aperture settings.
        fieldsEditor (FieldsEditor): The editor for field settings.
        wavelengthsEditor (WavelengthsEditor): The editor for wavelength settings.
    """

    def __init__(self, connector: OptilandConnector, parent=None):
        """Initializes the SystemPropertiesPanel."""
        super().__init__(parent)
        self.connector = connector
        self.setWindowTitle("System Properties")
        self._refresh_timer = QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.setInterval(60)
        self._refresh_timer.timeout.connect(self._refresh_derived_views)

        self._init_ui()
        self._create_editor_pages()

        self.navTree.itemClicked.connect(self.on_nav_item_clicked)
        self.navTree.currentItemChanged.connect(self._on_nav_current_changed)
        self.navTree.expandAll()
        if self.navTree.topLevelItemCount() > 0:
            self.navTree.setCurrentItem(self.navTree.topLevelItem(0))
            self.stackedWidget.setCurrentIndex(0)
        self.refresh_summaries()

        self.connector.document_state.committed.connect(self._on_document_change)

    def _on_document_change(self, change):
        if "polarization" in change.categories:
            self.polarizationEditor.load_data()
        if change.categories <= {"polarization", "presentation", "gui"}:
            self.refresh_summaries()
            return
        if change.structural or (change.affects_optics and not change.surface_indices):
            self.load_properties()
        elif change.affects_optics:
            # A surface edit changes the derived pupil quantities and summaries.
            self._refresh_timer.start()

    def _refresh_derived_views(self) -> None:
        """Refresh the aperture's derived block and the navigation summaries."""
        self.apertureEditor.refresh_derived()
        self.refresh_summaries()

    def _init_ui(self):
        """Initializes the main layout, navigation list,
        and stacked widget."""
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(8, 8, 8, 8)
        main_layout.setSpacing(8)

        self.navTree = _NavTree()
        self.navTree.setObjectName("SystemPropertiesNav")
        self.navTree.setHeaderHidden(True)
        self.navTree.setRootIsDecorated(False)
        self.navTree.setItemDelegate(_NavDelegate(self.navTree))
        self.navTree.setUniformRowHeights(True)
        self.navTree.setIndentation(0)
        # A compact, fixed-width list: the editor beside it gets all spare room.
        self.navTree.setFixedWidth(NAV_WIDTH)
        self.navTree.setSizePolicy(
            QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Expanding
        )
        main_layout.addWidget(self.navTree)

        self.stackedWidget = QStackedWidget()
        self.stackedWidget.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        main_layout.addWidget(self.stackedWidget, 1)

    def _create_editor_pages(self):
        """Creates and adds all the property editor pages to the
        navigation list and stacked widget."""
        self.apertureEditor = ApertureEditor(self.connector)
        self.fieldsEditor = FieldsEditor(self.connector)
        self.wavelengthsEditor = WavelengthsEditor(self.connector)
        self.polarizationEditor = PolarizationEditor(self.connector)

        self.add_nav_item("Aperture", self.apertureEditor, "aperture")
        self.add_nav_item("Fields", self.fieldsEditor, "fields")
        self.add_nav_item("Wavelengths", self.wavelengthsEditor, "wavelengths")
        self.add_nav_item("Polarization", self.polarizationEditor, "polarization")

    def add_nav_item(self, name, widget, glyph: str = ""):
        """
        Adds a navigation item and its corresponding widget editor.

        Args:
            name (str): The name to display in the navigation list.
            widget (QWidget): The editor widget to add to the stacked layout.
            glyph (str): Glyph kind drawn beside the name (see ``draw_glyph``).
        """
        item = QTreeWidgetItem(self.navTree, [name])
        index = self.stackedWidget.addWidget(widget)
        item.setData(0, Qt.ItemDataRole.UserRole, index)
        item.setData(0, GLYPH_ROLE, glyph)
        item.setData(0, SUMMARY_ROLE, "")
        item.setSizeHint(0, QSize(NAV_WIDTH, _NavDelegate.ROW_HEIGHT))

    def refresh_summaries(self) -> None:
        """Update the live one-line summary under every navigation entry."""
        optic = self.connector.get_optic()
        summaries = {
            self.apertureEditor: aperture_summary(optic),
            self.fieldsEditor: fields_summary(optic),
            self.wavelengthsEditor: wavelengths_summary(optic),
            self.polarizationEditor: polarization_summary(optic),
        }
        for i in range(self.navTree.topLevelItemCount()):
            item = self.navTree.topLevelItem(i)
            widget = self.stackedWidget.widget(item.data(0, Qt.ItemDataRole.UserRole))
            if widget in summaries:
                item.setData(0, SUMMARY_ROLE, summaries[widget])
                item.setToolTip(0, f"{item.text(0)}: {summaries[widget]}")
        self.navTree.viewport().update()

    @Slot(QTreeWidgetItem, int)
    def on_nav_item_clicked(self, item, column):
        """
        Handles clicks on navigation list items to switch editor pages.

        Args:
            item (QTreeWidgetItem): The clicked tree widget item.
            column (int): The column index that was clicked.
        """
        index = item.data(0, Qt.ItemDataRole.UserRole)
        if index is not None:
            self.stackedWidget.setCurrentIndex(index)

    def _on_nav_current_changed(self, current, previous) -> None:
        """Follow keyboard navigation in the list."""
        if current is not None:
            self.on_nav_item_clicked(current, 0)

    @Slot()
    def load_properties(self):
        """Loads or reloads data into all property editors."""
        self.apertureEditor.load_data()
        self.fieldsEditor.load_data()
        self.wavelengthsEditor.load_data()
        self.polarizationEditor.load_data()
        self.refresh_summaries()


BURST_MS = 350
"""Quiet time after the last wheel/arrow step before an edit is committed."""


class PropertyEditorBase(QWidget):
    """
    Abstract base class for property editor widgets.

    Provides a common structure for editors, including an OptilandConnector,
    a loading flag to prevent recursive updates, and abstract methods for UI
    initialization and data loading.

    Attributes:
        connector (OptilandConnector): The connector to the main application logic.
        is_loading (bool): A flag to indicate if data is being loaded, to prevent
                           unwanted signal emissions.
    """

    def __init__(self, connector: OptilandConnector, parent=None):
        """
        Initializes the PropertyEditorBase.

        Args:
            connector (OptilandConnector): The connector to the main application logic.
            parent (QWidget, optional): The parent widget. Defaults to None.
        """
        super().__init__(parent)
        self.connector = connector
        self.is_loading = False
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        # One commit per burst of wheel/arrow steps: the timer restarts on each
        # step and fires BURST_MS after the last one.
        self._burst_timer = QTimer(self)
        self._burst_timer.setSingleShot(True)
        self._burst_timer.setInterval(BURST_MS)
        self._burst_timer.timeout.connect(self.commit_pending)
        self.init_ui()

    def _commit(self, mutate) -> None:
        """Run ``mutate(optic)`` as one undoable edit and publish it once.

        The optic is restored if ``mutate`` raises, so a failed edit never
        leaves a half-applied system or an undo entry behind.

        Args:
            mutate: Callable taking the active optic and changing it.
        """
        document = self.connector.document
        old = document.capture()
        with document.transaction():
            try:
                mutate(document.optic)
            except Exception:
                # A rejected value usually fails before touching anything;
                # only roll back when the system really changed.
                if not same_state(document.capture(), old):
                    document.restore(old)
                raise
            # The document has restored the lens and told the user.
            with contextlib.suppress(LinkError):
                document.commit(old)

    @staticmethod
    def _set_invalid(widget: QWidget, reason: str | None, tip: str = "") -> None:
        """Show or clear the inline danger ring of an input.

        Args:
            widget: The input to mark.
            reason: Why the value is rejected, or None to clear the ring.
            tip: The tooltip restored when the ring is cleared.
        """
        invalid = reason is not None
        widget.setProperty("invalid", invalid)
        widget.setToolTip(reason if invalid else tip)
        style = widget.style()
        style.unpolish(widget)
        style.polish(widget)
        widget.update()

    def _mark_cell(self, item: QTableWidgetItem, reason: str | None) -> None:
        """Tint a table cell with the danger token and give the reason."""
        if reason is None:
            item.setData(Qt.ItemDataRole.BackgroundRole, None)
            item.setToolTip("")
            return
        tint = current_theme().color("danger")
        tint.setAlpha(70)
        item.setBackground(QBrush(tint))
        item.setToolTip(reason)

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt API
        """Esc anywhere on the page restores the last applied values."""
        if event.key() == Qt.Key.Key_Escape:
            self.restore_last_good()
            event.accept()
            return
        super().keyPressEvent(event)

    @Slot()
    def commit_pending(self) -> None:
        """Apply the edit that is waiting for the end of a burst (if any)."""
        self._burst_timer.stop()
        self._apply_pending()

    def _apply_pending(self) -> None:
        """Apply the editor's current draft; subclasses with spinboxes override."""

    def _step_made(self) -> None:
        """Restart the burst timer after a wheel or arrow step."""
        if not self.is_loading:
            self._burst_timer.start()

    @Slot()
    def restore_last_good(self) -> None:
        """Esc: drop the draft and show the last applied values again."""
        self._burst_timer.stop()
        self.load_data()

    @staticmethod
    def _make_header(title: str, hint: str) -> QWidget:
        """Build the page title and one-line hint shared by every page."""
        header = QWidget()
        layout = QVBoxLayout(header)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(1)
        title_label = QLabel(title)
        title_label.setObjectName("SysPropTitle")
        hint_label = QLabel(hint)
        hint_label.setObjectName("SysPropHint")
        hint_label.setWordWrap(True)
        layout.addWidget(title_label)
        layout.addWidget(hint_label)
        return header

    @staticmethod
    def _make_presets_button(entries: list[str], tip: str) -> QPushButton:
        """Build a ``Presets`` button whose menu lists ``entries``."""
        button = QPushButton("Presets")
        button.setObjectName("SysPropPresets")
        button.setToolTip(tip)
        menu = QMenu(button)
        for entry in entries:
            menu.addAction(entry).setData(entry)
        button.setMenu(menu)
        return button

    def init_ui(self):
        """
        Initializes the user interface of the editor.

        This method must be implemented by subclasses.
        """
        raise NotImplementedError

    def load_data(self):
        """
        Loads data from the optical system into the editor's widgets.

        This method must be implemented by subclasses.
        """
        raise NotImplementedError


class ApertureEditor(PropertyEditorBase):
    """A widget for editing the aperture properties of the optical system.

    Below the controls, a read-only block shows the paraxial quantities that
    follow from the aperture (pupil size, F-number, numerical apertures and
    focal length), so the consequence of an edit is visible at once.
    """

    _DERIVED_TILES = (
        ("epd", "EPD (mm)"),
        ("fno", "Image F/#"),
        ("na_image", "Image NA"),
        ("na_object", "Object NA"),
        ("efl", "EFL (mm)"),
        ("xpd", "Exit pupil (mm)"),
    )

    def init_ui(self):
        """Initializes the UI for the aperture editor."""
        outer = QFormLayout(self)
        outer.setContentsMargins(12, 12, 12, 12)
        _style_form(outer)
        outer.addRow(
            self._make_header("Aperture", "How much light the system accepts.")
        )

        layout = outer

        self.cmbApertureType = QComboBox()
        self.cmbApertureType.setMaximumWidth(FIELD_MAX_WIDTH)
        for key in self.connector.get_aperture_types():
            self.cmbApertureType.addItem(key)
            self.cmbApertureType.setItemData(
                self.cmbApertureType.count() - 1,
                _APERTURE_HELP.get(key, key),
                Qt.ItemDataRole.ToolTipRole,
            )
        layout.addRow("Aperture Type:", self.cmbApertureType)

        self.spnApertureValue = DoubleSpinBox()
        self.spnApertureValue.setMaximumWidth(FIELD_MAX_WIDTH)
        self.spnApertureValue.setDecimals(4)
        self.spnApertureValue.setRange(-1e9, 1e9)
        self.spnApertureValue.setSingleStep(0.1)
        # Typing commits on Enter / focus-out; wheel and arrow steps commit
        # once, BURST_MS after the last step.
        self.spnApertureValue.setKeyboardTracking(False)
        layout.addRow("Value:", self.spnApertureValue)

        self.rayAiming = RayAimingSection(self.connector, self._commit, BURST_MS)
        outer.addRow(self.rayAiming)

        caption = QLabel("DERIVED")
        caption.setObjectName("SysPropCaption")
        self._derived_caption = caption
        outer.addRow(caption)
        self._tiles: dict[str, QLabel] = {}
        self._tile_frames: dict[str, QFrame] = {}
        grid = QGridLayout()
        self._derived_grid = grid
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(8)
        for n, (key, label) in enumerate(self._DERIVED_TILES):
            tile = QFrame()
            tile.setObjectName("SysPropTile")
            tile_layout = QVBoxLayout(tile)
            tile_layout.setContentsMargins(10, 6, 10, 6)
            tile_layout.setSpacing(0)
            name = QLabel(label)
            name.setObjectName("SysPropCaption")
            value = QLabel("—")
            value.setObjectName("SysPropValue")
            value.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            tile_layout.addWidget(name)
            tile_layout.addWidget(value)
            grid.addWidget(tile, n // 2, n % 2)
            self._tiles[key] = value
            self._tile_frames[key] = tile
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        outer.addRow(grid)
        self.lblDerivedNote = QLabel("")
        self.lblDerivedNote.setObjectName("SysPropHint")
        self.lblDerivedNote.setWordWrap(True)
        outer.addRow(self.lblDerivedNote)

        self.cmbApertureType.currentTextChanged.connect(self._update_value_format)
        self.cmbApertureType.currentTextChanged.connect(self._on_type_changed)
        self.spnApertureValue.valueChanged.connect(self._on_value_stepped)
        self.spnApertureValue.editingFinished.connect(self.commit_pending)
        self._update_value_format(self.cmbApertureType.currentText())

    @Slot(str)
    def _on_type_changed(self, _text: str) -> None:
        """A combo change commits at once."""
        if not self.is_loading:
            self.commit_pending()

    @Slot(float)
    def _on_value_stepped(self, _value: float) -> None:
        """Validate the draft as it changes; commit after the burst ends."""
        if self.is_loading:
            return
        self._set_invalid(self.spnApertureValue, self._aperture_problem())
        self._step_made()

    def _aperture_problem(self) -> str | None:
        """Return why the current draft cannot be applied, or None."""
        if self.spnApertureValue.value() <= 0:
            what = (
                "F/#" if self.cmbApertureType.currentText() == "imageFNO" else "value"
            )
            return f"The aperture {what} must be greater than 0."
        return None

    def _apply_pending(self) -> None:
        self.apply_aperture_changes()

    @Slot(str)
    def _update_value_format(self, ap_type: str) -> None:
        """Show the unit that belongs to the selected aperture type."""
        self.spnApertureValue.setPrefix("f/" if ap_type == "imageFNO" else "")
        self.spnApertureValue.setSuffix(
            " mm" if ap_type in ("EPD", "float_by_stop_size") else ""
        )

    def refresh_derived(self) -> None:
        """Recompute the read-only derived block from the current system."""
        optic = self.connector.get_optic()
        derived = aperture_derived(optic)
        # Only quantities that apply to this system are shown; the rest are
        # hidden rather than shown as a dash or a misleading zero.
        shown = 0
        for key, _label in self._DERIVED_TILES:
            text = derived.get(key, "—")
            self._tiles[key].setText(text)
            frame = self._tile_frames[key]
            self._derived_grid.removeWidget(frame)
            if text == "—":
                frame.hide()
                continue
            self._derived_grid.addWidget(frame, shown // 2, shown % 2)
            frame.show()
            shown += 1
        self._derived_caption.setVisible(shown > 0)
        self.lblDerivedNote.setVisible(shown > 0)
        try:
            wavelength = float(optic.primary_wavelength)
        except Exception:  # note is decorative
            logger.debug("No primary wavelength.", exc_info=True)
            self.lblDerivedNote.setText("")
            return
        if is_rotationally_symmetric(optic):
            note = f"Paraxial values at the primary wavelength ({wavelength:.4f} µm)."
        else:
            note = (
                f"On-axis paraxial estimates at {wavelength:.4f} µm: the system "
                "is not rotationally symmetric, so use real-ray analyses for "
                "the final numbers."
            )
        self.lblDerivedNote.setText(note)

    @Slot()
    def load_data(self):
        """Loads aperture data from the current optical system into the UI."""
        self.is_loading = True
        optic = self.connector.get_optic()
        if optic and optic.aperture:
            self.cmbApertureType.setCurrentText(optic.aperture.ap_type)
            self._update_value_format(optic.aperture.ap_type)
            self.spnApertureValue.setValue(optic.aperture.value)
        else:
            self.cmbApertureType.setCurrentIndex(0)
            self.spnApertureValue.setValue(10.0)
        self.is_loading = False
        self._set_invalid(self.spnApertureValue, None)
        self.rayAiming.load()
        self.refresh_derived()

    @Slot()
    def apply_aperture_changes(self):
        """Commit the aperture draft as one undoable edit.

        An invalid draft (value of 0 or less) is flagged and never applied.
        """
        if self.is_loading:
            return
        problem = self._aperture_problem()
        self._set_invalid(self.spnApertureValue, problem)
        if problem:
            return
        optic = self.connector.get_optic()
        if optic:
            ap_type = self.cmbApertureType.currentText()
            ap_value = self.spnApertureValue.value()
            if (
                optic.aperture
                and optic.aperture.ap_type == ap_type
                and optic.aperture.value == ap_value
            ):
                return
            try:
                self._commit(lambda o: o.set_aperture(ap_type, ap_value))
            except ValueError as e:
                self._set_invalid(self.spnApertureValue, str(e))


class FieldsEditor(PropertyEditorBase):
    """A widget for editing the field points of the optical system.

    Alongside the table, a field map plots the points (normalised to the
    largest field) and updates as cells are edited.
    """

    _COLUMNS = 5  # X, Y, vignetting X, vignetting Y, weight

    def init_ui(self):
        """Initializes the UI for the fields editor."""
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(12, 12, 12, 12)
        main_layout.setSpacing(8)

        main_layout.addWidget(
            self._make_header("Fields", "Where the system is evaluated in the field.")
        )
        self._create_type_selector(main_layout)
        self._create_fields_table(main_layout)
        self._create_control_buttons(main_layout)

        self._defer_commit = QTimer(self)
        self._defer_commit.setSingleShot(True)
        self._defer_commit.setInterval(0)
        self._defer_commit.timeout.connect(self.apply_table_field_changes)
        self.cmbFieldType.currentTextChanged.connect(self.apply_field_type_change)
        self.btnAddField.clicked.connect(self.add_field)
        self.btnRemoveField.clicked.connect(self.remove_field)
        self.btnPresets.menu().triggered.connect(self._on_preset_chosen)
        self.tableFields.itemChanged.connect(self._on_item_edited)

    def _create_type_selector(self, parent_layout):
        """Creates the field type dropdown menu and the presets button."""
        row = QHBoxLayout()
        row.setSpacing(8)
        form_layout = QFormLayout()
        _style_form(form_layout)
        form_layout.setContentsMargins(0, 0, 0, 0)
        self.cmbFieldType = QComboBox()
        self.cmbFieldType.setMaximumWidth(FIELD_MAX_WIDTH)
        for _display, key in self.connector.get_field_types():
            self.cmbFieldType.addItem(_display, userData=key)
        form_layout.addRow("Field Type:", self.cmbFieldType)
        row.addLayout(form_layout, 1)
        self.btnPresets = self._make_presets_button(
            list(FIELD_PRESETS),
            "Replace the fields with a standard set, as fractions of the largest field",
        )
        row.addWidget(self.btnPresets)
        parent_layout.addLayout(row)

    def _create_fields_table(self, parent_layout):
        """Creates the table for editing field points."""
        self.tableFields = QTableWidget()
        self.tableFields.setColumnCount(self._COLUMNS)
        self._set_headers("°")
        self.tableFields.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )
        _style_table(self.tableFields)
        parent_layout.addWidget(self.tableFields, 1)

    def _set_headers(self, unit: str) -> None:
        """Label the columns, naming the unit of the field coordinates."""
        self.tableFields.setHorizontalHeaderLabels(
            [f"X ({unit})", f"Y ({unit})", "Vig. X", "Vig. Y", "Weight"]
        )
        tips = [
            "Field X coordinate",
            "Field Y coordinate",
            "Vignetting factor along X (0 = none)",
            "Vignetting factor along Y (0 = none)",
            "Relative weight (0 excludes the field from optimization)",
        ]
        for column, tip in enumerate(tips):
            self.tableFields.horizontalHeaderItem(column).setToolTip(tip)

    def _create_control_buttons(self, parent_layout):
        """Creates the field map and the Add, Remove, and Apply buttons."""
        row = QHBoxLayout()
        row.setSpacing(12)
        self.fieldMap = FieldMap()
        row.addWidget(self.fieldMap, 0, Qt.AlignmentFlag.AlignTop)
        column = QVBoxLayout()
        column.setSpacing(6)
        self.lblFieldInfo = QLabel("")
        self.lblFieldInfo.setObjectName("SysPropHint")
        self.lblFieldInfo.setWordWrap(True)
        column.addWidget(self.lblFieldInfo)
        column.addStretch()
        self.btnAddField = QPushButton("Add Field")
        self.btnRemoveField = QPushButton("Remove Field")
        for button in (self.btnAddField, self.btnRemoveField):
            column.addWidget(button)
        row.addLayout(column, 1)
        parent_layout.addLayout(row)

    @staticmethod
    def _cell_text(value: float) -> str:
        return format_number(float(value), 6)

    def _set_cell(self, row: int, column: int, text: str) -> None:
        item = QTableWidgetItem(text)
        item.setData(BASELINE_ROLE, text)
        item.setTextAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        self.tableFields.setItem(row, column, item)

    def _draft_points(self) -> tuple[list[tuple[float, float]], list[float]]:
        """Read the (possibly unapplied) table as map points and weights."""
        points: list[tuple[float, float]] = []
        weights: list[float] = []
        for row in range(self.tableFields.rowCount()):
            try:
                points.append(
                    (
                        float(self.tableFields.item(row, 0).text()),
                        float(self.tableFields.item(row, 1).text()),
                    )
                )
                weights.append(float(self.tableFields.item(row, 4).text()))
            except (ValueError, AttributeError):
                continue
        return points, weights

    def _update_map(self) -> None:
        """Redraw the field map from the table, and refresh the info label."""
        optic = self.connector.get_optic()
        unit = field_unit(optic)
        points, weights = self._draft_points()
        finite = [(x, y) for x, y in points if math.isfinite(x) and math.isfinite(y)]
        self.fieldMap.set_points(finite, weights[: len(finite)], unit)
        self.lblFieldInfo.setText(
            f"{fields_summary(optic)}. Dots are normalized to the largest "
            f"field; a hollow dot has zero weight."
        )

    @Slot(QTableWidgetItem)
    def _on_item_edited(self, item: QTableWidgetItem) -> None:
        """Commit a cell edit; the map follows the draft either way."""
        if self.is_loading:
            return
        self._update_map()
        # Publishing rebuilds the table; let this cell edit finish first.
        self._defer_commit.start()

    @Slot()
    def load_data(self):
        """Loads field data from the current optical system into the table."""
        self.is_loading = True
        optic = self.connector.get_optic()
        self._select_field_type(optic)
        self._set_headers(field_unit(optic))

        self.tableFields.setRowCount(0)
        if optic and optic.fields:
            self._fill_field_rows(optic)
        self.is_loading = False
        self._update_map()

    def _select_field_type(self, optic) -> None:
        """Select the combo entry that matches the optic's field definition."""
        if not (optic and optic.fields and optic.fields.field_definition):
            return
        key = _FIELD_TYPE_MAP.get(type(optic.fields.field_definition))
        if key is None:
            return
        for i in range(self.cmbFieldType.count()):
            if self.cmbFieldType.itemData(i) == key:
                self.cmbFieldType.setCurrentIndex(i)
                break

    def _fill_field_rows(self, optic) -> None:
        """Write one table row per field of ``optic``."""
        num_fields = optic.fields.num_fields
        self.tableFields.setRowCount(num_fields)
        for i, field_obj in enumerate(optic.fields.fields):
            self.tableFields.setVerticalHeaderItem(i, QTableWidgetItem(str(i)))
            for column, value in enumerate(
                (
                    field_obj.x,
                    field_obj.y,
                    field_obj.vx,
                    field_obj.vy,
                    field_obj.weight,
                )
            ):
                self._set_cell(i, column, self._cell_text(value))

    @Slot()
    def apply_field_type_change(self):
        """Applies the selected field type to the optical system."""
        if self.is_loading:
            return
        optic = self.connector.get_optic()
        if optic:
            new_type = self.cmbFieldType.currentData()
            if new_type is None or new_type == _FIELD_TYPE_MAP.get(
                type(optic.fields.field_definition)
            ):
                return
            try:
                self._commit(lambda o: o.fields.set_type(new_type))
            except ValueError as e:
                self._set_invalid(self.cmbFieldType, str(e))
                self.load_data()

    @Slot()
    def add_field(self):
        """Adds a new field point to the optical system."""
        optic = self.connector.get_optic()
        if optic:
            y_val = (
                optic.fields.max_y_field * 0.5
                if optic.fields.num_fields > 0 and optic.fields.max_y_field > 0
                else 1.0
                if optic.fields.num_fields == 0
                else 0.0
            )

            self._commit(lambda o: o.fields.add(y=y_val))

    @Slot()
    def remove_field(self):
        """Removes the selected field point from the optical system."""
        optic = self.connector.get_optic()
        current_row = self.tableFields.currentRow()
        if optic and current_row != -1 and optic.fields.num_fields > current_row:
            self._commit(lambda o: o.fields.fields.pop(current_row))

    def apply_preset(self, name: str) -> None:
        """Replace the fields with a preset set of Y fields.

        The preset gives fractions of the largest current field (or a default
        extent when the system has none), so switching presets keeps the
        field of view.

        Args:
            name: A key of ``FIELD_PRESETS``.
        """
        optic = self.connector.get_optic()
        fractions = FIELD_PRESETS.get(name)
        if not (optic and optic.fields and fractions):
            return
        extent = max(
            (math.hypot(float(f.x), float(f.y)) for f in optic.fields.fields),
            default=0.0,
        )
        if extent <= 0:
            extent = 10.0 if field_unit(optic) == "°" else 1.0

        def replace(o) -> None:
            o.fields.fields.clear()
            for fraction in fractions:
                o.fields.add(y=round(extent * fraction, 6))

        self._commit(replace)

    def _on_preset_chosen(self, action) -> None:
        self.apply_preset(action.data())

    def _field_cell_problem(self, row: int, column: int) -> str | None:
        """Return why one table cell cannot be applied, or None."""
        item = self.tableFields.item(row, column)
        try:
            value = float(item.text())
        except (ValueError, AttributeError):
            return "Enter a number."
        if not math.isfinite(value):
            return "The value must be finite."
        if column == 4 and value < 0:
            return "The weight must not be negative."
        return None

    def _field_values_from_row(self, row_index):
        """Validate one draft row without mutating the live prescription.

        Cells left as loaded keep the model's exact value, so applying never
        rounds numbers that were only displayed rounded.

        Raises:
            ValueError: If a cell of the row is not applicable.
        """
        values = []
        for column in range(self._COLUMNS):
            problem = self._field_cell_problem(row_index, column)
            if problem:
                raise ValueError(f"Invalid data in row {row_index + 1}: {problem}")
            values.append(float(self.tableFields.item(row_index, column).text()))
        return tuple(values)

    def _flag_invalid_cells(self) -> bool:
        """Mark every bad cell with the danger tint; True if any is bad."""
        any_bad = False
        self.is_loading = True
        try:
            for row in range(self.tableFields.rowCount()):
                for column in range(self._COLUMNS):
                    problem = self._field_cell_problem(row, column)
                    item = self.tableFields.item(row, column)
                    if item is not None:
                        self._mark_cell(item, problem)
                    any_bad = any_bad or problem is not None
        finally:
            self.is_loading = False
        return any_bad

    @Slot()
    def apply_table_field_changes(self):
        """Commit the fields table as one undoable edit.

        Invalid cells get a danger tint with the reason and nothing is applied
        until they are corrected (or Esc restores the last good values).
        """
        optic = self.connector.get_optic()
        if not (optic and optic.fields):
            return

        if self.tableFields.rowCount() != optic.fields.num_fields:
            self.load_data()  # Mismatch, so reload to be safe
            return

        if self._flag_invalid_cells():
            return
        rows = [
            self._field_values_from_row(i) for i in range(self.tableFields.rowCount())
        ]
        fields = optic.fields.fields
        merged: list[tuple[float, ...]] = []
        for row, field in enumerate(fields):
            current = (field.x, field.y, field.vx, field.vy, field.weight)
            merged.append(
                tuple(
                    current[column]
                    if self.tableFields.item(row, column).text()
                    == self.tableFields.item(row, column).data(BASELINE_ROLE)
                    else rows[row][column]
                    for column in range(self._COLUMNS)
                )
            )
        if all(
            (field.x, field.y, field.vx, field.vy, field.weight) == values
            for field, values in zip(fields, merged, strict=True)
        ):
            return

        def write(o) -> None:
            for field, values in zip(o.fields.fields, merged, strict=True):
                field.x, field.y, field.vx, field.vy, field.weight = values

        self._commit(write)


class WavelengthsEditor(PropertyEditorBase):
    """A widget for editing the wavelengths of the optical system.

    Each row shows the colour of its wavelength (or a UV/IR badge) and a star
    on the primary wavelength; a strip below the table marks the chosen
    wavelengths on the spectrum.
    """

    _REMOVE_TIP = "Remove the selected wavelength"

    def init_ui(self):
        """Initializes the UI for the wavelengths editor."""
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(12, 12, 12, 12)
        main_layout.setSpacing(8)

        self._create_header(main_layout)
        self._create_wavelengths_table(main_layout)
        self.spectrumStrip = SpectrumStrip()
        main_layout.addWidget(self.spectrumStrip)
        self._create_control_buttons(main_layout)

        self._defer_commit = QTimer(self)
        self._defer_commit.setSingleShot(True)
        self._defer_commit.setInterval(0)
        self._defer_commit.timeout.connect(self.apply_table_wavelength_changes)
        self.btnAddWavelength.clicked.connect(self.add_wavelength)
        self.btnRemoveWavelength.clicked.connect(self.remove_wavelength)
        self.btnSetPrimary.clicked.connect(self.set_primary_wavelength)
        self.btnPresets.menu().triggered.connect(self._on_preset_chosen)
        self.tableWavelengths.itemChanged.connect(self._on_item_edited)

    def _create_header(self, parent_layout):
        """Creates the title row with the presets button."""
        row = QHBoxLayout()
        row.setSpacing(8)
        row.addWidget(
            self._make_header(
                "Wavelengths", "The spectrum the system is evaluated at."
            ),
            1,
        )
        self.btnPresets = self._make_presets_button(
            [preset.name for preset in WAVELENGTH_PRESETS],
            "Replace the wavelengths with a standard set",
        )
        row.addWidget(self.btnPresets, 0, Qt.AlignmentFlag.AlignTop)
        parent_layout.addLayout(row)

    def _create_wavelengths_table(self, parent_layout):
        """Creates the table for editing wavelengths."""
        self.tableWavelengths = QTableWidget()
        self.tableWavelengths.setColumnCount(4)
        self.tableWavelengths.setHorizontalHeaderLabels(
            ["Value (µm)", "Unit", "Primary", "Weight"]
        )
        self.tableWavelengths.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )
        self.tableWavelengths.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.tableWavelengths.setSelectionMode(
            QAbstractItemView.SelectionMode.SingleSelection
        )
        _style_table(self.tableWavelengths)
        parent_layout.addWidget(self.tableWavelengths, 1)

    def _create_control_buttons(self, parent_layout):
        """Creates the control buttons for managing wavelengths."""
        button_layout = QGridLayout()
        # Short labels keep the page narrow enough for a compact dock on every
        # platform's font metrics; the tooltips carry the full action.
        self.btnAddWavelength = QPushButton("Add")
        self.btnAddWavelength.setToolTip("Add a wavelength")
        self.btnRemoveWavelength = QPushButton("Remove")
        self.btnRemoveWavelength.setToolTip(self._REMOVE_TIP)
        self.btnSetPrimary = QPushButton("Set Primary")
        self.btnSetPrimary.setToolTip("Set the selected wavelength as primary")
        button_layout.addWidget(self.btnAddWavelength, 0, 0)
        button_layout.addWidget(self.btnRemoveWavelength, 0, 1)
        button_layout.addWidget(self.btnSetPrimary, 1, 0)
        parent_layout.addLayout(button_layout)

    def _star_icon(self, filled: bool) -> QIcon:
        """Return the primary-wavelength marker icon."""
        pixmap = QPixmap(14, 14)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        star = current_theme().color("warning")
        painter.setPen(QPen(star, 1.2))
        painter.setBrush(star if filled else Qt.BrushStyle.NoBrush)
        points = []
        for k in range(10):
            radius = 6.0 if k % 2 == 0 else 2.6
            angle = math.radians(-90 + 36 * k)
            points.append(
                QPointF(7 + radius * math.cos(angle), 7 + radius * math.sin(angle))
            )
        painter.drawPolygon(points)
        painter.end()
        return QIcon(pixmap)

    def _swatch_for_text(self, text: str) -> QIcon | None:
        """Return the colour swatch for a cell's wavelength text, if valid."""
        try:
            value = float(text)
        except ValueError:
            return None
        if not math.isfinite(value) or value <= 0:
            return None
        return wavelength_swatch(value)

    def _update_strip(self) -> None:
        """Mark the table's (possibly unapplied) wavelengths on the strip."""
        values: list[float] = []
        primary = -1
        for row in range(self.tableWavelengths.rowCount()):
            try:
                value = float(self.tableWavelengths.item(row, 0).text())
            except (ValueError, AttributeError):
                continue
            if value > 0 and math.isfinite(value):
                if self.tableWavelengths.item(row, 2).text() == "Yes":
                    primary = len(values)
                values.append(value)
        self.spectrumStrip.set_wavelengths(values, primary)

    @Slot(QTableWidgetItem)
    def _on_item_edited(self, item: QTableWidgetItem) -> None:
        """Recolour a row's swatch and the strip as its value is edited."""
        if self.is_loading or item.column() not in (0, 3):
            return
        if item.column() == 3:
            self._defer_commit.start()
            return
        icon = self._swatch_for_text(item.text())
        self.is_loading = True
        try:
            item.setIcon(icon if icon is not None else QIcon())
        finally:
            self.is_loading = False
        self._update_strip()
        self._defer_commit.start()

    @Slot()
    def load_data(self):
        """Loads wavelength data from the current optical system into the table."""
        self.is_loading = True
        self._set_invalid(self.btnRemoveWavelength, None, self._REMOVE_TIP)
        self.tableWavelengths.setRowCount(0)
        optic = self.connector.get_optic()
        if optic and optic.wavelengths:
            num_wl = optic.wavelengths.num_wavelengths
            self.tableWavelengths.setRowCount(num_wl)
            for i, wl_obj in enumerate(optic.wavelengths.wavelengths):
                self.tableWavelengths.setVerticalHeaderItem(i, QTableWidgetItem(str(i)))
                text = f"{wl_obj.value:.4f}"
                item_value = QTableWidgetItem(text)
                item_value.setData(BASELINE_ROLE, text)
                item_value.setIcon(wavelength_swatch(wl_obj.value))
                item_value.setTextAlignment(
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                )
                self.tableWavelengths.setItem(i, 0, item_value)
                item_unit = QTableWidgetItem(
                    wl_obj._unit if hasattr(wl_obj, "_unit") else "um"
                )
                item_unit.setFlags(item_unit.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self.tableWavelengths.setItem(i, 1, item_unit)

                primary_item = QTableWidgetItem("Yes" if wl_obj.is_primary else "No")
                primary_item.setFlags(
                    primary_item.flags() & ~Qt.ItemFlag.ItemIsEditable
                )
                primary_item.setIcon(self._star_icon(bool(wl_obj.is_primary)))
                self.tableWavelengths.setItem(i, 2, primary_item)

                weight_text = format_number(float(wl_obj.weight), 6)
                weight_item = QTableWidgetItem(weight_text)
                weight_item.setData(BASELINE_ROLE, weight_text)
                weight_item.setTextAlignment(
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                )
                self.tableWavelengths.setItem(i, 3, weight_item)
        self.is_loading = False
        self._update_strip()

    @Slot()
    def add_wavelength(self):
        """Adds a new wavelength to the optical system."""
        optic = self.connector.get_optic()
        if optic:
            is_new_primary = optic.wavelengths.num_wavelengths == 0
            self._commit(
                lambda o: o.wavelengths.add(
                    0.6328, is_primary=is_new_primary, unit="um"
                )
            )

    @Slot()
    def remove_wavelength(self):
        """Removes the selected wavelength from the optical system."""
        optic = self.connector.get_optic()
        current_row = self.tableWavelengths.currentRow()
        if (
            optic
            and current_row != -1
            and optic.wavelengths.num_wavelengths > current_row
        ):
            reason = self._removal_problem(optic, current_row)
            self._set_invalid(self.btnRemoveWavelength, reason, self._REMOVE_TIP)
            if reason:
                return
            self._commit(lambda o: o.wavelengths.wavelengths.pop(current_row))

    @staticmethod
    def _removal_problem(optic, row: int) -> str | None:
        """Return why ``row`` cannot be removed, or None."""
        if optic.wavelengths.num_wavelengths == 1:
            return "A system needs at least one wavelength."
        if optic.wavelengths.wavelengths[row].is_primary:
            return "This is the primary wavelength; set another as primary first."
        return None

    @Slot()
    def set_primary_wavelength(self):
        """Sets the selected wavelength as the primary wavelength."""
        optic = self.connector.get_optic()
        current_row = self.tableWavelengths.currentRow()
        if (
            optic
            and current_row != -1
            and optic.wavelengths.num_wavelengths > current_row
        ):
            if optic.wavelengths.primary_index == current_row:
                return

            def promote(o) -> None:
                for i, wl_obj in enumerate(o.wavelengths.wavelengths):
                    wl_obj.is_primary = i == current_row

            self._commit(promote)

    def apply_preset(self, name: str) -> None:
        """Replace the wavelengths with a named preset.

        Args:
            name: The ``name`` of an entry of ``WAVELENGTH_PRESETS``.
        """
        optic = self.connector.get_optic()
        preset = next((p for p in WAVELENGTH_PRESETS if p.name == name), None)
        if not (optic and optic.wavelengths and preset):
            return

        def replace(o) -> None:
            o.wavelengths.wavelengths.clear()
            for index, value in enumerate(preset.values):
                o.wavelengths.add(value, is_primary=index == preset.primary, unit="um")

        self._commit(replace)

    def _on_preset_chosen(self, action) -> None:
        self.apply_preset(action.data())

    @Slot()
    def apply_table_wavelength_changes(self):
        """Applies changes from the wavelengths table to the optical system."""
        optic = self.connector.get_optic()
        if self.is_loading or not optic or not optic.wavelengths:
            return

        if self.tableWavelengths.rowCount() != optic.wavelengths.num_wavelengths:
            self.load_data()
            return
        wavelengths = optic.wavelengths.wavelengths
        if self._flag_invalid_cells(wavelengths):
            return
        drafts = self._read_wavelength_drafts(wavelengths)
        if all(
            wavelength.value == value and wavelength.weight == weight
            for wavelength, (value, weight) in zip(wavelengths, drafts, strict=True)
        ):
            return

        def write(o) -> None:
            for wavelength, (value, weight) in zip(
                o.wavelengths.wavelengths, drafts, strict=True
            ):
                if wavelength.value != value:
                    wavelength._value = value
                    wavelength._unit = "um"
                    wavelength._value_in_um = value
                wavelength.weight = weight

        self._commit(write)

    def _wavelength_cell_problem(self, row: int, column: int, current) -> str | None:
        """Return why one table cell cannot be applied, or None."""
        try:
            value = self._draft_cell(self.tableWavelengths.item(row, column), current)
        except (ValueError, AttributeError):
            return "Enter a number."
        if column == 0 and not (math.isfinite(value) and value > 0):
            return "A wavelength must be finite and greater than 0."
        if column == 3 and not (math.isfinite(value) and value >= 0):
            return "The weight must be finite and not negative."
        return None

    def _flag_invalid_cells(self, wavelengths) -> bool:
        """Mark every bad cell with the danger tint; True if any is bad."""
        any_bad = False
        self.is_loading = True
        try:
            for row, wavelength in enumerate(wavelengths):
                for column, current in ((0, wavelength.value), (3, wavelength.weight)):
                    problem = self._wavelength_cell_problem(row, column, current)
                    self._mark_cell(self.tableWavelengths.item(row, column), problem)
                    any_bad = any_bad or problem is not None
        finally:
            self.is_loading = False
        return any_bad

    def _read_wavelength_drafts(self, wavelengths) -> list[tuple[float, float]]:
        """Read and validate the (value, weight) pair of every table row.

        Raises:
            ValueError: If a cell is not a valid number or is out of range.
            AttributeError: If a table cell is missing.
        """
        drafts: list[tuple[float, float]] = []
        for row, wavelength in enumerate(wavelengths):
            value_item = self.tableWavelengths.item(row, 0)
            weight_item = self.tableWavelengths.item(row, 3)
            value = self._draft_cell(value_item, wavelength.value)
            weight = self._draft_cell(weight_item, wavelength.weight)
            if not (math.isfinite(value) and value > 0):
                raise ValueError("Wavelengths must be finite and positive")
            if not (math.isfinite(weight) and weight >= 0):
                raise ValueError("Weights must be finite and non-negative")
            drafts.append((value, weight))
        return drafts

    @staticmethod
    def _draft_cell(item: QTableWidgetItem, current: float) -> float:
        """Return ``current`` for an untouched cell, else the parsed cell text."""
        if item.text() == item.data(BASELINE_ROLE):
            return current
        return float(item.text())


class PolarizationEditor(PropertyEditorBase):
    """A widget for configuring the polarization state of the optical system.

    Provides a combobox to select between Ignore, Unpolarized, or Polarized
    and four numeric inputs for Ex, Ey, Phase X, and Phase Y.
    Phase values are shown in degrees; they are converted to radians before
    being passed to the core.

    When mode is not "Polarized", all four spin boxes are disabled.
    Validation errors are shown via an inline error label instead of a dialog.
    """

    def init_ui(self) -> None:
        """Initializes the polarization editor UI."""
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(12, 12, 12, 12)
        main_layout.setSpacing(8)

        main_layout.addWidget(
            self._make_header("Polarization", "The polarization state of the light.")
        )
        layout_mode = QHBoxLayout()
        layout_mode.addWidget(QLabel("Mode:"))
        self.cmbMode = QComboBox()
        self.cmbMode.addItems(["Ignore", "Unpolarized", "Polarized"])
        layout_mode.addWidget(self.cmbMode)
        layout_mode.addStretch()
        main_layout.addLayout(layout_mode)

        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        _style_form(form)

        self.spnEx = self._make_spinbox()
        self.spnEy = self._make_spinbox()
        self.spnPhaseX = self._make_angle_spinbox()
        self.spnPhaseY = self._make_angle_spinbox()

        form.addRow("Ex:", self.spnEx)
        form.addRow("Ey:", self.spnEy)
        form.addRow("Phase X (°):", self.spnPhaseX)
        form.addRow("Phase Y (°):", self.spnPhaseY)
        main_layout.addLayout(form)

        self.lblError = QLabel()
        self.lblError.setWordWrap(True)
        self.lblError.setObjectName("SysPropError")
        self.lblError.hide()
        main_layout.addWidget(self.lblError)

        self.lblApplied = QLabel()
        self.lblApplied.setWordWrap(True)
        main_layout.addWidget(self.lblApplied)
        main_layout.addStretch()

        self.cmbMode.currentIndexChanged.connect(self._on_mode_changed)
        self.cmbMode.currentIndexChanged.connect(self._on_mode_picked)
        for control in self._spinboxes():
            control.setKeyboardTracking(False)
            control.valueChanged.connect(self._on_value_stepped)
            control.editingFinished.connect(self.commit_pending)

        self._set_inputs_enabled(False)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _make_spinbox(self) -> QDoubleSpinBox:
        """Return a QDoubleSpinBox suitable for Ex / Ey amplitude."""
        spn = DoubleSpinBox()
        spn.setMaximumWidth(FIELD_MAX_WIDTH)
        spn.setDecimals(6)
        spn.setRange(-1e9, 1e9)
        spn.setSingleStep(0.1)
        return spn

    def _make_angle_spinbox(self) -> QDoubleSpinBox:
        """Return a QDoubleSpinBox suitable for phase angles in degrees."""
        spn = DoubleSpinBox()
        spn.setMaximumWidth(FIELD_MAX_WIDTH)
        spn.setDecimals(4)
        spn.setRange(-360.0, 360.0)
        spn.setSingleStep(1.0)
        spn.setSuffix(" °")
        return spn

    def _spinboxes(self) -> tuple[QDoubleSpinBox, ...]:
        return (self.spnEx, self.spnEy, self.spnPhaseX, self.spnPhaseY)

    @Slot(int)
    def _on_mode_picked(self, _index: int) -> None:
        """A mode change commits at once."""
        if not self.is_loading:
            self.lblApplied.clear()
            self.commit_pending()

    @Slot(float)
    def _on_value_stepped(self, _value: float) -> None:
        """Validate the draft as it changes; commit after the burst ends."""
        if self.is_loading:
            return
        self.lblApplied.clear()
        self._show_problem(self._polarization_problem())
        self._step_made()

    def _polarization_problem(self) -> str | None:
        """Return why the current draft cannot be applied, or None."""
        if (
            self.cmbMode.currentIndex() == 2
            and self.spnEx.value() == self.spnEy.value() == 0
        ):
            return "Polarized light requires a nonzero field amplitude."
        return None

    def _show_problem(self, reason: str | None) -> None:
        """Ring Ex and Ey and show ``reason`` under the form (None clears)."""
        for spn in (self.spnEx, self.spnEy):
            self._set_invalid(spn, reason)
        self.lblError.setText(reason or "")
        self.lblError.setVisible(reason is not None)

    def _apply_pending(self) -> None:
        self.apply_polarization()

    def _set_inputs_enabled(self, enabled: bool) -> None:
        """Enable or disable the four numeric spin boxes."""
        for spn in (self.spnEx, self.spnEy, self.spnPhaseX, self.spnPhaseY):
            spn.setEnabled(enabled)

    # ------------------------------------------------------------------
    # Slots
    # ------------------------------------------------------------------

    @Slot(int)
    def _on_mode_changed(self, index: int) -> None:
        """Enable/disable numeric inputs when the combo box changes."""
        self._set_inputs_enabled(index == 2)
        self._show_problem(None)

    @Slot()
    def load_data(self) -> None:
        """Load the current polarization state from the optic into the UI."""
        self.is_loading = True
        optic = self.connector.get_optic()
        self._show_problem(None)

        if optic is None:
            self.cmbMode.setCurrentIndex(0)
            self._set_inputs_enabled(False)
            self.is_loading = False
            return

        pol = optic.polarization
        if pol == "ignore" or pol is None:
            self.cmbMode.setCurrentIndex(0)
            self._set_inputs_enabled(False)
            self.spnEx.setValue(0.0)
            self.spnEy.setValue(0.0)
            self.spnPhaseX.setValue(0.0)
            self.spnPhaseY.setValue(0.0)
        elif hasattr(pol, "is_polarized"):
            if pol.is_polarized:
                self.cmbMode.setCurrentIndex(2)
                self._set_inputs_enabled(True)
                # Ex / Ey may be backend tensors; convert to plain float
                self.spnEx.setValue(float(pol.Ex))
                self.spnEy.setValue(float(pol.Ey))
                self.spnPhaseX.setValue(math.degrees(float(pol.phase_x)))
                self.spnPhaseY.setValue(math.degrees(float(pol.phase_y)))
            else:
                self.cmbMode.setCurrentIndex(1)
                self._set_inputs_enabled(False)
                self.spnEx.setValue(0.0)
                self.spnEy.setValue(0.0)
                self.spnPhaseX.setValue(0.0)
                self.spnPhaseY.setValue(0.0)
        else:
            self.cmbMode.setCurrentIndex(0)
            self._set_inputs_enabled(False)
            self.spnEx.setValue(0.0)
            self.spnEy.setValue(0.0)
            self.spnPhaseX.setValue(0.0)
            self.spnPhaseY.setValue(0.0)

        self.is_loading = False

    @Slot()
    def apply_polarization(self) -> None:
        """Read the form and apply the polarization state to the optic."""
        if self.is_loading:
            return
        problem = self._polarization_problem()
        self._show_problem(problem)
        if problem:
            return

        mode_idx = self.cmbMode.currentIndex()
        if mode_idx == 0:
            mode = "ignore"
        elif mode_idx == 1:
            mode = "unpolarized"
        else:
            mode = "polarized"

        if mode == "polarized":
            Ex = self.spnEx.value()
            Ey = self.spnEy.value()
            phase_x_deg = self.spnPhaseX.value()
            phase_y_deg = self.spnPhaseY.value()
        else:
            Ex = Ey = phase_x_deg = phase_y_deg = None

        try:
            self.connector.set_polarization_state(
                mode, Ex, Ey, phase_x_deg, phase_y_deg
            )
            # Reload to display the normalized values the core computed
            self.load_data()
            self.lblApplied.setText(
                "Polarization applied. View updates are shown in the System Viewer."
            )
        except ValueError as exc:
            self._show_problem(str(exc))
