"""Full Optimization Panel for the Optiland GUI.

Provides a dockable panel for configuring and running optical-system
optimisations.  The panel is divided into three tabs (Variables, Operands,
Optimizer), a persistent live-updates section, Run/Stop buttons, and a
scrollable results log, all above a live monitor of the running optimization.

Author: Manuel Fragata Mendes / Kramer Harrison, 2025
"""

from __future__ import annotations

import math
import time
from typing import TYPE_CHECKING

from PySide6.QtCore import Qt, QTimer, Signal, Slot
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from optiland_gui.services.preferences import preferences
from optiland_gui.theme.engine import current_theme
from optiland_gui.theme.icons import icon
from optiland_gui.utils.variants import set_variant

from .config import DEFAULT_TAB_POSITION
from .widgets.merit_table import (
    MeritSummary,
    NumberEditDelegate,
    OperandTypeDelegate,
    RangeBarDelegate,
    ShareBarDelegate,
    category_color,
    draw_icon,
    filter_operand_types,
    fraction_in_range,
    operand_display_name,
    operand_field_summary,
    order_by_share,
    summarize_operands,
)
from .widgets.optimization_monitor import OptimizationMonitor, OptimizationResultBar
from .widgets.spinbox_hit_areas import DoubleSpinBox, SpinBox

if TYPE_CHECKING:
    from .optiland_connector import OptilandConnector


# ---------------------------------------------------------------------------
# Helper dialogs
# ---------------------------------------------------------------------------


class AddVariableDialog(QDialog):
    """Small dialog for specifying a new optimization variable.

    Args:
        connector: The :class:`~optiland_gui.optiland_connector.OptilandConnector`.
        surface_index: Pre-selected surface number (default 1).
        suggested_type: Pre-selected variable type key (default ``"radius"``).
        parent: Parent widget.
    """

    def __init__(
        self,
        connector: OptilandConnector,
        surface_index: int = 1,
        suggested_type: str = "radius",
        initial_vd: dict | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(
            "Add Optimization Variable"
            if not initial_vd
            else "Edit Optimization Variable"
        )
        self.setMinimumWidth(380)
        self._connector = connector
        self._suggested_surface = surface_index
        if initial_vd:
            self._suggested_surface = initial_vd.get("surface_number", surface_index)
            suggested_type = initial_vd.get("type", suggested_type)

        self._param_widgets: dict[str, QWidget] = {}
        self._dynamic_rows: list[int] = []

        layout = QVBoxLayout(self)
        self.top_form = QFormLayout()
        self.dynamic_form = QFormLayout()
        self.bottom_form = QFormLayout()
        for f in [self.top_form, self.dynamic_form, self.bottom_form]:
            f.setSpacing(8)

        layout.addLayout(self.top_form)
        layout.addLayout(self.dynamic_form)
        layout.addLayout(self.bottom_form)

        # Surface number (always required for variables)
        self.spnSurface = SpinBox(self)
        self.spnSurface.setRange(0, 9999)
        self.spnSurface.setValue(self._suggested_surface)
        self.top_form.addRow("Surface #:", self.spnSurface)

        # Variable type
        self.cmbType = QComboBox(self)
        for display, key in connector.get_common_variable_types():
            self.cmbType.addItem(display, userData=key)
        self.top_form.addRow("Type:", self.cmbType)

        # Min / Max (always at the bottom)
        min_val = (
            str(initial_vd.get("min_val"))
            if initial_vd and initial_vd.get("min_val") is not None
            else "None"
        )
        max_val = (
            str(initial_vd.get("max_val"))
            if initial_vd and initial_vd.get("max_val") is not None
            else "None"
        )
        self.txtMin = QLineEdit(min_val, self)
        self.txtMax = QLineEdit(max_val, self)
        self.bottom_form.addRow("Min value:", self.txtMin)
        self.bottom_form.addRow("Max value:", self.txtMax)

        self.cmbType.currentIndexChanged.connect(self._rebuild_form)

        # Initial build
        idx = self.cmbType.findData(suggested_type)
        if idx >= 0:
            self.cmbType.setCurrentIndex(idx)

        self._rebuild_form()

        if initial_vd:
            self._apply_initial_vd(initial_vd)

        # Buttons
        buttons = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel, Qt.Horizontal, self
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _rebuild_form(self) -> None:
        """Clear and rebuild the dynamic parameters part of the form."""
        while self.dynamic_form.rowCount() > 0:
            self.dynamic_form.removeRow(0)

        self._param_widgets.clear()
        var_type = self.cmbType.currentData()
        meta = self._connector.get_variable_metadata(var_type)

        for name, info in meta.items():
            label = name.replace("_", " ").capitalize() + ":"
            widget = self._create_widget(name, info)
            self.dynamic_form.addRow(label, widget)
            self._param_widgets[name] = widget

    def _create_widget(self, name: str, info: dict) -> QWidget:
        """Create a widget based on metadata."""
        w_type = info.get("type", "int")

        if w_type == "int":
            w = SpinBox()
            w.setRange(info.get("min", 0), info.get("max", 1000000))
            w.setValue(info.get("default", 0))
            return w

        if w_type == "float":
            w = DoubleSpinBox()
            w.setRange(info.get("min", -1e9), info.get("max", 1e9))
            w.setDecimals(info.get("decimals", 4))
            w.setValue(info.get("default", 0.0))
            return w

        if w_type == "choice":
            w = QComboBox()
            w.addItems(info.get("options", []))
            idx = w.findText(info.get("default", ""))
            if idx >= 0:
                w.setCurrentIndex(idx)
            return w

        if w_type == "wavelength":
            w = QComboBox()
            w.addItem("Primary", userData="primary")
            for display, val in self._connector.get_wavelength_options():
                w.addItem(display, userData=val)
            return w

        return QLineEdit(str(info.get("default", "")))

    def _apply_initial_vd(self, vd: dict) -> None:
        """Apply parameters from vd to dynamic widgets."""
        for name, widget in self._param_widgets.items():
            if name in vd:
                val = vd[name]
                if isinstance(widget, QSpinBox | QDoubleSpinBox):
                    widget.setValue(val)
                elif isinstance(widget, QComboBox):
                    idx = widget.findData(val)
                    if idx < 0:
                        idx = widget.findText(str(val))
                    if idx >= 0:
                        widget.setCurrentIndex(idx)
                elif isinstance(widget, QLineEdit):
                    widget.setText(str(val))

    def get_variable_dict(self) -> dict:
        """Return the variable descriptor dict from the current form values."""

        def _parse_val(text):
            text = text.strip()
            if text.lower() == "none" or not text:
                return None
            try:
                return float(text)
            except ValueError:
                return None

        vd: dict = {
            "type": self.cmbType.currentData(),
            "surface_number": self.spnSurface.value(),
            "min_val": _parse_val(self.txtMin.text()),
            "max_val": _parse_val(self.txtMax.text()),
        }

        for name, widget in self._param_widgets.items():
            if isinstance(widget, QSpinBox | QDoubleSpinBox):
                vd[name] = widget.value()
            elif isinstance(widget, QComboBox):
                data = widget.currentData()
                vd[name] = data if data is not None else widget.currentText()
            elif isinstance(widget, QLineEdit):
                vd[name] = widget.text()

        return vd


class AddOperandDialog(QDialog):
    """Small dialog for specifying a new optimization operand.

    Args:
        connector: The :class:`~optiland_gui.optiland_connector.OptilandConnector`.
        parent: Parent widget.
    """

    def __init__(
        self,
        connector: OptilandConnector,
        initial_od: dict | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(
            "Add Optimization Operand"
            if not initial_od
            else "Edit Optimization Operand"
        )
        self.setMinimumWidth(440)
        self._connector = connector
        self._param_widgets: dict[str, QWidget] = {}

        layout = QVBoxLayout(self)
        self.top_form = QFormLayout()
        self.dynamic_form = QFormLayout()
        self.bottom_form = QFormLayout()
        for f in [self.top_form, self.dynamic_form, self.bottom_form]:
            f.setSpacing(8)

        layout.addLayout(self.top_form)
        layout.addLayout(self.dynamic_form)
        layout.addLayout(self.bottom_form)

        # Type-ahead search across every category
        self.txtSearch = QLineEdit(self)
        self.txtSearch.setPlaceholderText("Search operands (name, code or category)")
        self.txtSearch.setClearButtonEnabled(True)
        self.lstSearch = QListWidget(self)
        self.lstSearch.setObjectName("OperandSearchResults")
        self.lstSearch.setMaximumHeight(150)
        self.lstSearch.setVisible(False)
        self.txtSearch.textChanged.connect(self._on_search_edited)
        self.txtSearch.returnPressed.connect(self._on_search_enter)
        self.lstSearch.itemActivated.connect(self._on_search_picked)
        self.lstSearch.itemClicked.connect(self._on_search_picked)
        self.top_form.addRow("Search:", self.txtSearch)
        self.top_form.addRow("", self.lstSearch)

        # Category
        categories = list(connector.get_operand_categories().keys())
        self.cmbCategory = QComboBox(self)
        self.cmbCategory.addItems(categories)
        self.top_form.addRow("Category:", self.cmbCategory)

        # Type — filtered by category
        self.cmbType = QComboBox(self)
        self.top_form.addRow("Type:", self.cmbType)

        # Target / Weight (static)
        self.spnTarget = DoubleSpinBox(self)
        self.spnTarget.setDecimals(6)
        self.spnTarget.setRange(-1e9, 1e9)
        self.spnTarget.setValue(0.0)

        self.spnWeight = DoubleSpinBox(self)
        self.spnWeight.setDecimals(4)
        self.spnWeight.setRange(0.0, 1e9)
        self.spnWeight.setValue(1.0)

        self.bottom_form.addRow(QLabel("<hr>"))
        self.bottom_form.addRow("Target:", self.spnTarget)
        self.bottom_form.addRow("Weight:", self.spnWeight)

        self.cmbCategory.currentTextChanged.connect(self._on_category_changed)
        self.cmbType.currentTextChanged.connect(self._rebuild_form)

        if initial_od:
            cat_idx = self.cmbCategory.findText(initial_od.get("category", ""))
            if cat_idx >= 0:
                self.cmbCategory.setCurrentIndex(cat_idx)

            self._on_category_changed(self.cmbCategory.currentText())

            type_idx = self.cmbType.findText(initial_od.get("type", ""))
            if type_idx >= 0:
                self.cmbType.setCurrentIndex(type_idx)

            self.spnTarget.setValue(initial_od.get("target", 0.0))
            self.spnWeight.setValue(initial_od.get("weight", 1.0))
        else:
            # Initial build
            self._on_category_changed(self.cmbCategory.currentText())

        if initial_od:
            self._apply_initial_od(initial_od)

        self._error_label = QLabel("")
        self._error_label.setObjectName("OptDialogError")
        self._error_label.setVisible(False)
        layout.addWidget(self._error_label)

        buttons = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel, Qt.Horizontal, self
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def keyPressEvent(self, event) -> None:  # noqa: N802
        """Keep Enter in the search box from accepting the dialog."""
        if event.key() in (Qt.Key_Return, Qt.Key_Enter) and self.txtSearch.hasFocus():
            self._on_search_enter()
            return
        super().keyPressEvent(event)

    def search_matches(self, query: str) -> list[tuple[str, str]]:
        """Return ``(category, type)`` pairs matching a search query."""
        return filter_operand_types(query, self._connector.get_operand_categories())

    @Slot(str)
    def _on_search_edited(self, text: str) -> None:
        """Fill the result list from the typed query; hide it when empty."""
        self.lstSearch.clear()
        if not text.strip():
            self.lstSearch.setVisible(False)
            return
        for category, key in self.search_matches(text):
            name = operand_display_name(key)
            label = f"{name}   {key}" if name != key else key
            item = QListWidgetItem(f"{label}   ·   {category}")
            item.setData(Qt.UserRole, (category, key))
            self.lstSearch.addItem(item)
        if self.lstSearch.count():
            self.lstSearch.setCurrentRow(0)
        else:
            self.lstSearch.addItem(QListWidgetItem("No matching operand"))
            self.lstSearch.item(0).setFlags(Qt.NoItemFlags)
        self.lstSearch.setVisible(True)

    @Slot()
    def _on_search_enter(self) -> None:
        """Pick the highlighted result with Enter instead of closing the dialog."""
        item = self.lstSearch.currentItem()
        if item is not None:
            self._on_search_picked(item)

    @Slot(QListWidgetItem)
    def _on_search_picked(self, item: QListWidgetItem) -> None:
        """Select the category and type chosen from the result list."""
        entry = item.data(Qt.UserRole)
        if not entry:
            return
        self.select_operand(*entry)
        self.txtSearch.clear()

    def select_operand(self, category: str, key: str) -> None:
        """Select an operand type (and its category) in the form."""
        index = self.cmbCategory.findText(category)
        if index >= 0:
            self.cmbCategory.setCurrentIndex(index)
            self._on_category_changed(category)
        type_index = self.cmbType.findText(key)
        if type_index >= 0:
            self.cmbType.setCurrentIndex(type_index)

    @Slot(str)
    def _on_category_changed(self, category: str) -> None:
        """Repopulate the Type combo when the category changes."""
        self.cmbType.blockSignals(True)
        self.cmbType.clear()
        types = self._connector.get_operand_categories().get(category, [])
        self.cmbType.addItems(types)
        self.cmbType.blockSignals(False)
        self._rebuild_form()

    def _rebuild_form(self) -> None:
        """Clear and rebuild the dynamic parameters part of the form."""
        while self.dynamic_form.rowCount() > 0:
            self.dynamic_form.removeRow(0)

        self._param_widgets.clear()
        op_type = self.cmbType.currentText()
        if not op_type:
            return

        meta = self._connector.get_operand_metadata(op_type)

        if meta:
            # Header for extra parameters
            sep = QLabel("<b>Parameters</b>")
            sep.setAlignment(Qt.AlignCenter)
            self.dynamic_form.addRow(sep)

            for name, info in meta.items():
                label = (
                    name.replace("_", " ")
                    .replace("line ray", "Ray A")
                    .replace("point ray", "Ray B")
                    .capitalize()
                    + ":"
                )
                widget = self._create_widget(name, info)
                self.dynamic_form.addRow(label, widget)
                self._param_widgets[name] = widget

    def _create_widget(self, name: str, info: dict) -> QWidget:
        """Create a widget based on metadata."""
        factories = {
            "int": self._create_int_widget,
            "float": self._create_float_widget,
            "choice": self._create_choice_widget,
            "wavelength": self._create_wavelength_widget,
            "tuple": self._create_tuple_widget,
        }
        factory = factories.get(info.get("type", "int"), self._create_text_widget)
        return factory(name, info)

    def _create_int_widget(self, name: str, info: dict) -> QWidget:
        """Create the spin box of an integer parameter."""
        w = SpinBox()
        w.setRange(info.get("min", 0), info.get("max", 9999))

        default = info.get("default", 1)
        if "surface" in name.lower():
            optic = self._connector.get_optic()
            if optic:
                # Default to image surface (last surface)
                default = max(0, optic.surface_group.num_surfaces - 1)

        w.setValue(default)
        return w

    def _create_float_widget(self, name: str, info: dict) -> QWidget:
        """Create the double spin box of a float parameter."""
        w = DoubleSpinBox()
        if name in ["Hx", "Hy", "Px", "Py"]:
            w.setRange(-1.0, 1.0)
        else:
            w.setRange(info.get("min", -1e9), info.get("max", 1e9))
        w.setDecimals(info.get("decimals", 4))
        w.setValue(info.get("default", 0.0))
        return w

    def _create_choice_widget(self, name: str, info: dict) -> QWidget:
        """Create the combo box of a parameter with fixed options."""
        w = QComboBox()
        w.addItems(info.get("options", []))
        idx = w.findText(info.get("default", ""))
        if idx >= 0:
            w.setCurrentIndex(idx)
        return w

    def _create_wavelength_widget(self, name: str, info: dict) -> QWidget:
        """Create the combo box listing the primary and system wavelengths."""
        w = QComboBox()
        w.addItem("Primary", userData="primary")
        for display, val in self._connector.get_wavelength_options():
            w.addItem(display, userData=val)
        return w

    def _create_tuple_widget(self, name: str, info: dict) -> QWidget:
        """Create a pair of spin boxes for a tuple parameter such as (Hx, Hy)."""
        container = QWidget()
        h_layout = QHBoxLayout(container)
        h_layout.setContentsMargins(0, 0, 0, 0)

        w1 = DoubleSpinBox()
        w2 = DoubleSpinBox()

        if "coords" in name.lower():
            w1.setRange(-1.0, 1.0)
            w2.setRange(-1.0, 1.0)
        else:
            w1.setRange(-1e9, 1e9)
            w2.setRange(-1e9, 1e9)

        w1.setDecimals(4)
        w1.setValue(info.get("default", [0.0, 0.0])[0])

        w2.setDecimals(4)
        w2.setValue(info.get("default", [0.0, 0.0])[1])

        h_layout.addWidget(w1)
        h_layout.addWidget(w2)

        # Monkey-patch a way to get the value
        container.get_value = lambda: [w1.value(), w2.value()]
        return container

    @staticmethod
    def _create_text_widget(name: str, info: dict) -> QWidget:
        """Create the line edit used for any other parameter type."""
        return QLineEdit(str(info.get("default", "")))

    def _apply_initial_od(self, od: dict) -> None:
        """Apply parameters from od to dynamic widgets."""
        input_data = od.get("input_data", {})
        for name, widget in self._param_widgets.items():
            if name in input_data:
                self._set_param_widget_value(widget, input_data[name])

    @staticmethod
    def _set_param_widget_value(widget: QWidget, val: object) -> None:
        """Show ``val`` in a dynamic parameter widget of any supported kind."""
        if hasattr(widget, "get_value"):  # Tuple container
            spinboxes = widget.findChildren(QDoubleSpinBox)
            if len(spinboxes) >= 2 and isinstance(val, list | tuple) and len(val) >= 2:
                spinboxes[0].setValue(val[0])
                spinboxes[1].setValue(val[1])
        elif isinstance(widget, QSpinBox | QDoubleSpinBox):
            widget.setValue(val)
        elif isinstance(widget, QComboBox):
            idx = widget.findData(val)
            if idx < 0:
                idx = widget.findText(str(val))
            if idx >= 0:
                widget.setCurrentIndex(idx)
        elif isinstance(widget, QLineEdit):
            widget.setText(str(val))

    def accept(self) -> None:
        """Validate before accepting."""
        # For now, minimal validation as GUI is more restrictive than JSON
        super().accept()

    def get_operand_dict(self) -> dict:
        """Return the operand descriptor dict from the current form values."""
        input_data = {}
        for name, widget in self._param_widgets.items():
            if hasattr(widget, "get_value"):
                input_data[name] = widget.get_value()
            elif isinstance(widget, QSpinBox | QDoubleSpinBox):
                input_data[name] = widget.value()
            elif isinstance(widget, QComboBox):
                data = widget.currentData()
                input_data[name] = data if data is not None else widget.currentText()
            elif isinstance(widget, QLineEdit):
                input_data[name] = widget.text()

        return {
            "type": self.cmbType.currentText(),
            "category": self.cmbCategory.currentText(),
            "target": self.spnTarget.value(),
            "min_val": None,
            "max_val": None,
            "weight": self.spnWeight.value(),
            "input_data": input_data,
        }


class AutoGenerateOperandsDialog(QDialog):
    """Dialog for batch-generating image quality operands.

    Args:
        connector: The :class:`~optiland_gui.optiland_connector.OptilandConnector`.
        parent: Parent widget.
    """

    def __init__(
        self,
        connector: OptilandConnector,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Auto-Generate Image Quality Operands")
        self.setMinimumWidth(500)
        self._connector = connector

        layout = QVBoxLayout(self)

        # Selection Group (Fields & Wavelengths)
        selection_layout = QHBoxLayout()

        # Fields
        field_group = QGroupBox("Fields")
        field_vbox = QVBoxLayout(field_group)
        self.listFields = QListWidget()
        optic = connector.get_optic()
        if optic:
            field_coords = optic.fields.get_field_coords()
            for i, (hx, hy) in enumerate(field_coords):
                display_name = f"Field {i + 1}: ({hx:.3f}, {hy:.3f})"
                item = QListWidgetItem(display_name)
                item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
                item.setCheckState(Qt.Checked)
                item.setData(Qt.UserRole, (hx, hy))
                self.listFields.addItem(item)
        field_vbox.addWidget(self.listFields)
        selection_layout.addWidget(field_group)

        # Wavelengths
        wave_group = QGroupBox("Wavelengths")
        wave_vbox = QVBoxLayout(wave_group)
        self.listWaves = QListWidget()
        if optic:
            wavelength_values = optic.wavelengths.get_wavelengths()
            for wl in wavelength_values:
                display_name = f"{wl:.4f} µm"
                item = QListWidgetItem(display_name)
                item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
                item.setCheckState(Qt.Checked)
                item.setData(Qt.UserRole, wl)
                self.listWaves.addItem(item)
        wave_vbox.addWidget(self.listWaves)
        selection_layout.addWidget(wave_group)

        layout.addLayout(selection_layout)

        # Metric Group
        metric_group = QGroupBox("Target Metric")
        metric_hbox = QHBoxLayout(metric_group)
        self.radRMS = QRadioButton("RMS Spot Size")
        self.radOPD = QRadioButton("Optical Path Difference (OPD)")
        self.radRMS.setChecked(True)
        metric_hbox.addWidget(self.radRMS)
        metric_hbox.addWidget(self.radOPD)
        layout.addWidget(metric_group)

        # Parameters Form
        params_group = QGroupBox("Parameters")
        self.form_layout = QFormLayout(params_group)

        self.spnRays = SpinBox()
        self.spnRays.setRange(1, 100)
        self.spnRays.setValue(3)
        self.form_layout.addRow("Number of Rays:", self.spnRays)

        self.cmbDist = QComboBox()
        self.form_layout.addRow("Distribution:", self.cmbDist)

        self.spnTarget = DoubleSpinBox()
        self.spnTarget.setDecimals(6)
        self.spnTarget.setRange(-1e9, 1e9)
        self.spnTarget.setValue(0.0)
        self.form_layout.addRow("Target:", self.spnTarget)

        self.spnWeight = DoubleSpinBox()
        self.spnWeight.setDecimals(4)
        self.spnWeight.setRange(0.0, 1e9)
        self.spnWeight.setValue(1.0)
        self.form_layout.addRow("Weight:", self.spnWeight)

        layout.addWidget(params_group)

        # Signals
        self.radRMS.toggled.connect(self._update_distributions)
        self.radOPD.toggled.connect(self._update_distributions)

        # Initial distributions
        self._update_distributions()

        # Buttons
        buttons = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel, Qt.Horizontal, self
        )
        buttons.button(QDialogButtonBox.Ok).setText("Generate")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _update_distributions(self) -> None:
        self.cmbDist.clear()
        if self.radRMS.isChecked():
            self.cmbDist.addItems(["hexapolar", "grid", "uniform", "random"])
        else:
            self.cmbDist.addItems(["gaussian_quad", "hexapolar", "grid"])

    def get_selection(self) -> dict:
        fields = []
        for i in range(self.listFields.count()):
            item = self.listFields.item(i)
            if item.checkState() == Qt.Checked:
                fields.append(item.data(Qt.UserRole))

        waves = []
        for i in range(self.listWaves.count()):
            item = self.listWaves.item(i)
            if item.checkState() == Qt.Checked:
                waves.append(item.data(Qt.UserRole))

        return {
            "fields": fields,
            "wavelengths": waves,
            "metric": "rms_spot_size" if self.radRMS.isChecked() else "OPD_difference",
            "num_rays": self.spnRays.value(),
            "distribution": self.cmbDist.currentText(),
            "target": self.spnTarget.value(),
            "weight": self.spnWeight.value(),
        }


# ---------------------------------------------------------------------------
# Main panel
# ---------------------------------------------------------------------------

# The Variables and Operands tables show at least this many rows (header plus
# four 30 px rows); the live monitor scrolls instead of squeezing them.
_SETUP_TABLE_MIN_HEIGHT = 150


class OptimizationPanel(QWidget):
    """Full optimization panel with Variables, Operands, and Optimizer tabs.

    Provides controls for defining variables and operands, selecting and
    configuring an optimizer algorithm, live-update options, Run/Stop buttons,
    and a scrollable results log.

    Signals:
        addVariableRequested (int, str): Emitted when the panel requests a new
            variable (surface_index, suggested_type).  Re-emitted from
            ``connector.requestAddOptimizationVariable``.
    """

    addVariableRequested = Signal(int, str)

    def __init__(self, connector: OptilandConnector, parent: QWidget | None = None):
        super().__init__(parent)
        self.connector = connector
        self.setWindowTitle("Optimization")

        self._iteration_count = 0
        self._initial_merit: float | None = None
        self._final_merit: float | None = None
        self._opt_start_time: float | None = None
        self.current_theme = "dark"
        # Table row -> operand index (identity unless sorted by contribution).
        self._order: list[int] = []
        self._row_of: dict[int, int] = {}
        self._sort_by_share = False

        self._init_ui()
        from .services.operand_previews import OperandPreviews

        self._operand_previews = OperandPreviews(connector, self)
        self._operand_rows_pending = set()
        self._operand_install_timer = QTimer(self)
        self._operand_install_timer.setSingleShot(True)
        self._operand_install_timer.timeout.connect(self._install_operand_rows)
        self._operand_previews.rowsChanged.connect(self._queue_operand_rows)
        self._operand_previews.statusChanged.connect(self._operand_status_changed)
        self._connect_signals()
        self._refresh_variables_table()
        self._refresh_operands_table()

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------

    def _init_ui(self) -> None:
        """Build the full panel layout."""
        outer = QVBoxLayout(self)
        outer.setContentsMargins(4, 4, 4, 4)
        outer.setSpacing(6)

        # Run / Stop / Reset live in the workspace context bar; the panel owns
        # the actions and keeps their enabled state current.
        self.run_action = QAction(icon("run"), "Run", self)
        self.run_action.setToolTip("Run the optimizer")
        self.stop_action = QAction(icon("stop"), "Stop", self)
        self.stop_action.setToolTip("Stop the running optimization")
        self.stop_action.setEnabled(False)
        self.reset_action = QAction(icon("undo-2"), "Reset to start", self)
        self.reset_action.setToolTip("Undo the applied optimization result")
        self.reset_action.setEnabled(False)

        self.resultBar = OptimizationResultBar()
        outer.addWidget(self.resultBar)

        splitter = QSplitter(Qt.Vertical)
        outer.addWidget(splitter, 1)

        # Top: definitions and live-update options
        top_widget = QWidget()
        top_layout = QVBoxLayout(top_widget)
        top_layout.setContentsMargins(0, 0, 0, 0)
        top_layout.setSpacing(4)

        self._tabs = QTabWidget()
        self._tabs.setTabPosition(DEFAULT_TAB_POSITION)
        self._tabs.addTab(self._build_variables_tab(), "Variables")
        self._tabs.addTab(self._build_operands_tab(), "Operands")
        self._tabs.addTab(self._build_optimizer_tab(), "Optimizer")
        top_layout.addWidget(self._tabs, 1)

        top_layout.addWidget(self._build_live_updates_widget())

        splitter.addWidget(top_widget)

        # Middle: live monitor (merit, layout, variables)
        self.monitor = OptimizationMonitor()
        splitter.addWidget(self.monitor)

        # Bottom half: log
        log_widget = QWidget()
        log_layout = QVBoxLayout(log_widget)
        log_layout.setContentsMargins(0, 0, 0, 0)
        log_layout.setSpacing(2)
        log_layout.addWidget(QLabel("Results / Log:"))
        self.txtLog = QTextEdit()
        self.txtLog.setReadOnly(True)
        self.txtLog.document().setMaximumBlockCount(1000)
        self.txtLog.setMinimumHeight(56)
        log_layout.addWidget(self.txtLog)
        splitter.addWidget(log_widget)

        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 4)
        splitter.setStretchFactor(2, 1)
        splitter.setChildrenCollapsible(False)
        splitter.setSizes([340, 300, 90])
        self.monitor.setMinimumHeight(150)
        splitter.setObjectName("OptPanelSplitter")
        self._splitter = splitter
        self._saved_sizes: list[int] | None = None

    def _make_tool_button(
        self, text: str, icon: str, tooltip: str, object_name: str
    ) -> QPushButton:
        """Create a compact icon button for a table action row."""
        button = QPushButton(text)
        button.setObjectName(object_name)
        button.setProperty("flat", True)
        button.setIcon(draw_icon(icon, current_theme().token("text-secondary")))
        # The workspace's one primary is the context bar's Run.
        set_variant(button, "secondary")
        button.setToolTip(tooltip)
        return button

    def _style_setup_table(self, table: QTableWidget) -> None:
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

    def _build_variables_tab(self) -> QWidget:
        """Build the Variables tab widget."""
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        self.tblVariables = QTableWidget()
        self.tblVariables.setObjectName("OptVariablesTable")
        self.tblVariables.setColumnCount(6)
        self.tblVariables.setHorizontalHeaderLabels(
            ["Surface", "Type", "Current Value", "Min", "Max", "Range"]
        )
        self._style_setup_table(self.tblVariables)
        header = self.tblVariables.horizontalHeader()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        for col in (2, 3, 4):
            header.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(5, QHeaderView.ResizeMode.Fixed)
        self.tblVariables.setColumnWidth(5, 84)
        self._range_delegate = RangeBarDelegate(self.tblVariables)
        self.tblVariables.setItemDelegateForColumn(5, self._range_delegate)
        layout.addWidget(self.tblVariables)

        btn_layout = QHBoxLayout()
        btn_layout.setSpacing(4)
        self.btnAddVariable = self._make_tool_button(
            "Add", "add", "Add an optimization variable", "btnAddVariable"
        )
        self.btnRemoveVariable = self._make_tool_button(
            "Remove",
            "remove",
            "Remove the selected variable",
            "btnRemoveVariable",
        )
        self.btnRefreshVariables = QPushButton()
        self.btnRefreshVariables.setToolTip("Refresh current values")
        self.btnRefreshVariables.setFixedSize(25, 25)
        set_variant(self.btnRefreshVariables, "ghost")
        self.btnRefreshVariables.setIcon(icon("refresh"))

        btn_layout.addWidget(self.btnAddVariable)
        btn_layout.addWidget(self.btnRemoveVariable)
        btn_layout.addWidget(self.btnRefreshVariables)
        btn_layout.addStretch()
        layout.addLayout(btn_layout)

        return w

    def _build_operands_tab(self) -> QWidget:
        """Build the Operands (merit function) tab widget."""
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        self.meritSummary = MeritSummary()
        layout.addWidget(self.meritSummary)

        self.tblOperands = QTableWidget()
        self.tblOperands.setObjectName("OptOperandsTable")
        self.tblOperands.setColumnCount(7)
        self.tblOperands.setHorizontalHeaderLabels(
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
        self._style_setup_table(self.tblOperands)
        header = self.tblOperands.horizontalHeader()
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
            self.tblOperands.setColumnWidth(col, width)
        header.setSectionsClickable(True)
        header.setToolTip("Click % of Merit to sort by contribution.")
        # Visual order puts what matters first; logical columns are unchanged.
        for logical, visual in ((1, 0), (2, 1), (3, 2), (4, 3), (6, 4)):
            header.moveSection(header.visualIndex(logical), visual)
        self._type_delegate = OperandTypeDelegate(self.tblOperands)
        self._share_delegate = ShareBarDelegate(self.tblOperands)
        self._target_delegate = NumberEditDelegate(6, parent=self.tblOperands)
        self._weight_delegate = NumberEditDelegate(4, 0.0, 1e9, self.tblOperands)
        self.tblOperands.setItemDelegateForColumn(1, self._type_delegate)
        self.tblOperands.setItemDelegateForColumn(3, self._target_delegate)
        self.tblOperands.setItemDelegateForColumn(4, self._weight_delegate)
        self.tblOperands.setItemDelegateForColumn(6, self._share_delegate)
        self._target_delegate.valueCommitted.connect(self._on_operand_cell_edited)
        self._weight_delegate.valueCommitted.connect(self._on_operand_cell_edited)
        layout.addWidget(self.tblOperands)

        btn_layout = QHBoxLayout()
        btn_layout.setSpacing(4)
        self.btnAddOperand = self._make_tool_button(
            "Add", "add", "Add an operand (searchable)", "btnAddOperand"
        )
        self.btnDuplicateOperand = self._make_tool_button(
            "", "copy", "Duplicate the selected operand", "btnDuplicateOperand"
        )
        self.btnRemoveOperand = self._make_tool_button(
            "", "remove", "Remove the selected operand", "btnRemoveOperand"
        )
        self.btnAutoGenerateOperands = self._make_tool_button(
            "Auto", "wand", "Auto-generate image quality operands", "btnAutoGenerate"
        )
        self.btnRefreshOperands = QPushButton()
        self.btnRefreshOperands.setToolTip("Refresh current values")
        self.btnRefreshOperands.setFixedSize(25, 25)
        set_variant(self.btnRefreshOperands, "ghost")
        self.btnRefreshOperands.setIcon(icon("refresh"))
        self.btnSortOperands = QPushButton("Sort by %")
        self.btnSortOperands.setObjectName("btnSortOperands")
        self.btnSortOperands.setCheckable(True)
        set_variant(self.btnSortOperands, "secondary")
        self.btnSortOperands.setToolTip(
            "Order operands by their contribution to the merit (largest first)."
        )

        for button in (
            self.btnAddOperand,
            self.btnDuplicateOperand,
            self.btnRemoveOperand,
            self.btnAutoGenerateOperands,
            self.btnRefreshOperands,
        ):
            btn_layout.addWidget(button)
        btn_layout.addStretch()
        btn_layout.addWidget(self.btnSortOperands)
        layout.addLayout(btn_layout)

        progress_layout = QHBoxLayout()
        self.lblOperandStatus = QLabel("Operand values need refresh")
        self.lblOperandStatus.setWordWrap(True)
        self.operandProgress = QProgressBar()
        self.operandProgress.setMaximumWidth(160)
        self.operandProgress.setVisible(False)
        self.btnStopOperandRefresh = QPushButton("Cancel Update")
        self.btnStopOperandRefresh.setVisible(False)
        set_variant(self.btnStopOperandRefresh, "danger")  # visible only while busy
        progress_layout.addWidget(self.lblOperandStatus, 1)
        progress_layout.addWidget(self.operandProgress)
        progress_layout.addWidget(self.btnStopOperandRefresh)
        layout.addLayout(progress_layout)

        return w

    def _build_optimizer_tab(self) -> QWidget:
        """Build the Optimizer tab with algorithm selector and dynamic settings."""
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(6)

        form_top = QFormLayout()
        self.cmbAlgorithm = QComboBox()
        model = self.cmbAlgorithm.model()
        groups = self.connector.get_optimizer_groups()
        for group_name, entries in groups.items():
            # Non-selectable group header
            self.cmbAlgorithm.addItem(group_name)
            header_idx = self.cmbAlgorithm.count() - 1
            header_item = model.item(header_idx)
            if header_item:
                header_item.setEnabled(False)
                font = header_item.font()
                font.setBold(True)
                header_item.setFont(font)
            for name, cls, _bounds_mode in entries:
                self.cmbAlgorithm.addItem(f"  {name}", userData=cls)
        form_top.addRow("Algorithm:", self.cmbAlgorithm)
        layout.addLayout(form_top)

        # Scrollable dynamic settings area
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)
        self._optimizer_settings_widget = QWidget()
        self._optimizer_settings_layout = QFormLayout(self._optimizer_settings_widget)
        self._optimizer_settings_layout.setSpacing(6)
        scroll.setWidget(self._optimizer_settings_widget)
        layout.addWidget(scroll, 1)

        self._optimizer_param_widgets: dict[str, QWidget] = {}
        self.cmbAlgorithm.currentIndexChanged.connect(self._rebuild_optimizer_settings)

        # Select first valid algorithm (usually index 1 as 0 is "Local" header)
        if self.cmbAlgorithm.count() > 1:
            self.cmbAlgorithm.setCurrentIndex(1)
            self._rebuild_optimizer_settings()

        return w

    def _build_live_updates_widget(self) -> QWidget:
        """Build the Live Updates options as one compact row."""
        row = QWidget()
        row.setObjectName("OptLiveUpdates")
        layout = QHBoxLayout(row)
        # No side margins: the parent layout already insets the row, and the
        # row must fit narrow docks under any platform's font metrics.
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        self.chkLiveViz = QCheckBox("Live layout")
        self.chkLiveViz.setToolTip(
            "Show the candidate in the System Viewer while the optimizer runs."
        )
        self.chkLiveViz.setChecked(True)
        self.chkLiveVars = QCheckBox("Variables")
        self.chkLiveVars.setToolTip(
            "Show current variable values while the optimizer runs."
        )
        self.spnFrequency = SpinBox()
        self.spnFrequency.setRange(1, 10)
        self.spnFrequency.setValue(3)
        self.spnFrequency.setPrefix("Refresh ")
        self.spnFrequency.setSuffix("/s")
        self.spnFrequency.setToolTip("Layout updates per second while running.")
        layout.addWidget(self.chkLiveViz)
        layout.addWidget(self.chkLiveVars)
        layout.addStretch(1)
        layout.addWidget(self.spnFrequency)
        return row

    # ------------------------------------------------------------------
    # Optimizer settings form
    # ------------------------------------------------------------------

    def _rebuild_optimizer_settings(self) -> None:
        """Clear and re-populate the Optimizer settings form."""
        while self._optimizer_settings_layout.rowCount() > 0:
            self._optimizer_settings_layout.removeRow(0)

        self._optimizer_param_widgets.clear()
        cls = self.cmbAlgorithm.currentData()
        if not cls:
            return

        meta = self.connector.get_optimizer_metadata(cls)
        if not meta:
            return

        for name, info in meta.items():
            label = name.replace("_", " ").capitalize() + ":"
            widget = self._create_optimizer_widget(name, info)
            self._optimizer_settings_layout.addRow(label, widget)
            self._optimizer_param_widgets[name] = widget

    def _create_optimizer_widget(self, name: str, info: dict) -> QWidget:
        """Create a widget based on metadata for optimizer settings."""
        w_type = info.get("type", "float")

        if w_type == "int":
            w = SpinBox()
            w.setRange(0, 1000000)
            w.setValue(info.get("default", 1000))
            return w

        if w_type == "float":
            w = DoubleSpinBox()
            w.setRange(0, 1e9)
            w.setDecimals(info.get("decimals", 4))
            w.setValue(info.get("default", 0.001))
            return w

        if w_type == "choice":
            w = QComboBox()
            w.addItems(info.get("options", []))
            idx = w.findText(info.get("default", ""))
            if idx >= 0:
                w.setCurrentIndex(idx)
            return w

        if w_type == "bool":
            w = QCheckBox()
            w.setChecked(info.get("default", True))
            return w

        return QLineEdit(str(info.get("default", "")))

    def _collect_optimizer_kwargs(self) -> dict:
        """Collect all optimizer settings from the dynamic widgets.

        Returns:
            A dict of ``param_name → value``.
        """
        kwargs = {}
        for name, widget in self._optimizer_param_widgets.items():
            if isinstance(widget, QSpinBox | QDoubleSpinBox):
                kwargs[name] = widget.value()
            elif isinstance(widget, QComboBox):
                kwargs[name] = widget.currentText()
            elif isinstance(widget, QCheckBox):
                kwargs[name] = widget.isChecked()
            elif isinstance(widget, QLineEdit):
                kwargs[name] = widget.text()
        return kwargs

    def _optimizer_state(self) -> dict:
        """The algorithm and settings, as saved with the lens."""
        cls = self.cmbAlgorithm.currentData()
        return {
            "optimizer": cls.__qualname__ if cls else None,
            "settings": self._collect_optimizer_kwargs(),
        }

    @Slot()
    def _on_definitions_restored(self) -> None:
        """Show definitions replaced by a file load, undo or surface remap."""
        saved = self.connector._optimization_service.restored_optimizer
        names = [
            getattr(self.cmbAlgorithm.itemData(i), "__qualname__", None)
            for i in range(self.cmbAlgorithm.count())
        ]
        name = saved["optimizer"]
        # Index 1 is the default; index 0 is a group header.
        index = names.index(name) if name and name in names else 1
        if index != self.cmbAlgorithm.currentIndex():
            self.cmbAlgorithm.setCurrentIndex(index)
        elif not saved["settings"]:
            self._rebuild_optimizer_settings()
        for key, value in saved["settings"].items():
            widget = self._optimizer_param_widgets.get(key)
            if isinstance(widget, QSpinBox | QDoubleSpinBox):
                if isinstance(value, int | float):
                    widget.setValue(value)
            elif isinstance(widget, QComboBox):
                widget.setCurrentText(str(value))
            elif isinstance(widget, QCheckBox):
                widget.setChecked(bool(value))
            elif isinstance(widget, QLineEdit):
                widget.setText(str(value))
        self._refresh_operands_table()

    # ------------------------------------------------------------------
    # Signal connections
    # ------------------------------------------------------------------

    def _connect_signals(self) -> None:
        """Wire all internal signals."""
        self.btnAddVariable.clicked.connect(self._on_add_variable)
        self.btnRemoveVariable.clicked.connect(self._on_remove_variable)
        self.btnRefreshVariables.clicked.connect(self._refresh_variables_current_values)
        self.tblVariables.itemDoubleClicked.connect(self._on_variable_double_clicked)

        self.btnAddOperand.clicked.connect(self._on_add_operand)
        self.btnAutoGenerateOperands.clicked.connect(self._on_auto_generate_operands)
        self.btnRemoveOperand.clicked.connect(self._on_remove_operand)
        self.btnDuplicateOperand.clicked.connect(self._on_duplicate_operand)
        self.btnSortOperands.toggled.connect(self._on_sort_toggled)
        self.tblOperands.horizontalHeader().sectionClicked.connect(
            self._on_operand_header_clicked
        )
        self.btnRefreshOperands.clicked.connect(self._refresh_operands_current_values)
        self.btnStopOperandRefresh.clicked.connect(self._operand_previews.stop)
        self._tabs.currentChanged.connect(self._operand_visibility_changed)
        self.tblOperands.itemDoubleClicked.connect(self._on_operand_double_clicked)

        self.run_action.triggered.connect(self._on_run)
        self.stop_action.triggered.connect(self._on_stop)
        self.reset_action.triggered.connect(self._on_undo_applied)
        service = self.connector._optimization_service
        service.progressChanged.connect(self._on_optimization_progress)
        service.completed.connect(self._on_optimization_finished)
        service.failed.connect(self._on_optimization_error)
        service.stateChanged.connect(self._on_optimization_state)
        service.outcomeChanged.connect(self._on_outcome)
        service.definitionsRestored.connect(self._on_definitions_restored)
        service.optimizer_state_provider = self._optimizer_state
        self.resultBar.applyClicked.connect(self._on_apply_clicked)
        self.resultBar.applyConfirmed.connect(service.apply_candidate)
        self.resultBar.discardClicked.connect(service.discard_candidate)
        self.resultBar.undoClicked.connect(self._on_undo_applied)
        self.connector.document_state.committed.connect(self._on_document_committed)

        # Connector signal → open add-variable dialog pre-filled
        self.connector.requestAddOptimizationVariable.connect(
            self.open_add_variable_dialog
        )
        # Reflect variable changes in the lens editor highlighting
        self.connector.optimizationVariablesChanged.connect(
            self._refresh_variables_table
        )

    # ------------------------------------------------------------------
    # Slots — Variables
    # ------------------------------------------------------------------

    @Slot()
    def _on_add_variable(self) -> None:
        """Open the Add Variable dialog from the panel button."""
        self.open_add_variable_dialog(surface_index=0, suggested_type="radius")

    @Slot(int, str)
    def open_add_variable_dialog(
        self, surface_index: int = 0, suggested_type: str = "radius"
    ) -> None:
        """Open the AddVariableDialog pre-filled with the given values.

        Args:
            surface_index: Pre-selected surface number.
            suggested_type: Pre-selected variable type key.
        """
        dlg = AddVariableDialog(
            self.connector, surface_index, suggested_type, parent=self
        )
        if dlg.exec() == QDialog.Accepted:
            self.connector.add_optimization_variable(dlg.get_variable_dict())
            self._refresh_variables_table()

    @Slot()
    def _on_remove_variable(self) -> None:
        row = self.tblVariables.currentRow()
        if row < 0:
            return
        self.connector.remove_optimization_variable(row)
        self._refresh_variables_table()

    @Slot(QTableWidgetItem)
    def _on_variable_double_clicked(self, item: QTableWidgetItem) -> None:
        """Edit the double-clicked variable."""
        row = item.row()
        variables = self.connector.get_optimization_variables()
        if 0 <= row < len(variables):
            vd = variables[row]
            dlg = AddVariableDialog(self.connector, initial_vd=vd, parent=self)
            if dlg.exec() == QDialog.Accepted:
                self.connector.set_optimization_variable(row, dlg.get_variable_dict())
                self._refresh_variables_table()

    @staticmethod
    def _bound_text(value: object) -> str:
        return "—" if value is None or value == "" else str(value)

    def _set_number_item(self, table: QTableWidget, row: int, col: int, text: str):
        """Set a right-aligned, read-only numeric cell."""
        item = QTableWidgetItem(text)
        item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
        item.setFlags(item.flags() & ~Qt.ItemIsEditable)
        table.setItem(row, col, item)
        return item

    @Slot()
    def _refresh_variables_table(self) -> None:
        """Reload the Variables table from the connector."""
        variables = self.connector.get_optimization_variables()
        self.tblVariables.setRowCount(len(variables))
        for i, vd in enumerate(variables):
            cur_val = self.connector.get_variable_current_value(vd)
            cur_str = f"{cur_val:.4f}" if cur_val is not None else "N/A"
            coeff_str = (
                f" [{vd['coeff_number']}]" if vd.get("coeff_number") is not None else ""
            )
            surf = QTableWidgetItem(str(vd.get("surface_number", "")))
            surf.setTextAlignment(Qt.AlignCenter)
            self.tblVariables.setItem(i, 0, surf)
            type_item = QTableWidgetItem(vd.get("type", "") + coeff_str)
            type_item.setToolTip(f"Surface {vd.get('surface_number', '?')}")
            self.tblVariables.setItem(i, 1, type_item)
            self._set_number_item(self.tblVariables, i, 2, cur_str)
            self._set_number_item(
                self.tblVariables, i, 3, self._bound_text(vd.get("min_val"))
            )
            self._set_number_item(
                self.tblVariables, i, 4, self._bound_text(vd.get("max_val"))
            )
            self._set_range_item(i, vd, cur_val)

    def _set_range_item(self, row: int, vd: dict, value: float | None) -> None:
        """Store the position-in-range fraction for the Range bar column."""
        fraction = fraction_in_range(value, vd.get("min_val"), vd.get("max_val"))
        item = QTableWidgetItem()
        item.setData(Qt.UserRole, fraction)
        item.setFlags(item.flags() & ~Qt.ItemIsEditable)
        if fraction is not None:
            item.setToolTip(f"{fraction * 100:.0f}% of the allowed range")
        else:
            item.setToolTip("No finite bounds")
        self.tblVariables.setItem(row, 5, item)

    def _refresh_variables_current_values(self) -> None:
        """Update only the Current Value column (cheaper than full refresh)."""
        variables = self.connector.get_optimization_variables()
        for i, vd in enumerate(variables):
            if i >= self.tblVariables.rowCount():
                break
            cur_val = self.connector.get_variable_current_value(vd)
            cur_str = f"{cur_val:.4f}" if cur_val is not None else "N/A"
            self._set_number_item(self.tblVariables, i, 2, cur_str)
            self._set_range_item(i, vd, cur_val)

    # ------------------------------------------------------------------
    # Slots — Operands
    # ------------------------------------------------------------------

    @Slot()
    def _on_add_operand(self) -> None:
        dlg = AddOperandDialog(self.connector, parent=self)
        if dlg.exec() == QDialog.Accepted:
            self.connector.add_optimization_operand(dlg.get_operand_dict())
            self._refresh_operands_table()

    @Slot()
    def _on_auto_generate_operands(self) -> None:
        """Open the auto-generate operands dialog and process results."""
        dialog = AutoGenerateOperandsDialog(self.connector, self)
        if dialog.exec() == QDialog.Accepted:
            selection = dialog.get_selection()
            fields = selection["fields"]
            waves = selection["wavelengths"]
            metric = selection["metric"]
            num_rays = selection["num_rays"]
            dist = selection["distribution"]
            target = selection["target"]
            weight = selection["weight"]

            last_surface = self.connector.get_surface_count() - 1

            for hx, hy in fields:
                for wl in waves:
                    input_data = {
                        "Hx": hx,
                        "Hy": hy,
                        "num_rays": num_rays,
                        "wavelength": wl,
                        "distribution": dist,
                    }
                    if metric == "rms_spot_size":
                        input_data["surface_number"] = last_surface

                    op_dict = {
                        "type": metric,
                        "category": "Ray",
                        "target": target,
                        "weight": weight,
                        "input_data": input_data,
                    }
                    self.connector.add_optimization_operand(op_dict)

            self._refresh_operands_table()

    def _operand_at(self, row: int) -> int:
        """Return the operand index shown on a table row (``-1`` if none)."""
        if 0 <= row < len(self._order):
            return self._order[row]
        return -1

    def selected_operand_index(self) -> int:
        """Return the operand index of the selected row, or ``-1``."""
        return self._operand_at(self.tblOperands.currentRow())

    @Slot()
    def _on_remove_operand(self) -> None:
        index = self.selected_operand_index()
        if index < 0:
            return
        self.connector.remove_optimization_operand(index)
        self._refresh_operands_table()

    @Slot()
    def _on_duplicate_operand(self) -> None:
        """Append a copy of the selected operand."""
        import copy

        index = self.selected_operand_index()
        operands = self.connector.get_optimization_operands()
        if not 0 <= index < len(operands):
            return
        self.connector.add_optimization_operand(copy.deepcopy(operands[index]))
        self._refresh_operands_table()
        self.tblOperands.selectRow(self._row_of.get(len(operands), len(operands)))

    @Slot(QTableWidgetItem)
    def _on_operand_double_clicked(self, item: QTableWidgetItem) -> None:
        """Edit numbers inline; open the full dialog for every other cell."""
        if item.column() in (3, 4):
            self.tblOperands.editItem(item)
            return
        index = self._operand_at(item.row())
        operands = self.connector.get_optimization_operands()
        if 0 <= index < len(operands):
            dlg = AddOperandDialog(
                self.connector, initial_od=operands[index], parent=self
            )
            if dlg.exec() == QDialog.Accepted:
                self.connector.set_optimization_operand(index, dlg.get_operand_dict())
                self._refresh_operands_table()

    @Slot(int, int, float)
    def _on_operand_cell_edited(self, row: int, column: int, value: float) -> None:
        """Commit an inline Target (column 3) or Weight (column 4) edit."""
        index = self._operand_at(row)
        operands = self.connector.get_optimization_operands()
        if not 0 <= index < len(operands):
            return
        key = "target" if column == 3 else "weight"
        if operands[index].get(key) == value:
            return
        self.connector.set_optimization_operand(index, {**operands[index], key: value})
        self._refresh_operands_table()

    @Slot(bool)
    def _on_sort_toggled(self, checked: bool) -> None:
        """Order rows by contribution (largest first) or by definition."""
        self._sort_by_share = checked
        self._refresh_operands_table()

    @Slot(int)
    def _on_operand_header_clicked(self, section: int) -> None:
        """Clicking the % of Merit header toggles the contribution sort."""
        if section == 6:
            self.btnSortOperands.toggle()

    def _compute_order(self, count: int) -> list[int]:
        rows = self._operand_previews.rows
        if self._sort_by_share and len(rows) == count:
            return order_by_share(rows, count)
        return list(range(count))

    def _decorate_operand_row(self, row: int, index: int, od: dict) -> None:
        """Create the static cells of one operand row."""
        table = self.tblOperands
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

        value_item = self._set_number_item(table, row, 2, "—")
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

    @Slot()
    def _refresh_operands_table(self) -> None:
        """Rebuild changed definitions without calculating any operand on Qt."""
        operands = self.connector.get_optimization_operands()
        self._operand_previews.refresh()
        self._order = self._compute_order(len(operands))
        self._row_of = {index: row for row, index in enumerate(self._order)}
        self.tblOperands.setRowCount(len(operands))
        for row, index in enumerate(self._order):
            self._decorate_operand_row(row, index, operands[index])
        self._queue_operand_rows(list(range(len(operands))))
        self._update_merit_summary()

    def _refresh_operands_current_values(self) -> None:
        """Explicitly refresh a frozen operand batch in the calculation worker."""
        self._operand_previews.refresh(explicit=True)

    @Slot(list)
    def _queue_operand_rows(self, indices):
        self._operand_rows_pending.update(indices)
        self._operand_install_timer.start(0)

    def _update_merit_summary(self) -> None:
        """Refresh the header above the operand table from the preview rows."""
        operands = self.connector.get_optimization_operands()
        self.meritSummary.set_summary(
            summarize_operands(operands, self._operand_previews.rows)
        )

    @Slot()
    def _install_operand_rows(self):
        """Bound each paint update and preserve selection, scroll and definitions."""
        from .services.operand_previews import definition_key

        previews = self._operand_previews
        operands = self.connector.get_optimization_operands()
        if definition_key(operands) != previews._key:
            self._operand_rows_pending.clear()
            self._refresh_operands_table()
            return
        for index in sorted(self._operand_rows_pending)[:128]:
            self._operand_rows_pending.discard(index)
            table_row = self._row_of.get(index)
            if not self._operand_row_installable(index, table_row):
                continue
            row = previews.rows[index]
            self._install_value_cell(table_row, row)
            self._install_share_cell(table_row, row)
        if self._operand_rows_pending:
            self._operand_install_timer.start(0)
            return
        self._update_merit_summary()
        if self._sort_by_share:
            new_order = self._compute_order(len(operands))
            if new_order != self._order:
                self._refresh_operands_table()

    def _operand_row_installable(self, index: int, table_row: int | None) -> bool:
        """Whether preview ``index`` still maps onto an existing table row."""
        return (
            table_row is not None
            and index < len(self._operand_previews.rows)
            and table_row < self.tblOperands.rowCount()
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
        item = self.tblOperands.item(table_row, 2)
        if item is None:
            item = QTableWidgetItem()
            item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            self.tblOperands.setItem(table_row, 2, item)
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
        share_item = self.tblOperands.item(table_row, 6)
        if share_item is None:
            share_item = QTableWidgetItem()
            self.tblOperands.setItem(table_row, 6, share_item)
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

    @Slot(str, int, int)
    def _operand_status_changed(self, status, completed, total):
        self.lblOperandStatus.setText(status)
        busy = self._operand_previews.busy
        self.btnStopOperandRefresh.setVisible(busy)
        self.operandProgress.setVisible(busy)
        self.operandProgress.setRange(0, total if completed else 0)
        self.operandProgress.setValue(completed)

    @Slot()
    def _operand_visibility_changed(self):
        self._operand_previews.set_visible(
            self.isVisible() and self._tabs.currentIndex() == 1
        )

    def _update_operand_columns(self) -> None:
        """Show Category only when the dock is wide enough.

        The raw Parameters column stays hidden: the Type cell already names
        the field and wavelength, and its tooltip lists every parameter.
        """
        wide = self.width() >= 640
        self.tblOperands.setColumnHidden(0, not wide)
        self.tblOperands.setColumnHidden(5, True)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_operand_columns()

    def showEvent(self, event):
        super().showEvent(event)
        self._operand_visibility_changed()

    def hideEvent(self, event):
        self._operand_previews.set_visible(False)
        super().hideEvent(event)

    # ------------------------------------------------------------------
    # Slots — Run / Stop
    # ------------------------------------------------------------------

    @Slot()
    def _on_run(self) -> None:
        if self.connector.is_optimization_running():
            return
        if self.connector.get_optic() is None:
            self._on_optimization_error(
                "Open an optical system before running optimization."
            )
            return

        self.txtLog.clear()
        self._iteration_count = 0
        self.resultBar.show_outcome({"state": "none"})
        self.txtLog.append("Starting optimization...")
        self.run_action.setEnabled(False)
        self.stop_action.setEnabled(True)

        cls = self.cmbAlgorithm.currentData()
        if cls is None:
            self.txtLog.append("Error: no optimizer selected.")
            self.run_action.setEnabled(True)
            self.stop_action.setEnabled(False)
            return

        # Validate bounds requirements for the selected optimizer
        bounds_err = self.connector.validate_bounds_for_optimizer(cls)
        if bounds_err:
            self.txtLog.append(f"Error: {bounds_err}")
            tm = getattr(self.connector, "toast_manager", None)
            if tm is not None:
                tm.notify(bounds_err, "error")
            self.run_action.setEnabled(True)
            self.stop_action.setEnabled(False)
            return

        # Validate operand input_data before starting
        for od in self.connector.get_optimization_operands():
            input_val = od.get("input_data") or od.get("input_data_str", "{}")
            err = self.connector.validate_operand_input_data(
                od.get("type", ""), input_val
            )
            if err:
                self.txtLog.append(f"Error: {err}")
                tm = getattr(self.connector, "toast_manager", None)
                if tm is not None:
                    tm.notify(err, "error")
                self.run_action.setEnabled(True)
                self.stop_action.setEnabled(False)
                return

        optimizer_kwargs = self._collect_optimizer_kwargs()
        self.connector._optimization_service.preview_options = {
            "enabled": self.chkLiveViz.isChecked(),
            "frequency": self.spnFrequency.value(),
        }
        self._begin_monitor()
        self.connector.run_optimization(cls, optimizer_kwargs)

    @Slot(dict)
    def _on_optimization_progress(self, details: dict) -> None:
        self._iteration_count = details.get("evaluations", 0)
        text = details["stage"]
        if "merit" in details:
            text += (
                f" — evaluations {details['evaluations']}, latest merit "
                f"{details['merit']:.6g}, {details['elapsed']:.1f} s"
            )
        self.stop_action.setToolTip(text)
        self.txtLog.append(text)
        if self.chkLiveVars.isChecked() and details.get("definitions_current", True):
            self.tblVariables.setHorizontalHeaderItem(
                2, QTableWidgetItem("Candidate Value")
            )
            for row, value in enumerate(details.get("variables", [])):
                if row < self.tblVariables.rowCount():
                    self._set_number_item(self.tblVariables, row, 2, f"{value:.4f}")
        if not self.monitor.is_running:
            # A run started elsewhere (e.g. a script): follow it anyway.
            self._begin_monitor()
        self.monitor.update_progress(details)
        if "preview_error" in details:
            self.txtLog.append(
                f"Candidate preview unavailable: {details['preview_error']}"
            )

    @Slot(str)
    def _on_optimization_finished(self, summary: str) -> None:
        self.txtLog.append(summary)
        if self.connector.is_optimization_running():
            return
        self._restore_splitter()
        status = self._run_status(summary)
        self.monitor.finish(status, self._final_merit)
        self._maybe_show_reward_toast(status)
        self._initial_merit = None
        self._final_merit = None
        self._opt_start_time = None
        self.run_action.setEnabled(True)
        self.stop_action.setEnabled(False)
        self.stop_action.setText("Stop")
        self.tblVariables.setHorizontalHeaderItem(2, QTableWidgetItem("Current Value"))
        self._refresh_variables_table()

    @Slot(str)
    def _on_optimization_error(self, message: str) -> None:
        self._on_optimization_finished(f"Optimization failed: {message}")

    @Slot(str)
    def _on_optimization_state(self, state: str) -> None:
        if state == "cancelling":
            self.stop_action.setText("Cancelling…")
            self.stop_action.setEnabled(False)

    def _begin_monitor(self) -> None:
        """Reset the monitor for a run that starts now."""
        self._opt_start_time = time.monotonic()
        self._initial_merit = None
        self._final_merit = None
        variables = self.connector.get_optimization_variables()
        self.monitor.begin_run(
            [self._variable_label(vd) for vd in variables],
            [self.connector.get_variable_current_value(vd) for vd in variables],
        )
        self._focus_monitor()

    def _focus_monitor(self) -> None:
        """Give a short dock's spare height to the monitor for the run's duration."""
        sizes = self._splitter.sizes()
        if len(sizes) != 3 or sizes[1] >= 330:
            return
        top_min = self._splitter.widget(0).minimumSizeHint().height()
        log_min = self._splitter.widget(2).minimumSizeHint().height()
        spare = max(sizes[0] - top_min, 0) + max(sizes[2] - log_min, 0)
        if spare <= 0:
            return
        self._saved_sizes = sizes
        self._splitter.setSizes([top_min, sizes[1] + spare, log_min])

    def _restore_splitter(self) -> None:
        if self._saved_sizes is not None:
            self._splitter.setSizes(self._saved_sizes)
            self._saved_sizes = None

    @staticmethod
    def _variable_label(vd: dict) -> str:
        coeff = f"[{vd['coeff_number']}]" if vd.get("coeff_number") is not None else ""
        return f"S{vd.get('surface_number', '?')} {vd.get('type', '')}{coeff}"

    @staticmethod
    def _run_status(summary: str) -> str:
        if summary.startswith("Optimization failed"):
            return "failed"
        if "cancelled" in summary.lower():
            return "stopped"
        return "finished"

    @Slot(dict)
    def _on_outcome(self, outcome: dict) -> None:
        self.resultBar.show_outcome(outcome)
        self.reset_action.setEnabled(
            self.connector._optimization_service.can_undo_applied
        )
        if outcome.get("state") != "none":
            if outcome.get("initial_merit") is not None:
                self._initial_merit = outcome.get("initial_merit")
            self._final_merit = outcome.get("final_merit")

    def _maybe_show_reward_toast(self, status: str) -> None:
        """Show a reward toast with Undo when optimization improves merit > 1%."""
        if status != "finished":
            return
        try:
            enabled = bool(preferences().get("feedback/reward_toast"))
        except KeyError:
            enabled = True
        if not enabled:
            return
        initial = self._initial_merit
        final = self._final_merit
        if initial is None or final is None:
            return
        if not (math.isfinite(initial) and math.isfinite(final)):
            return
        if initial <= 0 or (initial - final) / initial <= 0.01:
            return
        tm = getattr(self.connector, "toast_manager", None)
        if tm is None:
            return
        pct = 100.0 * (initial - final) / initial
        elapsed = (
            max(0.0, time.monotonic() - self._opt_start_time)
            if self._opt_start_time is not None
            else 0.0
        )
        message = f"Merit {initial:.4g} → {final:.4g} (−{pct:.0f} %) in {elapsed:.1f} s"
        service = getattr(self.connector, "_optimization_service", None)
        can_undo = getattr(service, "can_undo_applied", True)
        if can_undo:
            tm.notify(
                message,
                "success",
                action_text="Undo",
                action_callback=self._on_undo_applied,
            )
        else:
            tm.notify(message, "success")

    @Slot()
    def _on_apply_clicked(self) -> None:
        service = self.connector._optimization_service
        if service.candidate_is_stale:
            self.resultBar.ask_confirm()
        else:
            service.apply_candidate()

    @Slot()
    def _on_undo_applied(self) -> None:
        self.resultBar.show_outcome({"state": "none"})
        self.connector.request_undo()

    @Slot(object)
    def _on_document_committed(self, _change: object) -> None:
        """Keep Undo honest once the applied result is no longer the newest edit."""
        service = self.connector._optimization_service
        self.resultBar.set_undo_available(service.can_undo_applied)
        self.reset_action.setEnabled(service.can_undo_applied)

    @Slot()
    def _on_stop(self) -> None:
        self.connector.stop_optimization()
        self.txtLog.append(
            f"Stop requested. Evaluations so far: {self._iteration_count}"
        )

    # ------------------------------------------------------------------
    # Theme
    # ------------------------------------------------------------------

    def update_theme(self, theme_name: str) -> None:
        """Propagate theme changes to the embedded monitor plots.

        Args:
            theme_name: ``"dark"`` or ``"light"``.
        """
        self.current_theme = theme_name
        self.btnRefreshVariables.setIcon(icon("refresh", mode=theme_name))
        self.btnRefreshOperands.setIcon(icon("refresh", mode=theme_name))
        self.monitor.set_theme(theme_name)
        for delegate in (
            self._type_delegate,
            self._share_delegate,
            self._range_delegate,
        ):
            delegate.theme = theme_name
        self.tblOperands.viewport().update()
        self.tblVariables.viewport().update()
