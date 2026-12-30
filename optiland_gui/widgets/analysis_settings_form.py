"""Settings form of an analysis: one widget per parameter, and back to values.

The parameters come from ``optiland_gui._analysis_params``. The form does not
know the analysis pages or when an analysis runs.
"""

from __future__ import annotations

import ast
import copy
from enum import Enum
from typing import TYPE_CHECKING, Any, Literal, get_args, get_origin

from PySide6.QtCore import QRegularExpression, Signal
from PySide6.QtGui import QRegularExpressionValidator
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QSizePolicy,
    QSpacerItem,
    QSpinBox,
    QWidget,
)

from .._analysis_params import (
    PAIR_PARAMS,
    VIEW_PARAMS,
    get_analysis_params,
    pair_text_error,
    parse_param_text,
    prepare_param_details,
)
from .spinbox_hit_areas import DoubleSpinBox, SpinBox

if TYPE_CHECKING:
    from ..optiland_connector import OptilandConnector


#: Parameters whose choices come from the open lens. The item data is the value.
_LENS_CHOICES = ("fields", "wavelengths", "wavelength")

_INT_RANGES = {
    "num_rays": (1, 10000000),
    "num_points": (1, 10000000),
    "num_rings": (1, 1024),
    "num_fields": (1, 1024),
    "num_steps": (1, 51),
    "surface_idx": (-100, 1000),
    "detector_surface": (-100, 1000),
    "grid_size": (32, 8192),
}

#: Normalized coordinates, which range from -1 to 1.
_NORMALIZED = ("hx", "hy", "px", "py", "field_x", "field_y", "pupil_x", "pupil_y")

#: String parameters with a fixed set of values.
_TEXT_CHOICES = {
    "distribution": [
        "hexapolar",
        "grid",
        "random",
        "ring",
        "line_x",
        "line_y",
        "gaussian",
        "uniform",
    ],
    "coordinates": ["local", "global"],
    "distortion_type": ["f-tan", "f-theta"],
    "cmap": ["inferno", "viridis", "plasma", "magma", "gray", "jet"],
    "strategy": ["chief_ray", "centroid", "best_fit"],
    "reference": ["chief_ray", "centroid"],
    "zernike_type": ["fringe", "standard", "noll"],
}


def _create_spinbox_for_parameter(param_name, default_value, annotation):
    """Creates and configures a QSpinBox or QDoubleSpinBox."""
    if annotation is int:
        widget = SpinBox()
        min_v, max_v = _INT_RANGES.get(param_name, (-1000000, 1000000))
        step_v = 32 if param_name == "grid_size" else 1
        widget.setRange(min_v, max_v)
        widget.setSingleStep(step_v)
        widget.setValue(int(default_value) if default_value is not None else 0)
    else:  # float
        widget = DoubleSpinBox()
        widget.setDecimals(4)

        if param_name.lower() in _NORMALIZED:
            widget.setRange(-1.0, 1.0)
        else:
            widget.setRange(-1e9, 1e11)

        widget.setSingleStep(0.01 if "delta_focus" in param_name else 0.1)
        widget.setValue(float(default_value) if default_value is not None else 0.0)
    return widget


def _create_widget_for_string_parameter(param_name, default_value):
    """Creates a QComboBox or QLineEdit for a string parameter."""
    if param_name in _TEXT_CHOICES:
        widget = QComboBox()
        widget.addItems(_TEXT_CHOICES[param_name])

        # If default_value is an Enum, use its value or name for matching
        if isinstance(default_value, Enum):
            match_val = str(default_value.value)
        else:
            match_val = str(default_value)

        widget.setCurrentText(match_val if default_value else widget.itemText(0))
    else:
        if isinstance(default_value, Enum):
            text = str(default_value.value)
        else:
            text = str(default_value) if default_value is not None else ""
        widget = QLineEdit(text)
    return widget


def _create_literal_combobox(annotation, default_value):
    """Creates a QComboBox from a Literal type annotation."""
    widget = QComboBox()
    options = get_args(annotation)
    widget.addItems([str(opt) for opt in options])
    if str(default_value) in [str(o) for o in options]:
        widget.setCurrentText(str(default_value))
    return widget


def _create_checkbox(param_name, default_value):
    """Creates a QCheckBox for a boolean parameter."""
    widget = QCheckBox(param_name.replace("_", " ").title())
    widget.setChecked(bool(default_value) if default_value is not None else False)
    return widget


def _create_tuple_line_edit(default_value):
    """Creates a QLineEdit for a tuple parameter with validation."""
    widget = QLineEdit(", ".join(map(str, default_value)) if default_value else "")
    widget.setPlaceholderText("e.g., 0, 0.5 or 128, 128")

    # Regex for one or more numbers separated by commas/spaces
    regex = QRegularExpression(r"^[-+]?[\d\.]+\s*(,\s*[-+]?[\d\.]+\s*)*$")
    validator = QRegularExpressionValidator(regex, widget)
    widget.setValidator(validator)
    return widget


def _set_line_edit_value(widget, value):
    """Sets the text of a QLineEdit, handling tuples."""
    text = (
        ", ".join(map(str, value)) if isinstance(value, (tuple, list)) else str(value)
    )
    widget.setText(text)


def _set_combobox_value(widget, value, param_name):
    """Sets the value of a QComboBox, dispatching to a special handler if needed."""
    if param_name in _LENS_CHOICES:
        _set_special_combobox_value(widget, value, param_name)
    elif param_name == "axis":
        widget.setCurrentIndex(0 if value == 1 else 1)
    else:
        index = widget.findText(str(value))
        if index != -1:
            widget.setCurrentIndex(index)


def _set_special_combobox_value(widget, value, param_name):
    """Sets the value for a QComboBox that uses itemData."""
    if (
        param_name == "fields"
        and isinstance(value, list)
        and all(isinstance(field, (list, tuple)) for field in value)
    ):
        # JSON arrays preserve the selected field coordinates but not tuple types.
        value = [tuple(field) for field in value]
    for i in range(widget.count()):
        try:
            item_data = ast.literal_eval(widget.itemData(i) or "None")
        except (ValueError, SyntaxError):
            item_data = widget.itemData(i)
        if (
            param_name == "wavelength"
            and isinstance(item_data, list)
            and len(item_data) == 1
        ):
            item_data = item_data[0]
        if item_data == value:
            widget.setCurrentIndex(i)
            return


def _get_value_from_combobox(widget, param_name):
    """Extracts the value from a QComboBox, handling special cases."""
    if param_name in _LENS_CHOICES:
        return _get_data_value_from_combobox(widget, param_name)
    if param_name == "axis":
        return 1 if "Y-Axis" in widget.currentText() else 0
    return widget.currentText()


def _get_data_value_from_combobox(widget, param_name):
    """Parses the stored data string of a field/wavelength combo box."""
    value_str = widget.currentData()
    if not value_str:
        return None
    try:
        value = ast.literal_eval(value_str)
    except (ValueError, SyntaxError):
        return value_str
    is_single = isinstance(value, list) and len(value) == 1
    return value[0] if param_name == "wavelength" and is_single else value


#: Widget types and the signal that reports a user edit of each.
_EDIT_SIGNALS = (
    ((QSpinBox, QDoubleSpinBox), "valueChanged"),
    ((QCheckBox,), "toggled"),
    ((QComboBox,), "currentIndexChanged"),
    ((QLineEdit,), "textEdited"),
)


def _edit_signal(widget):
    """Return the signal reporting edits of a settings widget, if it has one."""
    for types, name in _EDIT_SIGNALS:
        if isinstance(widget, types):
            return getattr(widget, name)
    return None


class AnalysisSettingsForm(QWidget):
    """Edit the parameters of one analysis.

    Args:
        connector: Supplies the field and wavelength choices of the open lens.
        parent: The parent widget.
    """

    #: The user changed a setting.
    edited = Signal()

    def __init__(self, connector: OptilandConnector, parent: QWidget | None = None):
        super().__init__(parent)
        self._connector = connector
        self._layout = QFormLayout(self)
        #: The input widget of each parameter, by parameter name.
        self.inputs: dict[str, QWidget] = {}
        self._selected_name = ""

    def show_analysis(self, analysis_class: type | None, selected_name: str) -> None:
        """Rebuild the form with one widget per parameter of an analysis.

        Args:
            analysis_class: The analysis, or ``None`` when it has no settings.
            selected_name: The analysis shown in the type selector.
        """
        self._selected_name = selected_name
        while self._layout.rowCount() > 0:
            self._layout.removeRow(0)
        self.inputs.clear()

        if not analysis_class:
            self._layout.addRow(QLabel("No settings available."))
            return

        init_params, view_params = get_analysis_params(analysis_class)

        for params in (init_params, view_params):
            for param_name, param_info in params.items():
                self._add_setting_widget(param_name, param_info)

        self._layout.addItem(
            QSpacerItem(20, 0, QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Expanding)
        )

    def _create_combobox_for_parameter(self, param_name, default_value):
        """Creates and configures a QComboBox for a given parameter."""
        widget = QComboBox()
        if param_name == "fields":
            options = self._connector.get_field_options()
            for display_name, value_str in options:
                widget.addItem(display_name, userData=value_str)
            all_index = widget.findText("all")
            if all_index != -1:
                widget.setCurrentIndex(all_index)
        elif param_name in ["wavelengths", "wavelength"]:
            options = self._connector.get_wavelength_options()
            for display_name, value_str in options:
                widget.addItem(display_name, userData=value_str)
            default_index = widget.findText(str(default_value))
            if default_index != -1:
                widget.setCurrentIndex(default_index)
        elif param_name == "axis":
            widget.addItems(["Y-Axis (1)", "X-Axis (0)"])
            if default_value is not None:
                widget.setCurrentIndex(0 if default_value == 1 else 1)
        return widget

    def create_widget(
        self, param_name: str, annotation: Any, default_value: Any
    ) -> QWidget | None:
        """Create the input of a parameter.

        Args:
            param_name: Constructor or view parameter name.
            annotation: Its resolved type.
            default_value: The value to start with.

        Returns:
            The widget, or ``None`` when the type has no input.
        """
        widget = None
        if get_origin(annotation) is Literal:
            widget = _create_literal_combobox(annotation, default_value)
        elif param_name in _LENS_CHOICES or param_name == "axis":
            widget = self._create_combobox_for_parameter(param_name, default_value)
        elif annotation in [int, float]:
            widget = _create_spinbox_for_parameter(
                param_name, default_value, annotation
            )
        elif annotation is bool:
            return _create_checkbox(param_name, default_value)
        elif annotation is str:
            widget = _create_widget_for_string_parameter(param_name, default_value)
        elif annotation is tuple or get_origin(annotation) is tuple:
            widget = _create_tuple_line_edit(default_value)
        return widget

    def _add_setting_widget(self, param_name: str, param_info: dict):
        """Adds a settings widget to the form layout for a given parameter."""
        if param_name == "kwargs":
            return

        label_text, default_value, annotation = prepare_param_details(
            param_name, param_info
        )
        widget = self.create_widget(param_name, annotation, default_value)

        if not widget:
            print(
                f"Warning: No widget created for '{param_name}' "
                f"(annotation: {annotation})"
            )
            return
        self._configure_setting_widget(widget, param_name, param_info)
        if isinstance(widget, QCheckBox):
            self._layout.addRow(widget)
        else:
            self._layout.addRow(QLabel(label_text), widget)
        self.inputs[param_name] = widget
        signal = _edit_signal(widget)
        if signal is not None:
            signal.connect(self.edited)

    def _configure_setting_widget(self, widget, param_name, param_info):
        """Apply tooltip, optional-value and precision tweaks to a new widget."""
        if param_name == "num_rays":
            family = self._selected_name
            per_axis = "PSF" in family or family == "FFT MTF"
            widget.setToolTip(
                "Pupil samples per axis; work grows with the square of this value."
                if per_axis
                else "Sampling count; available memory is checked before Run."
            )
        if (
            isinstance(widget, (QSpinBox, QDoubleSpinBox))
            and param_info.get("default") is None
        ):
            widget.setProperty("allowNone", True)
            widget.setMinimum(0)
            widget.setSpecialValueText("Auto")
            widget.setValue(0)
        if isinstance(widget, QDoubleSpinBox) and param_name == "pixel_pitch":
            widget.setDecimals(9)

    def set_widget_value(self, widget: QWidget, value: Any, param_name: str) -> None:
        """Show a parameter value in its input.

        Args:
            widget: The input of the parameter.
            value: The value. ``None`` selects "Auto" where the input has it.
            param_name: Constructor or view parameter name.
        """
        if isinstance(widget, (QSpinBox, QDoubleSpinBox)):
            if value is not None:
                widget.setValue(value)
            elif widget.property("allowNone"):
                widget.setValue(widget.minimum())
        elif value is None:
            return
        elif isinstance(widget, QCheckBox):
            widget.setChecked(bool(value))
        elif isinstance(widget, QLineEdit):
            _set_line_edit_value(widget, value)
        elif isinstance(widget, QComboBox):
            _set_combobox_value(widget, value, param_name)

    def set_values(self, args: dict[str, Any]) -> None:
        """Show parameter values; names without an input are ignored.

        Args:
            args: Constructor and view arguments by name.
        """
        for param_name, value in args.items():
            if param_name in self.inputs:
                self.set_widget_value(self.inputs[param_name], value, param_name)

    def validate(self) -> tuple[bool, str]:
        """Check the inputs that take free text.

        Returns:
            Whether all inputs are valid, and the first error message.
        """
        for param_name, widget in self.inputs.items():
            if isinstance(widget, QLineEdit) and param_name in PAIR_PARAMS:
                error = pair_text_error(param_name, widget.text())
                if error:
                    return False, error
        return True, ""

    def spinbox_value(self, widget: QSpinBox | QDoubleSpinBox) -> float | None:
        """Return the value of a number input, or ``None`` when it shows "Auto"."""
        if widget.property("allowNone") and widget.value() == widget.minimum():
            return None
        return widget.value()

    def values(self) -> tuple[dict[str, Any], dict[str, Any]]:
        """Return the constructor and view arguments that the form shows.

        Empty and invalid inputs are left out; :meth:`validate` reports them.
        """
        constructor_args, view_args = {}, {}
        for param_name, widget in self.inputs.items():
            value = None
            if isinstance(widget, (QSpinBox, QDoubleSpinBox)):
                value = self.spinbox_value(widget)
            elif isinstance(widget, QCheckBox):
                value = widget.isChecked()
            elif isinstance(widget, QComboBox):
                value = _get_value_from_combobox(widget, param_name)
            elif isinstance(widget, QLineEdit):
                value = parse_param_text(param_name, widget.text())

            if value is not None:
                args = view_args if param_name in VIEW_PARAMS else constructor_args
                args[param_name] = value
        return constructor_args, view_args

    def capture_draft(self) -> dict[str, Any]:
        """Keep raw editor values, including incomplete text, without validation."""
        draft = {}
        for name, widget in self.inputs.items():
            if isinstance(widget, QLineEdit):
                draft[name] = widget.text()
            elif isinstance(widget, QComboBox):
                draft[name] = (
                    widget.currentText(),
                    copy.deepcopy(widget.currentData()),
                )
            elif isinstance(widget, QCheckBox):
                draft[name] = widget.isChecked()
            elif isinstance(widget, (QSpinBox, QDoubleSpinBox)):
                draft[name] = widget.value()
        return draft

    def restore_draft(self, draft: dict[str, Any]) -> None:
        """Show the raw input values from :meth:`capture_draft` again."""
        for name, value in draft.items():
            widget = self.inputs.get(name)
            if isinstance(widget, QLineEdit):
                widget.setText(value)
            elif isinstance(widget, QComboBox):
                text, data = value
                index = widget.findData(data) if data is not None else -1
                widget.setCurrentIndex(index if index != -1 else widget.findText(text))
            elif isinstance(widget, QCheckBox):
                widget.setChecked(value)
            elif isinstance(widget, (QSpinBox, QDoubleSpinBox)):
                widget.setValue(value)
