"""Algorithm selector and settings form of the Optimization panel."""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QLineEdit,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from .spinbox_hit_areas import DoubleSpinBox, SpinBox

if TYPE_CHECKING:
    from optiland_gui.optiland_connector import OptilandConnector


class OptimizerSettingsForm(QWidget):
    """Choice of the optimizer and one input per setting it accepts.

    Args:
        connector: Lists the optimizers and describes their settings.
        parent: Parent widget.
    """

    def __init__(
        self, connector: OptilandConnector, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self.connector = connector
        layout = QVBoxLayout(self)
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
        settings_widget = QWidget()
        self._settings_layout = QFormLayout(settings_widget)
        self._settings_layout.setSpacing(6)
        scroll.setWidget(settings_widget)
        layout.addWidget(scroll, 1)

        self.param_widgets: dict[str, QWidget] = {}
        self.cmbAlgorithm.currentIndexChanged.connect(self._rebuild)

        # Select first valid algorithm (usually index 1 as 0 is "Local" header)
        if self.cmbAlgorithm.count() > 1:
            self.cmbAlgorithm.setCurrentIndex(1)
            self._rebuild()

    def _rebuild(self) -> None:
        """Clear and re-populate the Optimizer settings form."""
        while self._settings_layout.rowCount() > 0:
            self._settings_layout.removeRow(0)

        self.param_widgets.clear()
        cls = self.cmbAlgorithm.currentData()
        if not cls:
            return

        meta = self.connector.get_optimizer_metadata(cls)
        if not meta:
            return

        for name, info in meta.items():
            label = name.replace("_", " ").capitalize() + ":"
            widget = self._create_widget(name, info)
            self._settings_layout.addRow(label, widget)
            self.param_widgets[name] = widget

    def _create_widget(self, name: str, info: dict) -> QWidget:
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

    def settings(self) -> dict:
        """Collect all optimizer settings from the dynamic widgets.

        Returns:
            A dict of ``param_name → value``.
        """
        kwargs = {}
        for name, widget in self.param_widgets.items():
            if isinstance(widget, QSpinBox | QDoubleSpinBox):
                kwargs[name] = widget.value()
            elif isinstance(widget, QComboBox):
                kwargs[name] = widget.currentText()
            elif isinstance(widget, QCheckBox):
                kwargs[name] = widget.isChecked()
            elif isinstance(widget, QLineEdit):
                kwargs[name] = widget.text()
        return kwargs

    def state(self) -> dict:
        """The algorithm and settings, as saved with the lens."""
        cls = self.cmbAlgorithm.currentData()
        return {
            "optimizer": cls.__qualname__ if cls else None,
            "settings": self.settings(),
        }

    def restore(self, saved: dict) -> None:
        """Show an algorithm and settings that :meth:`state` returned.

        Args:
            saved: ``{"optimizer": name or None, "settings": {...}}``; an unknown
                name selects the default algorithm.
        """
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
            self._rebuild()
        for key, value in saved["settings"].items():
            widget = self.param_widgets.get(key)
            if isinstance(widget, QSpinBox | QDoubleSpinBox):
                if isinstance(value, int | float):
                    widget.setValue(value)
            elif isinstance(widget, QComboBox):
                widget.setCurrentText(str(value))
            elif isinstance(widget, QCheckBox):
                widget.setChecked(bool(value))
            elif isinstance(widget, QLineEdit):
                widget.setText(str(value))
