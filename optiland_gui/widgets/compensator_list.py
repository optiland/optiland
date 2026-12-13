"""Quick focus and optimizer compensators."""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from .spinbox_hit_areas import SpinBox

if TYPE_CHECKING:
    from ..services.tolerancing_model import ToleranceSetup

_SELECTABLE = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
_FOCUS_DEFAULTS = {"num_rays": 5, "wavelength": "primary"}


class CompensatorList(QWidget):
    """Compensator settings; emits edits instead of writing to the setup.

    Signals:
        settingRequested (str, object): ``ToleranceSetup`` attribute and value.
        enabledRequested (str, bool): Compensator uid and state.
        addRequested (): Add an optimizer compensator.
        editDialogRequested (str): Edit the compensator with this uid.
        removeRequested (list): Uids to remove.
    """

    settingRequested = Signal(str, object)
    enabledRequested = Signal(str, bool)
    addRequested = Signal()
    editDialogRequested = Signal(str)
    removeRequested = Signal(list)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._uids: list[str] = []
        self._focus_kwargs: dict = {}
        self._tol = 1e-5
        layout = QVBoxLayout(self)
        focus_row = QHBoxLayout()
        self.chkQuickFocus = QCheckBox("Quick focus on every trial")
        self.btnOptions = QToolButton()
        self.btnOptions.setText("Options ▸")
        self.btnOptions.setCheckable(True)
        focus_row.addWidget(self.chkQuickFocus)
        focus_row.addStretch(1)
        focus_row.addWidget(self.btnOptions)
        layout.addLayout(focus_row)

        self.options = QWidget()
        form = QFormLayout(self.options)
        form.setContentsMargins(20, 0, 0, 0)
        self.cmbWavelength = QComboBox()
        self.spnRays = SpinBox()
        self.spnRays.setRange(1, 64)
        form.addRow("Wavelength:", self.cmbWavelength)
        form.addRow("Rings (num_rays):", self.spnRays)
        self.options.setVisible(False)
        layout.addWidget(self.options)

        layout.addWidget(QLabel("Optimizer compensators"))
        self.table = QTableWidget(0, 5)
        self.table.setObjectName("TolCompensatorTable")
        self.table.setHorizontalHeaderLabels(["", "Variable", "Target", "Min", "Max"])
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self.table, 1)

        buttons = QHBoxLayout()
        self.btnAdd = QPushButton("Add…")
        self.btnRemove = QPushButton("Remove")
        buttons.addWidget(self.btnAdd)
        buttons.addWidget(self.btnRemove)
        buttons.addStretch(1)
        layout.addLayout(buttons)

        method = QFormLayout()
        self.cmbMethod = QComboBox()
        self.cmbMethod.addItem("Generic", "generic")
        self.cmbMethod.addItem("Least squares", "least_squares")
        self.txtTol = QLineEdit()
        method.addRow("Method:", self.cmbMethod)
        method.addRow("Tolerance:", self.txtTol)
        layout.addLayout(method)

        self.lblEstimate = QLabel()
        self.lblEstimate.setObjectName("TolHint")
        self.lblEstimate.setWordWrap(True)
        layout.addWidget(self.lblEstimate)

        self.btnOptions.toggled.connect(self._on_options_toggled)
        self.chkQuickFocus.clicked.connect(
            lambda on: self.settingRequested.emit("quick_focus", on)
        )
        self.cmbWavelength.activated.connect(self._emit_focus_options)
        self.spnRays.editingFinished.connect(self._emit_focus_options)
        self.cmbMethod.activated.connect(
            lambda _: self.settingRequested.emit(
                "compensator_method", self.cmbMethod.currentData()
            )
        )
        self.txtTol.editingFinished.connect(self._emit_tol)
        self.table.itemChanged.connect(self._on_item_changed)
        self.table.itemDoubleClicked.connect(
            lambda item: self.editDialogRequested.emit(self._uids[item.row()])
        )
        self.btnAdd.clicked.connect(lambda _=False: self.addRequested.emit())
        self.btnRemove.clicked.connect(
            lambda _=False: self.removeRequested.emit(self.selected_uids())
        )

    def _on_options_toggled(self, shown: bool) -> None:
        self.btnOptions.setText("Options ▾" if shown else "Options ▸")
        self.options.setVisible(shown)

    def _emit_focus_options(self) -> None:
        kwargs = dict(self._focus_kwargs)
        chosen = {
            "num_rays": self.spnRays.value(),
            "wavelength": self.cmbWavelength.currentData(),
        }
        for key, value in chosen.items():
            if value != _FOCUS_DEFAULTS[key] or key in kwargs:
                kwargs[key] = value
        if kwargs != self._focus_kwargs:
            self.settingRequested.emit("quick_focus_kwargs", kwargs)

    def _emit_tol(self) -> None:
        try:
            value = float(self.txtTol.text())
        except ValueError:
            value = -1.0
        if not value > 0:
            self.txtTol.setText(f"{self._tol:g}")
        elif f"{value:g}" != f"{self._tol:g}":
            self.settingRequested.emit("compensator_tol", value)

    def set_content(self, setup: ToleranceSetup, wavelengths: list[float]) -> None:
        """Show the compensator settings.

        Args:
            setup: The setup.
            wavelengths: System wavelengths in µm.
        """
        self._focus_kwargs = dict(setup.quick_focus_kwargs)
        self._tol = setup.compensator_tol
        self.chkQuickFocus.setChecked(setup.quick_focus)
        self.btnOptions.setEnabled(setup.quick_focus)
        self.options.setEnabled(setup.quick_focus)
        self.cmbWavelength.clear()
        self.cmbWavelength.addItem("Primary", "primary")
        for value in wavelengths:
            self.cmbWavelength.addItem(f"{value:.4g} µm", value)
        chosen = self._focus_kwargs.get("wavelength", "primary")
        self.cmbWavelength.setCurrentIndex(max(0, self.cmbWavelength.findData(chosen)))
        self.spnRays.setValue(int(self._focus_kwargs.get("num_rays", 5)))
        self.cmbMethod.setCurrentIndex(
            max(0, self.cmbMethod.findData(setup.compensator_method))
        )
        self.txtTol.setText(f"{self._tol:g}")

        self.table.blockSignals(True)
        self.table.setRowCount(len(setup.compensators))
        self._uids = [c.uid for c in setup.compensators]
        for row, comp in enumerate(setup.compensators):
            check = QTableWidgetItem()
            check.setFlags(_SELECTABLE | Qt.ItemFlag.ItemIsUserCheckable)
            check.setCheckState(
                Qt.CheckState.Checked if comp.enabled else Qt.CheckState.Unchecked
            )
            self.table.setItem(row, 0, check)
            target = f"S{comp.kwargs.get('surface_number', '?')}"
            extra = [
                str(v)
                for k, v in comp.kwargs.items()
                if k in ("axis", "coeff_number", "coeff_index")
            ]
            cells = (
                comp.variable_type,
                " · ".join([target, *extra]),
                "—" if comp.min_val is None else f"{comp.min_val:g}",
                "—" if comp.max_val is None else f"{comp.max_val:g}",
            )
            for column, text in enumerate(cells, start=1):
                item = QTableWidgetItem(text)
                item.setFlags(_SELECTABLE)
                self.table.setItem(row, column, item)
        self.table.blockSignals(False)

    def _on_item_changed(self, item: QTableWidgetItem) -> None:
        if item.column() == 0:
            self.enabledRequested.emit(
                self._uids[item.row()], item.checkState() == Qt.CheckState.Checked
            )

    def selected_uids(self) -> list[str]:
        """Return the uids of the selected compensators."""
        rows = sorted({i.row() for i in self.table.selectedIndexes()})
        return [self._uids[r] for r in rows]
