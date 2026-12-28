"""Ray aiming controls of the Aperture page of System Properties."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from PySide6.QtCore import QTimer, Slot
from PySide6.QtWidgets import (
    QCheckBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..services._aiming_report import PARAXIAL_MODE
from ..services.aiming_status import (
    CHECKING_TEXT,
    AimingStatusService,
    status_text,
)
from ..utils.variants import set_variant
from .spinbox_hit_areas import SpinBox

if TYPE_CHECKING:
    from collections.abc import Callable

    from ..optiland_connector import OptilandConnector

#: A tolerance of this value means "relative to the stop radius".
RELATIVE_TOL = 1e-6
_ADVANCED_CLOSED = "Advanced \u25b8"
_ADVANCED_OPEN = "Advanced \u25be"
_TOL_TIP = (
    'Largest miss of a solved ray at the stop, in mm. Leave empty for "relative", '
    "which scales with the stop radius."
)


class RayAimingSection(QWidget):
    """Switch, live status and advanced settings of ray aiming.

    A file with the ``"iterative"`` mode shows the switch on and keeps its
    mode until the user touches the switch.

    Args:
        connector: The connector to the main application logic.
        commit: Runs ``mutate(optic)`` as one undoable edit.
        burst_ms: Quiet time after the last arrow step before it is committed.
        parent: Optional parent widget.
    """

    def __init__(
        self,
        connector: OptilandConnector,
        commit: Callable,
        burst_ms: int,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.connector = connector
        self._commit = commit
        self.is_loading = False
        self._burst_timer = QTimer(self)
        self._burst_timer.setSingleShot(True)
        self._burst_timer.setInterval(burst_ms)
        self._burst_timer.timeout.connect(self.apply_advanced)
        self._build_ui()
        self.status_service = AimingStatusService(connector, self)
        self.status_service.updated.connect(self.show_status)

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        self.chkAiming = QCheckBox("Fill the real stop (ray aiming)")
        layout.addWidget(self.chkAiming)
        self.lblLegacy = QLabel("legacy iterative mode")
        self.lblLegacy.setObjectName("SysPropHint")
        layout.addWidget(self.lblLegacy)
        self.lblStatus = QLabel(CHECKING_TEXT)
        self.lblStatus.setObjectName("SysPropHint")
        self.lblStatus.setWordWrap(True)
        layout.addWidget(self.lblStatus)

        row = QHBoxLayout()
        self.btnTurnOn = QPushButton("Turn on")
        set_variant(self.btnTurnOn, "secondary")
        self.btnTurnOn.hide()
        row.addWidget(self.btnTurnOn)
        row.addStretch(1)
        layout.addLayout(row)

        self.btnAdvanced = QPushButton(_ADVANCED_CLOSED)
        self.btnAdvanced.setCheckable(True)
        set_variant(self.btnAdvanced, "ghost")
        advanced_row = QHBoxLayout()
        advanced_row.addWidget(self.btnAdvanced)
        advanced_row.addStretch(1)
        layout.addLayout(advanced_row)

        self.advanced = QWidget()
        form = QFormLayout(self.advanced)
        form.setContentsMargins(0, 0, 0, 0)
        self.edtTolerance = QLineEdit()
        self.edtTolerance.setPlaceholderText("relative")
        self.edtTolerance.setToolTip(_TOL_TIP)
        self.edtTolerance.setMaximumWidth(140)
        form.addRow("Tolerance (mm):", self.edtTolerance)
        self.spnIterations = SpinBox()
        self.spnIterations.setRange(1, 1000)
        self.spnIterations.setKeyboardTracking(False)
        self.spnIterations.setMaximumWidth(140)
        form.addRow("Iteration limit:", self.spnIterations)
        self.advanced.hide()
        layout.addWidget(self.advanced)

        self.chkAiming.toggled.connect(self._on_switched)
        self.btnTurnOn.clicked.connect(lambda: self.chkAiming.setChecked(True))
        self.btnAdvanced.toggled.connect(self._on_advanced_toggled)
        self.edtTolerance.editingFinished.connect(self.apply_advanced)
        self.spnIterations.valueChanged.connect(self._on_iterations_stepped)
        self.spnIterations.editingFinished.connect(self.apply_advanced)

    def showEvent(self, event) -> None:  # noqa: N802 - Qt API
        """Compute the status only while it is on screen."""
        super().showEvent(event)
        self.status_service.set_active(True)

    def hideEvent(self, event) -> None:  # noqa: N802 - Qt API
        """Stop computing the status of a hidden page."""
        super().hideEvent(event)
        self.status_service.set_active(False)

    def _config(self) -> dict | None:
        optic = self.connector.get_optic()
        return None if optic is None else dict(optic.ray_tracer.ray_aiming_config)

    def load(self) -> None:
        """Show the settings of the current lens without editing it."""
        config = self._config()
        if config is None:
            return
        self._burst_timer.stop()
        self.is_loading = True
        mode = config.get("mode", PARAXIAL_MODE)
        self.chkAiming.setChecked(mode != PARAXIAL_MODE)
        self.lblLegacy.setVisible(mode == "iterative")
        tol = config.get("tol", RELATIVE_TOL)
        self.edtTolerance.setText("" if tol == RELATIVE_TOL else repr(float(tol)))
        self.spnIterations.setValue(int(config.get("max_iter", 10)))
        self.is_loading = False
        self._mark_tolerance(None)

    @Slot(object)
    def show_status(self, status: dict | None) -> None:
        """Show a status of the worker, or that it is being computed.

        Args:
            status: The status dict, or ``None``.
        """
        self.lblStatus.setText(CHECKING_TEXT if status is None else status_text(status))
        self.btnTurnOn.setVisible(
            status is not None
            and status.get("state") == "unaimed"
            and not status["good"]
        )

    def _write(self, **changes) -> None:
        config = self._config()
        if config is None:
            return
        updated = {**config, **changes}
        if updated != config:
            self._commit(lambda optic: optic.ray_tracer.set_aiming(**updated))

    @Slot(bool)
    def _on_switched(self, checked: bool) -> None:
        if not self.is_loading:
            self._write(mode="robust" if checked else PARAXIAL_MODE)

    @Slot(bool)
    def _on_advanced_toggled(self, open_: bool) -> None:
        self.btnAdvanced.setText(_ADVANCED_OPEN if open_ else _ADVANCED_CLOSED)
        self.advanced.setVisible(open_)

    @Slot(int)
    def _on_iterations_stepped(self, _value: int) -> None:
        if not self.is_loading:
            self._burst_timer.start()

    def _mark_tolerance(self, reason: str | None) -> None:
        self.edtTolerance.setProperty("invalid", reason is not None)
        self.edtTolerance.setToolTip(reason or _TOL_TIP)
        style = self.edtTolerance.style()
        style.unpolish(self.edtTolerance)
        style.polish(self.edtTolerance)

    @Slot()
    def apply_advanced(self) -> None:
        """Commit the tolerance and iteration limit as one undoable edit."""
        self._burst_timer.stop()
        if self.is_loading:
            return
        text = self.edtTolerance.text().strip()
        try:
            tol = float(text) if text and text.lower() != "relative" else RELATIVE_TOL
        except ValueError:
            tol = math.nan
        if not (math.isfinite(tol) and tol > 0):
            self._mark_tolerance("The tolerance must be a number greater than 0.")
            return
        self._mark_tolerance(None)
        self._write(tol=tol, max_iter=self.spnIterations.value())
