"""Run tab of the Tolerancing panel: Monte Carlo settings and run buttons."""

from __future__ import annotations

import os
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from optiland import backend as be
from optiland_gui.utils.variants import set_variant

from .spinbox_hit_areas import SpinBox

if TYPE_CHECKING:
    from optiland_gui.services.tolerancing_model import ToleranceSetup

MIN_TRIALS, MAX_TRIALS = 10, 100_000


def max_workers() -> int:
    """Return the largest worker count offered."""
    return max(1, min((os.cpu_count() or 2) - 1, 8))


def format_duration(seconds: float) -> str:
    """Return a rough duration such as ``"4 min"``.

    Args:
        seconds: Duration in seconds.
    """
    if seconds < 90:
        return f"{max(1, round(seconds))} s"
    if seconds < 5400:
        return f"{round(seconds / 60)} min"
    return f"{seconds / 3600:.1f} h"


def named_button(text: str, name: str, tooltip: str = "") -> QPushButton:
    """Create a push button with an object name and a tooltip."""
    button = QPushButton(text)
    button.setObjectName(name)
    button.setToolTip(tooltip)
    return button


class TolerancingRunTab(QWidget):
    """Monte Carlo settings, run buttons and what a run would use.

    Signals:
        warned: A rejected input, as text for the user.

    Args:
        service: A ``TolerancingService``.
        parent: Parent widget.
    """

    warned = Signal(str)

    def __init__(self, service: Any, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.service = service
        self._build()
        self._connect()

    def _build(self) -> None:
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.spnTrials = SpinBox()
        self.spnTrials.setRange(MIN_TRIALS, MAX_TRIALS)
        self.spnTrials.setKeyboardTracking(False)
        seed_row = QHBoxLayout()
        self.txtSeed = QLineEdit()
        self.txtSeed.setPlaceholderText("random")
        self.lblSeed = QLabel()
        self.btnPin = named_button("Pin", "btnPinSeed", "Reuse the last seed")
        seed_row.addWidget(self.txtSeed, 1)
        seed_row.addWidget(self.lblSeed)
        seed_row.addWidget(self.btnPin)
        self.spnWorkers = SpinBox()
        self.spnWorkers.setRange(1, max_workers())
        self.spnWorkers.setKeyboardTracking(False)
        form.addRow("Monte Carlo trials:", self.spnTrials)
        form.addRow("Seed:", seed_row)
        form.addRow("Workers:", self.spnWorkers)
        layout.addLayout(form)

        self.lblSummary = QLabel()
        self.lblSummary.setObjectName("TolSummary")
        self.lblSummary.setWordWrap(True)
        layout.addWidget(self.lblSummary)

        self.btnSensitivity = named_button("Run sensitivity", "btnRunSensitivity")
        self.btnMonteCarlo = named_button("Run Monte Carlo", "btnRunMonteCarlo")
        self.btnInverse = named_button("Inverse limits", "btnRunInverse")
        self.btnStop = named_button("Stop", "btnStopTolerancing")
        # The workspace's one primary is the context bar's sensitivity run.
        for button in (
            self.btnSensitivity,
            self.btnMonteCarlo,
            self.btnInverse,
            self.btnStop,
        ):
            set_variant(button, "secondary")
        first, second = QHBoxLayout(), QHBoxLayout()
        first.addWidget(self.btnSensitivity)
        first.addWidget(self.btnMonteCarlo)
        second.addWidget(self.btnInverse)
        second.addWidget(self.btnStop)
        layout.addLayout(first)
        layout.addLayout(second)
        self.lblReason = QLabel()
        self.lblReason.setObjectName("TolHint")
        self.lblReason.setWordWrap(True)
        layout.addWidget(self.lblReason)
        self.lblError = QLabel()
        self.lblError.setObjectName("TolError")
        self.lblError.setWordWrap(True)
        self.lblError.hide()
        layout.addWidget(self.lblError)
        layout.addStretch(1)

    def _connect(self) -> None:
        self.spnTrials.valueChanged.connect(lambda v: self.set_mc(trials=v))
        self.spnWorkers.valueChanged.connect(lambda v: self.set_mc(workers=v))
        self.txtSeed.editingFinished.connect(self._on_seed_edited)
        self.btnPin.clicked.connect(lambda _=False: self.pin_seed())
        self.btnSensitivity.clicked.connect(
            lambda _=False: self.service.run_sensitivity()
        )
        self.btnMonteCarlo.clicked.connect(
            lambda _=False: self.service.run_monte_carlo()
        )
        self.btnInverse.clicked.connect(lambda _=False: self.service.run_inverse())
        self.btnStop.clicked.connect(lambda _=False: self.service.stop())

    @property
    def setup(self) -> ToleranceSetup:
        """The setup shown; change it only through ``service.edit_setup``."""
        return self.service.setup

    def refresh(
        self, valid: int, invalid: int, criteria: list, compensators: int
    ) -> None:
        """Show the settings and which runs the setup allows.

        Args:
            valid: Number of enabled tolerances that can run.
            invalid: Number of enabled tolerances with an error.
            criteria: The enabled criteria.
            compensators: Number of enabled optimizer compensators.
        """
        self._sync_inputs()
        self._refresh_summary(valid, invalid, len(criteria), compensators)
        self._refresh_buttons(valid, criteria)

    def _sync_inputs(self) -> None:
        """Show the trial, worker and seed settings of the setup."""
        setup, service = self.setup, self.service
        for spin, value in (
            (self.spnTrials, setup.mc.trials),
            (self.spnWorkers, setup.mc.workers),
        ):
            spin.blockSignals(True)
            spin.setValue(int(value))
            spin.blockSignals(False)
        torch = be.get_backend() == "torch"
        self.spnWorkers.setEnabled(not torch)
        self.spnWorkers.setToolTip(
            "The torch backend runs trials serially." if torch else ""
        )
        if not self.txtSeed.hasFocus():
            self.txtSeed.setText("" if setup.mc.seed is None else str(setup.mc.seed))
        last = service.last_seed
        self.lblSeed.setText("" if last is None else f"last: {last}")
        self.btnPin.setEnabled(last is not None and last != setup.mc.seed)

    def _refresh_summary(
        self, valid: int, invalid: int, num_criteria: int, compensators: int
    ) -> None:
        """Write the one-line summary of the tolerance setup."""
        text = (
            f"{valid} tolerance{'s' if valid != 1 else ''}"
            + (f" ({invalid} invalid excluded)" if invalid else "")
            + f", {num_criteria} criteri{'a' if num_criteria != 1 else 'on'}, "
        )
        parts = ["quick focus"] if self.setup.quick_focus else []
        if compensators:
            parts.append(
                f"{compensators} compensator{'s' if compensators != 1 else ''}"
            )
        self.lblSummary.setText(text + (" + ".join(parts) or "no compensator"))

    def _refresh_buttons(self, valid: int, criteria: list) -> None:
        """Enable the run buttons and explain why they are disabled."""
        running = self.service.state == "running"
        reason = ""
        if not criteria:
            reason = "Add at least one enabled criterion to run."
        elif not valid:
            reason = "Add at least one valid, enabled tolerance to run."
        ready = not running and not reason
        has_budget = any(c.budget is not None for c in criteria)
        self.btnSensitivity.setEnabled(ready)
        self.btnMonteCarlo.setEnabled(ready)
        self.btnInverse.setEnabled(ready and has_budget)
        self.btnInverse.setToolTip(
            "" if has_budget else "Set an inverse budget Δ on a criterion."
        )
        self.btnStop.setEnabled(running)
        set_variant(self.btnStop, "danger" if running else "secondary")
        self.lblReason.setText("A run is in progress." if running else reason)

    def runtime_estimate(self) -> str:
        """Return the Monte Carlo runtime estimate line."""
        seconds = self.service.sensitivity_seconds_per_trial
        if not seconds:
            return "Run sensitivity to estimate the Monte Carlo runtime."
        trials = self.setup.mc.trials
        workers = max(1, min(self.setup.mc.workers, max_workers()))
        if be.get_backend() == "torch":
            workers = 1
        shared = f", {workers} workers" if workers > 1 else ""
        return (
            f"≈ {format_duration(seconds * trials / workers)} for {trials} trials"
            f"{shared} ({seconds:.2g} s/trial, measured by last sensitivity run)"
        )

    def show_error(self, message: str) -> None:
        """Show the error of a failed job.

        Args:
            message: The error text.
        """
        self.lblError.setText(message)
        self.lblError.show()

    def show_inverse_progress(self, completed: int, total: int) -> None:
        """Show how many tolerance sides the limit search has finished.

        Args:
            completed: Finished tolerance sides.
            total: All tolerance sides.
        """
        self.lblReason.setText(
            f"Searching limits: {completed} of {total} tolerance sides"
        )

    def set_mc(self, **changes: Any) -> None:
        """Change Monte Carlo settings.

        Args:
            **changes: ``trials``, ``seed`` or ``workers``.
        """
        if replace(self.setup.mc, **changes) == self.setup.mc:
            return
        self.service.edit_setup(
            lambda setup: setattr(setup, "mc", replace(setup.mc, **changes)),
            "Edit Monte Carlo settings",
        )

    def _on_seed_edited(self) -> None:
        text = self.txtSeed.text().strip()
        if not text:
            self.set_mc(seed=None)
        elif text.isdecimal():
            self.set_mc(seed=int(text))
        else:
            self.warned.emit("The seed must be a non-negative whole number.")
            seed = self.setup.mc.seed
            self.txtSeed.setText("" if seed is None else str(seed))

    def pin_seed(self) -> None:
        """Reuse the seed of the last Monte Carlo run."""
        if self.service.last_seed is not None:
            self.set_mc(seed=self.service.last_seed)
