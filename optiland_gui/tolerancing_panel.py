"""Setup dock of the Tolerancing workspace.

The panel edits the :class:`ToleranceSetup` held by a tolerancing service and
starts runs through it. Every write goes through ``service.edit_setup``, so
each user action is one undo step.
"""

from __future__ import annotations

import os
from dataclasses import replace
from math import isfinite
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import QSettings, Qt, QTimer
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QPushButton,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from optiland import backend as be
from optiland.optimization.operand.operand import METRIC_DICT

from .config import APPLICATION_NAME, ORGANIZATION_NAME
from .optimization_panel import AddOperandDialog, AddVariableDialog
from .services import tolerance_tables as tables
from .services.tolerancing_model import Compensator, Criterion, new_uid
from .services.tolerancing_units import family_of, to_core, unit_for
from .utils.variants import set_variant
from .widgets.compensator_list import CompensatorList
from .widgets.criteria_table import CriteriaTable
from .widgets.spinbox_hit_areas import SpinBox
from .widgets.tolerance_dialogs import (
    AddToleranceDialog,
    ApplyTableDialog,
    BulkEditDialog,
    MergeDialog,
)
from .widgets.tolerance_table import ToleranceTableModel, ToleranceTableView

if TYPE_CHECKING:
    from .services.tolerancing_model import ToleranceRow, ToleranceSetup

#: Preset key to (button text, operand type).
PRESETS = {
    "spot": ("RMS spot per field", "rms_spot_size"),
    "wavefront": ("RMS wavefront per field", "rms_wavefront"),
    "efl": ("EFL", "f2"),
}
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


class TolerancingPanel(QWidget):
    """Tolerances, criteria, compensators and run controls.

    Args:
        connector: The GUI connector; the lens is only read.
        service: A ``TolerancingService``.
        parent: Parent widget.
        settings: Store of user grade tables; defaults to the application's.
    """

    def __init__(
        self,
        connector: Any,
        service: Any,
        parent: QWidget | None = None,
        settings: QSettings | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("TolerancingPanel")
        self.setWindowTitle("Tolerancing")
        self.connector = connector
        self.service = service
        self.settings = settings or QSettings(ORGANIZATION_NAME, APPLICATION_NAME)
        self._errors: dict[str, str] = {}
        self._error_cache: dict[tuple, str | None] = {}
        self._pending_percents: dict[str, dict] = {}

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        self.tabs = QTabWidget()
        self.tabs.setObjectName("TolTabs")
        self.tabs.addTab(self._build_tolerances_tab(), "Tolerances")
        self.tabs.addTab(self._build_criteria_tab(), "Criteria")
        self.tabs.addTab(self._build_compensators_tab(), "Compensators")
        self.tabs.addTab(self._build_run_tab(), "Run")
        layout.addWidget(self.tabs)

        # One refresh per event loop turn, after the editor that caused it closed.
        self._refresh_timer = QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.setInterval(0)
        self._refresh_timer.timeout.connect(self.refresh)
        self._connect()
        self.refresh()

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    @staticmethod
    def _button(text: str, name: str, tooltip: str = "") -> QPushButton:
        button = QPushButton(text)
        button.setObjectName(name)
        button.setToolTip(tooltip)
        return button

    def _build_tolerances_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        bar = QHBoxLayout()
        self.btnAdd = QToolButton()
        self.btnAdd.setObjectName("btnAddTolerance")
        self.btnAdd.setText("＋ Add")
        self.btnAdd.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.addMenu = QMenu(self.btnAdd)
        for key, label in tables.TYPE_LABELS.items():
            action = self.addMenu.addAction(label)
            action.setData(key)
            action.triggered.connect(lambda _=False, k=key: self.add_tolerance(k))
        self.btnAdd.setMenu(self.addMenu)
        self.btnTable = self._button("Grade table…", "btnGradeTable")
        self.btnDrawing = self._button(
            "Drawing…", "btnImportDrawing", "Import ISO 10110 drawing files"
        )
        set_variant(self.btnTable, "secondary")
        set_variant(self.btnDrawing, "secondary")
        self.btnBulk = self._button("Edit…", "btnBulkEdit", "Edit selected rows")
        self.btnDelete = self._button("Delete", "btnDeleteTolerance")
        self.chkGrouped = QCheckBox("Group")
        self.chkGrouped.setToolTip("Group by surface or element")
        self.chkGrouped.setChecked(True)
        for widget in (
            self.btnAdd,
            self.btnTable,
            self.btnDrawing,
            self.btnBulk,
            self.btnDelete,
        ):
            bar.addWidget(widget)
        bar.addStretch(1)
        bar.addWidget(self.chkGrouped)
        layout.addLayout(bar)

        self.lblEmpty = QLabel(
            "No tolerances yet. Apply a grade table, import a drawing or add one."
        )
        self.lblEmpty.setObjectName("TolHint")
        self.lblEmpty.setWordWrap(True)
        layout.addWidget(self.lblEmpty)
        self.model = ToleranceTableModel(self)
        self.table = ToleranceTableView(self.model)
        self.table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        layout.addWidget(self.table, 1)
        return page

    def _build_criteria_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        bar = QHBoxLayout()
        self.presetButtons = {}
        for key, (text, operand) in PRESETS.items():
            button = self._button(text, f"btnPreset_{key}")
            if operand not in METRIC_DICT:
                button.hide()
            button.clicked.connect(lambda _=False, k=key: self.add_preset(k))
            self.presetButtons[key] = button
            bar.addWidget(button)
        bar.addStretch(1)
        layout.addLayout(bar)
        self.criteria = CriteriaTable()
        layout.addWidget(self.criteria, 1)
        row = QHBoxLayout()
        self.btnAddOperand = self._button("Add operand…", "btnAddCriterion")
        self.btnRemoveCriterion = self._button("Remove", "btnRemoveCriterion")
        row.addWidget(self.btnAddOperand)
        row.addWidget(self.btnRemoveCriterion)
        row.addStretch(1)
        layout.addLayout(row)
        return page

    def _build_compensators_tab(self) -> QWidget:
        self.compensators = CompensatorList()
        return self.compensators

    def _build_run_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        form = QFormLayout()
        self.spnTrials = SpinBox()
        self.spnTrials.setRange(MIN_TRIALS, MAX_TRIALS)
        self.spnTrials.setKeyboardTracking(False)
        seed_row = QHBoxLayout()
        self.txtSeed = QLineEdit()
        self.txtSeed.setPlaceholderText("random")
        self.lblSeed = QLabel()
        self.btnPin = self._button("Pin", "btnPinSeed", "Reuse the last seed")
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

        self.btnSensitivity = self._button("Run sensitivity", "btnRunSensitivity")
        self.btnMonteCarlo = self._button("Run Monte Carlo", "btnRunMonteCarlo")
        self.btnInverse = self._button("Inverse limits", "btnRunInverse")
        self.btnStop = self._button("Stop", "btnStopTolerancing")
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
        return page

    def _connect(self) -> None:
        service = self.service
        service.setupChanged.connect(self.schedule_refresh)
        service.stateChanged.connect(self._on_state_changed)
        service.sensitivityReady.connect(self._on_result)
        service.mcFinished.connect(self._on_result)
        service.criterionSelected.connect(lambda _: self._refresh_shares())
        service.staleChanged.connect(lambda _: self._refresh_shares())
        service.rowSelectionRequested.connect(self.select_row)
        service.tableExpanded.connect(self._on_table_expanded)
        service.drawingImported.connect(self._on_drawing_imported)
        service.failed.connect(self._on_failed)
        service.inverseReady.connect(self._on_inverse_ready)
        service.progress.connect(self._on_progress)
        for name in ("opticChanged", "opticLoaded", "surfaceCountChanged"):
            signal = getattr(self.connector, name, None)
            if signal is not None:
                signal.connect(self._on_optic_changed)

        self.model.editRequested.connect(self.edit_row)
        self.model.editRejected.connect(self._warn)
        self.table.unitRequested.connect(self.set_display_unit)
        self.table.linkToggled.connect(self.toggle_link)
        self.table.deleteRequested.connect(self.delete_selected)
        self.table.customContextMenuRequested.connect(self._show_row_menu)
        self.table.selectionModel().selectionChanged.connect(self._on_selection)
        self.table.model().modelReset.connect(self._on_selection)
        self.chkGrouped.toggled.connect(self.model.set_grouped)
        self.btnTable.clicked.connect(lambda _=False: self.open_apply_table_dialog())
        self.btnDrawing.clicked.connect(lambda _=False: self.import_drawings())
        self.btnBulk.clicked.connect(lambda _=False: self.bulk_edit())
        self.btnDelete.clicked.connect(lambda _=False: self.delete_selected())

        self.criteria.editRequested.connect(self.edit_criterion)
        self.criteria.editRejected.connect(self._warn)
        self.btnAddOperand.clicked.connect(lambda _=False: self.add_operand())
        self.btnRemoveCriterion.clicked.connect(lambda _=False: self.remove_criteria())

        self.compensators.settingRequested.connect(self.set_setting)
        self.compensators.enabledRequested.connect(self.set_compensator_enabled)
        self.compensators.addRequested.connect(self.add_compensator)
        self.compensators.editDialogRequested.connect(self.edit_compensator)
        self.compensators.removeRequested.connect(self.remove_compensators)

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

    # ------------------------------------------------------------------
    # Refresh
    # ------------------------------------------------------------------
    @property
    def setup(self) -> ToleranceSetup:
        """The setup shown; change it only through ``service.edit_setup``."""
        return self.service.setup

    def schedule_refresh(self, *_: object) -> None:
        """Refresh once control returns to the event loop."""
        self._refresh_timer.start()

    def _on_optic_changed(self, *_: object) -> None:
        self._error_cache.clear()
        self.schedule_refresh()

    def _validate(self, optic: Any) -> dict[str, str]:
        errors, cache = {}, {}
        for row in self.setup.rows:
            key = (row.type, repr(row.target), row.minus, row.plus, row.distribution)
            reason = (
                self._error_cache[key]
                if key in self._error_cache
                else tables.row_error(optic, row)
            )
            cache[key] = reason
            if reason:
                errors[row.uid] = reason
        self._error_cache = cache
        return errors

    def _shares(self) -> dict[str, float]:
        return self.service.sensitivity_shares() or {}

    def _shares_stale(self) -> bool:
        check = getattr(self.service, "is_result_stale", None)
        if check is None:
            return False
        return bool(check(self.service.last_sensitivity))

    def _refresh_shares(self) -> None:
        self.model.set_shares(self._shares(), self._shares_stale())

    def refresh(self) -> None:
        """Show the current setup, lens and service state."""
        self._refresh_timer.stop()
        optic = self.connector.get_optic()
        setup = self.setup
        selected = self.table.selected_uids()
        self._errors = self._validate(optic)
        self.model.set_content(
            optic, setup, self._errors, self._shares(), self._shares_stale()
        )
        self._restore_selection(selected)
        self.lblEmpty.setVisible(not setup.rows)
        self.criteria.set_content(setup.criteria, self._nominals())
        wavelengths = [float(w.value) for w in optic.wavelengths.wavelengths]
        self.compensators.set_content(setup, wavelengths)
        self._refresh_run_tab()

    def _restore_selection(self, uids: list[str]) -> None:
        selection = self.table.selectionModel()
        flags = selection.SelectionFlag.Select | selection.SelectionFlag.Rows
        for uid in uids:
            row = self.model.row_of(uid)
            if row is not None:
                selection.select(self.model.index(row, 0), flags)

    def select_row(self, uid: str) -> None:
        """Show and select one tolerance.

        Args:
            uid: Row uid.
        """
        if self._refresh_timer.isActive():
            self.refresh()
        self.tabs.setCurrentIndex(0)
        self.table.select_uid(uid)

    def _on_selection(self, *_: object) -> None:
        chosen = bool(self.table.selected_uids())
        self.btnBulk.setEnabled(chosen)
        self.btnDelete.setEnabled(chosen)

    def _nominals(self) -> dict[str, float]:
        for name in ("last_monte_carlo", "last_sensitivity"):
            result = getattr(self.service, name, None)
            nominal = result.get("nominal") if isinstance(result, dict) else None
            if isinstance(nominal, dict):
                return nominal
        return {}

    def _on_result(self, _: object) -> None:
        self.schedule_refresh()

    def _on_state_changed(self, state: str) -> None:
        if state == "running":
            self.lblError.hide()
        self._refresh_run_tab()

    def _on_failed(self, message: str) -> None:
        self.lblError.setText(message)
        self.lblError.show()

    def _refresh_run_tab(self) -> None:
        setup = self.setup
        enabled = [r for r in setup.rows if r.enabled]
        invalid = sum(r.uid in self._errors for r in enabled)
        valid = len(enabled) - invalid
        criteria = [c for c in setup.criteria if c.enabled]
        compensators = sum(c.enabled for c in setup.compensators)

        self._sync_run_inputs()
        self._refresh_summary(valid, invalid, len(criteria), compensators)
        self._refresh_run_buttons(valid, criteria)
        self.compensators.lblEstimate.setText(self.runtime_estimate())

    def _sync_run_inputs(self) -> None:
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

    def _refresh_run_buttons(self, valid: int, criteria: list) -> None:
        """Enable the run buttons and explain why they are disabled."""
        running = self.service.state == "running"
        # these submit jobs that would queue behind the run
        self.btnTable.setEnabled(not running)
        self.btnDrawing.setEnabled(not running)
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

    def _warn(self, message: str) -> None:
        manager = getattr(self.window(), "toast_manager", None)
        if manager is not None:
            manager.notify(message, "warning")
        else:
            self._on_failed(message)

    # ------------------------------------------------------------------
    # Tolerance edits
    # ------------------------------------------------------------------
    def _row(self, uid: str) -> ToleranceRow | None:
        return next((r for r in self.setup.rows if r.uid == uid), None)

    def _apply_field(
        self, row: ToleranceRow, name: str, value: Any, linked: bool
    ) -> None:
        if name in ("minus", "plus") and linked:
            row.minus, row.plus = -abs(value), abs(value)
        else:
            setattr(row, name, value)
        if name != "enabled" and row.source != "manual":
            row.edited = True

    def edit_row(self, uid: str, name: str, value: Any) -> None:
        """Change one field of a tolerance, mirroring symmetric limits.

        Args:
            uid: Row uid.
            name: ``enabled``, ``minus``, ``plus`` or ``distribution``.
            value: New value in core units.
        """
        row = self._row(uid)
        if row is None:
            return
        linked = self.model.is_linked(row)

        def mutate(setup: ToleranceSetup) -> None:
            for item in setup.rows:
                if item.uid == uid:
                    self._apply_field(item, name, value, linked)

        self.service.edit_setup(mutate, "Edit tolerance")

    def toggle_link(self, uid: str) -> None:
        """Lock or unlock the symmetry of a row.

        Args:
            uid: Row uid.
        """
        row = self._row(uid)
        if row is None:
            return
        if self.model.is_linked(row):
            self.model.unlocked.add(uid)
            self.schedule_refresh()
            return
        self.model.unlocked.discard(uid)
        limit = abs(row.plus) or abs(row.minus)
        if row.minus == -limit and row.plus == limit:
            self.schedule_refresh()
        else:
            self.edit_row_limits(uid, -limit, limit)

    def edit_row_limits(self, uid: str, minus: float, plus: float) -> None:
        """Set both limits of a tolerance.

        Args:
            uid: Row uid.
            minus: Lower limit in core units.
            plus: Upper limit in core units.
        """

        def mutate(setup: ToleranceSetup) -> None:
            for item in setup.rows:
                if item.uid == uid:
                    item.minus, item.plus = minus, plus
                    item.edited = item.edited or item.source != "manual"

        self.service.edit_setup(mutate, "Edit tolerance")

    def set_display_unit(self, family: str, key: str) -> None:
        """Choose the unit a column family is shown in.

        Args:
            family: Column family.
            key: Unit key.
        """
        self.service.edit_setup(
            lambda setup: setup.display_units.__setitem__(family, key),
            "Change display unit",
        )

    def add_tolerance(self, tolerance_type: str) -> None:
        """Ask for a target and limit and add the tolerance.

        Args:
            tolerance_type: A tolerance registry key.
        """
        dialog = AddToleranceDialog(
            self.connector.get_optic(),
            tolerance_type,
            self.setup.display_units,
            self,
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        rows = dialog.rows()
        if rows:
            self.service.edit_setup(
                lambda setup: setup.rows.extend(rows), "Add tolerance"
            )

    def delete_selected(self) -> None:
        """Remove the selected tolerances."""
        uids = set(self.table.selected_uids())
        if not uids:
            return

        def mutate(setup: ToleranceSetup) -> None:
            setup.rows = [r for r in setup.rows if r.uid not in uids]

        self.service.edit_setup(mutate, "Delete tolerances")

    def bulk_edit(self) -> None:
        """Edit enabled state, limits or distribution of the selected rows."""
        uids = self.table.selected_uids()
        rows = [row for uid in uids if (row := self._row(uid)) is not None]
        if not rows:
            return
        units = {self.model.unit_and_context(r)[:2] for r in rows}
        label = unit_for(*next(iter(units))).label if len(units) == 1 else None
        dialog = BulkEditDialog(len(rows), label, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.apply_bulk(uids, dialog.changes())

    def apply_bulk(self, uids: list[str], changes: dict) -> None:
        """Apply the same changes to several rows as one undo step.

        Args:
            uids: Row uids.
            changes: ``enabled``, ``distribution``, ``minus``, ``plus``; limits
                in each row's display unit.
        """
        if not changes:
            return
        per_row = {}
        for uid in uids:
            row = self._row(uid)
            if row is None:
                continue
            per_row[uid] = self._bulk_row_values(row, changes)

        def mutate(setup: ToleranceSetup) -> None:
            for item in setup.rows:
                values, linked = per_row.get(item.uid, ({}, False))
                for name, value in values.items():
                    self._apply_field(item, name, value, linked)

        self.service.edit_setup(mutate, "Edit tolerances")

    def _bulk_row_values(self, row, changes: dict) -> tuple[dict, bool]:
        """Convert ``changes`` for one row; return its values and link flag."""
        family, key, nominal = self.model.unit_and_context(row)
        values = dict(changes)
        for name in ("minus", "plus"):
            if name in values:
                values[name] = to_core(changes[name], family, key, nominal)
        linked = self.model.is_linked(row)
        if "minus" in values and "plus" in values:
            linked = False  # both typed: take them as they are
        return values, linked

    def _show_row_menu(self, position) -> None:
        if not self.table.selected_uids():
            return
        menu = QMenu(self)
        menu.addAction("Edit selected…", self.bulk_edit)
        uids = self.table.selected_uids()
        menu.addAction("Enable", lambda: self.apply_bulk(uids, {"enabled": True}))
        menu.addAction("Disable", lambda: self.apply_bulk(uids, {"enabled": False}))
        menu.addAction("Delete", self.delete_selected)
        menu.exec(self.table.viewport().mapToGlobal(position))

    # ------------------------------------------------------------------
    # Bulk sources
    # ------------------------------------------------------------------
    def _busy(self) -> bool:
        """Warn and return True while a run occupies the job lane."""
        busy = self.service.state == "running"
        if busy:
            self._warn("Wait for the run to finish, or stop it.")
        return busy

    def open_apply_table_dialog(self) -> None:
        """Pick a grade table and ask the engine to expand it."""
        if self._busy():
            return
        dialog = ApplyTableDialog(self.settings, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        table = dialog.selected_table()
        if table is not None:
            self.apply_table(table)

    def apply_table(self, table: tables.GradeTable) -> None:
        """Expand a grade table on the lens; the preview follows.

        Args:
            table: The table.
        """
        if self._busy():
            return
        core, percents = tables.prepare_table(table.values)
        hints = {}
        for name, entry in table.values.items():
            if isinstance(entry, dict) and entry.get("display_unit"):
                hints[family_of(name)] = entry["display_unit"]
        self._pending_percents[table.name] = (percents, hints)
        self.tabs.setCurrentIndex(0)
        self.service.expand_table(core, table.name)

    def _on_table_expanded(self, rows: list[ToleranceRow], name: str) -> None:
        percents, hints = self._pending_percents.pop(name, ({}, {}))
        rows = [
            replace(r, source="table", source_name=name, edited=False) for r in rows
        ]
        rows, skipped = tables.scale_percent_rows(
            rows, self.connector.get_optic(), percents
        )
        # Open the dialog outside the service's signal emission.
        QTimer.singleShot(
            0, lambda: self.show_merge(rows, "table", name, skipped, hints)
        )

    def import_drawings(self) -> None:
        """Pick ISO 10110 drawing files and ask the engine to read them."""
        if self._busy():
            return
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Import ISO 10110 drawings",
            "",
            "Drawing specifications (*.yaml *.yml *.json)",
        )
        if paths:
            self.service.import_drawings(paths)

    def _on_drawing_imported(
        self, rows: list[ToleranceRow], skipped: list[str]
    ) -> None:
        rows = [replace(r, source="drawing", edited=False) for r in rows]
        names = list(dict.fromkeys(r.source_name for r in rows))

        def show() -> None:
            # One preview per drawing, so "remove missing" stays per drawing.
            for index, name in enumerate(names or [""]):
                self.show_merge(
                    [r for r in rows if r.source_name == name],
                    "drawing",
                    name,
                    skipped if index == 0 else [],
                )

        QTimer.singleShot(0, show)

    def _on_inverse_ready(self, data: Any) -> None:
        # Open the dialog outside the service's signal emission.
        QTimer.singleShot(0, lambda: self.show_inverse(data))

    def show_inverse(self, data: Any) -> bool:
        """Review the limits of an inverse run and apply them.

        Args:
            data: The ``InverseData`` of the run.

        Returns:
            Whether the setup was changed.
        """
        rows, notes = [], []
        if self.service.is_result_stale(data):
            notes.append("The lens or setup changed since this run.")
        for row in self.setup.rows:
            limits = data.limits.get(row.uid)
            if limits is None:
                continue
            label = (
                f"{tables.TYPE_LABELS.get(row.type, row.type)} "
                f"{tables.target_label(row.target)}"
            )
            if not (isfinite(limits["minus"]) and isfinite(limits["plus"])):
                notes.append(f"{label}: no limit found")
                continue
            capped = [
                side for side in ("minus", "plus") if limits.get(f"capped_{side}")
            ]
            if capped:
                notes.append(
                    f"{label}: {' and '.join(capped)} side capped at the search "
                    "limit (the budget was not reached)"
                )
            rows.append(
                replace(
                    row,
                    target=dict(row.target),
                    minus=limits["minus"],
                    plus=limits["plus"],
                    source="inverse",
                    source_name="Inverse limits",
                    edited=False,
                )
            )
        if not rows:
            self._warn("The inverse run returned no limits for this setup.")
            return False
        return self.show_merge(
            rows, "inverse", "Inverse limits", notes, notes_title="Notes"
        )

    def _on_progress(self, details: dict) -> None:
        if details.get("kind") != "inverse" or details.get("completed") is None:
            return
        self.lblReason.setText(
            f"Searching limits: {details['completed']} of {details['total']} "
            "tolerance sides"
        )

    def show_merge(
        self,
        rows: list[ToleranceRow],
        source: str,
        source_name: str,
        skipped: list[str] | None = None,
        unit_hints: dict[str, str] | None = None,
        notes_title: str = "Skipped",
    ) -> bool:
        """Preview a bulk set and apply it as one undo step if confirmed.

        Args:
            rows: Incoming rows.
            source: Source kind.
            source_name: Table or drawing name.
            skipped: Entries the source could not provide.
            unit_hints: Display units to adopt for families not yet set.
            notes_title: Heading of the ``skipped`` list.

        Returns:
            Whether the setup was changed.
        """
        dialog = MergeDialog(
            self.setup.rows,
            rows,
            source,
            source_name,
            self.setup.display_units,
            skipped,
            self,
            notes_title=notes_title,
        )
        if dialog.exec() != QDialog.DialogCode.Accepted or not dialog.has_changes:
            return False

        def mutate(setup: ToleranceSetup) -> None:
            tables.apply_merge(
                setup,
                dialog.entries,
                source,
                source_name,
                dialog.remove_missing,
            )
            for family, key in (unit_hints or {}).items():
                setup.display_units.setdefault(family, key)

        self.service.edit_setup(mutate, f"Apply {source_name or source}")
        return True

    # ------------------------------------------------------------------
    # Criteria
    # ------------------------------------------------------------------
    def _append_criteria(self, criteria: list[Criterion], label: str) -> None:
        def key(c: Criterion) -> tuple:
            return c.operand_type, repr(sorted(c.input_data.items()))

        present = {key(c) for c in self.setup.criteria}
        new = [c for c in criteria if key(c) not in present]
        if new:
            self.service.edit_setup(lambda s: s.criteria.extend(new), label)

    def add_preset(self, preset: str) -> None:
        """Add the criteria of a preset.

        Args:
            preset: A ``PRESETS`` key.
        """
        optic = self.connector.get_optic()
        operand = PRESETS[preset][1]
        if preset == "efl":
            self._append_criteria(
                [Criterion(new_uid(), operand, {}, "EFL")], "Add criterion"
            )
            return
        criteria = []
        image = optic.surfaces.num_surfaces - 1
        for number, (hx, hy) in enumerate(optic.fields.get_field_coords(), start=1):
            data = {
                "Hx": float(be.to_numpy(hx)),
                "Hy": float(be.to_numpy(hy)),
                "num_rays": 6,
                "wavelength": "primary",
            }
            if preset == "spot":
                data = {"surface_number": image, **data}
                data["distribution"] = "hexapolar"
                label = f"RMS spot F{number}"
            else:
                label = f"RMS wavefront F{number}"
            criteria.append(Criterion(new_uid(), operand, data, label))
        self._append_criteria(criteria, "Add criteria")

    def add_operand(self) -> None:
        """Pick any optimization operand as a criterion."""
        dialog = AddOperandDialog(self.connector, parent=self)
        dialog.setObjectName("TolDialog")
        dialog.setWindowTitle("Add criterion")
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        data = dialog.get_operand_dict()
        if not data["type"]:
            return
        criterion = Criterion(
            new_uid(), data["type"], dict(data["input_data"]), data["type"]
        )
        self._append_criteria([criterion], "Add criterion")

    def edit_criterion(self, uid: str, name: str, value: Any) -> None:
        """Change one attribute of a criterion.

        Args:
            uid: Criterion uid.
            name: Attribute name.
            value: New value.
        """

        def mutate(setup: ToleranceSetup) -> None:
            for item in setup.criteria:
                if item.uid == uid:
                    setattr(item, name, value)

        self.service.edit_setup(mutate, "Edit criterion")

    def remove_criteria(self) -> None:
        """Remove the selected criteria."""
        uids = set(self.criteria.selected_uids())
        if not uids:
            return

        def mutate(setup: ToleranceSetup) -> None:
            setup.criteria = [c for c in setup.criteria if c.uid not in uids]

        self.service.edit_setup(mutate, "Remove criteria")

    # ------------------------------------------------------------------
    # Compensators and run settings
    # ------------------------------------------------------------------
    def set_setting(self, name: str, value: Any) -> None:
        """Change a scalar attribute of the setup.

        Args:
            name: Attribute name.
            value: New value.
        """
        self.service.edit_setup(
            lambda setup: setattr(setup, name, value), "Edit compensation"
        )

    def set_compensator_enabled(self, uid: str, enabled: bool) -> None:
        """Enable or disable an optimizer compensator.

        Args:
            uid: Compensator uid.
            enabled: New state.
        """

        def mutate(setup: ToleranceSetup) -> None:
            for item in setup.compensators:
                if item.uid == uid:
                    item.enabled = enabled

        self.service.edit_setup(mutate, "Edit compensator")

    def compensator_from(self, variable: dict, uid: str | None = None) -> Compensator:
        """Build a compensator from an optimization variable definition.

        Args:
            variable: As returned by the variable dialog.
            uid: Uid to keep when editing.
        """
        kwargs = {
            k: v
            for k, v in variable.items()
            if k not in ("type", "min_val", "max_val") and v is not None
        }
        if kwargs.get("wavelength") == "primary":
            kwargs["wavelength"] = float(self.connector.get_optic().primary_wavelength)
        return Compensator(
            uid or new_uid(),
            variable["type"],
            kwargs,
            variable.get("min_val"),
            variable.get("max_val"),
        )

    def add_compensator(self) -> None:
        """Pick a variable to optimize on every trial."""
        dialog = AddVariableDialog(
            self.connector, suggested_type="thickness", parent=self
        )
        dialog.setObjectName("TolDialog")
        dialog.setWindowTitle("Add compensator")
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        compensator = self.compensator_from(dialog.get_variable_dict())
        self.service.edit_setup(
            lambda s: s.compensators.append(compensator), "Add compensator"
        )

    def edit_compensator(self, uid: str) -> None:
        """Edit an optimizer compensator.

        Args:
            uid: Compensator uid.
        """
        old = next((c for c in self.setup.compensators if c.uid == uid), None)
        if old is None:
            return
        initial = {
            "type": old.variable_type,
            "min_val": old.min_val,
            "max_val": old.max_val,
            **old.kwargs,
        }
        dialog = AddVariableDialog(self.connector, initial_vd=initial, parent=self)
        dialog.setObjectName("TolDialog")
        dialog.setWindowTitle("Edit compensator")
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        new = self.compensator_from(dialog.get_variable_dict(), uid)
        new.enabled = old.enabled

        def mutate(setup: ToleranceSetup) -> None:
            setup.compensators = [
                new if c.uid == uid else c for c in setup.compensators
            ]

        self.service.edit_setup(mutate, "Edit compensator")

    def remove_compensators(self, uids: list[str]) -> None:
        """Remove optimizer compensators.

        Args:
            uids: Compensator uids.
        """
        if not uids:
            return

        def mutate(setup: ToleranceSetup) -> None:
            setup.compensators = [c for c in setup.compensators if c.uid not in uids]

        self.service.edit_setup(mutate, "Remove compensators")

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
            self._warn("The seed must be a non-negative whole number.")
            seed = self.setup.mc.seed
            self.txtSeed.setText("" if seed is None else str(seed))

    def pin_seed(self) -> None:
        """Reuse the seed of the last Monte Carlo run."""
        if self.service.last_seed is not None:
            self.set_mc(seed=self.service.last_seed)
