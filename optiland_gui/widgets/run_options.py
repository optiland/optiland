"""Run options and live merits for a lens with several configurations."""

from __future__ import annotations

import html
import math
from typing import TYPE_CHECKING

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QComboBox, QFormLayout, QLabel, QSizePolicy, QWidget

from optiland_gui.services._configuration_problem import RunScope

if TYPE_CHECKING:
    from collections.abc import Mapping

    from PySide6.QtGui import QAction

    from optiland_gui.configurations.service import ConfigurationService
    from optiland_gui.optiland_connector import OptilandConnector
    from optiland_gui.services.optimization_service import OptimizationService

_MUTED = "OptMonitorMuted"


class RunOptions(QWidget):
    """Chooses which configurations and values an optimization run covers.

    It is hidden, and leaves the run action alone, while the lens has only one
    configuration.

    Args:
        connector: The connector of the application.
        run_action: Disabled with a reason while a run cannot start.
    """

    def __init__(self, connector: OptilandConnector, run_action: QAction) -> None:
        super().__init__()
        self.setObjectName("OptRunOptions")
        self._service = service = connector.configurations
        self._optimization = optimization = connector.optimization_service
        self._run_action = run_action
        self._run_tooltip = run_action.toolTip()
        self._obstacle = ""

        self.cmbMembers = _choice("Optimize", "All configurations", "")
        self.cmbValues = _choice("Move", "Shared and own values", "Own values only")
        self.lblNote = QLabel()
        self.lblNote.setObjectName(_MUTED)
        self.lblNote.setWordWrap(True)
        form = QFormLayout(self)
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(4)
        form.addRow("Optimize", self.cmbMembers)
        form.addRow("Move", self.cmbValues)
        form.addRow(self.lblNote)

        self.cmbMembers.currentIndexChanged.connect(self._choose)
        self.cmbValues.currentIndexChanged.connect(self._choose)
        # One refresh after all listeners of a change: an undo step restores the
        # variables and the table one after the other, and the panel enables the
        # run action when a run ends.
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.refresh)
        for signal in (
            service.changed,
            service.blockerChanged,
            optimization.definitionsRestored,
            connector.document_state.committed,
        ):
            signal.connect(lambda *_: self._timer.start())
        self.refresh()

    def _choose(self) -> None:
        self._service.scope.options = RunScope(
            active_only=self.cmbMembers.currentIndex() == 1,
            own_only=self.cmbValues.currentIndex() == 1,
        )
        self.refresh()

    def refresh(self) -> None:
        """Show the options that apply to the present lens."""
        table = self._service.configurations
        self.setVisible(not table.is_single)
        self.cmbMembers.setItemText(1, f"Only {table.active.name}")
        busy = self._optimization.is_running
        self.cmbMembers.setEnabled(not busy)
        self.cmbValues.setEnabled(not busy)
        if busy:
            return
        obstacle = self._service.scope.obstacle()
        note = obstacle or self._side_effect(len(table.configurations) - 1)
        self.lblNote.setText(note)
        self.lblNote.setVisible(bool(note))
        if obstacle or self._obstacle:
            self._run_action.setEnabled(not obstacle)
            self._run_action.setToolTip(obstacle or self._run_tooltip)
        self._obstacle = obstacle

    def _side_effect(self, others: int) -> str:
        """Warn when a run for one configuration also changes the others."""
        scope = self._service.scope
        if not others or not scope.options.active_only or scope.options.own_only:
            return ""
        planned = scope.planned_variables(self._optimization.get_variables())
        if all(entry["configuration"] is not None for entry in planned):
            return ""
        noun = "configuration" if others == 1 else f"{others} configurations"
        return f"Shared values also change the other {noun}."


class ConfigurationMerits(QLabel):
    """Shows the merit of each configuration while the optimizer runs.

    The largest one stands out, because it limits the design.

    Args:
        service: Owns the names of the configurations.
        optimization: Runs the optimizer.
    """

    def __init__(
        self, service: ConfigurationService, optimization: OptimizationService
    ) -> None:
        super().__init__()
        self.setObjectName(_MUTED)
        self.setWordWrap(True)
        self.setTextFormat(Qt.TextFormat.RichText)
        self.setToolTip("Merit of each configuration")
        self._service = service
        self.show_merits({})
        optimization.stateChanged.connect(self._on_state)
        optimization.progressChanged.connect(self._on_message)
        optimization.outcomeChanged.connect(self._on_message)

    def _on_state(self, state: str) -> None:
        if state == "queued":
            self.show_merits({})

    def _on_message(self, message: dict) -> None:
        merits = message.get("configuration_merits")
        if merits:
            self.show_merits(merits)

    def show_merits(self, merits: Mapping[str, float | None]) -> None:
        """Show merits by configuration id; None stands for a failed one."""
        names = {c.id: c.name for c in self._service.configurations.configurations}
        known = {i: merit for i, merit in merits.items() if i in names}
        worst = max(
            known, key=lambda i: math.inf if known[i] is None else known[i], default=""
        )
        parts = []
        for member, merit in known.items():
            value = "no result" if merit is None else f"{merit:.4g}"
            text = f"{html.escape(names[member])}&nbsp;{value}"
            parts.append(f"<b>{text}</b>" if member == worst else text)
        self.setText(" &nbsp;·&nbsp; ".join(parts))
        self.setVisible(bool(parts))


def _choice(name: str, *texts: str) -> QComboBox:
    box = QComboBox()
    box.addItems(texts)
    box.setAccessibleName(name)
    # A long name of a configuration must not widen the dock.
    box.setSizeAdjustPolicy(
        QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
    )
    box.setMinimumContentsLength(12)
    box.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
    return box
