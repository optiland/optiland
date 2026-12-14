"""Stand-in for ``TolerancingService`` with the same public interface."""

from __future__ import annotations

from PySide6.QtCore import QObject, Signal

from optiland_gui.services.tolerancing_model import ToleranceSetup


class TolerancingService(QObject):
    """Holds a setup, records calls and lets tests emit the signals."""

    setupChanged = Signal()
    stateChanged = Signal(str)
    progress = Signal(dict)
    sensitivityReady = Signal(object)
    mcRowsAppended = Signal(object)
    mcFinished = Signal(object)
    inverseReady = Signal(object)
    staleChanged = Signal(bool)
    failed = Signal(str)
    tableExpanded = Signal(object, str)
    drawingImported = Signal(object, object)
    reproduced = Signal(object)
    criterionSelected = Signal(str)
    rowSelectionRequested = Signal(str)
    exportRequested = Signal()

    def __init__(self, connector=None, lane=None, parent=None) -> None:
        super().__init__(parent)
        self.connector = connector
        self.setup = ToleranceSetup()
        self.state = "idle"
        self.is_stale = False
        self.selected_criterion = None
        self.last_sensitivity = None
        self.last_monte_carlo = None
        self.last_inverse = None
        self.sensitivity_seconds_per_trial = None
        self.last_seed = None
        self.shares: dict[str, float] = {}
        self.labels: list[str] = []
        self.calls: list[tuple] = []

    def edit_setup(self, mutator, label: str) -> None:
        mutator(self.setup)
        self.labels.append(label)
        self.setupChanged.emit()

    def is_result_stale(self, data) -> bool:
        return False

    def run_sensitivity(self) -> None:
        self.calls.append(("sensitivity",))

    def run_monte_carlo(self) -> None:
        self.calls.append(("monte_carlo",))

    def run_inverse(self) -> None:
        self.calls.append(("inverse",))

    def stop(self) -> None:
        self.calls.append(("stop",))

    def expand_table(self, table: dict, name: str) -> None:
        self.calls.append(("expand_table", table, name))

    def import_drawings(self, paths: list[str]) -> None:
        self.calls.append(("import_drawings", paths))

    def sensitivity_shares(self, criterion_uid: str | None = None) -> dict:
        return dict(self.shares)

    def request_export(self) -> None:
        self.exportRequested.emit()
