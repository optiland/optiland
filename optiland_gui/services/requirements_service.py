"""The lens spec of the document and its verdict, computed in the background."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import QObject, QTimer, Signal, Slot

from optiland.design import LensSpec
from optiland_gui.services.job_records import OpticSnapshot

if TYPE_CHECKING:
    from optiland_gui.optiland_connector import OptilandConnector
    from optiland_gui.services.job_records import JobRequest, JobResult

logger = logging.getLogger(__name__)

TARGET = "requirements"
DEBOUNCE_MS = 500
_HANDLERS = "optiland_gui.services.requirements_jobs"


class RequirementsService(QObject):
    """Owns the spec of the document and keeps its report up to date.

    The spec is a section of the GUI state: it is saved with the lens, replaced
    when another lens is opened, and every edit is one undo step. The report is
    computed by the calculation process after a short delay, and only while the
    panel is shown and no optimization runs. Without a spec, the service reads
    the focal length, F-number and field that a new spec would start from.

    Signals:
        specChanged: The spec was edited, undone, loaded or cleared.
        reportChanged: A new report or new starting goals are available.
        stateChanged: :attr:`state` has a new value.
    """

    name = "requirements"
    schema = 1

    specChanged = Signal()
    reportChanged = Signal()
    stateChanged = Signal(str)

    def __init__(
        self,
        connector: OptilandConnector,
        parent: QObject | None = None,
        *,
        debounce_ms: int = DEBOUNCE_MS,
    ) -> None:
        """Connect to the document, the job queue and the optimizer.

        Args:
            connector: Application connector owning them.
            parent: Optional Qt parent object.
            debounce_ms: Delay between the last edit and the calculation.
        """
        super().__init__(parent)
        self._connector = connector
        self._jobs = connector.calculation_jobs
        self._spec: LensSpec | None = None
        self._report: dict[str, Any] | None = None
        self._goals: dict[str, float | None] | None = None
        self._error = ""
        self._state = "ready"
        self._request: JobRequest | None = None
        self._active = False
        self._dirty = True

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(int(debounce_ms))
        self._timer.timeout.connect(self._submit)

        self._jobs.finished.connect(self._on_finished)
        connector.document_state.committed.connect(self._on_document_committed)
        optimizer = connector.optimization_service
        for signal in (optimizer.stateChanged, optimizer.completed, optimizer.failed):
            signal.connect(self._on_optimizer_changed)
        connector.gui_state.register(self)

    # -- what the panel shows --------------------------------------------

    @property
    def spec(self) -> LensSpec | None:
        """The spec. Replace it with :meth:`edit`; do not change it in place."""
        return self._spec

    @property
    def report(self) -> dict[str, Any] | None:
        """The last report, which may be older than the lens or the spec."""
        return self._report

    @property
    def goals(self) -> dict[str, float | None] | None:
        """Focal length, F-number and field of the lens, to start a spec from."""
        return self._goals

    @property
    def state(self) -> str:
        """``"ready"``, ``"updating"``, ``"paused"`` or ``"failed"``."""
        return self._state

    @property
    def error(self) -> str:
        """Why the last calculation failed, or ``""``."""
        return self._error

    @property
    def is_report_current(self) -> bool:
        """True if the report belongs to the current lens and spec."""
        return self._report is not None and self._state == "ready" and not self._dirty

    @property
    def is_active(self) -> bool:
        """Whether the panel is in view, so that results are wanted."""
        return self._active

    # -- edits and files ---------------------------------------------------

    def edit(self, spec: LensSpec | None, label: str) -> None:
        """Replace the spec as one undo step.

        Args:
            spec: The new spec, or None to remove it.
            label: What the edit does.
        """
        with self._connector.gui_state_edit(label):
            self._replace(spec)

    def open_file(self, path: str) -> None:
        """Load a spec from a JSON file as one undo step.

        Raises:
            OSError: If the file cannot be read.
            ValueError: If it does not hold a spec.
        """
        self.edit(LensSpec.load(path), "Open requirements")

    def save_file(self, path: str) -> None:
        """Save the spec to a JSON file.

        Raises:
            OSError: If the file cannot be written.
        """
        if self._spec is not None:
            self._spec.save(path)

    # -- GUI state section ---------------------------------------------------

    def capture(self) -> dict[str, Any]:
        """Return the spec as JSON data. It is nested, as it has its own schema."""
        return {"spec": None if self._spec is None else self._spec.to_dict()}

    def restore(self, data: dict[str, Any] | None) -> None:
        """Replace the spec with a captured one, or clear it.

        Raises:
            ValueError: If the data does not hold a spec this version can read.
        """
        stored = None if data is None else data.get("spec")
        self._replace(None if stored is None else LensSpec.from_dict(stored))

    def remap_surfaces(self, mapping: dict[int, int | None]) -> list[str]:
        """Return nothing: a spec does not refer to surfaces."""
        return []

    # -- scheduling ------------------------------------------------------------

    def set_active(self, active: bool) -> None:
        """Calculate only while the panel is shown.

        Args:
            active: Whether the panel is visible.
        """
        self._active = active
        if not active:
            self._timer.stop()
        if active and self._dirty and self._request is None:
            self._schedule()

    @Slot()
    def refresh(self) -> None:
        """Calculate again without delay."""
        self._schedule(delay=False)

    def _replace(self, spec: LensSpec | None) -> None:
        if spec == self._spec:
            return
        self._spec = spec
        if spec is None:
            self._report = None
        self._schedule()
        self.specChanged.emit()

    @Slot(object)
    def _on_document_committed(self, change: Any) -> None:
        if change.affects_optics:
            self._schedule()

    @Slot()
    def _on_optimizer_changed(self, *_: object) -> None:
        if self._connector.is_optimization_running():
            if self._request is not None or self._timer.isActive():
                self._schedule()
        elif self._dirty:
            self._schedule()

    def _schedule(self, delay: bool = True) -> None:
        """Drop the running calculation and plan one for the current inputs."""
        self._dirty = True
        self._forget_goals()
        self._timer.stop()
        if self._request is not None:
            # Cleared first: cancelling reports back before it returns.
            self._request = None
            self._jobs.cancel_target(TARGET)
        if self._connector.is_optimization_running():
            self._set_state("paused")
            return
        self._set_state("updating")
        if not self._active:
            return
        if delay:
            self._timer.start()
        else:
            self._submit()

    def _forget_goals(self) -> None:
        """Drop the goals: they belong to the lens before the last change."""
        if self._goals is not None:
            self._goals = None
            self.reportChanged.emit()

    @Slot()
    def _submit(self) -> None:
        if self._spec is None:
            handler, parameters = f"{_HANDLERS}:measure_goals", {}
        else:
            handler = f"{_HANDLERS}:evaluate_requirements"
            parameters = {"spec": self._spec.to_dict()}
        try:
            self._request = self._jobs.submit(
                TARGET,
                handler,
                OpticSnapshot.capture(self._connector.get_optic()),
                parameters,
                replace=True,
                cancel_on_document_change=True,
                priority="low",
            )
        except (RuntimeError, ValueError, TypeError, AttributeError) as error:
            self._fail(str(error))
            return
        self._dirty = False

    @Slot(object)
    def _on_finished(self, result: JobResult) -> None:
        request = self._request
        if request is None or result.request.job_id != request.job_id:
            return
        self._request = None
        if result.status == "failed":
            self._fail(result.error)
        elif result.status == "cancelled" or not self._jobs.is_current(request):
            self._schedule()
        else:
            if request.handler.endswith(":measure_goals"):
                self._goals = result.data
            else:
                self._report = result.data
            self._error = ""
            self._set_state("ready")
            self.reportChanged.emit()

    def _fail(self, error: str) -> None:
        logger.warning("The requirements could not be checked: %s", error)
        lines = error.strip().splitlines()
        self._error = lines[-1] if lines else "The calculation stopped."
        self._dirty = True
        self._set_state("failed")

    def _set_state(self, state: str) -> None:
        if state != self._state:
            self._state = state
            self.stateChanged.emit(state)
