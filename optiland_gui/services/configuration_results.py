"""Keeps the results of all configurations up to date in the background."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import QObject, QTimer, Signal, Slot

from .job_records import OpticSnapshot

if TYPE_CHECKING:
    from optiland_gui.optiland_connector import OptilandConnector

    from .job_records import JobRequest, JobResult

logger = logging.getLogger(__name__)

TARGET = "configurations"
DEBOUNCE_MS = 150
_HANDLER = "optiland_gui.services.configuration_tasks:evaluate"


class ConfigurationEvaluator(QObject):
    """Computes focal length, spot size and merit of every configuration.

    It works only while the table is shown and no optimization runs. A newer
    edit replaces a calculation that has not finished. Results that no longer
    belong to the lens stay available and are marked as stale, so the table
    never goes blank. Switching between configurations changes none of them.

    Args:
        connector: The connector of the application.
        debounce_ms: Delay between the last edit and the calculation.

    Signals:
        changed: Results arrived, or became stale.
    """

    changed = Signal()

    def __init__(
        self, connector: OptilandConnector, *, debounce_ms: int = DEBOUNCE_MS
    ) -> None:
        super().__init__(connector)
        self._connector = connector
        self._service = connector.configurations
        self._jobs = connector.calculation_jobs
        self._results: dict[str, dict[str, dict]] = {}
        self._current: set[str] = set()
        self._token: Any = None
        self._error = ""
        self._active = False
        self._request: JobRequest | None = None
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(debounce_ms)
        self._timer.timeout.connect(self._submit)
        self._jobs.progress.connect(self._on_progress)
        self._jobs.finished.connect(self._on_finished)
        for signal in (
            connector.document_state.committed,
            self._service.changed,
            self._service.blockerChanged,
        ):
            signal.connect(self._check)

    def result(self, configuration_id: str, name: str) -> dict | None:
        """Return a result as ``{"value": ...}`` or ``{"error": reason}``.

        Args:
            configuration_id: The configuration.
            name: See :func:`~.configuration_tasks.evaluate`.

        Returns:
            The last known result, None if there has been none.
        """
        known = self._results.get(configuration_id, {}).get(name)
        if known is None and self._error:
            return {"error": self._error}
        return known

    def is_stale(self, configuration_id: str) -> bool:
        """Whether the results belong to the configuration before an edit."""
        return configuration_id not in self._current

    def set_active(self, active: bool) -> None:
        """Compute only while the table is visible."""
        self._active = active
        if active:
            self._check()
        else:
            self._timer.stop()

    @Slot()
    def _check(self, *_: object) -> None:
        """Plan a calculation if an edit has changed the lens or the table."""
        token = self._connector.document_state.edit_token
        if (self._token, token) == self._service.last_switch:
            self._token = token
        elif token != self._token:
            self._token = token
            if self._request is not None:
                self._request = None
                self._jobs.cancel_target(TARGET)
            if self._current:
                self._current.clear()
                self.changed.emit()
        table = self._service.configurations
        if table.is_single:
            self._results.clear()
            return
        missing = {c.id for c in table.configurations} - self._current
        if missing and self._active and self._request is None:
            self._timer.start()

    @Slot()
    def _submit(self) -> None:
        optimization = self._connector.optimization_service
        if optimization.is_running or self._service.configurations.is_single:
            return
        parameters = {
            "configurations": self._service.configurations.to_dict(),
            "operands": optimization.get_operands(),
            "operand_metadata": optimization.OPERAND_METADATA,
        }
        try:
            self._request = self._jobs.submit(
                TARGET,
                _HANDLER,
                OpticSnapshot.capture(self._connector.get_optic()),
                parameters,
                replace=True,
                # A switch is a change of the document, but of no result.
                cancel_on_document_change=False,
                priority="low",
            )
        except (RuntimeError, ValueError, TypeError, AttributeError) as error:
            self._fail(str(error))

    def _is_ours(self, request: JobRequest) -> bool:
        return self._request is not None and request.job_id == self._request.job_id

    @Slot(object, dict)
    def _on_progress(self, request: JobRequest, message: dict) -> None:
        details = message.get("details") or {}
        if self._is_ours(request) and "configuration" in details:
            self._install({details["configuration"]: details["results"]})

    @Slot(object)
    def _on_finished(self, result: JobResult) -> None:
        if not self._is_ours(result.request):
            return
        self._request = None
        if result.status == "failed":
            self._fail(result.error)
        elif result.status == "cancelled":
            self._check()
        else:
            self._install(result.data)

    def _install(self, results: dict[str, dict[str, dict]]) -> None:
        self._error = ""
        self._results.update(results)
        self._current.update(results)
        self.changed.emit()

    def _fail(self, error: str) -> None:
        logger.warning("The configurations could not be evaluated: %s", error)
        lines = error.strip().splitlines()
        self._error = lines[-1] if lines else "The calculation stopped."
        self._results.clear()
        self.changed.emit()
