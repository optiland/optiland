"""Shared background health-check service for the status bar and Dash."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from PySide6.QtCore import QObject, QTimer, Signal, Slot

from optiland_gui.services.job_records import OpticSnapshot

if TYPE_CHECKING:
    from optiland_gui.optiland_connector import OptilandConnector
    from optiland_gui.services.job_records import DocumentToken, JobRequest, JobResult

logger = logging.getLogger(__name__)

TARGET = "health"
HANDLER = "optiland_gui.services._dash_health:prepare_health"
DEBOUNCE_MS = 500


class HealthService(QObject):
    """Run design-sanity health checks in the calculation lane and share results.

    The service debounces optical document changes by :data:`DEBOUNCE_MS`
    milliseconds, cancels superseded jobs, and skips execution while an
    optimization is running so it never contends with active optimization.
    Computed check lists are cached and broadcast to both the status-bar
    :class:`~optiland_gui.widgets.health_indicator.HealthIndicator` and
    :class:`~optiland_gui.dash_panel.DashPanel`.

    Signals:
        updated: Emitted with the latest ``list[dict]`` of health checks.
        computing: Emitted with ``True`` while a background health job is active.
    """

    updated = Signal(list)
    computing = Signal(bool)

    def __init__(
        self,
        connector: OptilandConnector,
        parent: QObject | None = None,
        *,
        debounce_ms: int = DEBOUNCE_MS,
    ) -> None:
        """Initialize the shared health service.

        Args:
            connector: Application connector owning the document and job queue.
            parent: Optional Qt parent object.
            debounce_ms: Coalescing delay in milliseconds after document edits.
        """
        super().__init__(parent)
        self._connector = connector
        self._jobs = connector.calculation_jobs
        self._checks: list[dict] = []
        self._request: JobRequest | None = None
        self._computing = False
        self._dirty = False
        self._optimization_running = self._is_connector_optimizing()
        self._cached_token: DocumentToken | None = None

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(int(debounce_ms))
        self._timer.timeout.connect(self._submit)

        self._jobs.finished.connect(self._on_finished)
        connector.document_state.committed.connect(self._on_document_committed)
        connector.opticLoaded.connect(self._on_optic_loaded)

        opt_service = getattr(connector, "optimization_service", None)
        if opt_service is not None:
            if hasattr(opt_service, "stateChanged"):
                opt_service.stateChanged.connect(self._on_optimization_state_changed)
            if hasattr(opt_service, "completed"):
                opt_service.completed.connect(self._on_optimization_settled)
            if hasattr(opt_service, "failed"):
                opt_service.failed.connect(self._on_optimization_settled)

    @property
    def checks(self) -> list[dict]:
        """Return the most recently computed health checks."""
        return list(self._checks)

    @property
    def is_computing(self) -> bool:
        """Return ``True`` when a health-check job is currently running."""
        return self._computing

    @property
    def optimization_running(self) -> bool:
        """Return ``True`` when optimization is suppressing health checks."""
        return self._optimization_running

    @property
    def cached_token(self) -> DocumentToken | None:
        """Return the document token associated with :attr:`checks`."""
        return self._cached_token

    def _is_connector_optimizing(self) -> bool:
        checker = getattr(self._connector, "is_optimization_running", None)
        if callable(checker):
            try:
                return bool(checker())
            except Exception:
                logger.debug("Optimizer state unknown.", exc_info=True)
                return False
        return False

    def _set_computing(self, active: bool) -> None:
        active = bool(active)
        if self._computing != active:
            self._computing = active
            self.computing.emit(active)

    @Slot(str)
    def _on_optimization_state_changed(self, state: str) -> None:
        self.set_optimization_running(state == "running")

    @Slot()
    def _on_optimization_settled(self, *_: object) -> None:
        """Flush deferred health checks once optimization finishes committing."""
        if self._dirty and not self._is_connector_optimizing():
            self._optimization_running = False
            self.schedule()

    @Slot(bool)
    def set_optimization_running(self, running: bool) -> None:
        """Pause health checks while optimization runs and resume afterwards."""
        running = bool(running)
        if self._optimization_running == running:
            return
        self._optimization_running = running
        if running:
            self._timer.stop()
            if self._request is not None:
                self._request = None
                self._jobs.cancel_target(TARGET)
                self._dirty = True
            self._set_computing(False)
        elif self._dirty:
            self.schedule()

    @Slot(object)
    def _on_document_committed(self, change) -> None:
        if getattr(change, "affects_optics", True):
            self.schedule()

    @Slot()
    def _on_optic_loaded(self) -> None:
        self.schedule()

    @Slot()
    def schedule(self, immediate: bool = False) -> None:
        """Schedule a debounced health check, cancelling any stale request."""
        self._dirty = True
        if self._optimization_running or self._is_connector_optimizing():
            self._timer.stop()
            return
        if self._connector.get_optic() is None:
            self._timer.stop()
            self._request = None
            self._jobs.cancel_target(TARGET)
            self._dirty = False
            self._cached_token = None
            self._checks = []
            self._set_computing(False)
            self.updated.emit([])
            return
        if immediate:
            self._timer.stop()
            self._submit()
        else:
            self._timer.start()

    def publish(
        self,
        checks: list[dict],
        document_token: DocumentToken | None = None,
    ) -> None:
        """Install externally computed checks (e.g. from Dash) for the current optic.

        Args:
            checks: Health check dicts returned by ``health_summary``.
            document_token: Optional token of the document that produced *checks*.
        """
        current_token = self._jobs.document.token
        if document_token is not None and document_token != current_token:
            return
        self._timer.stop()
        if self._request is not None:
            self._request = None
            self._jobs.cancel_target(TARGET)
        self._dirty = False
        self._cached_token = current_token
        self._checks = list(checks or [])
        self._set_computing(False)
        self.updated.emit(list(self._checks))

    @Slot()
    def _submit(self) -> None:
        if self._optimization_running or self._is_connector_optimizing():
            self._dirty = True
            return
        has_target = getattr(self._jobs, "has_target", None)
        if callable(has_target) and has_target("dash"):
            # Dash computes and publishes health; avoid duplicate background work.
            self._dirty = False
            return
        optic = self._connector.get_optic()
        if optic is None:
            self._dirty = False
            self._cached_token = None
            self._checks = []
            self._set_computing(False)
            self.updated.emit([])
            return
        try:
            snapshot = OpticSnapshot.capture(optic)
            self._jobs.set_target_visible(TARGET, True)
            self._request = self._jobs.submit(
                TARGET,
                HANDLER,
                snapshot,
                {},
                replace=True,
                cancel_on_document_change=True,
                priority="low",
            )
        except Exception:
            logger.debug("Could not submit the health check.", exc_info=True)
            self._request = None
            self._set_computing(False)
            return
        self._dirty = False
        self._set_computing(True)

    @Slot(object)
    def _on_finished(self, result: JobResult) -> None:
        request = self._request
        if request is None or result.request.job_id != request.job_id:
            return
        self._request = None
        if result.status == "cancelled":
            self._set_computing(False)
            return
        if result.status != "succeeded":
            self._set_computing(False)
            return
        if not self._jobs.is_current(result.request):
            self._set_computing(False)
            self.schedule()
            return
        self._cached_token = result.request.document
        self._checks = list(result.data or [])
        self._set_computing(False)
        self.updated.emit(list(self._checks))
