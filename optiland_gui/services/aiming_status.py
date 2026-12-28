"""Live ray aiming status of the open lens."""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING

from PySide6.QtCore import QObject, QTimer, Signal, Slot

from optiland.rays.ray_aiming._check import PARAXIAL_MISS_LIMIT
from optiland_gui.services.job_records import OpticSnapshot

if TYPE_CHECKING:
    from optiland_gui.optiland_connector import OptilandConnector
    from optiland_gui.services.job_records import JobRequest, JobResult

logger = logging.getLogger(__name__)

TARGET = "ray_aiming"
HANDLER = "optiland_gui.services._aiming_report:prepare_aiming_status"
DEBOUNCE_MS = 400

CHECKING_TEXT = "Checking ray aiming..."
UNAVAILABLE_TEXT = "Ray aiming status is not available for this lens."


def status_text(status: dict) -> str:
    """Word a status of the calculation worker for the status line.

    Args:
        status: A dict of ``_aiming_report.aiming_status``.

    Returns:
        One or two short sentences.
    """
    state = status.get("state")
    if state == "paraxial":
        if status["good"]:
            return "Paraxial aiming fills the stop."
        where = f"at field {status['field']}"
        miss = status["miss"]
        # A lens can fail the check by lost rays alone, then the miss says little.
        if status["lost"] and (miss <= PARAXIAL_MISS_LIMIT or math.isinf(miss)):
            return f"Paraxial aiming loses rays before the stop {where}."
        return f"Paraxial aiming misses the stop by {miss:.0%} {where}."
    if state == "traced":
        lost, total = status["lost"], status["total"]
        if not lost:
            return "Stop filled. No rays lost."
        if lost == total:
            return "Ray aiming failed. No ray reaches the stop."
        return (
            f"Stop filled. {lost} of {total} rays cannot reach the stop "
            f"(field {status['field']})."
        )
    return UNAVAILABLE_TEXT


class AimingStatusService(QObject):
    """Compute the ray aiming status in the calculation worker.

    Edits are debounced, and a result of an earlier state of the lens is
    dropped. Nothing is computed while nobody shows the status.

    Signals:
        updated: Emitted with the status dict, or ``None`` while the status of
            the current lens is not known yet.
    """

    updated = Signal(object)

    def __init__(
        self,
        connector: OptilandConnector,
        parent: QObject | None = None,
        *,
        debounce_ms: int = DEBOUNCE_MS,
    ) -> None:
        """Initialize the service.

        Args:
            connector: Application connector owning the document and job queue.
            parent: Optional Qt parent object.
            debounce_ms: Coalescing delay after document edits.
        """
        super().__init__(parent)
        self._connector = connector
        self._jobs = connector.calculation_jobs
        self._request: JobRequest | None = None
        self._active = False
        self._dirty = True

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(int(debounce_ms))
        self._timer.timeout.connect(self._submit)

        self._jobs.finished.connect(self._on_finished)
        connector.document_state.committed.connect(self._on_document_committed)

    def set_active(self, active: bool) -> None:
        """Say whether the status is on screen.

        Args:
            active: ``True`` computes a status that is out of date.
        """
        self._active = bool(active)
        if self._active and self._dirty:
            self._timer.start()
        elif not self._active:
            self._timer.stop()

    @Slot(object)
    def _on_document_committed(self, change) -> None:
        if not change.affects_optics:
            return
        self._dirty = True
        self._request = None
        self.updated.emit(None)
        if self._active:
            self._timer.start()

    @Slot()
    def _submit(self) -> None:
        optic = self._connector.get_optic()
        if optic is None:
            return
        self._dirty = False
        self._request = None
        try:
            self._request = self._jobs.submit(
                TARGET,
                HANDLER,
                OpticSnapshot.capture(optic),
                {},
                priority="low",
            )
        except Exception:
            logger.debug("Could not submit the aiming status.", exc_info=True)
            self.updated.emit({"state": "unavailable"})

    @Slot(object)
    def _on_finished(self, result: JobResult) -> None:
        request = self._request
        if request is None or result.request.job_id != request.job_id:
            return
        self._request = None
        if result.status == "cancelled" or not self._jobs.is_current(result.request):
            # Out of date. Compute again if no edit has asked for it already.
            self._dirty = True
            if self._active and not self._timer.isActive():
                self._timer.start()
            return
        if result.status != "succeeded":
            self.updated.emit({"state": "unavailable"})
            return
        self.updated.emit(result.data)
