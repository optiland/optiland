"""Latest-wins client of the materials preview worker (Qt side, never traces).

Modelled on :class:`~optiland_gui.services.operand_previews.OperandPreviews`.
Callers hand in :class:`PreviewRequest` objects as often as they like (hover,
drag); the client debounces them, runs at most one job at a time, always
submits the newest request, drops results whose generation is stale, and
throttles itself to 4 Hz when the last coarse trace was slow.
"""

from __future__ import annotations

import dataclasses
import logging
import time

from PySide6.QtCore import QObject, QTimer, Signal, Slot

from optiland_gui.configurations.active import active_goals

from .job_records import OpticSnapshot
from .materials_model import PreviewRequest, PreviewResult

logger = logging.getLogger(__name__)

HANDLER = "optiland_gui.services.material_preview_worker:prepare_material_preview"
DEBOUNCE_MS = 80
HEAVY_SECONDS = 0.150
THROTTLE_SECONDS = 0.250  # 4 Hz


class MaterialPreviews(QObject):
    """Debounced, latest-wins preview requests over the calculation service.

    Signals:
        resultReady(PreviewResult): A current result (or an error result).
        busyChanged(bool): True while a request is waiting or running.
        heavyChanged(bool, str): The heavy-system verdict changed, with reason.
    """

    resultReady = Signal(object)
    busyChanged = Signal(bool)
    heavyChanged = Signal(bool, str)

    def __init__(self, connector, parent: QObject | None = None) -> None:
        """Create the client.

        Args:
            connector: The ``OpticConnector`` (document state, optic, jobs).
            parent: Optional Qt parent.
        """
        super().__init__(parent)
        self.connector = connector
        self.jobs = connector.calculation_jobs
        self.target = f"material-preview:{id(self):x}"
        self._generation = 0
        self._pending: PreviewRequest | None = None
        self._request = None
        self._running_since: float | None = None
        self._last_submit = 0.0
        self._last_coarse_seconds = 0.0
        self._heavy = False
        self._reason = ""
        self._busy = False
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(DEBOUNCE_MS)
        self._timer.timeout.connect(self._submit)
        self.jobs.finished.connect(self._on_finished)
        self.jobs.state_changed.connect(self._on_state)
        connector.document_state.changed.connect(self._document_changed)
        jobs, target = self.jobs, self.target
        self.destroyed.connect(lambda: jobs.cancel_target(target))

    @property
    def heavy(self) -> bool:
        """True when the last coarse trace took longer than 150 ms."""
        return self._heavy

    @property
    def heavy_reason(self) -> str:
        """Why the system counts as heavy (empty when it does not)."""
        return self._reason

    @property
    def busy(self) -> bool:
        """True while a request is waiting, queued or running."""
        return self._request is not None or self._pending is not None

    @property
    def generation(self) -> int:
        """The current document generation requests are stamped with."""
        return self._generation

    def request(self, request: PreviewRequest) -> None:
        """Ask for a preview; a newer call replaces an older unsent one.

        The request's ``generation`` is overwritten with the client's current
        document generation.

        Args:
            request: What to preview.
        """
        self._pending = dataclasses.replace(request, generation=self._generation)
        self._timer.start()
        self._update_busy()

    def cancel(self) -> None:
        """Drop the waiting request and revoke a running job."""
        self._timer.stop()
        self._pending = None
        if self._request is not None:
            self._request = None
            self.jobs.cancel_target(self.target)
        self._update_busy()

    def _update_busy(self) -> None:
        busy = self.busy
        if busy != self._busy:
            self._busy = busy
            self.busyChanged.emit(busy)

    @Slot(object)
    def _document_changed(self, _token) -> None:
        self._generation += 1
        self.cancel()

    @Slot()
    def _submit(self) -> None:
        if self._pending is None:
            self._update_busy()
            return
        if self._request is not None:
            return  # coalesce: _on_finished re-arms the timer
        wait = self._last_submit + self._interval() - time.monotonic()
        if wait > 0:
            self._timer.start(int(wait * 1000) + 1)
            return
        request, self._pending = self._pending, None
        if request.generation != self._generation:
            self._update_busy()
            return
        optic = self.connector.get_optic()
        if optic is None:
            self._emit_error(request, "No optic is loaded.")
            return
        try:
            snapshot = OpticSnapshot.capture(optic)
            operands = active_goals(self.connector)
            metadata = (
                self.connector.optimization_service.OPERAND_METADATA if operands else {}
            )
            self._request = self.jobs.submit(
                self.target,
                HANDLER,
                snapshot,
                {
                    "request": request,
                    "operands": operands,
                    "operand_metadata": metadata,
                },
                context=request.generation,
            )
        except Exception as error:
            logger.debug("Could not submit the material preview.", exc_info=True)
            self._emit_error(request, f"{type(error).__name__}: {error}")
            return
        self._last_submit = time.monotonic()
        self._update_busy()

    def _interval(self) -> float:
        return THROTTLE_SECONDS if self._heavy else 0.0

    def _emit_error(self, request: PreviewRequest, message: str) -> None:
        self._update_busy()
        self.resultReady.emit(
            PreviewResult(
                generation=request.generation,
                coarse=request.fidelity == "coarse",
                error=message[:2000],
            )
        )

    @Slot(object, str)
    def _on_state(self, request, state: str) -> None:
        if (
            self._request is not None
            and request.job_id == self._request.job_id
            and state == "running"
        ):
            self._running_since = time.monotonic()

    @Slot(object)
    def _on_finished(self, result) -> None:
        if self._request is None or result.request.job_id != self._request.job_id:
            return
        started, self._running_since = self._running_since, None
        self._request = None
        elapsed = time.monotonic() - started if started is not None else 0.0
        accepted = (
            result.current
            and result.status == "succeeded"
            and result.request.context == self._generation
        )
        payload = None
        if accepted:
            payload = (result.data or {}).get("result")
            if payload is None or payload.generation != self._generation:
                accepted = False
        if accepted:
            if payload.coarse and payload.error is None:
                self._set_heavy(elapsed)
            self.resultReady.emit(payload)
        elif result.status == "failed" and result.request.context == self._generation:
            self.resultReady.emit(
                PreviewResult(
                    generation=self._generation, error=(result.error or "")[:2000]
                )
            )
        if self._pending is not None:
            self._timer.start()
        self._update_busy()

    def _set_heavy(self, seconds: float) -> None:
        self._last_coarse_seconds = seconds
        heavy = seconds > HEAVY_SECONDS
        reason = (
            f"Coarse preview takes {seconds * 1000:.0f} ms (limit "
            f"{HEAVY_SECONDS * 1000:.0f} ms)"
            if heavy
            else ""
        )
        if heavy != self._heavy or reason != self._reason:
            changed = heavy != self._heavy
            self._heavy, self._reason = heavy, reason
            if changed:
                self.heavyChanged.emit(heavy, reason)
