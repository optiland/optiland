"""Second calculation queue, dedicated to tolerancing runs.

Long Monte Carlo runs get their own worker process so that analyses, layout
and optimization stay responsive. The process starts on the first job and
stops after a period without jobs.
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import QObject, QTimer, Signal, Slot

from optiland_gui.services.calculation_jobs import CalculationJobs

if TYPE_CHECKING:
    from optiland_gui.services.calculation_jobs import DocumentState
    from optiland_gui.services.job_records import (
        DocumentToken,
        JobRequest,
        OpticSnapshot,
    )

IDLE_TIMEOUT_MS = 120_000


class TolerancingLane(QObject):
    """A lazily started, idle-stopping ``CalculationJobs`` of its own.

    The interface is that of :class:`CalculationJobs`. The one difference is
    that jobs default to surviving document changes: a run finishes on its
    snapshot, and progress keeps arriving after the lens is edited. Callers
    decide staleness; ``JobResult.current`` is False for an edited document.

    Args:
        document: The document state of the GUI.
        parent: Qt parent.
        worker_command: Overrides the worker process command.
        idle_timeout_ms: Time without jobs before the worker is stopped.
    """

    state_changed = Signal(object, str)
    progress = Signal(object, dict)
    finished = Signal(object)
    stopped = Signal()

    def __init__(
        self,
        document: DocumentState,
        parent: QObject | None = None,
        *,
        worker_command: list[str] | None = None,
        idle_timeout_ms: int = IDLE_TIMEOUT_MS,
    ) -> None:
        super().__init__(parent)
        self.jobs = CalculationJobs(
            document,
            self,
            max_pending=4,
            stale_progress=True,
            worker_command=worker_command
            or [
                sys.executable,
                "-u",
                "-m",
                "optiland_gui.services.tolerancing_worker",
            ],
        )
        self._idle = QTimer(self)
        self._idle.setSingleShot(True)
        self._idle.setInterval(idle_timeout_ms)
        self._idle.timeout.connect(self.jobs.release_worker)
        self.jobs.state_changed.connect(self.state_changed)
        self.jobs.progress.connect(self.progress)
        self.jobs.finished.connect(self.finished)
        self.jobs.finished.connect(self._start_idle_timer)
        self.jobs.stopped.connect(self.stopped)

    @property
    def document(self) -> DocumentState:
        """The document state jobs are tagged with."""
        return self.jobs.document

    @property
    def running(self) -> bool:
        """True while a job is active or queued."""
        return self.jobs.running

    @property
    def active_request(self) -> JobRequest | None:
        """The job the worker is executing."""
        return self.jobs.active_request

    def submit(
        self,
        target: str,
        handler: str,
        snapshot: OpticSnapshot | None,
        parameters: dict,
        *,
        replace: bool = True,
        cancel_on_document_change: bool = False,
        document_token: DocumentToken | None = None,
        context: Any = None,
    ) -> JobRequest:
        """Queue a job; see :meth:`CalculationJobs.submit`."""
        request = self.jobs.submit(
            target,
            handler,
            snapshot,
            parameters,
            replace=replace,
            cancel_on_document_change=cancel_on_document_change,
            document_token=document_token,
            context=context,
        )
        self._idle.stop()
        return request

    def is_current(self, request: JobRequest) -> bool:
        """Return whether a job's inputs still match the document."""
        return self.jobs.is_current(request)

    def set_target_visible(self, target: str, visible: bool) -> None:
        """See :meth:`CalculationJobs.set_target_visible`."""
        self.jobs.set_target_visible(target, visible)

    def cancel_target(self, target: str) -> None:
        """Cancel the queued and running jobs of a target."""
        self.jobs.cancel_target(target)

    @Slot()
    def shutdown(self) -> None:
        """Stop the worker; ``stopped`` is emitted once the process is gone."""
        self._idle.stop()
        self.jobs.shutdown()

    close = shutdown

    @Slot(object)
    def _start_idle_timer(self, _result: object) -> None:
        if not self.jobs.running:
            self._idle.start()
