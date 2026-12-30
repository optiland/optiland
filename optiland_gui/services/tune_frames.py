"""Requests the frames of Live Tune, one at a time and newest first."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import QObject, Signal, Slot

from optiland_gui.configurations.active import active_goals
from optiland_gui.services.tune_model import TuneEdit

if TYPE_CHECKING:
    from collections.abc import Callable

    from optiland_gui.optiland_connector import OptilandConnector
    from optiland_gui.services.job_records import (
        JobRequest,
        JobResult,
        OpticSnapshot,
    )

logger = logging.getLogger(__name__)

TARGET = "live-tune"
HANDLER = "optiland_gui.services.tune_jobs:prepare_frame"


class TuneFrames(QObject):
    """Turns wishes for a frame into jobs.

    A wish that comes while a frame is calculated waits for it, and a newer wish
    replaces it. Running frames are not cancelled, so that a slider that keeps
    moving still gets a steady stream of frames. The starting lens gets its own
    frame, before any other.

    A frame is what :func:`~.tune_jobs.prepare_frame` returns.

    Attributes:
        start: The frame of the starting lens, or None.
        current: The last possible frame, or None. Merit and requirements are
            older than the rest unless it is ``complete``.
        error: Why the newest values have no frame, or ``""``.

    Signals:
        changed: One of the attributes changed.
        arrived: A frame of the newest values arrived.
    """

    changed = Signal()
    arrived = Signal()

    def __init__(
        self,
        connector: OptilandConnector,
        edit: Callable[[], TuneEdit],
        spec: Callable[[], dict[str, Any] | None],
        parent: QObject | None = None,
    ) -> None:
        """Connect to the calculation process.

        Args:
            connector: Application connector owning it.
            edit: Returns the edit that a frame must show.
            spec: Returns the lens requirements as JSON data, or None.
            parent: Optional Qt parent object.
        """
        super().__init__(parent)
        self._connector = connector
        self._jobs = connector.calculation_jobs
        self._edit = edit
        self._spec = spec
        #: Returns the ray settings of the layout that shows the preview.
        self.layout_options: Callable[[], dict[str, Any]] = lambda: {
            "num_rays": 3,
            "distribution": "line_y",
        }
        self.start: dict[str, Any] | None = None
        self.current: dict[str, Any] | None = None
        self.error = ""
        self._first: OpticSnapshot | None = None
        self._lens: OpticSnapshot | None = None
        self._revision = 0
        self._request: JobRequest | None = None
        self._wanted: bool | None = None  # None, or whether it must be complete
        self._jobs.finished.connect(self._on_finished)

    def restart(self, lens: OpticSnapshot | None) -> None:
        """Use another starting lens, or none to forget everything."""
        self._first = lens
        self.start = self.current = None
        self.error = ""
        self.drop()
        self.changed.emit()

    def set_lens(self, lens: OpticSnapshot) -> None:
        """Use another open lens; frames of the old one no longer arrive."""
        self._lens = lens
        self.set_error("")
        self.drop()

    def drop(self) -> None:
        """Forget the wish and ignore the running frame."""
        self._revision += 1
        self._wanted = None

    def want(self, complete: bool) -> None:
        """Ask for a frame of the newest values.

        Args:
            complete: Whether to include the merit function and requirements.
        """
        self._wanted = complete
        self._submit()

    def set_error(self, error: str) -> None:
        """Report that values are impossible, or ``""`` if they are not."""
        if error != self.error:
            self.error = error
            self.changed.emit()

    def _submit(self) -> None:
        if self._request is not None or self._wanted is None or self._first is None:
            return
        first = self.start is None
        complete = first or self._wanted
        parameters: dict[str, Any] = {
            "edit": TuneEdit(()) if first else self._edit(),
            "layout": self.layout_options(),
            "complete": complete,
        }
        if complete:
            optimizer = self._connector.optimization_service
            parameters["operands"] = active_goals(self._connector)
            parameters["operand_metadata"] = optimizer.OPERAND_METADATA
            parameters["spec"] = self._spec()
        if not first:
            self._wanted = None
        try:
            self._request = self._jobs.submit(
                TARGET,
                HANDLER,
                self._first if first else self._lens,
                parameters,
                cancel_on_document_change=False,
                context=(self._revision, first),
            )
        except (RuntimeError, ValueError, TypeError, AttributeError) as error:
            self._wanted = None
            self.set_error(str(error))

    @Slot(object)
    def _on_finished(self, result: JobResult) -> None:
        request = self._request
        if request is None or result.request.job_id != request.job_id:
            return
        self._request = None
        revision, first = request.context
        if result.status == "failed":
            self._wanted = None
            logger.warning("A tuning frame failed: %s", result.error)
            lines = result.error.strip().splitlines()
            self.set_error(lines[-1] if lines else "The calculation stopped.")
        elif result.status == "succeeded" and first:
            if request.snapshot is self._first:  # else it was replaced meanwhile
                self.start = result.data
                self.current = self.current or result.data
                self.changed.emit()
        elif result.status == "succeeded" and revision == self._revision:
            self._take(result.data)
        self._submit()

    def _take(self, frame: dict[str, Any]) -> None:
        if frame["error"]:
            self.set_error(frame["error"])
            return
        if not frame["complete"] and self.current is not None:
            # Quick frames leave these out; the old ones stay until the pause.
            old = {key: self.current[key] for key in ("merit", "requirements")}
            frame = {**frame, **old}
        self.error = ""
        self.current = frame
        self.changed.emit()
        self.arrived.emit()
