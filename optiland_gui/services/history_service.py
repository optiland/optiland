"""Guarded asynchronous Undo/Redo; history advances only with model acceptance."""

from __future__ import annotations

import pickle

from PySide6.QtCore import QObject, Signal, Slot

import optiland.backend as be
from optiland_gui.services.job_records import OpticSnapshot
from optiland_gui.services.prepared_optic import PreparedOptic


def wrap_history_state(state: object, gui: dict) -> dict:
    """Return a history entry holding the optic and the GUI setup.

    Args:
        state: An optic dict, or an entry that is already wrapped.
        gui: The GUI setup that belongs to a plain optic dict.
    """
    if isinstance(state, dict) and state.keys() == {"optic", "gui"}:
        return state
    return {"optic": state, "gui": gui}


def split_history_state(state: dict) -> tuple[dict, dict | None]:
    """Return ``(optic dict, GUI setup)``; legacy plain optic dicts have no GUI."""
    if state.keys() == {"optic", "gui"}:
        return state["optic"], state["gui"]
    return state, None


def _same_mapping(first: dict, second: object) -> bool:
    """Compare a dict state with another state key by key."""
    return (
        isinstance(second, dict)
        and first.keys() == second.keys()
        and all(same_state(value, second[key]) for key, value in first.items())
    )


def _same_sequence(first: list | tuple, second: object) -> bool:
    """Compare a list or tuple state with another state element by element."""
    return (
        isinstance(second, list | tuple)
        and len(first) == len(second)
        and all(map(same_state, first, second))
    )


def same_state(first: object, second: object) -> bool:
    """Compare two serialized states that may hold arrays and NaN values."""
    if isinstance(first, dict):
        return _same_mapping(first, second)
    if isinstance(first, list | tuple):
        return _same_sequence(first, second)
    if first is second:
        return True
    return _same_leaf(first, second)


def _same_leaf(first: object, second: object) -> bool:
    """Compare two non-container values, treating NaN as equal to NaN."""
    try:
        if hasattr(first, "shape") or hasattr(second, "shape"):
            # to_numpy detaches tensors that track gradients.
            a, b = be.to_numpy(first), be.to_numpy(second)
            equal = (a == b) | ((a != a) & (b != b))  # NaN equals NaN
            return a.shape == b.shape and bool(equal.all())
        if first != first:  # NaN
            return second != second
        return bool(first == second) or pickle.dumps(first) == pickle.dumps(second)
    except Exception:  # incomparable values are treated as different
        return False


class HistoryService(QObject):
    """Keep the current design usable while a detached history model is prepared."""

    state_changed = Signal(bool, str)
    finished = Signal(str, str)
    target = "document-history"

    def __init__(self, connector):
        super().__init__(connector)
        self.connector = connector
        self.jobs = connector.calculation_jobs
        self.request = None
        self.busy = False
        self.jobs.finished.connect(self._finished)

    def submit(self, direction):
        manager = self.connector._undo_redo_manager
        state = manager.peek(direction)
        if state is None:
            return None
        optic_state, gui = split_history_state(state)
        if gui is not None and same_state(
            optic_state, self.connector._capture_optic_state()
        ):
            self._apply_gui_only(direction)
            return None
        try:
            current = OpticSnapshot.capture(self.connector.get_optic())
            snapshot = OpticSnapshot(
                pickle.dumps(optic_state, protocol=5), current.backend
            )
            context = (
                self.connector.document_state.edit_token,
                manager.revision,
                state,
                direction,
                pickle.loads(current.data),
            )
            self.request = self.jobs.submit(
                self.target,
                "optiland_gui.services.history_tasks:prepare_history",
                snapshot,
                {},
                context=context,
            )
        except Exception as exc:
            self.finished.emit("failed", str(exc))
            self.state_changed.emit(self.busy, str(exc))
            return None
        self.busy = True
        self.state_changed.emit(True, f"Preparing {direction}…")
        return self.request

    def _apply_gui_only(self, direction: str) -> None:
        """Apply a step that leaves the lens alone, without a worker job."""
        if self.request is not None:
            self.request, self.busy = None, False
            self.cancel()
        self.connector._apply_gui_history(direction)
        message = f"{direction.title()} applied"
        self.state_changed.emit(False, message)
        self.finished.emit("succeeded", message)

    @Slot()
    def cancel(self):
        self.jobs.cancel_target(self.target)

    def _is_stale(self, result, manager) -> bool:
        """Whether a finished history job no longer matches the live document."""
        if not result.current or not self.jobs.is_current(result.request):
            return True
        token, revision, expected, direction, _current = result.request.context
        return (
            token != self.connector.document_state.edit_token
            or revision != manager.revision
            or manager.peek(direction) is not expected
        )

    @Slot(object)
    def _finished(self, result):
        if self.request is None or result.request.job_id != self.request.job_id:
            return
        self.request = None
        status, message = result.status, result.error
        if status == "succeeded":
            _token, _revision, expected, direction, current = result.request.context
            manager = self.connector._undo_redo_manager
            if self._is_stale(result, manager):
                status = "stale"
                message = "History was not applied because the design changed."
            else:
                try:
                    if not isinstance(result.data, PreparedOptic):
                        raise ValueError("Invalid prepared history result.")
                    candidate = result.data.restore()
                    # No signal dispatch or event processing occurs between the
                    # ownership check, stack move and owned model assignment.
                    manager.move(direction, current, notify=False)
                    self.connector._optic = candidate
                    self.connector.notify_change("replacement")
                    self.connector._restore_gui_state(split_history_state(expected)[1])
                    self.connector.set_modified(True)
                    manager.emit_availability()
                    message = f"{direction.title()} applied"
                except Exception as exc:
                    status, message = "failed", str(exc)
        elif status == "cancelled":
            message = "History preparation cancelled"
        self.busy = False
        self.state_changed.emit(False, message)
        self.finished.emit(status, message)
