"""Autosave recovery: periodic snapshots of unsaved work, found again on launch.

While the document has unsaved edits, :class:`RecoveryService` writes a
snapshot to ``<AppData>/recovery/<session-id>.json`` every N minutes. The
snapshot is captured on the GUI thread (the only thread that may touch the
document); serializing to JSON and writing the file happen on a single worker
thread, so the GUI never blocks on disk. Writes are atomic (temp file plus
``os.replace``) and never touch the user's own file. The snapshot is deleted
when the document is saved or the window closes cleanly, so a file that is
still present at the next launch means the previous session ended abnormally.

Thread contract: :class:`RecoveryService` lives on the GUI thread. Worker
tasks receive only plain data (``dict``/``str``) and communicate back through
the ``written``/``failed`` signals, which Qt delivers on the GUI thread.

Example:
    >>> found = scan_recovery_files(recovery_dir())  # doctest: +SKIP
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import time
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import (
    QObject,
    QRunnable,
    QStandardPaths,
    QThreadPool,
    QTimer,
    Signal,
)

from optiland_gui.services import preferences as prefs

if TYPE_CHECKING:
    from collections.abc import Callable

logger = logging.getLogger(__name__)

#: Version of the recovery file layout.
FORMAT_VERSION = 1

#: Preference keys (declared in :mod:`optiland_gui.services.preferences`).
ENABLED_KEY = "feedback/autosave_recovery"
INTERVAL_KEY = "feedback/autosave_interval_min"


def recovery_dir() -> str:
    """Return the folder that holds recovery files (not created).

    Returns:
        ``<AppDataLocation>/recovery``.
    """
    base = QStandardPaths.writableLocation(
        QStandardPaths.StandardLocation.AppDataLocation
    )
    return os.path.join(base, "recovery")


@dataclass(frozen=True)
class RecoveryInfo:
    """A usable recovery file found on disk.

    Attributes:
        path: The recovery file.
        source: Path the document was saved under, or ``None`` for a new one.
        saved_at: POSIX time of the snapshot.
        name: Display name of the document.
        payload: Document state (``Optic.to_dict`` plus a ``"gui"`` entry).
    """

    path: str
    source: str | None
    saved_at: float
    name: str
    payload: dict

    @property
    def message(self) -> str:
        """Banner text, for example ``Recovered unsaved work on cooke.json``."""
        when = time.strftime("%H:%M", time.localtime(self.saved_at))
        return f"Unsaved work on {self.name} was recovered from {when}."


def _remove(path: str) -> None:
    with contextlib.suppress(OSError):
        os.remove(path)


def _parse(path: str) -> dict | None:
    """Return the recovery record in *path*, or ``None`` if it is unusable."""
    try:
        with open(path, encoding="utf-8") as handle:
            record = json.load(handle)
    except (OSError, ValueError):
        return None
    if not isinstance(record, dict) or record.get("version") != FORMAT_VERSION:
        return None
    if not isinstance(record.get("payload"), dict):
        return None
    if not isinstance(record.get("saved_at"), (int, float)):
        return None
    return record


def scan_recovery_files(directory: str, skip: str | None = None) -> list[RecoveryInfo]:
    """List usable recovery files, newest first.

    Corrupt files and files whose source was saved after the snapshot are
    deleted, since they can never be offered. Safe to call from any thread.

    Args:
        directory: The recovery folder (may not exist).
        skip: Session id whose file must be ignored (the running session).

    Returns:
        Usable entries, newest first.
    """
    try:
        names = [n for n in os.listdir(directory) if n.endswith(".json")]
    except OSError:
        return []
    found: list[RecoveryInfo] = []
    for name in names:
        if skip and name == f"{skip}.json":
            continue
        path = os.path.join(directory, name)
        record = _parse(path)
        if record is None:
            _remove(path)
            continue
        source = record.get("source") or None
        saved_at = float(record["saved_at"])
        try:
            if source and os.path.getmtime(source) >= saved_at:
                _remove(path)  # the user saved after this snapshot: stale
                continue
        except OSError:
            pass  # source gone: the snapshot is all that is left
        label = str(record.get("name") or (os.path.basename(source) if source else ""))
        found.append(
            RecoveryInfo(path, source, saved_at, label or "Untitled", record["payload"])
        )
    return sorted(found, key=lambda info: info.saved_at, reverse=True)


class _Emitter(QObject):
    """Signal carrier shared by worker tasks (signals are thread-safe)."""

    written = Signal(str)
    write_failed = Signal(str)
    failed = Signal(str)
    found = Signal(object)


class _Task(QRunnable):
    """One unit of work for the single recovery thread."""

    def __init__(
        self, work: Callable[[], None], emitter: _Emitter, *, is_write: bool = False
    ) -> None:
        super().__init__()
        self._work = work
        self._emitter = emitter
        self._is_write = is_write
        self.setAutoDelete(True)

    def run(self) -> None:
        """Run the work, reporting failures instead of raising."""
        try:
            self._work()
        except Exception as exc:  # never kill the pool thread
            logger.debug("Recovery task failed.", exc_info=True)
            with contextlib.suppress(RuntimeError):
                if self._is_write:
                    self._emitter.write_failed.emit(str(exc))
                else:
                    self._emitter.failed.emit(str(exc))


def _write_snapshot(path: str, record: dict) -> None:
    """Serialize *record* and replace *path* atomically (worker thread)."""
    from optiland_gui.services.file_service import SpecialFloatEncoder

    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(record, handle, cls=SpecialFloatEncoder)
    os.replace(tmp, path)


class RecoveryService(QObject):
    """Writes and clears the autosave snapshot of one running session.

    Args:
        connector: The document owner (``OptilandConnector``-like).
        directory: Recovery folder; defaults to :func:`recovery_dir`.
        preferences: Preference service; defaults to the process-wide one.
        parent: Optional Qt parent.

    Signals:
        written: A snapshot reached disk (path).
        found: Result of :meth:`scan` (a list of :class:`RecoveryInfo`).
        failed: A worker task failed (message); autosave keeps trying.
    """

    written = Signal(str)
    failed = Signal(str)
    found = Signal(object)

    def __init__(
        self,
        connector: Any,
        directory: str | None = None,
        preferences: prefs.Preferences | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.connector = connector
        self.directory = directory or recovery_dir()
        self._prefs = preferences
        self.session_id = uuid.uuid4().hex
        self.path = os.path.join(self.directory, f"{self.session_id}.json")
        self._emitter = _Emitter(self)
        self._emitter.written.connect(self._on_written)
        self._emitter.write_failed.connect(self._on_write_failed)
        self._emitter.failed.connect(self._on_failed)
        self._emitter.found.connect(self.found)
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(1)  # tasks run in submission order
        self._closed = False
        self._in_flight = False
        self._stale = bool(connector.is_modified())  # edits since last snapshot
        self._timer = QTimer(self)
        self._timer.timeout.connect(self.tick)
        connector.modifiedStateChanged.connect(self._on_modified)
        connector.opticChanged.connect(self._mark_stale)
        self.preferences.changed.connect(self._on_pref)
        self._apply_interval()

    @property
    def preferences(self) -> prefs.Preferences:
        """The preference service in use."""
        return self._prefs or prefs.preferences()

    # -- scheduling ----------------------------------------------------
    def _apply_interval(self) -> None:
        """(Re)start the timer from the preferences, or stop it."""
        if not self.preferences.get(ENABLED_KEY):
            self._timer.stop()
            return
        minutes = max(1, int(self.preferences.get(INTERVAL_KEY)))
        self._timer.start(minutes * 60_000)

    def _on_pref(self, key: str) -> None:
        if key in (ENABLED_KEY, INTERVAL_KEY):
            self._apply_interval()
            if key == ENABLED_KEY and not self.preferences.get(ENABLED_KEY):
                self.discard()

    def _mark_stale(self) -> None:
        self._stale = True

    def _on_modified(self, modified: bool) -> None:
        if modified:
            self._stale = True
        else:
            self.discard()  # saved, loaded or new: nothing left to recover

    def _on_written(self, path: str) -> None:
        self._in_flight = False
        if not self._closed:
            self.written.emit(path)

    def _on_write_failed(self, message: str) -> None:
        self._in_flight = False
        self._on_failed(message)

    def _on_failed(self, message: str) -> None:
        if self._closed:
            return
        logger.warning("Autosave recovery failed: %s", message)
        self.failed.emit(message)

    # -- snapshots -----------------------------------------------------
    def tick(self) -> bool:
        """Write a snapshot now if the document is dirty and changed.

        Returns:
            ``True`` if a snapshot was queued.
        """
        if (
            self._closed
            or not self.preferences.get(ENABLED_KEY)
            or self._in_flight
            or not self._stale
            or not self.connector.is_modified()
            or self.connector.file_operations.busy
        ):
            return False
        try:
            record = self._capture()
        except Exception:  # noqa: BLE001 - a bad capture must not break the GUI
            logger.exception("Autosave capture failed")
            return False
        self._stale = False
        self._in_flight = True
        path = self.path
        emitter = self._emitter

        def work() -> None:
            _write_snapshot(path, record)
            with contextlib.suppress(RuntimeError):
                emitter.written.emit(path)

        self._pool.start(_Task(work, self._emitter, is_write=True))
        return True

    def _capture(self) -> dict:
        """Snapshot the document on the GUI thread (plain dicts only)."""
        from optiland_gui.services.material_library import embed_in_gui

        connector = self.connector
        payload = connector.document.capture()
        payload["gui"] = connector.gui_state.capture()
        embed_in_gui(payload["gui"], connector.document.optic)
        source = connector.get_current_filepath()
        name = os.path.basename(source) if source else "Untitled"
        return {
            "version": FORMAT_VERSION,
            "session": self.session_id,
            "source": source,
            "name": name,
            "saved_at": time.time(),
            "payload": payload,
        }

    def discard(self) -> None:
        """Delete this session's snapshot (queued after any pending write)."""
        self._stale = False
        path = self.path
        self._pool.start(_Task(lambda: _remove(path), self._emitter))

    def scan(self) -> None:
        """Look for recovery files of earlier sessions on the worker thread.

        The result arrives through :attr:`found`.
        """
        if self._closed:
            return
        directory, own = self.directory, self.session_id
        emitter = self._emitter

        def work() -> None:
            with contextlib.suppress(RuntimeError):
                emitter.found.emit(scan_recovery_files(directory, skip=own))

        self._pool.start(_Task(work, emitter))

    def remove(self, path: str) -> None:
        """Delete another session's recovery file on the worker thread.

        Args:
            path: A recovery file returned by :meth:`scan`.
        """
        self._pool.start(_Task(lambda: _remove(path), self._emitter))

    def shutdown(self, timeout_ms: int = 2000) -> None:
        """Stop autosaving, delete the snapshot and drain the worker (clean exit).

        Args:
            timeout_ms: Longest wait for the worker to finish.
        """
        self._timer.stop()
        self.discard()
        self._closed = True
        self._pool.waitForDone(timeout_ms)


def restore_into(connector: Any, info: RecoveryInfo) -> None:
    """Load *info* into the open document as an unsaved, untitled design.

    The user's source file is never rewritten: the restored design has no file
    path, so *Save* asks where to write it.

    Args:
        connector: The document owner.
        info: The recovery entry to load.
    """
    from optiland.optic import Optic

    payload = dict(info.payload)
    gui = payload.pop("gui", None)
    candidate = Optic.from_dict(payload)
    connector._file_service._publish_candidate(candidate, None, modified=True, gui=gui)
