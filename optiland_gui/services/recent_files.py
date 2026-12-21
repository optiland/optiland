"""Most-recently-used file list for the Home page and File > Open recent.

The list is stored as JSON text under ``recent/files`` in the application's
``QSettings``. Entries are deduplicated by normalized path and the newest is
first. This module never touches the file system: whether a file still exists
is decided by the thumbnail worker, so a slow network path cannot block the GUI.

Example:
    >>> recent_files().add("C:/designs/triplet.json")
    >>> recent_files().entries()[0].path
    'C:/designs/triplet.json'
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

from PySide6.QtCore import QObject, QSettings, Signal

from optiland_gui.config import APPLICATION_NAME, ORGANIZATION_NAME

if TYPE_CHECKING:
    from collections.abc import Callable

#: ``QSettings`` key holding the JSON list.
RECENT_KEY = "recent/files"

#: Number of entries kept (and shown as cards on Home).
MAX_RECENT = 12


@dataclass(frozen=True)
class RecentEntry:
    """One remembered file.

    Attributes:
        path: Path as it was opened or saved.
        opened_at: Unix time of the last open or save.
    """

    path: str
    opened_at: float


def normalize_path(path: str) -> str:
    """Return the key used to deduplicate *path* (absolute, case-folded on Windows).

    Args:
        path: Any file path.

    Returns:
        The normalized path.
    """
    return os.path.normcase(os.path.abspath(path))


def relative_time(timestamp: float, now: float) -> str:
    """Describe how long ago *timestamp* was.

    Args:
        timestamp: Unix time of the event.
        now: Current Unix time.

    Returns:
        A short phrase such as ``"just now"``, ``"5 min ago"``, ``"3 h ago"``,
        ``"yesterday"`` or ``"4 days ago"``; older entries show the date.
    """
    seconds = max(0.0, now - timestamp)
    if seconds < 60:
        return "just now"
    if seconds < 3600:
        return f"{int(seconds // 60)} min ago"
    if seconds < 86400:
        return f"{int(seconds // 3600)} h ago"
    days = int(seconds // 86400)
    if days == 1:
        return "yesterday"
    if days < 30:
        return f"{days} days ago"
    return time.strftime("%Y-%m-%d", time.localtime(timestamp))


class RecentFiles(QObject):
    """Persistent most-recently-used list.

    Attributes:
        changed: Emitted after the list changed.
    """

    changed = Signal()

    def __init__(
        self,
        settings: QSettings | None = None,
        clock: Callable[[], float] = time.time,
        parent: QObject | None = None,
    ) -> None:
        """Create the list.

        Args:
            settings: Backing store; defaults to the application's ``QSettings``.
            clock: Source of the current Unix time (a fake in tests).
            parent: Optional Qt parent.
        """
        super().__init__(parent)
        self._settings = settings or QSettings(ORGANIZATION_NAME, APPLICATION_NAME)
        self._clock = clock

    def entries(self) -> list[RecentEntry]:
        """Return the stored entries, newest first (malformed rows are dropped)."""
        raw = self._settings.value(RECENT_KEY, "")
        try:
            rows = json.loads(raw) if raw else []
        except (TypeError, ValueError):
            return []
        result: list[RecentEntry] = []
        for row in rows if isinstance(rows, list) else []:
            if isinstance(row, dict) and isinstance(row.get("path"), str):
                try:
                    result.append(RecentEntry(row["path"], float(row.get("t", 0.0))))
                except (TypeError, ValueError):
                    continue
        return result[:MAX_RECENT]

    def _store(self, entries: list[RecentEntry]) -> None:
        rows = [{"path": e.path, "t": e.opened_at} for e in entries[:MAX_RECENT]]
        self._settings.setValue(RECENT_KEY, json.dumps(rows))
        self.changed.emit()

    def add(self, path: str) -> None:
        """Put *path* first, dropping an older entry for the same file.

        Args:
            path: The file that was opened or saved.
        """
        key = normalize_path(path)
        kept = [e for e in self.entries() if normalize_path(e.path) != key]
        self._store([RecentEntry(path, self._clock()), *kept])

    def remove(self, path: str) -> None:
        """Forget *path*.

        Args:
            path: The entry to drop (matched by normalized path).
        """
        key = normalize_path(path)
        current = self.entries()
        kept = [e for e in current if normalize_path(e.path) != key]
        if len(kept) != len(current):
            self._store(kept)

    def clear(self) -> None:
        """Forget every entry."""
        self._store([])


_instance: RecentFiles | None = None


def recent_files() -> RecentFiles:
    """Return the process-wide :class:`RecentFiles`."""
    global _instance
    if _instance is None:
        _instance = RecentFiles()
    return _instance


def set_recent_files(instance: RecentFiles | None) -> None:
    """Replace the process-wide instance (tests).

    Args:
        instance: The replacement, or ``None`` to recreate lazily.
    """
    global _instance
    _instance = instance
