"""Named window layouts persisted in :class:`~PySide6.QtCore.QSettings`.

Each layout lives under ``layouts/named/<name>/`` with the keys ``geometry``,
``state``, ``terminal_state`` and ``version``. The two legacy workspace slots
(``Layouts/Config{1,2}*``) are copied once into layouts named after the slot.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from PySide6.QtCore import QByteArray, QSettings

NAMED_PREFIX = "layouts/named"
MIGRATED_FLAG = "layouts/migrated_legacy_slots"
LEGACY_SLOTS = (1, 2)


@dataclass(frozen=True)
class StoredLayout:
    """The persisted parts of one named layout.

    Attributes:
        geometry: ``QMainWindow.saveGeometry()`` bytes (any stored value).
        state: ``QMainWindow.saveState()`` bytes (any stored value).
        terminal_state: Nested script dock state, or ``None``.
        version: Layout format version the layout was saved with, or ``None``
            when it predates versioning.
    """

    geometry: object
    state: object
    terminal_state: object | None
    version: int | None


def clean_layout_name(name: str) -> str:
    """Return *name* made safe for use as a settings group.

    Args:
        name: The user-entered name.

    Returns:
        The stripped name with path separators replaced by a dash.
    """
    return name.strip().replace("/", "-").replace("\\", "-")


class LayoutStore:
    """Read and write named layouts.

    Args:
        settings: The application's settings object.
    """

    def __init__(self, settings: QSettings) -> None:
        self._settings = settings

    def _key(self, name: str, field: str) -> str:
        return f"{NAMED_PREFIX}/{name}/{field}"

    def names(self) -> list[str]:
        """Return the saved layout names, sorted case-insensitively."""
        self._settings.beginGroup(NAMED_PREFIX)
        try:
            found = list(self._settings.childGroups())
        finally:
            self._settings.endGroup()
        return sorted(found, key=str.casefold)

    def exists(self, name: str) -> bool:
        """Return whether a layout with geometry and state is stored as *name*."""
        return self._settings.contains(
            self._key(name, "geometry")
        ) and self._settings.contains(self._key(name, "state"))

    def write(
        self,
        name: str,
        geometry: QByteArray,
        state: QByteArray,
        terminal_state: QByteArray | None,
        version: int,
    ) -> None:
        """Store a layout under *name*, replacing any previous one.

        Args:
            name: Layout name (see :func:`clean_layout_name`).
            geometry: Window geometry bytes.
            state: Dock state bytes.
            terminal_state: Nested script dock state, if any.
            version: The layout format version.
        """
        settings = self._settings
        settings.setValue(self._key(name, "geometry"), geometry)
        settings.setValue(self._key(name, "state"), state)
        if terminal_state is None:
            settings.remove(self._key(name, "terminal_state"))
        else:
            settings.setValue(self._key(name, "terminal_state"), terminal_state)
        settings.setValue(self._key(name, "version"), version)

    def read(self, name: str) -> StoredLayout | None:
        """Return the layout stored as *name*, or ``None`` if absent."""
        if not self.exists(name):
            return None
        settings = self._settings
        version_key = self._key(name, "version")
        version = (
            settings.value(version_key, None, type=int)
            if (settings.contains(version_key))
            else None
        )
        terminal_key = self._key(name, "terminal_state")
        return StoredLayout(
            geometry=settings.value(self._key(name, "geometry")),
            state=settings.value(self._key(name, "state")),
            terminal_state=(
                settings.value(terminal_key)
                if settings.contains(terminal_key)
                else None
            ),
            version=version,
        )

    def delete(self, name: str) -> None:
        """Remove the layout stored as *name* (a no-op if absent)."""
        self._settings.remove(f"{NAMED_PREFIX}/{name}")

    def rename(self, old: str, new: str) -> bool:
        """Rename a layout.

        Args:
            old: Existing name.
            new: New name; must not already exist.

        Returns:
            ``True`` if the layout was renamed.
        """
        if old == new or not self.exists(old) or self.exists(new):
            return False
        settings = self._settings
        for field in ("geometry", "state", "terminal_state", "version"):
            key = self._key(old, field)
            if settings.contains(key):
                settings.setValue(self._key(new, field), settings.value(key))
        self.delete(old)
        return True

    def migrate_legacy_slots(self, current_version: int) -> list[str]:
        """Copy the legacy workspace slots into named layouts, once.

        The legacy keys are left in place. Slots without stored geometry and
        state are skipped, and an existing named layout is never overwritten.

        Args:
            current_version: Layout version assumed for slots saved before
                versioning existed.

        Returns:
            The names of the layouts that were created.
        """
        settings = self._settings
        if settings.value(MIGRATED_FLAG, False, type=bool):
            return []
        created: list[str] = []
        for slot in LEGACY_SLOTS:
            prefix = f"Layouts/Config{slot}"
            if not (
                settings.contains(f"{prefix}Geometry")
                and settings.contains(f"{prefix}State")
            ):
                continue
            raw_name = settings.value(f"{prefix}Name", f"Workspace {slot}", type=str)
            name = clean_layout_name(raw_name) or f"Workspace {slot}"
            if name != raw_name:
                # Keep the legacy key in step so "Restore Workspace N" finds
                # the migrated layout by the name it now has.
                settings.setValue(f"{prefix}Name", name)
            if self.exists(name):
                continue
            terminal = (
                settings.value(f"{prefix}TerminalState")
                if settings.contains(f"{prefix}TerminalState")
                else None
            )
            self.write(
                name,
                settings.value(f"{prefix}Geometry"),
                settings.value(f"{prefix}State"),
                terminal,
                settings.value(f"{prefix}Version", current_version, type=int),
            )
            created.append(name)
        settings.setValue(MIGRATED_FLAG, True)
        return created
