"""Saves the configurations with the lens and follows its undo history."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .model import ConfigurationSet

if TYPE_CHECKING:
    from collections.abc import Callable


class ConfigurationSection:
    """Holds the configurations as a section of the document's GUI state.

    Args:
        on_restored: Called after a file, an undo step or a surface edit
            replaced the set.

    Attributes:
        configurations: The present set. Assign a new one to edit it.
    """

    name = "configurations"
    schema = 1
    optional = True

    def __init__(self, on_restored: Callable[[], None] | None = None) -> None:
        self.configurations = ConfigurationSet.single()
        self._on_restored = on_restored

    def capture(self) -> dict:
        """Return the table without the active column.

        The document captures its GUI state after an edit has changed the lens.
        A value of the active configuration stored here would therefore disagree
        with the lens of the undo step.
        """
        if self.configurations.is_single:
            return {}
        return self.configurations.to_dict()

    def restore(self, data: dict | None) -> None:
        """Replace the set by a captured one.

        Args:
            data: Output of :meth:`capture`; None or an empty section means a
                lens without configurations.

        Raises:
            ValueError: If the data is malformed. Nothing is changed then.
        """
        if data and "configurations" in data:
            self._replace(ConfigurationSet.from_dict(data))
        elif data and data.keys() - {"schema"}:
            raise ValueError("Malformed configurations.")
        elif not self.configurations.is_single:
            self._replace(ConfigurationSet.single())

    def remap_surfaces(self, mapping: dict[int, int | None]) -> list[str]:
        """Follow surfaces that were inserted, deleted or moved.

        Args:
            mapping: Old surface number to new number, or None if deleted.

        Returns:
            What was removed, such as ``["1 configuration row"]``.
        """
        before = self.configurations
        self._replace(before.remap_surfaces(mapping))
        removed = len(before.rows) - len(self.configurations.rows)
        if not removed:
            return []
        return [f"{removed} configuration row{'s' if removed > 1 else ''}"]

    def _replace(self, configurations: ConfigurationSet) -> None:
        if configurations == self.configurations:
            return
        self.configurations = configurations
        if self._on_restored is not None:
            self._on_restored()
