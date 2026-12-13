"""Registry of GUI state that travels with a lens.

Each section (optimization setup, tolerancing setup) captures itself to a
JSON-serializable dict. The registry combines them under the lens file's
``"gui"`` key and in undo history.
"""

from __future__ import annotations

import logging
from typing import Protocol

logger = logging.getLogger(__name__)


class GuiStateSection(Protocol):
    """One named part of the GUI state.

    Attributes:
        name: Key of the section, e.g. ``"tolerancing"``.
        schema: Version of the data ``capture`` returns.
    """

    name: str
    schema: int

    def capture(self) -> dict:
        """Return the section's JSON-serializable state."""
        ...

    def restore(self, data: dict | None) -> None:
        """Restore a captured state; None resets the section to empty."""
        ...

    def remap_surfaces(self, mapping: dict[int, int | None]) -> list[str]:
        """Follow surfaces and return human-readable removals."""
        ...


class GuiStateRegistry:
    """Captures and restores the registered sections together."""

    SCHEMA = 1

    def __init__(self) -> None:
        self._sections: dict[str, GuiStateSection] = {}

    def register(self, section: GuiStateSection) -> None:
        """Add a section.

        Args:
            section: The section.

        Raises:
            ValueError: If the name is taken or reserved.
        """
        if section.name == "schema" or section.name in self._sections:
            raise ValueError(f"GUI state section {section.name!r} already exists.")
        self._sections[section.name] = section

    def capture(self) -> dict:
        """Return ``{"schema": 1, "<name>": {...}, ...}``."""
        data: dict = {"schema": self.SCHEMA}
        for name, section in self._sections.items():
            data[name] = {**section.capture(), "schema": section.schema}
        return data

    def restore(self, data: dict | None) -> list[str]:
        """Restore every section, never raising on bad data.

        Sections that are absent, newer than known or malformed are reset to
        empty.

        Args:
            data: Output of ``capture``, or None.

        Returns:
            Warnings to show the user.
        """
        warnings: list[str] = []
        newer = "Saved GUI setup is from a newer version and was skipped"
        if data is not None and not isinstance(data, dict):
            warnings.append("Saved GUI setup is unreadable and was skipped")
            data = None
        if data is not None:
            schema = data.get("schema")
            if not isinstance(schema, int):
                warnings.append("Saved GUI setup is unreadable and was skipped")
                data = None
            elif schema > self.SCHEMA:
                warnings.append(newer)
                data = None

        for name, section in self._sections.items():
            payload = None if data is None else data.get(name)
            if payload is not None:
                schema = payload.get("schema") if isinstance(payload, dict) else None
                if not isinstance(schema, int):
                    warnings.append(f"Saved {name} setup is unreadable; skipped")
                    payload = None
                elif schema > section.schema:
                    if newer not in warnings:
                        warnings.append(newer)
                    payload = None
            try:
                section.restore(payload)
            except Exception:
                logger.warning("Could not restore %s setup", name, exc_info=True)
                warnings.append(f"Saved {name} setup is unreadable; skipped")
                section.restore(None)
        return warnings

    def remap_surfaces(self, mapping: dict[int, int | None]) -> list[str]:
        """Remap every section and return the removals.

        Args:
            mapping: Old surface number to new number, or None if deleted.
        """
        removals: list[str] = []
        for section in self._sections.values():
            removals.extend(section.remap_surfaces(mapping))
        return removals
