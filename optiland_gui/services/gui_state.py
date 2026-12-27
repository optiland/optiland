"""Registry of GUI state that travels with a lens.

Each section (optimization setup, tolerancing setup) captures itself to a
JSON-serializable dict. The registry combines them under the lens file's
``"gui"`` key and in undo history.
"""

from __future__ import annotations

import logging
from typing import Protocol

logger = logging.getLogger(__name__)

_NEWER = "Saved GUI setup is from a newer version and was skipped"


def _screen_payload(
    name: str, section: GuiStateSection, payload: object, warnings: list[str]
) -> object | None:
    """Return a section's payload if it is readable and not newer, else None.

    Args:
        name: Section name.
        section: The section.
        payload: Its saved state.
        warnings: Receives the reason a payload is skipped.
    """
    schema = payload.get("schema") if isinstance(payload, dict) else None
    if not isinstance(schema, int):
        warnings.append(f"Saved {name} setup is unreadable; skipped")
        return None
    if schema > section.schema:
        if _NEWER not in warnings:
            warnings.append(_NEWER)
        return None
    return payload


class GuiStateSection(Protocol):
    """One named part of the GUI state.

    Attributes:
        name: Key of the section, e.g. ``"tolerancing"``.
        schema: Version of the data ``capture`` returns.

    A section may set ``optional = True``. Nothing is saved for it while
    ``capture`` returns an empty dict, so lenses that do not use it keep their
    files unchanged.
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
            captured = section.capture()
            if captured or not getattr(section, "optional", False):
                data[name] = {**captured, "schema": section.schema}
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
        data = self._screen_document(data, warnings)
        for name, section in self._sections.items():
            payload = None if data is None else data.get(name)
            if payload is not None:
                payload = _screen_payload(name, section, payload, warnings)
            try:
                section.restore(payload)
            except Exception:
                logger.warning("Could not restore %s setup", name, exc_info=True)
                warnings.append(f"Saved {name} setup is unreadable; skipped")
                section.restore(None)
        return warnings

    def _screen_document(self, data: object, warnings: list[str]) -> dict | None:
        """Return ``data`` if it is a readable, known-version document, else None.

        Args:
            data: The saved state.
            warnings: Receives the reason a document is skipped.
        """
        if data is None:
            return None
        schema = data.get("schema") if isinstance(data, dict) else None
        if not isinstance(schema, int):
            warnings.append("Saved GUI setup is unreadable and was skipped")
            return None
        if schema > self.SCHEMA:
            warnings.append(_NEWER)
            return None
        return data

    def remap_surfaces(self, mapping: dict[int, int | None]) -> list[str]:
        """Remap every section and return the removals.

        Args:
            mapping: Old surface number to new number, or None if deleted.
        """
        removals: list[str] = []
        for section in self._sections.values():
            removals.extend(section.remap_surfaces(mapping))
        return removals
