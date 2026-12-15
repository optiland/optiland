"""Grade tables of tolerance sizes: parsing, storage and percentage handling.

Re-exported by :mod:`optiland_gui.services.tolerance_tables`. Only
``QSettings`` is used, to store the user's own tables.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from optiland.tolerancing.presets import SCOPES

from .tolerancing_model import DISTRIBUTIONS
from .tolerancing_units import UNITS, family_of

if TYPE_CHECKING:
    from collections.abc import Iterable

    from PySide6.QtCore import QSettings

EXAMPLE_TABLES_PATH = (
    Path(__file__).resolve().parent.parent
    / "resources"
    / "tolerancing"
    / "example_tables.json"
)
USER_TABLES_KEY = "Tolerancing/UserTables"

_ENTRY_KEYS = {"limit", "minus", "plus", "distribution", "display_unit"}


@dataclass
class GradeTable:
    """A named table of tolerance sizes per type.

    Attributes:
        name: Table name.
        values: Type to a number (core units) or an entry dict with ``limit`` or
            ``minus``/``plus``, ``distribution`` and ``display_unit``. With a
            percentage ``display_unit`` the limits are percent of nominal.
        description: Free text.
        source: ``url``, ``publisher`` and ``accessed`` for example tables.
        builtin: True for the shipped examples, which cannot be edited.
    """

    name: str
    values: dict = field(default_factory=dict)
    description: str = ""
    source: dict | None = None
    builtin: bool = False

    def to_dict(self) -> dict:
        """Return the JSON form of the table."""
        data = {
            "name": self.name,
            "description": self.description,
            "values": dict(self.values),
        }
        if self.source:
            data["source"] = dict(self.source)
        return data

    @property
    def banner(self) -> str:
        """The warning shown before an example table is applied."""
        if not self.source:
            return ""
        return (
            "Example — replace with your vendor's values. Source: "
            f"{self.source.get('publisher', '?')}, accessed "
            f"{self.source.get('accessed', '?')}."
        )


def _check_entry(name: str, entry: Any) -> None:
    """Validate one ``values`` entry of a table.

    Args:
        name: The tolerance type.
        entry: A number or an entry dict.

    Raises:
        ValueError: If the type or the entry is not usable.
    """
    if name not in SCOPES:
        raise ValueError(f"Unknown tolerance type {name!r}.")
    if isinstance(entry, int | float):
        return
    if not isinstance(entry, dict) or set(entry) - _ENTRY_KEYS:
        raise ValueError(f"Bad entry for {name!r}.")
    if "limit" not in entry and not {"minus", "plus"} <= set(entry):
        raise ValueError(f"Entry {name!r} needs 'limit' or 'minus' and 'plus'.")
    for key in ("limit", "minus", "plus"):
        if key in entry and not isinstance(entry[key], int | float):
            raise ValueError(f"Entry {name!r}: {key} must be a number.")
    if entry.get("distribution", "normal") not in DISTRIBUTIONS:
        raise ValueError(f"Entry {name!r}: unknown distribution.")


def parse_table(data: Any, builtin: bool = False) -> GradeTable:
    """Validate and build a table from its JSON form.

    Args:
        data: ``{"name": ..., "values": {...}, ...}``.
        builtin: Whether it is a shipped example.

    Returns:
        The table.

    Raises:
        ValueError: If the data is not a usable table.
    """
    if not isinstance(data, dict) or not str(data.get("name", "")).strip():
        raise ValueError("A table needs a name.")
    values = data.get("values")
    if not isinstance(values, dict):
        raise ValueError("A table needs a 'values' mapping.")
    for name, entry in values.items():
        _check_entry(name, entry)
    source = data.get("source")
    return GradeTable(
        name=str(data["name"]).strip(),
        values=dict(values),
        description=str(data.get("description", "")),
        source=dict(source) if isinstance(source, dict) else None,
        builtin=builtin,
    )


def load_example_tables(path: Path = EXAMPLE_TABLES_PATH) -> list[GradeTable]:
    """Return the shipped example tables.

    Args:
        path: The JSON file.
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    return [parse_table(entry, builtin=True) for entry in data["tables"]]


def load_user_tables(settings: QSettings) -> list[GradeTable]:
    """Return the user's tables, skipping unreadable ones.

    Args:
        settings: Where they are stored.
    """
    try:
        entries = json.loads(settings.value(USER_TABLES_KEY, "[]") or "[]")
    except (TypeError, ValueError):
        return []
    tables = []
    for entry in entries if isinstance(entries, list) else []:
        try:
            tables.append(parse_table(entry))
        except ValueError:
            continue
    return tables


def save_user_tables(settings: QSettings, tables: Iterable[GradeTable]) -> None:
    """Store the user's tables.

    Args:
        settings: Where to store them.
        tables: All user tables.
    """
    settings.setValue(USER_TABLES_KEY, json.dumps([t.to_dict() for t in tables]))


def prepare_table(values: dict) -> tuple[dict, dict[str, tuple[float, float]]]:
    """Split a table into what the core takes and the percentage entries.

    Percentage entries are expanded with a placeholder limit of 1 and scaled
    afterwards by ``scale_percent_rows``.

    Args:
        values: ``GradeTable.values``.

    Returns:
        ``(core table, type to (minus percent, plus percent))``.
    """
    core, percents = {}, {}
    for name, entry in values.items():
        if not isinstance(entry, dict):
            core[name] = float(entry)
            continue
        unit = entry.get("display_unit")
        clean = {k: v for k, v in entry.items() if k != "display_unit"}
        family = family_of(name)
        if any(u.of_nominal and u.key == unit for u in UNITS.get(family, ())):
            limit = clean.pop("limit", None)
            minus = clean.pop("minus", None if limit is None else -abs(limit))
            plus = clean.pop("plus", None if limit is None else abs(limit))
            percents[name] = (float(minus), float(plus))
            clean["limit"] = 1.0
        core[name] = clean
    return core, percents
