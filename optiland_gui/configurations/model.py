"""The table of values that differ between the configurations of a lens.

Pure data: no Qt and no optics. The active configuration has no cells, because
its values are in the open lens and its variables are in the optimization setup.
Storing them here as well would let the two disagree after an edit elsewhere.
"""

from __future__ import annotations

import math
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any


def _number(value: Any, what: str) -> float:
    """Return ``value`` as a float, refusing everything that is not a number."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{what} must be a number.")
    if math.isnan(value):
        raise ValueError(f"{what} is not a number.")
    return float(value)


def _limit(value: Any) -> float | None:
    return None if value is None else _number(value, "A bound")


def _text(value: Any, what: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{what} must be a text.")
    return value


@dataclass(frozen=True)
class Freedom:
    """Bounds of a cell that the optimizer may change.

    Attributes:
        min_val: Lower bound, None if there is none.
        max_val: Upper bound, None if there is none.
    """

    min_val: float | None = None
    max_val: float | None = None


@dataclass(frozen=True)
class Cell:
    """The value of one parameter in one inactive configuration.

    Attributes:
        value: The value. Infinity is allowed, for example for a radius.
        freedom: Bounds of a free cell, None if the cell is fixed.
    """

    value: float
    freedom: Freedom | None = None

    def __post_init__(self) -> None:
        """Refuse a value that no lens can hold."""
        _number(self.value, "The value of a cell")

    def to_dict(self) -> dict:
        """Return a JSON-serializable copy."""
        data: dict = {"value": self.value}
        if self.freedom is not None:
            data["free"] = [self.freedom.min_val, self.freedom.max_val]
        return data

    @classmethod
    def from_dict(cls, data: Mapping) -> Cell:
        """Restore a cell.

        Raises:
            ValueError: If the data is malformed.
        """
        free = data.get("free")
        if free is None:
            return cls(_number(data["value"], "The value of a cell"))
        low, high = free
        freedom = Freedom(_limit(low), _limit(high))
        return cls(_number(data["value"], "The value of a cell"), freedom)


@dataclass(frozen=True)
class ParameterKey:
    """Identifies a parameter of the lens.

    Attributes:
        kind: Name of the provider that reads and writes it, e.g. ``"surface"``.
        name: Name within the kind, e.g. ``"thickness"`` or ``"coeff:2"``.
        surface: Surface number, None for a parameter of the whole system.
    """

    kind: str
    name: str
    surface: int | None = None


@dataclass(frozen=True)
class ParameterRow:
    """A parameter that differs between configurations.

    Attributes:
        key: The parameter.
        label: Its name without the surface number. Kept so that the row still
            has a name when the lens has no such parameter any more.
    """

    key: ParameterKey
    label: str = ""

    @property
    def place(self) -> str:
        """The name with the surface, such as ``"Thickness, S5"``."""
        label = self.label or self.key.name
        return label if self.key.surface is None else f"{label}, S{self.key.surface}"


@dataclass(frozen=True)
class Configuration:
    """One column of the table.

    Attributes:
        id: Stable identifier, never reused.
        name: Display name.
        weight: Factor on the weight of every goal of this configuration.
        enabled: Whether it takes part in the joint optimization.
    """

    id: str
    name: str
    weight: float = 1.0
    enabled: bool = True

    def __post_init__(self) -> None:
        """Refuse what the optimizer or the file could not handle."""
        _text(self.id, "The id of a configuration")
        _text(self.name, "The name of a configuration")
        if not 0 <= _number(self.weight, "The weight") < math.inf:
            raise ValueError("The weight of a configuration cannot be negative.")
        if not isinstance(self.enabled, bool):
            raise ValueError("A configuration is either enabled or not.")

    @classmethod
    def new(cls, name: str) -> Configuration:
        """Return a configuration with a new identifier."""
        return cls(uuid.uuid4().hex[:12], name)


#: The cells of one configuration.
Column = Mapping[ParameterKey, Cell]


@dataclass(frozen=True)
class ConfigurationSet:
    """The configurations of a lens; every edit returns a new set.

    Attributes:
        configurations: The columns, in display order.
        active_id: The configuration that is open in the document.
        rows: The parameters that differ, in display order.
        cells: Values of the inactive configurations by parameter and id.
    """

    configurations: tuple[Configuration, ...]
    active_id: str
    rows: tuple[ParameterRow, ...] = ()
    cells: Mapping[tuple[ParameterKey, str], Cell] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Check the invariants.

        Raises:
            ValueError: If the active configuration is missing, an id or a row
                occurs twice, a single configuration has rows, or the cells are
                not exactly those of the inactive configurations.
        """
        ids = [c.id for c in self.configurations]
        keys = [row.key for row in self.rows]
        if self.active_id not in ids:
            raise ValueError("The active configuration does not exist.")
        if len(set(ids)) != len(ids) or len(set(keys)) != len(keys):
            raise ValueError("A configuration or a row occurs twice.")
        if self.is_single and keys:
            raise ValueError("A single configuration has no rows.")
        inactive = [i for i in ids if i != self.active_id]
        if set(self.cells) != {(key, i) for key in keys for i in inactive}:
            raise ValueError("The cells do not match the inactive configurations.")
        object.__setattr__(self, "cells", dict(self.cells))

    @classmethod
    def single(cls, name: str = "Configuration 1") -> ConfigurationSet:
        """Return the set of a lens that has no configurations."""
        only = Configuration.new(name)
        return cls((only,), only.id)

    # ------------------------------------------------------------------
    # Reading
    # ------------------------------------------------------------------

    @property
    def is_single(self) -> bool:
        """Whether there is only one configuration."""
        return len(self.configurations) == 1

    @property
    def active(self) -> Configuration:
        """The configuration that is open in the document."""
        return self.configuration(self.active_id)

    @property
    def keys(self) -> tuple[ParameterKey, ...]:
        """The parameters that differ, in display order."""
        return tuple(row.key for row in self.rows)

    def configuration(self, configuration_id: str) -> Configuration:
        """Return a configuration.

        Raises:
            ValueError: If there is none with this id.
        """
        for configuration in self.configurations:
            if configuration.id == configuration_id:
                return configuration
        raise ValueError(f"There is no configuration {configuration_id!r}.")

    def column(self, configuration_id: str) -> dict[ParameterKey, Cell]:
        """Return the cells of an inactive configuration.

        Raises:
            ValueError: If the configuration is active or does not exist.
        """
        self._require_inactive(configuration_id)
        return {key: self.cells[key, configuration_id] for key in self.keys}

    def _require_inactive(self, configuration_id: str) -> None:
        self.configuration(configuration_id)
        if configuration_id == self.active_id:
            raise ValueError("The active configuration is in the lens.")

    # ------------------------------------------------------------------
    # Columns
    # ------------------------------------------------------------------

    def add(
        self, configuration: Configuration, column: Column, index: int | None = None
    ) -> ConfigurationSet:
        """Insert an inactive configuration.

        Args:
            configuration: The new configuration.
            column: Its cells, one for each row.
            index: Its position, None for the end.
        """
        columns = list(self.configurations)
        columns.insert(len(columns) if index is None else index, configuration)
        added = {(key, configuration.id): cell for key, cell in column.items()}
        return replace(
            self, configurations=tuple(columns), cells={**self.cells, **added}
        )

    def remove(self, configuration_id: str) -> ConfigurationSet:
        """Remove an inactive configuration, and all rows if one is left.

        Raises:
            ValueError: If the configuration is active. Activate another first.
        """
        self._require_inactive(configuration_id)
        kept = tuple(c for c in self.configurations if c.id != configuration_id)
        cells = {k: cell for k, cell in self.cells.items() if k[1] != configuration_id}
        rows = self.rows if len(kept) > 1 else ()
        return replace(self, configurations=kept, rows=rows, cells=cells)

    def move(self, configuration_id: str, index: int) -> ConfigurationSet:
        """Move a configuration to another position."""
        moved = self.configuration(configuration_id)
        columns = [c for c in self.configurations if c is not moved]
        columns.insert(index, moved)
        return replace(self, configurations=tuple(columns))

    def update(self, configuration_id: str, **changes: Any) -> ConfigurationSet:
        """Change the name, weight or enabled state of a configuration.

        Args:
            configuration_id: The configuration.
            **changes: New values of :class:`Configuration` attributes.

        Raises:
            ValueError: If a value is not allowed or the id would change.
        """
        old = self.configuration(configuration_id)
        new = replace(old, **changes)
        if new.id != old.id:
            raise ValueError("The id of a configuration cannot change.")
        columns = tuple(new if c is old else c for c in self.configurations)
        return replace(self, configurations=columns)

    def activate(self, configuration_id: str, leaving: Column) -> ConfigurationSet:
        """Make another configuration the active one.

        Args:
            configuration_id: The inactive configuration to activate. Its cells
                leave the table; read them with :meth:`column` first.
            leaving: The cells of the present active configuration, one for
                each row.
        """
        self._require_inactive(configuration_id)
        cells = {k: cell for k, cell in self.cells.items() if k[1] != configuration_id}
        cells.update({(key, self.active_id): cell for key, cell in leaving.items()})
        return replace(self, active_id=configuration_id, cells=cells)

    # ------------------------------------------------------------------
    # Rows
    # ------------------------------------------------------------------

    def add_row(self, row: ParameterRow, cell: Cell) -> ConfigurationSet:
        """Let a parameter differ; it starts with one value everywhere.

        Args:
            row: The parameter.
            cell: The cell of every inactive configuration.
        """
        added = {
            (row.key, c.id): cell for c in self.configurations if c.id != self.active_id
        }
        return replace(self, rows=(*self.rows, row), cells={**self.cells, **added})

    def remove_row(self, key: ParameterKey) -> ConfigurationSet:
        """Share a parameter again; the active value holds for all."""
        rows = tuple(row for row in self.rows if row.key != key)
        cells = {k: cell for k, cell in self.cells.items() if k[0] != key}
        return replace(self, rows=rows, cells=cells)

    def set_cell(
        self, key: ParameterKey, configuration_id: str, cell: Cell
    ) -> ConfigurationSet:
        """Replace a cell of an inactive configuration."""
        self._require_inactive(configuration_id)
        return replace(self, cells={**self.cells, (key, configuration_id): cell})

    def remap_surfaces(self, mapping: Mapping[int, int | None]) -> ConfigurationSet:
        """Move rows with their surfaces and drop those of deleted ones.

        Args:
            mapping: Old surface number to new number, or None if deleted.
                Numbers that are absent are unchanged.
        """
        keys = {}
        for key in self.keys:
            surface = mapping.get(key.surface, key.surface)
            if key.surface is None or surface is not None:
                keys[key] = replace(key, surface=surface)
        rows = tuple(replace(r, key=keys[r.key]) for r in self.rows if r.key in keys)
        cells = {(keys[k], i): c for (k, i), c in self.cells.items() if k in keys}
        return replace(self, rows=rows, cells=cells)

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        """Return a JSON-serializable copy."""
        rows = []
        for row in self.rows:
            cells = {i: c.to_dict() for (k, i), c in self.cells.items() if k == row.key}
            rows.append({**vars(row.key), "label": row.label, "cells": cells})
        return {
            "active": self.active_id,
            "configurations": [dict(vars(c)) for c in self.configurations],
            "rows": rows,
        }

    @classmethod
    def from_dict(cls, data: Mapping) -> ConfigurationSet:
        """Restore a set.

        Args:
            data: Output of :meth:`to_dict`. Unknown keys are ignored.

        Raises:
            ValueError: If the data is malformed.
        """
        try:
            configurations = tuple(
                Configuration(c["id"], c["name"], c["weight"], c["enabled"])
                for c in data["configurations"]
            )
            rows, cells = [], {}
            for entry in data["rows"]:
                row = _parse_row(entry)
                rows.append(row)
                for configuration_id, cell in entry["cells"].items():
                    cells[row.key, configuration_id] = Cell.from_dict(cell)
            return cls(configurations, data["active"], tuple(rows), cells)
        except (AttributeError, KeyError, TypeError) as exc:
            raise ValueError(f"Malformed configurations: {exc!r}") from exc


def _parse_row(entry: Mapping) -> ParameterRow:
    surface = entry["surface"]
    if surface is not None and type(surface) is not int:
        raise ValueError("The surface of a row must be a whole number.")
    kind, name = _text(entry["kind"], "The kind"), _text(entry["name"], "The name")
    return ParameterRow(ParameterKey(kind, name, surface), str(entry["label"]))
