"""What the cells and headers of the configuration table show.

Each function returns the item data by role, so that text, colour, hint and
the exact value of one kind of cell stand together.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import Qt

from optiland_gui.theme.engine import current_theme

from .free_gauge import GAUGE_ROLE, GaugeCell

if TYPE_CHECKING:
    from optiland_gui.configurations.model import Cell, Configuration

TITLE = "title"
PARAMETER = "parameter"
GOAL = "goal"
RESULT = "result"
#: Item data role: whether the optimizer can change the value.
FREEABLE_ROLE = int(Qt.ItemDataRole.UserRole) + 42

#: Name, label and number format of each result row.
RESULTS = (
    ("efl", "EFL, mm", ".3f"),
    ("fno", "F-number", ".3f"),
    ("rms_spot", "Largest RMS spot, µm", ".4g"),
    ("total_track", "Total track, mm", ".3f"),
    ("merit", "Merit", ".4g"),
)
_FORMATS = {name: text for name, _, text in RESULTS}
_OFF = "off"
_NONE = "–"

_TEXT = Qt.ItemDataRole.DisplayRole
_EXACT = Qt.ItemDataRole.EditRole
_HINT = Qt.ItemDataRole.ToolTipRole
_COLOR = Qt.ItemDataRole.ForegroundRole

Look = dict[int, Any]


@dataclass(frozen=True)
class TableRow:
    """One row of the table.

    Attributes:
        kind: :data:`TITLE`, :data:`PARAMETER`, :data:`GOAL` or :data:`RESULT`.
        label: Text in front of the row.
        key: The ``ParameterKey``, the index of the goal or the
            name of the result.
        reason: Why the lens cannot use a parameter now, or ``""``.
        unit: Unit of a parameter, may be empty.
        freeable: Whether the optimizer can change a parameter.
    """

    kind: str
    label: str
    key: Any = None
    reason: str = ""
    unit: str = ""
    freeable: bool = False


def _muted(muted: bool) -> Any:
    return current_theme().color("text-muted") if muted else None


def parameter_look(row: TableRow, cell: Cell | None) -> Look:
    """Return the look of a parameter value, None if the lens has no value."""
    look = {_TEXT: _NONE, _HINT: row.reason, _COLOR: _muted(bool(row.reason))}
    if cell is None:
        return look
    look |= {
        _TEXT: _value_text(cell.value),
        _EXACT: repr(float(cell.value)),
        FREEABLE_ROLE: row.freeable,
    }
    if cell.freedom is not None:
        low, high = cell.freedom.min_val, cell.freedom.max_val
        gauge = GaugeCell(row.key.surface or 0, row.key.name, low, high)
        look[GAUGE_ROLE] = gauge
        look[_HINT] = row.reason or gauge.describe(cell.value)
    return look


def goal_look(goal: dict | None, own: bool) -> Look:
    """Return the look of a goal; one that is shared by all is muted.

    Args:
        goal: The goal as the configuration sees it, None if it is off.
        own: Whether the configuration has a goal value of its own.
    """
    if goal is None:
        return {_TEXT: _OFF, _COLOR: _muted(True)}
    target = goal.get("target")
    source = "Set for this configuration" if own else "Same as the shared operand"
    return {
        _TEXT: _goal_text(goal),
        _EXACT: "" if target is None else repr(float(target)),
        _HINT: f"{source} · weight {goal.get('weight', 1.0):g}",
        _COLOR: _muted(not own),
    }


def result_look(name: str, result: dict | None, stale: bool) -> Look:
    """Return the look of a result; one of an earlier lens is muted."""
    result = result or {}
    value = result.get("value")
    hint = "Updating…" if stale else None
    if "error" in result:
        hint = result["error"]
    elif result and value is None:
        hint = "There is no operand in this configuration."
    text = _NONE if value is None else format(value, _FORMATS[name])
    return {_TEXT: text, _EXACT: text, _HINT: hint, _COLOR: _muted(stale)}


def column_look(number: int, item: Configuration, active: bool) -> Look:
    """Return the look of a column header.

    Args:
        number: Position, from 1.
        item: The configuration.
        active: Whether it is open in the document.
    """
    notes = [item.name]
    if not item.enabled:
        notes.append("Not included in the optimization")
    if item.weight != 1.0:
        notes.append(f"Weight {item.weight:g}")
    notes.append("Open in the editor" if active else "Click to open it")
    return {
        _TEXT: f"{number} {item.name}",
        _HINT: "\n".join(notes),
        Qt.ItemDataRole.UserRole: item,
    }


def label_look(row: TableRow) -> Look:
    """Return the look of a row header."""
    full = f"{row.label}, {row.unit}" if row.unit else row.label
    return {_TEXT: row.label, _HINT: row.reason or full}


def _value_text(value: float) -> str:
    if value and math.isfinite(value) and abs(value) < 1e-3:
        return f"{value:.3e}"
    return f"{value:.4f}"


def _goal_text(goal: dict) -> str:
    if goal.get("target") is not None:
        return f"{goal['target']:.6g}"
    low, high = goal.get("min_val"), goal.get("max_val")
    if low is not None and high is not None:
        return f"{low:.6g} … {high:.6g}"
    if low is not None:
        return f"≥ {low:.6g}"
    return _NONE if high is None else f"≤ {high:.6g}"
