"""Plain-English texts for the numbers and messages of a spec report."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from optiland.design import metric_registry

_UNITS = {"um": "µm", "deg": "°"}
#: A pass closer to its limit than this is on the limit but for rounding.
_ON_LIMIT = 1e-5
_TINY = 1e-4
#: Reasons of the metrics that need more words outside a scripting context.
_REASONS = {
    "unreliable: caustic in direction space": (
        "neighboring rays cross, so the result is unreliable"
    ),
    "non-finite value": "the calculation gives no finite number",
}


@dataclass(frozen=True)
class FieldScale:
    """What a normalized field of 1 means for the current lens.

    Attributes:
        maximum: The largest field, in ``unit``.
        unit: ``"°"`` for a field angle, ``"mm"`` for a height.
    """

    maximum: float
    unit: str

    @classmethod
    def of(cls, report: dict[str, Any] | None) -> FieldScale:
        """Return the scale that the worker stored in a report."""
        if not report or not report.get("max_field"):
            return cls(0.0, "°")
        angle = report.get("field_type") == "angle"
        return cls(float(report["max_field"]), "°" if angle else "mm")

    def text(self, field: list[float]) -> str:
        """Return a normalized field in the unit of the lens."""
        x, y = (self.maximum * float(value) for value in field)
        if x == 0:
            return quantity(y, self.unit)
        return f"({quantity(x, self.unit)}, {quantity(y, self.unit)})"


def unit_symbol(unit: str) -> str:
    """Return the symbol to show for a metric unit."""
    return _UNITS.get(unit, unit)


def number(value: float) -> str:
    """Return a value with four significant digits."""
    return f"{value:.4g}".replace("-", "−")


def quantity(value: float, unit: str) -> str:
    """Return a value with its unit; ``%`` and ``°`` follow without a space."""
    space = "" if unit in ("", "%", "°") else " "
    return f"{number(value)}{space}{unit}"


def inline(text: str) -> str:
    """Return a text for use inside a sentence; ``"F-number"`` keeps its capital."""
    return text[:1].lower() + text[1:] if text[1:2].islower() else text


def parse_number(text: str) -> float:
    """Read a typed number.

    Raises:
        ValueError: With a sentence for the user, if it is not a finite number.
    """
    if "," in text:
        raise ValueError("Enter a number with a decimal point, such as 1.5.")
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not math.isfinite(value):
        raise ValueError("Enter a number, such as 1.5.")
    return value


def margin_text(entry: dict[str, Any]) -> str:
    """Say how far a value is from its limit, such as ``"3.2 µm over"``."""
    margin, relative = entry["margin"], entry["relative_margin"]
    if margin is None or relative is None:
        return ""
    if 0 <= relative < _ON_LIMIT:
        return "On the limit"
    unit = unit_symbol(entry["unit"])
    size = float(f"{abs(margin):.3g}")
    amount = quantity(size, unit)
    if size < _TINY:
        amount = f"Less than {quantity(_TINY, unit)}"
    if margin >= 0:
        return f"{amount} to spare"
    below = entry["min"] is not None and entry["value"] < entry["min"]
    return f"{amount} {'under' if below else 'over'}"


def location_text(entry: dict[str, Any], scale: FieldScale) -> str:
    """Say where in the field, spectrum or lens the worst value is."""
    worst = entry["worst"]
    if worst is None:
        return ""
    parts = []
    if worst["field"] is not None:
        on_axis = not any(worst["field"])
        parts.append("on axis" if on_axis else f"{scale.text(worst['field'])} field")
    every = entry["options"].get("wavelength") == "all"
    if every and worst["wavelength"] is not None:
        parts.append(quantity(worst["wavelength"], "µm"))
    if worst["detail"] and entry["status"] != "error":
        parts.append(worst["detail"])
    return ", ".join(parts)


def plain(message: str) -> str:
    """Return an error message without class names, metric keys or ASCII units."""
    match = re.match(r"(\w+(?:Error|Exception)): (.*)", message, re.DOTALL)
    if match:
        prefix = "" if match[1] == "ValueError" else "The calculation failed: "
        message = prefix + match[2]
    for metric in metric_registry:
        message = re.sub(rf"'?\b{metric.name}\b'?", metric.label, message)
    message = re.sub(r"(?<=\d) um\b", " µm", message).strip().rstrip(".")
    return f"{message[:1].upper()}{message[1:]}." if message else "It has no result."


def error_text(entry: dict[str, Any], scale: FieldScale) -> str:
    """Say in a sentence why a requirement could not be checked."""
    worst = entry["worst"]
    if worst is None or not worst["detail"]:
        return plain(entry["message"])
    reason = _REASONS.get(worst["detail"], worst["detail"])
    where = location_text(entry, scale)
    if not where:
        return plain(reason)
    joint = " " if where.startswith("on axis") else " at the "
    return plain(f"{reason}{joint}{where}")


def lens_problem(report: dict[str, Any] | None) -> str:
    """Return the first problem that keeps the lens from being evaluated."""
    for finding in (report or {}).get("diagnostics", ()):
        if finding["severity"] == "error":
            return plain(finding["message"])
    return ""


def conditions_text(report: dict[str, Any], scale: FieldScale) -> str:
    """Say at which fields and wavelengths the lens was checked."""
    fields = [scale.text(field) for field in report["fields"]]
    waves = [number(value) for value in report["wavelengths"]]
    return (
        f"Checked at field{'s' * (len(fields) > 1)} {_listed(fields)}, "
        f"wavelength{'s' * (len(waves) > 1)} {_listed(waves)} µm."
    )


def _listed(items: list[str]) -> str:
    if len(items) < 2:
        return "".join(items)
    return f"{', '.join(items[:-1])} and {items[-1]}"
