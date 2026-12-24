"""Per-surface sensitivity heat of the tolerancing setup.

Turns the last sensitivity run into one value per lens surface, which the Lens
Editor and the Surface Inspector paint. The hue is the warm amber to red ramp
of the tolerancing workspace, never the accent color.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QPainter

from optiland_gui.services.tolerance_tables import TYPE_LABELS, target_label
from optiland_gui.theme.tokens import HEAT_RAMP

if TYPE_CHECKING:
    from PySide6.QtCore import QRect

HEAT_LOW, HEAT_HIGH = (QColor(value) for value in HEAT_RAMP)

#: Tolerance types shown in a Lens Editor column; the others use the comment one.
_COLUMN_OF_TYPE = {
    "radius": "COL_RADIUS",
    "fringes": "COL_RADIUS",
    "thickness": "COL_THICKNESS",
    "index": "COL_MATERIAL",
    "abbe": "COL_MATERIAL",
    "conic": "COL_CONIC",
}


def column_attribute(tolerance_type: str) -> str:
    """Return the connector column constant name a tolerance belongs to.

    Args:
        tolerance_type: A tolerance registry key.
    """
    return _COLUMN_OF_TYPE.get(tolerance_type, "COL_COMMENT")


def target_surfaces(target: dict) -> list[int]:
    """Return the surface numbers a tolerance target covers.

    Args:
        target: Target keyword arguments of a tolerance row.
    """
    first, last = target.get("first"), target.get("last")
    if first is not None and last is not None:
        return list(range(int(first), int(last) + 1))
    return [
        int(value)
        for key, value in target.items()
        if (key == "surface_number" or key.endswith("_surface_idx"))
        and value is not None
    ]


def heat_color(level: float, stale: bool = False) -> QColor:
    """Return the ramp color of a heat level.

    Args:
        level: 0 (amber) to 1 (red).
        stale: Desaturate, for results that no longer match the lens.
    """
    level = min(max(level, 0.0), 1.0)
    low, high = HEAT_LOW, HEAT_HIGH
    color = QColor(
        round(low.red() + (high.red() - low.red()) * level),
        round(low.green() + (high.green() - low.green()) * level),
        round(low.blue() + (high.blue() - low.blue()) * level),
    )
    if stale:
        hue, saturation, value, _ = color.getHsv()
        color.setHsv(hue, saturation // 5, value * 3 // 4)
    return color


def paint_heat_bar(painter: QPainter, rect: QRect, level: float, stale: bool) -> None:
    """Fill a gutter bar; stale bars are desaturated and hatched.

    Args:
        painter: Active painter.
        rect: Area of the bar.
        level: 0 to 1.
        stale: Whether the result is out of date.
    """
    painter.fillRect(rect, heat_color(level, stale))
    if stale:
        painter.fillRect(rect, QBrush(QColor(0, 0, 0, 160), Qt.BrushStyle.BDiagPattern))


@dataclass
class SurfaceHeat:
    """Tolerance information of one surface.

    Attributes:
        level: Position on the color ramp relative to the hottest surface, or
            None without a sensitivity result for its tolerances.
        percent: Share of the RSS sum of squares in percent, or None.
        entries: ``(tolerance type, tooltip line)`` per tolerance.
        stale: Whether the sensitivity result is out of date.
    """

    level: float | None = None
    percent: float | None = None
    entries: list[tuple[str, str]] = field(default_factory=list)
    stale: bool = False

    def tooltip(self) -> str:
        """Return the tolerances and their contributions."""
        head = "Tolerances"
        if self.percent is not None:
            head += f" · {self.percent:.0f}% of RSS"
        if self.stale:
            head += " (out of date)"
        return "\n".join([head, *(line for _, line in self.entries)])


def _squared_changes(data: Any, criterion: str | None) -> dict[str, float]:
    """Return the squared worst change per row uid, empty without a result.

    Args:
        data: The last sensitivity result, or None.
        criterion: The selected criterion uid, or None.
    """
    if data is None or criterion is None:
        return {}
    return {
        uid: change * change for uid, change in data.worst_changes(criterion).items()
    }


def _tolerance_line(row: Any, square: float | None, total: float) -> str:
    """Return the tooltip line of a tolerance row.

    Args:
        row: The tolerance row.
        square: Its squared worst change, or None without a result.
        total: Sum of the finite squares.
    """
    line = f"± {TYPE_LABELS.get(row.type, row.type)} {target_label(row.target)}"
    if square is None:
        return line
    if not math.isfinite(square):
        return line + ": could not be evaluated"
    return line + f": {100 * square / total if total else 0.0:.1f}%"


def _assign_levels(
    surfaces: dict[int, SurfaceHeat], sums: dict[int, float], total: float
) -> None:
    """Set each surface's color level and share of the RSS in place.

    Args:
        surfaces: Heat per surface number.
        sums: Squared change per surface number.
        total: Sum of the finite squares of all rows.
    """
    largest = max((v for v in sums.values() if math.isfinite(v)), default=0.0)
    for index, value in sums.items():
        heat = surfaces[index]
        if not math.isfinite(value):
            heat.level = 1.0
        else:
            heat.level = value / largest if largest else 0.0
            heat.percent = 100 * value / total if total else 0.0


class ToleranceHeat(QObject):
    """Computes the heat of each surface from the tolerancing service.

    Args:
        service: The tolerancing service.
        connector: The GUI connector, watched for lens changes.
        parent: Qt parent.
    """

    changed = Signal()

    def __init__(
        self, service: Any, connector: Any = None, parent: QObject | None = None
    ) -> None:
        super().__init__(parent)
        self.service = service
        self._enabled = True
        self._cache: dict[int, SurfaceHeat] | None = None
        for name in (
            "setupChanged",
            "sensitivityReady",
            "criterionSelected",
            "staleChanged",
        ):
            signal = getattr(service, name, None)
            if signal is not None:
                signal.connect(self.invalidate)
        document = getattr(connector, "document_state", None)
        if document is not None:
            document.committed.connect(self.invalidate)

    @property
    def enabled(self) -> bool:
        """Whether heat is shown."""
        return self._enabled

    def set_enabled(self, enabled: bool) -> None:
        """Show or hide the heat.

        Args:
            enabled: New state.
        """
        if bool(enabled) != self._enabled:
            self._enabled = bool(enabled)
            self.changed.emit()

    def invalidate(self, *_args: Any) -> None:
        """Recompute on next use and tell the views."""
        self._cache = None
        self.changed.emit()

    def surface(self, index: int) -> SurfaceHeat | None:
        """Return the heat of a surface, or None if off or not toleranced.

        Args:
            index: Surface number.
        """
        if not self._enabled:
            return None
        if self._cache is None:
            self._cache = self._compute()
        return self._cache.get(index)

    def _compute(self) -> dict[int, SurfaceHeat]:
        data = self.service.last_sensitivity
        squares = _squared_changes(data, self.service.selected_criterion)
        total = sum(v for v in squares.values() if math.isfinite(v))
        stale = bool(data is not None and self.service.is_result_stale(data))

        surfaces: dict[int, SurfaceHeat] = {}
        sums: dict[int, float] = {}
        for row in self.service.setup.rows:
            if not row.enabled:
                continue
            square = squares.get(row.uid)
            line = _tolerance_line(row, square, total)
            covered = target_surfaces(row.target)
            for index in covered:
                heat = surfaces.setdefault(index, SurfaceHeat(stale=stale))
                heat.entries.append((row.type, line))
                if square is not None:
                    # split an element's share, so the surfaces sum to 100 %
                    sums[index] = sums.get(index, 0.0) + square / len(covered)
        _assign_levels(surfaces, sums, total)
        return surfaces
