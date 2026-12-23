"""How close a value is to its limit, as a small painted gauge.

The limit is a tick at a fixed place, and numbers grow to the right. The
allowed side is a thick band, the other side a thin line. A value that meets
the limit is a disc, one that misses it a diamond, and one that misses it by
more than the scale an arrowhead at the edge. Shape and place carry the
meaning, so the gauge also reads without color.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QSizePolicy, QWidget

from optiland_gui.theme.engine import current_theme

if TYPE_CHECKING:
    from PySide6.QtGui import QPaintEvent

_RADIUS = 5.0
_HALO = 2.0
_STALE_OPACITY = 0.45
_STATUS_TOKEN = {"pass": "success", "fail": "danger", "error": "warning"}


def gauge_position(entry: dict[str, Any]) -> float:
    """Return where a value sits on the gauge, from -1 (left) to 1 (right).

    A single limit is at 0 and the scale ends where the value is off by the
    size of the limit. The limits of a range are at -0.5 and 0.5.

    Args:
        entry: One result of ``SpecReport.to_dict()``.
    """
    low, high = entry["min"], entry["max"]
    relative = entry["relative_margin"]
    if low is None:
        position = -relative
    elif high is None:
        position = relative
    else:
        side = 1 if entry["value"] >= (low + high) / 2 else -1
        position = side * (1 - relative) / 2
    return max(-1.0, min(1.0, position))


class MarginGauge(QWidget):
    """Paints one result; empty until :meth:`set_result` gets a value."""

    def __init__(self, parent: QWidget | None = None) -> None:
        """Create an empty gauge.

        Args:
            parent: Optional parent widget.
        """
        super().__init__(parent)
        self._entry: dict[str, Any] | None = None
        self._stale = False
        self.position = 0.0
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setFixedHeight(20)
        self.setMinimumWidth(90)

    def sizeHint(self) -> QSize:
        """Return the preferred size."""
        return QSize(180, 20)

    def set_result(self, entry: dict[str, Any] | None) -> None:
        """Show a result, or nothing if it has no value.

        Args:
            entry: One result of ``SpecReport.to_dict()``, or None.
        """
        usable = entry is not None and entry["relative_margin"] is not None
        self._entry = entry if usable else None
        self.position = gauge_position(entry) if usable else 0.0
        self.update()

    def set_stale(self, stale: bool) -> None:
        """Dim the gauge while its value is being recalculated."""
        if stale != self._stale:
            self._stale = stale
            self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        """Paint the scale, the limit and the value."""
        if self._entry is None:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self._stale:
            painter.setOpacity(_STALE_OPACITY)
        self._paint_scale(painter)
        self._paint_marker(painter)
        painter.end()

    def _x(self, position: float) -> float:
        margin = _RADIUS + _HALO + 1
        return self.width() / 2 + position * (self.width() / 2 - margin)

    def _paint_scale(self, painter: QPainter) -> None:
        theme = current_theme()
        middle = self.height() / 2
        low, high = self._entry["min"], self._entry["max"]
        two_sided = low is not None and high is not None
        ticks = (-0.5, 0.5) if two_sided else (0.0,)
        start = -1.0 if low is None else ticks[0]
        end = 1.0 if high is None else ticks[-1]
        painter.setPen(QPen(theme.color("text-muted"), 1.0))
        painter.drawLine(QPointF(self._x(-1), middle), QPointF(self._x(1), middle))
        band = QRectF(
            QPointF(self._x(start), middle - 3), QPointF(self._x(end), middle + 3)
        )
        painter.setPen(Qt.PenStyle.NoPen)
        # Opaque first, so that the band looks the same on a selected row.
        painter.setBrush(theme.color("surface-1"))
        painter.drawRoundedRect(band, 3, 3)
        fill = QColor(theme.color("success"))
        fill.setAlphaF(0.45)
        painter.setBrush(fill)
        painter.drawRoundedRect(band, 3, 3)
        painter.setBrush(theme.color("text-primary"))
        for tick in ticks:
            painter.drawRect(QRectF(self._x(tick) - 1, middle - 9, 2, 18))

    def _paint_marker(self, painter: QPainter) -> None:
        theme = current_theme()
        status = self._entry["status"]
        middle = self.height() / 2
        x = self._x(self.position)
        painter.setBrush(theme.color(_STATUS_TOKEN[status]))
        painter.setPen(QPen(theme.color("surface-0"), _HALO))
        size = _RADIUS + 1
        if status == "pass":
            painter.drawEllipse(QPointF(x, middle), size, size)
            return
        if abs(self.position) >= 1:
            tip = size if self.position > 0 else -size
            points = [(tip, 0), (-tip, -size), (-tip, size)]
        else:
            size += 1
            points = [(0, -size), (size, 0), (0, size), (-size, 0)]
        painter.drawPolygon(
            QPolygonF([QPointF(x + dx, middle + dy) for dx, dy in points])
        )


class StatusMark(QWidget):
    """A check, a cross, an exclamation mark or an empty ring for a status."""

    def __init__(self, size: int = 18, parent: QWidget | None = None) -> None:
        """Create a mark without a status.

        Args:
            size: Edge length in pixels.
            parent: Optional parent widget.
        """
        super().__init__(parent)
        self._status = ""
        self._stale = False
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setFixedSize(size, size)

    def set_status(self, status: str, stale: bool = False) -> None:
        """Show ``"pass"``, ``"fail"``, ``"error"`` or ``""`` for no result."""
        self._status, self._stale = status, stale
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        """Paint the mark."""
        theme = current_theme()
        side = float(self.width())
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self._stale:
            painter.setOpacity(_STALE_OPACITY)
        circle = QRectF(1, 1, side - 2, side - 2)
        if not self._status:
            painter.setPen(QPen(theme.color("text-muted"), 1.5))
            painter.drawEllipse(circle.adjusted(1, 1, -1, -1))
            return
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(theme.color(_STATUS_TOKEN[self._status]))
        painter.drawEllipse(circle)
        pen = QPen(theme.color("surface-0"), side / 9)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        strokes = {
            "pass": [[(0.29, 0.52), (0.44, 0.67), (0.71, 0.36)]],
            "fail": [[(0.34, 0.34), (0.66, 0.66)], [(0.66, 0.34), (0.34, 0.66)]],
            "error": [[(0.5, 0.26), (0.5, 0.55)], [(0.5, 0.73), (0.5, 0.735)]],
        }
        for stroke in strokes[self._status]:
            painter.drawPolyline([QPointF(x * side, y * side) for x, y in stroke])
