"""A compact, themed merit-history chart painted with QPainter.

The chart shows the merit on a log axis with decade gridlines, a smooth line
over a gradient area fill, a dashed start level, the best point and a halo on
the current value. It carries no toolkit chrome: no frame, toolbar or default
axes.
"""

from __future__ import annotations

import math
from typing import Any

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetricsF,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
)
from PySide6.QtWidgets import QSizePolicy, QWidget

ACCENT = "#007ACC"
GOOD = "#4CAF50"
FLOOR = 1e-300

_COLORS = {
    "dark": {"grid": "#3A3F44", "text": "#8D969F", "line": "#3EA6F2", "ref": "#8D969F"},
    "light": {
        "grid": "#E3E7EB",
        "text": "#6C757D",
        "line": "#0A78C2",
        "ref": "#8A949D",
    },
}

_SUPERSCRIPT = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def log_ticks(low: float, high: float) -> list[float]:
    """Return clean tick values for a log axis between ``low`` and ``high``.

    Whole decades when the range is wide, ``1, 2, 5`` multiples when narrow.

    Args:
        low: Smallest positive value shown.
        high: Largest value shown.
    """
    low = max(low, FLOOR)
    k0, k1 = math.floor(math.log10(low)), math.ceil(math.log10(high))
    multipliers = (1.0,) if k1 - k0 >= 4 else (1.0, 2.0, 5.0)
    ticks = [
        m * 10.0**k
        for k in range(k0, k1 + 1)
        for m in multipliers
        if low <= m * 10.0**k <= high
    ]
    if len(ticks) > 7:
        ticks = ticks[:: math.ceil(len(ticks) / 6)]
    return ticks


def format_log_tick(value: float) -> str:
    """Format a log-axis tick: plain numbers for 0.01-9999, powers of ten else."""
    if value <= 0:
        return "0"
    exponent = math.floor(math.log10(value) + 1e-9)
    mantissa = value / 10.0**exponent
    if 1e-2 <= value < 1e4:
        return f"{value:g}"
    base = "10" + str(exponent).translate(_SUPERSCRIPT)
    return base if abs(mantissa - 1.0) < 1e-6 else f"{mantissa:g}×{base}"


def nice_linear_ticks(high: float, count: int = 4) -> list[float]:
    """Return ``count`` or fewer clean tick values from 0 to ``high``."""
    if high <= 0:
        return [0.0]
    raw = high / max(count, 1)
    magnitude = 10.0 ** math.floor(math.log10(raw))
    step = next(m * magnitude for m in (1, 2, 5, 10) if m * magnitude >= raw)
    ticks, value = [], 0.0
    while value <= high + 1e-9:
        ticks.append(value)
        value += step
    return ticks


class MeritChart(QWidget):
    """Log-scale merit history chart.

    Args:
        parent: Parent widget.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("MeritChart")
        self._theme = "dark"
        self._xs: list[float] = []
        self._ys: list[float] = []
        self._start: float | None = None
        self._best: tuple[float, float] | None = None
        self.setMinimumSize(120, 130)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_theme(self, theme: str) -> None:
        """Switch between ``"dark"`` and ``"light"`` colours."""
        self._theme = theme if theme in _COLORS else "dark"
        self.update()

    def set_data(
        self,
        xs: list[float],
        ys: list[float],
        start: float | None,
        best: tuple[float, float] | None,
    ) -> None:
        """Replace the plotted history.

        Args:
            xs: Evaluation counts.
            ys: Merit values (zeros are clamped for the log axis).
            start: Merit at the start of the run, drawn as a dashed level.
            best: ``(evaluation, merit)`` of the best point.
        """
        self._xs = list(xs)
        self._ys = [max(y, FLOOR) for y in ys]
        self._start = None if start is None else max(start, FLOOR)
        self._best = None if best is None else (best[0], max(best[1], FLOOR))
        self.update()

    def clear(self) -> None:
        """Remove all data."""
        self.set_data([], [], None, None)

    # ------------------------------------------------------------------

    def _y_range(self) -> tuple[float, float]:
        values = list(self._ys) + ([self._start] if self._start else [])
        low, high = min(values), max(values)
        if high / low < 1.5:
            low, high = low / 1.6, high * 1.6
        else:
            low, high = low / 1.15, high * 1.15
        return low, high

    def paintEvent(self, event: Any) -> None:
        """Paint grid, area, line and markers."""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        colors = _COLORS[self._theme]
        font = QFont(self.font())
        font.setPointSizeF(max(7.0, font.pointSizeF() - 1.5))
        painter.setFont(font)
        metrics = QFontMetricsF(font)
        if not self._xs:
            painter.end()
            return
        low, high = self._y_range()
        ticks = log_ticks(low, high)
        labels = [format_log_tick(t) for t in ticks]
        left = max((metrics.horizontalAdvance(t) for t in labels), default=20) + 10
        plot = QRectF(left, 8, self.width() - left - 12, self.height() - 8 - 20)
        if plot.width() < 20 or plot.height() < 20:
            painter.end()
            return
        log_low, log_high = math.log10(low), math.log10(high)
        x_max = max(self._xs[-1], 1.0)
        x_min = min(self._xs[0], 0.0)

        def px(x: float) -> float:
            return plot.left() + plot.width() * (x - x_min) / max(x_max - x_min, 1e-12)

        def py(y: float) -> float:
            t = (math.log10(max(y, FLOOR)) - log_low) / max(log_high - log_low, 1e-12)
            return plot.bottom() - plot.height() * min(1.0, max(0.0, t))

        # Grid and axis labels
        grid_pen = QPen(QColor(colors["grid"]), 1.0)
        painter.setPen(grid_pen)
        for tick, label in zip(ticks, labels, strict=True):
            y = py(tick)
            painter.setPen(grid_pen)
            painter.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
            painter.setPen(QColor(colors["text"]))
            painter.drawText(
                QRectF(0, y - 8, left - 6, 16),
                int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter),
                label,
            )
        for tick in nice_linear_ticks(x_max, 4):
            x = px(tick)
            painter.setPen(QColor(colors["text"]))
            painter.drawText(
                QRectF(x - 24, plot.bottom() + 3, 48, 14),
                int(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop),
                f"{tick:g}",
            )

        # Start level
        if self._start is not None:
            ref = QPen(QColor(colors["ref"]), 1.0, Qt.PenStyle.DashLine)
            painter.setPen(ref)
            y = py(self._start)
            painter.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))

        points = [
            QPointF(px(x), py(y)) for x, y in zip(self._xs, self._ys, strict=True)
        ]
        line = QPainterPath()
        line.moveTo(points[0])
        if len(points) == 1:
            line.lineTo(points[0] + QPointF(0.01, 0))
        for i in range(1, len(points)):
            p0 = points[max(i - 2, 0)]
            p1, p2 = points[i - 1], points[i]
            p3 = points[min(i + 1, len(points) - 1)]
            c1 = p1 + (p2 - p0) / 6.0
            c2 = p2 - (p3 - p1) / 6.0
            # Keep the curve inside the vertical span of its segment.
            lo, hi = min(p1.y(), p2.y()), max(p1.y(), p2.y())
            c1.setY(min(max(c1.y(), lo), hi))
            c2.setY(min(max(c2.y(), lo), hi))
            line.cubicTo(c1, c2, p2)

        area = QPainterPath(line)
        area.lineTo(QPointF(points[-1].x(), plot.bottom()))
        area.lineTo(QPointF(points[0].x(), plot.bottom()))
        area.closeSubpath()
        gradient = QLinearGradient(0, plot.top(), 0, plot.bottom())
        top = QColor(colors["line"])
        top.setAlpha(95)
        bottom = QColor(colors["line"])
        bottom.setAlpha(0)
        gradient.setColorAt(0.0, top)
        gradient.setColorAt(1.0, bottom)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(gradient)
        painter.drawPath(area)

        pen = QPen(QColor(colors["line"]), 2.0)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(line)

        # Best and current markers
        last = points[-1]
        if self._best is not None:
            best = QPointF(px(self._best[0]), py(self._best[1]))
            if (best - last).manhattanLength() > 6:
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(GOOD))
                painter.drawEllipse(best, 3.5, 3.5)
        halo = QColor(colors["line"])
        halo.setAlpha(60)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(halo)
        painter.drawEllipse(last, 7.0, 7.0)
        painter.setBrush(QColor(colors["line"]))
        painter.drawEllipse(last, 3.6, 3.6)
        painter.end()
