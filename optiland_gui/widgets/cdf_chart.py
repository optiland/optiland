"""Cumulative distribution of Monte Carlo values with percentile markers."""

from __future__ import annotations

from typing import Any

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from optiland_gui.widgets.tornado_chart import CHART_COLORS

#: Percentiles marked on the curve.
PERCENTILES = (50, 90, 98)


class CdfChart(QWidget):
    """Cumulative fraction of trials below each value.

    Args:
        parent: Parent widget.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("CdfChart")
        self.setMinimumSize(160, 130)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._values = np.empty(0)
        self.percentiles: dict[int, float] = {}
        self._theme = "dark"

    def set_theme(self, theme: str) -> None:
        """Switch between ``"dark"`` and ``"light"`` colors."""
        self._theme = theme if theme in CHART_COLORS else "dark"
        self.update()

    def set_values(self, values: list[float]) -> None:
        """Set the trial values; non-finite ones are left out."""
        data = np.asarray(values, dtype=float)
        self._values = np.sort(data[np.isfinite(data)])
        self.percentiles = (
            {q: float(np.percentile(self._values, q)) for q in PERCENTILES}
            if self._values.size
            else {}
        )
        self.update()

    def paintEvent(self, event: Any) -> None:
        """Paint the curve and the percentile markers."""
        values = self._values
        plot = QRectF(36, 8, self.width() - 44, self.height() - 30)
        if not values.size or plot.width() < 40 or plot.height() < 30:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        colors = CHART_COLORS[self._theme]
        low, high = float(values[0]), float(values[-1])
        span = (high - low) or 1.0

        def point(value: float, fraction: float) -> QPointF:
            return QPointF(
                plot.left() + plot.width() * (value - low) / span,
                plot.bottom() - plot.height() * fraction,
            )

        for fraction in (0.0, 0.5, 1.0):
            y = plot.bottom() - plot.height() * fraction
            painter.setPen(QColor(colors["grid"]))
            painter.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
            painter.setPen(QColor(colors["text"]))
            painter.drawText(
                QRectF(0, y - 7, 32, 14),
                int(Qt.AlignmentFlag.AlignRight),
                f"{fraction:.0%}",
            )
        # one point per pixel column is enough for any number of trials
        count = values.size
        step = max(1, count // max(int(plot.width()), 1))
        path = QPainterPath(point(low, 1.0 / count))
        for i in (*range(0, count, step), count - 1):
            path.lineTo(point(float(values[i]), (i + 1) / count))
        painter.setPen(QPen(QColor(colors["line"]), 1.8))
        painter.drawPath(path)

        for row, (q, value) in enumerate(self.percentiles.items()):
            top = point(value, q / 100)
            painter.setPen(QPen(QColor(colors["limit"]), 1.0, Qt.PenStyle.DotLine))
            painter.drawLine(QPointF(top.x(), plot.bottom()), top)
            painter.setPen(QColor(colors["text"]))
            painter.drawText(
                QRectF(plot.right() - 150, plot.bottom() - 48 + 14 * row, 148, 14),
                int(Qt.AlignmentFlag.AlignRight),
                f"P{q}: {value:.4g}",
            )
        painter.drawText(QRectF(plot.left(), plot.bottom() + 4, 90, 14), f"{low:.4g}")
        painter.drawText(
            QRectF(plot.right() - 90, plot.bottom() + 4, 90, 14),
            int(Qt.AlignmentFlag.AlignRight),
            f"{high:.4g}",
        )
