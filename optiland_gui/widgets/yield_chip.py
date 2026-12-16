"""Yield summary chip with a yield-versus-trials sparkline."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import QPointF
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QHBoxLayout, QLabel, QWidget

from optiland_gui.widgets.tornado_chart import CHART_COLORS


def yield_text(passed: int, total: int, interval: tuple[float, float]) -> str:
    """Return e.g. ``"Yield 93.5% (95% CI 90.9–95.4, Wilson)"``.

    Args:
        passed: Passing trials.
        total: All trials, failed ones included.
        interval: Confidence interval as fractions.
    """
    low, high = interval
    return (
        f"Yield {100 * passed / total:.1f}% "
        f"(95% CI {100 * low:.1f}–{100 * high:.1f}, Wilson)"
    )


class Sparkline(QWidget):
    """Running yield against the number of trials.

    Args:
        parent: Parent widget.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("YieldSparkline")
        self.setFixedHeight(22)
        self.setMinimumWidth(80)
        self.setToolTip("Yield versus number of trials")
        self.values: list[float] = []
        self._theme = "dark"

    def set_theme(self, theme: str) -> None:
        """Switch between ``"dark"`` and ``"light"`` colors."""
        self._theme = theme if theme in CHART_COLORS else "dark"
        self.update()

    def paintEvent(self, event: Any) -> None:
        """Paint the line."""
        count = len(self.values)
        if count < 2:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        width, height = self.width() - 4, self.height() - 4
        # the first tenth is too noisy to set the scale
        settled = self.values[count // 10 :]
        low, high = min(settled), max(settled)
        pad = max((high - low) * 0.1, 0.02)
        low, high = low - pad, high + pad

        def point(i: int) -> QPointF:
            t = min(1.0, max(0.0, (self.values[i] - low) / (high - low)))
            return QPointF(2 + width * i / (count - 1), 2 + height * (1 - t))

        step = max(1, count // max(width, 1))
        path = QPainterPath(point(0))
        for i in (*range(step, count, step), count - 1):
            path.lineTo(point(i))
        painter.setPen(QPen(QColor(CHART_COLORS[self._theme]["line"]), 1.4))
        painter.drawPath(path)


class YieldChip(QWidget):
    """The combined yield as text, with its convergence sparkline.

    Args:
        parent: Parent widget.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.label = QLabel()
        self.label.setObjectName("TolYieldChip")
        self.sparkline = Sparkline()
        layout.addWidget(self.label)
        layout.addWidget(self.sparkline, 1)

    def set_theme(self, theme: str) -> None:
        """Switch between ``"dark"`` and ``"light"`` colors."""
        self.sparkline.set_theme(theme)

    def set_yield(self, text: str, history: list[float]) -> None:
        """Show a summary and the running yield.

        Args:
            text: Chip text.
            history: Yield after each trial.
        """
        self.label.setText(text)
        self.sparkline.values = history
        self.sparkline.update()
