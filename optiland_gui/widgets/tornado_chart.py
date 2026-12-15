"""Tornado chart of the change of one criterion per tolerance, and the colors
shared by the tolerancing charts."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFontMetricsF, QPainter, QPen
from PySide6.QtWidgets import QSizePolicy, QToolTip, QWidget

#: Chart colors per theme. ``minus``/``plus`` are kept apart from the accent.
CHART_COLORS: dict[str, dict[str, str]] = {
    "dark": {
        "grid": "#3A3F44",
        "axis": "#8A96A3",
        "text": "#B8C2CC",
        "bar": "#5E93B8",
        "minus": "#35B5A5",
        "plus": "#B58AE0",
        "failed": "#E5534B",
        "limit": "#F2B84B",
        "line": "#7FC4F0",
        "hover": "#FFFFFF",
    },
    "light": {
        "grid": "#D9DEE3",
        "axis": "#6B7682",
        "text": "#333C45",
        "bar": "#3F7FAE",
        "minus": "#137F73",
        "plus": "#7A48B0",
        "failed": "#C62828",
        "limit": "#B26A00",
        "line": "#0B66A8",
        "hover": "#000000",
    },
}

_ROW_HEIGHT = 20
#: Height of the x scale above the rows, visible without scrolling.
_SCALE_HEIGHT = 20


@dataclass
class TornadoItem:
    """One tolerance of the chart.

    Attributes:
        uid: Row uid.
        label: Text left of the bars.
        minus: Change of the criterion at the lower limit.
        plus: Change at the upper limit.
        tooltip: Hover text with the exact values.
    """

    uid: str
    label: str
    minus: float
    plus: float
    tooltip: str = ""


class TornadoChart(QWidget):
    """Two bars per tolerance, diverging from zero.

    Args:
        parent: Parent widget.
    """

    barClicked = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("TornadoChart")
        self.setMouseTracking(True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._items: list[TornadoItem] = []
        self._theme = "dark"
        self._hover = -1

    @property
    def items(self) -> list[TornadoItem]:
        """The plotted items, top to bottom."""
        return self._items

    def set_theme(self, theme: str) -> None:
        """Switch between ``"dark"`` and ``"light"`` colors."""
        self._theme = theme if theme in CHART_COLORS else "dark"
        self.update()

    def set_items(self, items: list[TornadoItem]) -> None:
        """Replace the plotted tolerances, given top to bottom."""
        self._items = list(items)
        self._hover = -1
        self.setMinimumHeight(_ROW_HEIGHT * len(self._items) + _SCALE_HEIGHT + 4)
        self.update()

    def row_at(self, y: float) -> int:
        """Return the item index at a widget height, or -1."""
        index = int((y - _SCALE_HEIGHT) // _ROW_HEIGHT)
        return index if y >= _SCALE_HEIGHT and 0 <= index < len(self._items) else -1

    def mouseMoveEvent(self, event: Any) -> None:
        """Highlight the hovered row and show its values."""
        index = self.row_at(event.position().y())
        if index != self._hover:
            self._hover = index
            self.update()
        if index >= 0:
            QToolTip.showText(
                event.globalPosition().toPoint(), self._items[index].tooltip, self
            )

    def leaveEvent(self, event: Any) -> None:
        """Drop the hover highlight."""
        self._hover = -1
        self.update()

    def mousePressEvent(self, event: Any) -> None:
        """Emit ``barClicked`` for the row under the cursor."""
        index = self.row_at(event.position().y())
        if index >= 0 and event.button() == Qt.MouseButton.LeftButton:
            self.barClicked.emit(self._items[index].uid)

    def paintEvent(self, event: Any) -> None:
        """Paint labels, bars and the zero axis."""
        if not self._items:
            return
        painter = QPainter(self)
        colors = CHART_COLORS[self._theme]
        metrics = QFontMetricsF(painter.font())
        left = min(
            max(metrics.horizontalAdvance(i.label) for i in self._items) + 10,
            self.width() * 0.4,
        )
        height = _ROW_HEIGHT * len(self._items)
        plot = QRectF(left, _SCALE_HEIGHT, self.width() - left - 8, height)
        values = [
            abs(v) for i in self._items for v in (i.minus, i.plus) if math.isfinite(v)
        ]
        span = max(values, default=0.0) or 1.0
        zero = plot.center().x()
        scale = plot.width() / 2 / span

        for row, item in enumerate(self._items):
            top = plot.top() + row * _ROW_HEIGHT
            if row == self._hover:
                shade = QColor(colors["hover"])
                shade.setAlpha(22)
                painter.fillRect(QRectF(0, top, self.width(), _ROW_HEIGHT), shade)
            painter.setPen(QColor(colors["text"]))
            text = metrics.elidedText(item.label, Qt.TextElideMode.ElideRight, left - 8)
            painter.drawText(
                QRectF(2, top, left - 8, _ROW_HEIGHT),
                int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter),
                text,
            )
            # side by side, so neither is hidden when both have one sign
            for offset, value, name in (
                (3, item.minus, "minus"),
                (10, item.plus, "plus"),
            ):
                if not math.isfinite(value):
                    painter.fillRect(
                        QRectF(zero - 5, top + offset, 10, 6), QColor(colors["failed"])
                    )
                    continue
                width = value * scale
                painter.fillRect(
                    QRectF(min(zero, zero + width), top + offset, abs(width), 7),
                    QColor(colors[name]),
                )

        painter.setPen(QPen(QColor(colors["axis"]), 1.0))
        painter.drawLine(QPointF(zero, plot.top()), QPointF(zero, plot.bottom()))
        painter.drawLine(plot.topLeft(), plot.topRight())
        for fraction in (-1.0, -0.5, 0.0, 0.5, 1.0):
            x = zero + fraction * plot.width() / 2
            painter.setPen(QPen(QColor(colors["axis"]), 1.0))
            painter.drawLine(QPointF(x, plot.top() - 3), QPointF(x, plot.top()))
            painter.setPen(QColor(colors["text"]))
            # the end labels stay inside the plot
            width = 80.0
            align = Qt.AlignmentFlag.AlignHCenter
            if fraction == -1.0:
                align, shift = Qt.AlignmentFlag.AlignLeft, 0.0
            elif fraction == 1.0:
                align, shift = Qt.AlignmentFlag.AlignRight, width
            else:
                shift = width / 2
            painter.drawText(
                QRectF(x - shift, 1, width, 14), int(align), f"{fraction * span:.3g}"
            )
