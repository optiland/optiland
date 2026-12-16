"""Incrementally binned histogram of Monte Carlo values with a failed bin."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QSizePolicy, QToolTip, QWidget

from optiland_gui.widgets.tornado_chart import CHART_COLORS

#: Trials after which the bin edges stay put while streaming.
STABLE_AFTER = 50
BINS = 30


class HistogramBins:
    """Bin counts that grow with new values.

    Edges follow the data until ``STABLE_AFTER`` values, then stay fixed, with
    outliers counted in the end bins, until ``rebin`` is called.

    Args:
        bins: Number of bins.
    """

    def __init__(self, bins: int = BINS) -> None:
        self.bins = bins
        self.clear()

    def clear(self) -> None:
        """Remove all values."""
        self.values: list[float] = []
        self.failed = 0
        self.edges: np.ndarray | None = None
        self.counts = np.zeros(self.bins, dtype=int)
        self._frozen = False

    def add(self, values: list[float], failed: int = 0) -> None:
        """Count new values.

        Args:
            values: Trial values; non-finite ones are dropped.
            failed: Number of failed trials among the new ones.
        """
        new = [v for v in values if math.isfinite(v)]
        self.values.extend(new)
        self.failed += failed
        if not self._frozen:
            self.rebin()
            self._frozen = len(self.values) >= STABLE_AFTER
        elif new:
            np.add.at(self.counts, self._indices(new), 1)

    def rebin(self) -> None:
        """Recompute the edges and counts from every value."""
        self.counts = np.zeros(self.bins, dtype=int)
        if not self.values:
            self.edges = None
            return
        low, high = min(self.values), max(self.values)
        if high - low <= 1e-12 * max(abs(low), 1.0):
            pad = abs(low) * 0.05 or 0.5
            low, high = low - pad, high + pad
        self.edges = np.linspace(low, high, self.bins + 1)
        np.add.at(self.counts, self._indices(self.values), 1)

    def _indices(self, values: list[float]) -> np.ndarray:
        found = np.searchsorted(self.edges, values, side="right") - 1
        return np.clip(found, 0, self.bins - 1)

    def bin_range(self, index: int) -> tuple[float, float]:
        """Return the values counted in a bin; end bins are open-ended.

        Args:
            index: Bin number.
        """
        low = -math.inf if index == 0 else float(self.edges[index])
        high = math.inf if index == self.bins - 1 else float(self.edges[index + 1])
        return low, high


class McHistogram(QWidget):
    """Histogram widget with a yield limit line and a red failed bin.

    Args:
        parent: Parent widget.
    """

    binClicked = Signal(float, float)
    failedClicked = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("McHistogram")
        self.setMouseTracking(True)
        self.setMinimumSize(160, 130)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.bins = HistogramBins()
        self.limit: float | None = None
        self._title = ""
        self._theme = "dark"

    def set_theme(self, theme: str) -> None:
        """Switch between ``"dark"`` and ``"light"`` colors."""
        self._theme = theme if theme in CHART_COLORS else "dark"
        self.update()

    def set_title(self, title: str, limit: float | None = None) -> None:
        """Set the axis title and the yield limit line.

        Args:
            title: Axis title.
            limit: Yield limit, or None for no line.
        """
        self._title, self.limit = title, limit
        self.update()

    def _plot(self) -> QRectF:
        return QRectF(36, 8, self.width() - 44, self.height() - 40)

    def _slot(self) -> float:
        # the failed bin takes a slot of its own after a gap
        extra = 2 if self.bins.failed else 0
        return self._plot().width() / (self.bins.bins + extra)

    def bin_at(self, x: float) -> int | None:
        """Return the bin under ``x``; ``bins.bins`` is the failed bin."""
        offset = x - self._plot().left()
        if offset < 0:
            return None
        index = int(offset // max(self._slot(), 1e-9))
        if self.bins.failed and index == self.bins.bins + 1:
            return self.bins.bins
        if index < self.bins.bins and self.bins.edges is not None:
            return index
        return None

    def mousePressEvent(self, event: Any) -> None:
        """Emit the clicked bin."""
        index = self.bin_at(event.position().x())
        if index == self.bins.bins:
            self.failedClicked.emit()
        elif index is not None:
            self.binClicked.emit(*self.bins.bin_range(index))

    def mouseMoveEvent(self, event: Any) -> None:
        """Show the count of the hovered bin."""
        index = self.bin_at(event.position().x())
        if index is None:
            return
        if index == self.bins.bins:
            text = f"{self.bins.failed} failed trials"
        else:
            edges = self.bins.edges
            text = (
                f"{edges[index]:.4g} to {edges[index + 1]:.4g}: "
                f"{self.bins.counts[index]} trials"
            )
        QToolTip.showText(event.globalPosition().toPoint(), text, self)

    def paintEvent(self, event: Any) -> None:
        """Paint bars, limit line, failed bin and axis labels."""
        painter = QPainter(self)
        colors = CHART_COLORS[self._theme]
        plot = self._plot()
        bins = self.bins
        painter.setPen(QColor(colors["text"]))
        painter.drawText(
            QRectF(0, self.height() - 16, self.width(), 16),
            int(Qt.AlignmentFlag.AlignHCenter),
            self._title,
        )
        peak = max(int(bins.counts.max()), bins.failed)
        if plot.width() < 40 or plot.height() < 30 or not peak:
            return
        slot = self._slot()

        def bar(index: int, count: int, color: str) -> None:
            height = plot.height() * count / peak
            left = plot.left() + index * slot + 0.5
            painter.fillRect(
                QRectF(left, plot.bottom() - height, max(slot - 1, 1), height),
                QColor(color),
            )

        for index, count in enumerate(bins.counts):
            bar(index, int(count), colors["bar"])
        if bins.failed:
            bar(bins.bins + 1, bins.failed, colors["failed"])
            painter.setPen(QColor(colors["failed"]))
            left = plot.left() + (bins.bins - 0.5) * slot
            painter.drawText(
                QRectF(left, plot.bottom() + 2, 4 * slot, 14),
                int(Qt.AlignmentFlag.AlignHCenter),
                "failed",
            )

        painter.setPen(QPen(QColor(colors["axis"]), 1.0))
        painter.drawLine(plot.bottomLeft(), plot.bottomRight())
        painter.setPen(QColor(colors["text"]))
        painter.drawText(
            QRectF(0, plot.top() - 6, 32, 14),
            int(Qt.AlignmentFlag.AlignRight),
            str(peak),
        )
        if bins.edges is None:
            return
        low, high = float(bins.edges[0]), float(bins.edges[-1])
        width = slot * bins.bins
        for x, value, align in (
            (plot.left(), low, Qt.AlignmentFlag.AlignLeft),
            (plot.left() + width - 80, high, Qt.AlignmentFlag.AlignRight),
        ):
            painter.drawText(
                QRectF(x, plot.bottom() + 2, 80, 14), int(align), f"{value:.4g}"
            )
        if self.limit is not None and low <= self.limit <= high:
            x = plot.left() + width * (self.limit - low) / (high - low)
            painter.setPen(QPen(QColor(colors["limit"]), 2.0, Qt.PenStyle.DashLine))
            painter.drawLine(QPointF(x, plot.top()), QPointF(x, plot.bottom()))
