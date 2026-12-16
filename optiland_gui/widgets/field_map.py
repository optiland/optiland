"""A small plot of field points in normalised field space."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from PySide6.QtCore import Property as QtProperty
from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from optiland_gui.theme.engine import current_theme

if TYPE_CHECKING:
    from collections.abc import Sequence


def normalise_field_points(
    points: Sequence[tuple[float, float]],
) -> tuple[list[tuple[float, float]], float]:
    """Scale field points so the farthest lies on the unit circle.

    Args:
        points: Field coordinates ``(x, y)`` in the field's own units.

    Returns:
        The normalised points and the radial extent used for scaling. When all
        points sit on the axis the extent is 0 and points are returned as-is.
    """
    extent = max((math.hypot(x, y) for x, y in points), default=0.0)
    if extent <= 0.0:
        return [(0.0, 0.0) for _ in points], 0.0
    return [(x / extent, y / extent) for x, y in points], extent


class FieldMap(QWidget):
    """Dots on a circle showing where each field point lies.

    The outer circle is the largest field radius; the cross marks the
    optical axis. A dot is hollow when the field has zero weight. Colours come
    from Qt properties so a style sheet can theme the widget.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        """Initialise an empty map.

        Args:
            parent: Optional parent widget.
        """
        super().__init__(parent)
        self.setObjectName("FieldMap")
        self._points: list[tuple[float, float]] = []
        self._weights: list[float] = []
        self._unit = ""
        theme = current_theme()
        self._line = theme.color("q-line")
        self._text = theme.color("q-text")
        self._dot = theme.color("q-dot")
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.setFixedSize(132, 132)

    # -- Qt properties settable from a style sheet ---------------------------
    def _get_line(self) -> QColor:
        return self._line

    def _set_line(self, color: QColor) -> None:
        self._line = QColor(color)
        self.update()

    def _get_text(self) -> QColor:
        return self._text

    def _set_text(self, color: QColor) -> None:
        self._text = QColor(color)
        self.update()

    def _get_dot(self) -> QColor:
        return self._dot

    def _set_dot(self, color: QColor) -> None:
        self._dot = QColor(color)
        self.update()

    lineColor = QtProperty(QColor, _get_line, _set_line)  # noqa: N815
    textColor = QtProperty(QColor, _get_text, _set_text)  # noqa: N815
    dotColor = QtProperty(QColor, _get_dot, _set_dot)  # noqa: N815

    @property
    def points(self) -> list[tuple[float, float]]:
        """list[tuple[float, float]]: Field points in the field's own units."""
        return list(self._points)

    @property
    def extent(self) -> float:
        """float: Radial extent that maps to the outer circle."""
        return normalise_field_points(self._points)[1]

    def set_points(
        self,
        points: Sequence[tuple[float, float]],
        weights: Sequence[float] | None = None,
        unit: str = "",
    ) -> None:
        """Set the field points to display.

        Args:
            points: Field coordinates ``(x, y)`` in the field's own units.
            weights: Optional field weights; zero draws a hollow dot.
            unit: Unit label appended to the extent label, e.g. ``"°"``.
        """
        self._points = [(float(x), float(y)) for x, y in points]
        self._weights = (
            [float(w) for w in weights] if weights is not None else [1.0] * len(points)
        )
        self._unit = unit
        self.update()

    def sizeHint(self) -> QSize:  # noqa: N802
        """Return the fixed preferred size."""
        return QSize(132, 132)

    def paintEvent(self, event) -> None:  # noqa: N802, ANN001
        """Paint the field circle, axes and dots."""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        side = min(self.width(), self.height())
        radius = side / 2.0 - 16.0
        centre = QPointF(self.width() / 2.0, self.height() / 2.0)
        painter.setPen(QPen(self._line, 1))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(centre, radius, radius)
        painter.drawEllipse(centre, radius * 0.5, radius * 0.5)
        painter.drawLine(
            QPointF(centre.x() - radius - 4, centre.y()),
            QPointF(centre.x() + radius + 4, centre.y()),
        )
        painter.drawLine(
            QPointF(centre.x(), centre.y() - radius - 4),
            QPointF(centre.x(), centre.y() + radius + 4),
        )

        normalised, extent = normalise_field_points(self._points)
        font = painter.font()
        font.setPixelSize(9)
        painter.setFont(font)
        for index, (nx, ny) in enumerate(normalised):
            pos = QPointF(centre.x() + nx * radius, centre.y() - ny * radius)
            weight = self._weights[index] if index < len(self._weights) else 1.0
            painter.setPen(QPen(self._dot, 1.5))
            painter.setBrush(self._dot if weight > 0 else Qt.BrushStyle.NoBrush)
            painter.drawEllipse(pos, 3.5, 3.5)
            painter.setPen(self._text)
            painter.drawText(
                QRectF(pos.x() + 4, pos.y() - 13, 14, 11),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                str(index),
            )
        painter.setPen(self._text)
        label = f"{extent:g}{self._unit}" if extent > 0 else "on axis"
        painter.drawText(
            QRectF(0, self.height() - 14, self.width(), 13),
            Qt.AlignmentFlag.AlignCenter,
            label,
        )
        painter.end()
