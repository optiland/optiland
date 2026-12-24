"""The small mark of a linked cell: two chain links, or a target for a solve."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QPainter, QPen
from PySide6.QtWidgets import QStyle, QStyleOptionViewItem

from optiland_gui.theme.engine import current_theme

from .free_gauge import GaugeCell, paint_value_text, text_padding

if TYPE_CHECKING:
    from optiland_gui.services.surface_links import Link

#: Edge of the glyph and the width it takes from the text.
GLYPH = 12
RESERVE = GLYPH + 6
_TEXT_MARGIN = 5


def _draw_glyph(painter: QPainter, center: QPointF, follows: bool) -> None:
    """Draw the glyph with the present pen."""
    if follows:
        painter.translate(center)
        painter.rotate(-45)
        for x in (-6.0, -1.0):
            painter.drawRoundedRect(QRectF(x, -2.4, 7.0, 4.8), 2.4, 2.4)
        painter.rotate(45)
        painter.translate(-center)
        return
    painter.drawEllipse(center, 4.0, 4.0)
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        direction = QPointF(dx, dy)
        painter.drawLine(center + direction * 2.0, center + direction * 6.0)


def paint_link_marker(
    painter: QPainter, option: Any, link: Link, cell: GaugeCell | None = None
) -> None:
    """Paint the mark at the right end of a cell.

    Args:
        painter: Active painter.
        option: The ``QStyleOptionViewItem`` of the cell.
        link: The link to mark.
        cell: The gauge of a cell that is also free, which a file can contain.
    """
    theme = current_theme()
    center = QRectF(option.rect).center()
    center.setX(option.rect.right() - text_padding(cell)[1] - 4 - GLYPH / 2)
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    pen = QPen(theme.color("link-marker"), 1.4)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    if option.state & QStyle.StateFlag.State_Selected:
        # The selection fill is a mid tone: a plate keeps the hue readable.
        plate = QRectF(0, 0, GLYPH + 4, GLYPH + 4)
        plate.moveCenter(center)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(theme.color("surface-2"))
        painter.drawRoundedRect(plate, 4, 4)
        painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.setPen(pen)
    _draw_glyph(painter, center, link.follows)
    painter.restore()


def elide_for_marker(option: Any, cell: GaugeCell | None) -> str:
    """Return the text of a linked cell, shortened to end before the mark.

    Args:
        option: The initialized ``QStyleOptionViewItem`` of the cell.
        cell: The gauge of a cell that is also free, or None.
    """
    width = option.rect.width() - sum(text_padding(cell)) - RESERVE - 2 * _TEXT_MARGIN
    return option.fontMetrics.elidedText(
        option.text, Qt.TextElideMode.ElideRight, max(width, 0)
    )


def paint_marked_value(
    painter: QPainter, option: Any, cell: GaugeCell | None, link: Link | None, text: str
) -> None:
    """Draw a right-aligned value clear of its gauge, and the mark behind it.

    Args:
        painter: Active painter.
        option: The ``QStyleOptionViewItem`` of the cell.
        cell: The gauge of a free cell, or None.
        link: The link of a linked cell, or None.
        text: The value.
    """
    trimmed = QStyleOptionViewItem(option)
    if link is not None:
        trimmed.rect = option.rect.adjusted(0, 0, -RESERVE, 0)
        paint_link_marker(painter, option, link, cell)
    paint_value_text(painter, trimmed, cell, text)
