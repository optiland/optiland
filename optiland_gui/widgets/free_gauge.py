"""Visual language of free (optimizable) parameters.

A parameter is either fixed or free. A free value carries a thin accent
coloured *range gauge* along the bottom edge of its cell or field: a track
spanning ``[min, max]`` with a tick at the current value. An unbounded free
value gets a dashed accent underline instead. A tick within 2 % of a bound
turns to the warning color, so a parameter pinned against a bound is visible
at a glance.

While an optimization runs, free values show the live candidate and a soft
tint that fades after each change, so it is obvious which parameters move.

This module holds the shared pieces: the painter used by item delegates, the
small toggle button, and the tracker that follows a running optimization.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from PySide6.QtCore import QObject, QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QToolButton

from optiland_gui.services.surface_parameters import (
    FreeState,
    free_descriptors,
    gauge_fraction,
    is_pinned,
)

#: Item data role carrying a :class:`GaugeCell` for free cells.
GAUGE_ROLE = int(Qt.ItemDataRole.UserRole) + 41

ACCENT = QColor("#007ACC")
WARNING = QColor("#E8A317")


@dataclass(frozen=True)
class GaugeCell:
    """Identity and bounds of a free value shown in one cell.

    Attributes:
        surface: Surface index.
        key: Parameter descriptor key.
        lo: Lower bound or ``None``.
        hi: Upper bound or ``None``.
    """

    surface: int
    key: str
    lo: float | None
    hi: float | None

    @property
    def tooltip(self) -> str:
        """Tooltip describing the bounds."""
        return FreeState(0, self.lo, self.hi).tooltip


def parse_number(text: Any) -> float | None:
    """Parse the leading number of a cell text, ``None`` if there is none."""
    try:
        return float(str(text).strip())
    except (TypeError, ValueError):
        return None


def paint_gauge(
    painter: QPainter,
    rect: QRectF | Any,
    cell: GaugeCell,
    value: float | None,
    tint: float = 0.0,
    accent: QColor = ACCENT,
    warning: QColor = WARNING,
) -> None:
    """Paint the free-parameter overlay for one cell or field.

    Args:
        painter: Active painter.
        rect: Cell rectangle; the gauge sits on its bottom edge.
        cell: Bounds of the free value.
        value: Current value, used for the tick.
        tint: ``0..1`` strength of the soft "just changed" tint.
        accent: Accent color of the theme.
        warning: Color of a tick pinned against a bound.
    """
    rect = QRectF(rect)
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    if tint > 0.0:
        fill = QColor(accent)
        fill.setAlphaF(min(0.28, 0.28 * tint))
        painter.fillRect(rect.adjusted(0, 0, -1, -1), fill)

    left, right = rect.left() + 5.0, rect.right() - 5.0
    y = rect.bottom() - 4.0
    fraction = gauge_fraction(value, cell.lo, cell.hi)
    if fraction is None:
        pen = QPen(accent, 1.8, Qt.PenStyle.CustomDashLine)
        pen.setDashPattern([2.5, 2.5])
        pen.setCapStyle(Qt.PenCapStyle.FlatCap)
        painter.setPen(pen)
        painter.drawLine(QPointF(left, y), QPointF(right, y))
        if cell.lo is not None or cell.hi is not None:
            # A one-sided bound still gets a solid cap on the bounded side.
            painter.setPen(QPen(accent, 1.6))
            x = left if cell.lo is not None else right
            painter.drawLine(QPointF(x, y - 3.0), QPointF(x, y + 2.0))
        painter.restore()
        return

    track = QColor(accent)
    track.setAlpha(150)
    painter.setPen(QPen(track, 1.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
    painter.drawLine(QPointF(left, y), QPointF(right, y))
    painter.setPen(QPen(accent, 1.0))
    for x in (left, right):
        painter.drawLine(QPointF(x, y - 2.5), QPointF(x, y + 2.5))
    pinned = is_pinned(value, cell.lo, cell.hi)
    tick_color = warning if pinned else accent
    x = left + fraction * (right - left)
    painter.setPen(
        QPen(tick_color, 2.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
    )
    painter.drawLine(QPointF(x, y - 4.5), QPointF(x, y + 3.5))
    painter.restore()


class FreeToggle(QToolButton):
    """Small checkable toggle: fixed (hollow gauge) or free (accent gauge)."""

    def __init__(self, parent: Any = None) -> None:
        super().__init__(parent)
        self.setObjectName("FreeToggle")
        self.setCheckable(True)
        self.setAutoRaise(True)
        self.setFixedSize(QSize(26, 22))
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self._bounded = False

    def set_bounded(self, bounded: bool) -> None:
        """Choose between the solid track (bounded) and dashed (unbounded) glyph."""
        self._bounded = bounded
        self.update()

    def paintEvent(self, event: Any) -> None:  # noqa: N802 - Qt API
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(self.rect())
        free = self.isChecked()
        enabled = self.isEnabled()
        base = ACCENT if free else self.palette().color(self.foregroundRole())
        color = QColor(base)
        color.setAlpha(255 if free else (110 if enabled else 50))
        if self.underMouse() and enabled:
            painter.fillRect(rect.adjusted(1, 1, -1, -1), QColor(128, 128, 128, 36))
        left, right = rect.left() + 6.0, rect.right() - 6.0
        y = rect.center().y()
        if free and not self._bounded:
            pen = QPen(color, 1.6, Qt.PenStyle.CustomDashLine)
            pen.setDashPattern([2.0, 2.0])
            painter.setPen(pen)
            painter.drawLine(QPointF(left, y), QPointF(right, y))
        else:
            painter.setPen(
                QPen(color, 1.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
            )
            painter.drawLine(QPointF(left, y), QPointF(right, y))
        painter.setPen(QPen(color, 1.0))
        for x in (left, right):
            painter.drawLine(QPointF(x, y - 3.0), QPointF(x, y + 3.0))
        tick = left + 0.6 * (right - left)
        painter.setPen(QPen(color, 2.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        if free:
            painter.drawLine(QPointF(tick, y - 5.0), QPointF(tick, y + 5.0))
        else:
            painter.drawPoint(QPointF(tick, y))
        painter.end()


class LiveValueTracker(QObject):
    """Follows a running optimization and exposes live values for free cells.

    ``changed`` is emitted whenever a live value arrives, the soft tint fades,
    or the run ends (display reverts to the document values).

    Args:
        connector: The ``OptilandConnector``; its ``optimization_service``
            provides ``progressChanged``, ``completed`` and ``failed``.
    """

    changed = Signal()

    _FADE_MS = 50
    _FADE_STEP = 0.1

    def __init__(self, connector: Any) -> None:
        super().__init__()
        self._connector = connector
        self.running = False
        self.live: dict[tuple[int, str], float] = {}
        self.tint: dict[tuple[int, str], float] = {}
        self._mapping: list[tuple[int, str]] | None = None
        self._timer = QTimer(self)
        self._timer.setInterval(self._FADE_MS)
        self._timer.timeout.connect(self._fade)
        service = connector.optimization_service
        service.progressChanged.connect(self._on_progress)
        service.completed.connect(self._on_end)
        service.failed.connect(self._on_end)

    @classmethod
    def for_connector(cls, connector: Any) -> LiveValueTracker:
        """Return the tracker shared by every view of *connector*."""
        existing = getattr(connector, "_free_live_tracker", None)
        if isinstance(existing, cls):
            return existing
        tracker = cls(connector)
        tracker.setParent(connector if isinstance(connector, QObject) else None)
        connector._free_live_tracker = tracker
        return tracker

    def _build_mapping(self, count: int) -> list[tuple[int, str]] | None:
        variables = self._connector.get_optimization_variables()
        if len(variables) != count:
            return None
        free = free_descriptors(self._connector.get_optic(), variables)
        mapping: list[tuple[int, str] | None] = [None] * count
        for (surface, key), (_, state) in free.items():
            mapping[state.index] = (surface, key)
        return mapping  # type: ignore[return-value]

    def _on_progress(self, message: dict) -> None:
        values = message.get("variables")
        if not values:
            return
        if self._mapping is None or len(self._mapping) != len(values):
            self._mapping = self._build_mapping(len(values))
            if self._mapping is None:
                return
        self.running = True
        for target, value in zip(self._mapping, values, strict=False):
            if target is None:
                continue
            previous = self.live.get(target)
            self.live[target] = float(value)
            if previous is None or abs(previous - float(value)) > 1e-12:
                self.tint[target] = 1.0
        if not self._timer.isActive():
            self._timer.start()
        self.changed.emit()

    def _fade(self) -> None:
        for key in list(self.tint):
            level = self.tint[key] - self._FADE_STEP
            if level <= 0.0:
                del self.tint[key]
            else:
                self.tint[key] = level
        if not self.tint:
            self._timer.stop()
        self.changed.emit()

    def _on_end(self, *_: Any) -> None:
        self.running = False
        self.live.clear()
        self.tint.clear()
        self._mapping = None
        self._timer.stop()
        self.changed.emit()
