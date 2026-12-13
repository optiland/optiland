"""Visual language of free (optimizable) parameters.

A free value carries a *variable marker*: a slim rounded pill on the leading
edge of its cell. A value that has both bounds also gets a compact capsule
meter on the trailing edge showing where it sits inside ``[min, max]``; the
meter turns amber when the value is within 2 % of a bound (pinned). An
unbounded value shows the pill only.

The marker uses a dedicated violet-magenta hue that is neither the selection
blue nor any status color, so it reads in every state. On a selected row the
marker switches to a light fill with a dark halo, which keeps its contrast on
the blue (dark theme) and gray (light theme) selection backgrounds. The pill
shape and the meter carry the meaning as well as the hue, so the cue also
works for color-vision deficiencies.

While an optimization runs, free values show the live candidate and a short
highlight pulse (about 400 ms) whenever it changes.

This module holds the shared pieces: the painter used by item delegates, the
text-padding helpers, the small toggle button and the live-value tracker.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from PySide6.QtCore import QObject, QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFontMetrics, QPainter, QPalette, QPen
from PySide6.QtWidgets import QStyle, QToolButton

from optiland_gui.services.surface_parameters import (
    free_descriptors,
    gauge_fraction,
    is_pinned,
)

#: Item data role carrying a :class:`GaugeCell` for free cells.
GAUGE_ROLE = int(Qt.ItemDataRole.UserRole) + 41

#: Selection / UI accent blue. Kept for compatibility; the variable marker no
#: longer uses it.
ACCENT = QColor("#007ACC")
WARNING = QColor("#E8A317")
#: Variable hue on dark and light surfaces (orchid / deep violet).
VARIABLE_DARK = QColor("#D679E8")
VARIABLE_LIGHT = QColor("#9A25B0")
#: Marker colors on a selected row: light fill with a dark halo.
SELECTED_FILL = QColor("#F7D4FF")
SELECTED_HALO = QColor(38, 12, 58, 235)

PILL_WIDTH = 3.0
PILL_INSET = 3.0
#: Horizontal space reserved on the leading edge for the pill.
LEFT_RESERVE = 10
METER_WIDTH = 30.0
METER_HEIGHT = 7.0
METER_MARGIN = 6.0
#: Horizontal space reserved on the trailing edge for the meter.
RIGHT_RESERVE = int(METER_WIDTH + METER_MARGIN + 4)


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
    def meter(self) -> bool:
        """Whether the cell shows a range meter (both bounds, ``hi > lo``)."""
        return self.lo is not None and self.hi is not None and self.hi > self.lo

    @property
    def tooltip(self) -> str:
        """Tooltip describing the variable and its bounds."""
        return self.describe(None)

    def describe(self, value: float | None) -> str:
        """Tooltip for the variable, with a pinned warning when applicable.

        Args:
            value: Current value, or ``None`` if unknown.

        Returns:
            ``"Variable · bounds [a, b]"`` or ``"Variable · unbounded"``,
            followed by a warning when *value* sits against a bound.
        """
        if self.lo is None and self.hi is None:
            text = "Variable · unbounded"
        else:
            lo = "-∞" if self.lo is None else f"{self.lo:g}"
            hi = "∞" if self.hi is None else f"{self.hi:g}"
            text = f"Variable · bounds [{lo}, {hi}]"
        if is_pinned(value, self.lo, self.hi):
            text += " · pinned at a bound"
        return text


def parse_number(text: Any) -> float | None:
    """Parse the leading number of a cell text, ``None`` if there is none."""
    try:
        return float(str(text).strip())
    except (TypeError, ValueError):
        return None


def text_padding(cell: GaugeCell | None) -> tuple[int, int]:
    """Horizontal padding ``(left, right)`` that keeps text clear of the marker.

    Args:
        cell: The free cell, or ``None`` for an ordinary cell.

    Returns:
        Pixels to reserve on the leading and trailing edge.
    """
    if cell is None:
        return 0, 0
    return LEFT_RESERVE, (RIGHT_RESERVE if cell.meter else 0)


def text_rect(rect: QRectF | Any, cell: GaugeCell | None) -> QRectF:
    """Area of *rect* available for value text next to the marker."""
    left, right = text_padding(cell)
    return QRectF(rect).adjusted(left, 0, -right, 0)


def _is_dark(palette: QPalette) -> bool:
    return palette.color(QPalette.ColorRole.Base).lightnessF() < 0.5


def _alpha(color: QColor, alpha: float) -> QColor:
    out = QColor(color)
    out.setAlphaF(max(0.0, min(1.0, alpha)))
    return out


def paint_gauge(
    painter: QPainter,
    rect: QRectF | Any,
    cell: GaugeCell,
    value: float | None,
    tint: float = 0.0,
    accent: QColor = ACCENT,
    warning: QColor = WARNING,
    *,
    option: Any = None,
    selected: bool | None = None,
    dark: bool | None = None,
    enabled: bool | None = None,
) -> None:
    """Paint the variable marker for one cell or field.

    Args:
        painter: Active painter.
        rect: Cell rectangle.
        cell: Bounds of the free value.
        value: Current value, used for the meter.
        tint: ``0..1`` strength of the "just changed" pulse.
        accent: Unused; kept so existing callers keep working. The marker has
            its own hue.
        warning: Color of a meter pinned against a bound.
        option: Optional ``QStyleOptionViewItem``; supplies *selected*,
            *dark* and *enabled* when those are not given.
        selected: Whether the cell is on a selected row.
        dark: Whether the surface is dark; inferred from *option*, else the
            application palette.
        enabled: Whether the cell is enabled.
    """
    del accent
    if option is not None:
        if selected is None:
            selected = bool(option.state & QStyle.StateFlag.State_Selected)
        if enabled is None:
            enabled = bool(option.state & QStyle.StateFlag.State_Enabled)
        if dark is None:
            dark = _is_dark(option.palette)
        # The light theme's plain selection is a pale gray the normal violet
        # reads on; only its focused (dark gray) cell needs the halo variant.
        if not dark and not option.state & QStyle.StateFlag.State_HasFocus:
            selected = False
    if dark is None:
        from PySide6.QtGui import QGuiApplication

        dark = _is_dark(QGuiApplication.palette())
    selected = bool(selected)
    enabled = True if enabled is None else bool(enabled)

    rect = QRectF(rect)
    base = VARIABLE_DARK if dark else VARIABLE_LIGHT
    fade = 1.0 if enabled else 0.4
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setPen(Qt.PenStyle.NoPen)

    if tint > 0.0:
        pulse = _alpha(base, 0.34 * min(1.0, tint) ** 1.5)
        painter.setBrush(pulse)
        painter.drawRoundedRect(rect.adjusted(1, 1, -1, -1), 3.0, 3.0)

    # Leading pill.
    pill = QRectF(
        rect.left() + PILL_INSET,
        rect.top() + 5.0,
        PILL_WIDTH,
        max(4.0, rect.height() - 10.0),
    )
    if selected:
        painter.setBrush(_alpha(SELECTED_HALO, fade))
        painter.drawRoundedRect(pill.adjusted(-1.2, -1.2, 1.2, 1.2), 2.7, 2.7)
        painter.setBrush(_alpha(SELECTED_FILL, fade))
    else:
        painter.setBrush(_alpha(base, fade))
    painter.drawRoundedRect(pill, 1.5, 1.5)

    pinned = is_pinned(value, cell.lo, cell.hi)
    mark = warning if pinned else (SELECTED_FILL if selected else base)
    if cell.meter:
        fraction = gauge_fraction(value, cell.lo, cell.hi)
        _paint_meter(painter, rect, fraction, mark, base, selected, pinned, fade)
    elif pinned:
        # One-sided bound: no meter, but a pinned value still shows amber.
        cx, cy = rect.right() - METER_MARGIN - 2.0, rect.center().y()
        if selected:
            painter.setBrush(_alpha(SELECTED_HALO, fade))
            painter.drawEllipse(QPointF(cx, cy), 4.6, 4.6)
        painter.setBrush(_alpha(warning, fade))
        painter.drawEllipse(QPointF(cx, cy), 3.2, 3.2)
    painter.restore()


def _paint_meter(
    painter: QPainter,
    rect: QRectF,
    fraction: float | None,
    mark: QColor,
    base: QColor,
    selected: bool,
    pinned: bool,
    fade: float,
) -> None:
    track = QRectF(
        rect.right() - METER_MARGIN - METER_WIDTH,
        rect.center().y() - METER_HEIGHT / 2.0,
        METER_WIDTH,
        METER_HEIGHT,
    )
    radius = METER_HEIGHT / 2.0
    if selected:
        painter.setBrush(_alpha(SELECTED_HALO, 0.85 * fade))
        painter.drawRoundedRect(track.adjusted(-1, -1, 1, 1), radius + 1, radius + 1)
    else:
        painter.setBrush(_alpha(base, 0.22 * fade))
        painter.drawRoundedRect(track, radius, radius)
    if fraction is None:
        return
    painter.setBrush(_alpha(mark, fade))
    width = max(METER_HEIGHT, fraction * METER_WIDTH)
    painter.drawRoundedRect(
        QRectF(track.left(), track.top(), width, METER_HEIGHT), radius, radius
    )
    if pinned and not selected:
        # A second cue besides color: an outline in the warning color.
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(_alpha(mark, fade), 1.0))
        painter.drawRoundedRect(track, radius, radius)
        painter.setPen(Qt.PenStyle.NoPen)


def value_text_color(option: Any) -> QColor:
    """Text color of a value cell, matching the theme's item rules.

    Args:
        option: The ``QStyleOptionViewItem`` being painted.

    Returns:
        The color to draw the value with.
    """
    palette = option.palette
    selected = bool(option.state & QStyle.StateFlag.State_Selected)
    if not selected:
        return QColor(palette.color(QPalette.ColorRole.Text))
    if _is_dark(palette):
        return QColor("#FFFFFF")
    if option.state & QStyle.StateFlag.State_HasFocus:
        return QColor("#F8F9FA")
    return QColor("#212529")


def paint_value_text(
    painter: QPainter, option: Any, cell: GaugeCell | None, text: str
) -> None:
    """Draw *text* in the cell, clear of the marker and the meter.

    Args:
        painter: Active painter.
        option: The ``QStyleOptionViewItem`` being painted.
        cell: Free cell whose padding applies, or ``None``.
        text: Text to draw; elided on the right when too long.
    """
    area = text_rect(option.rect, cell).adjusted(5, 0, -5, 0)
    metrics = QFontMetrics(option.font)
    elided = metrics.elidedText(text, Qt.TextElideMode.ElideRight, int(area.width()))
    painter.save()
    painter.setFont(option.font)
    color = value_text_color(option)
    if not option.state & QStyle.StateFlag.State_Enabled:
        color.setAlphaF(0.5)
    painter.setPen(color)
    flags = int(option.displayAlignment) or int(
        Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
    )
    painter.drawText(area, flags, elided)
    painter.restore()


class FreeToggle(QToolButton):
    """Small checkable toggle: fixed (hollow capsule) or free (marker glyph).

    The free glyph repeats the lens-editor language: a leading pill plus, when
    bounded, a capsule meter.
    """

    def __init__(self, parent: Any = None) -> None:
        super().__init__(parent)
        self.setObjectName("FreeToggle")
        self.setCheckable(True)
        self.setAutoRaise(True)
        self.setFixedSize(QSize(34, 22))
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self._bounded = False

    def set_bounded(self, bounded: bool) -> None:
        """Choose between the meter (bounded) and pill-only (unbounded) glyph."""
        self._bounded = bounded
        self.update()

    def paintEvent(self, event: Any) -> None:  # noqa: N802 - Qt API
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(self.rect())
        free = self.isChecked()
        enabled = self.isEnabled()
        dark = _is_dark(self.palette())
        base = VARIABLE_DARK if dark else VARIABLE_LIGHT
        muted = QColor(self.palette().color(QPalette.ColorRole.WindowText))
        fade = 1.0 if enabled else 0.4
        if enabled and (self.underMouse() or self.hasFocus()):
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(128, 128, 128, 40))
            painter.drawRoundedRect(rect.adjusted(1, 1, -1, -1), 4, 4)
        cy = rect.center().y()
        pill = QRectF(rect.left() + 6.0, cy - 6.0, PILL_WIDTH, 12.0)
        track = QRectF(pill.right() + 5.0, cy - 3.0, 14.0, 6.0)
        painter.setPen(Qt.PenStyle.NoPen)
        if free:
            painter.setBrush(_alpha(base, fade))
            painter.drawRoundedRect(pill, 1.5, 1.5)
            if self._bounded:
                painter.setBrush(_alpha(base, 0.25 * fade))
                painter.drawRoundedRect(track, 3, 3)
                painter.setBrush(_alpha(base, fade))
                painter.drawRoundedRect(
                    QRectF(track.left(), track.top(), 9.0, 6.0), 3, 3
                )
            else:
                painter.drawEllipse(QPointF(track.left() + 3.0, cy), 3.0, 3.0)
        else:
            outline = _alpha(muted, 0.45 * fade)
            painter.setPen(QPen(outline, 1.0))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(pill.adjusted(0.5, 0.5, -0.5, -0.5), 1.5, 1.5)
            painter.drawRoundedRect(track.adjusted(0.5, 0.5, -0.5, -0.5), 3, 3)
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

    _FADE_MS = 40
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
