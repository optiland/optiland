"""A slider for one pinned parameter, with a mark at its starting value."""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from optiland_gui.theme.engine import current_theme

if TYPE_CHECKING:
    from PySide6.QtGui import (
        QFocusEvent,
        QKeyEvent,
        QMouseEvent,
        QPaintEvent,
        QWheelEvent,
    )

_HANDLE = 7.0
_MARGIN = _HANDLE + 3
_STEP = 0.01
_FINE = 0.1
#: Keys and the wheel have no release, so a short rest counts as one.
REST_MS = 400

_KEY_STEPS = {
    Qt.Key.Key_Left: -1,
    Qt.Key.Key_Down: -1,
    Qt.Key.Key_Right: 1,
    Qt.Key.Key_Up: 1,
    Qt.Key.Key_PageDown: -10,
    Qt.Key.Key_PageUp: 10,
}


class TuneSlider(QWidget):
    """Moves a position between 0 and 1.

    Drag the handle, or click the track to move it there. Shift moves ten times
    finer. Double-click the handle or press Home to return to the start, and
    press Escape to give up a movement.

    Signals:
        moved: The user moved the handle to a new position.
        released: The movement ended.
        resetRequested: Return to the starting value.
        cancelled: Give up the movement.
    """

    moved = Signal(float)
    released = Signal()
    resetRequested = Signal()
    cancelled = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        """Create the slider in the middle of its travel.

        Args:
            parent: Optional parent widget.
        """
        super().__init__(parent)
        self.setObjectName("TuneSlider")
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMinimumWidth(90)
        self.setFixedHeight(26)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.position = 0.5
        self.start = 0.5
        self._drag_x: float | None = None
        self._jumped = False
        self._rest = QTimer(self)
        self._rest.setSingleShot(True)
        self._rest.setInterval(REST_MS)
        self._rest.timeout.connect(self.released)

    def sizeHint(self) -> QSize:
        """Return the preferred size."""
        return QSize(220, 26)

    @property
    def is_dragging(self) -> bool:
        """Whether the mouse holds the handle."""
        return self._drag_x is not None

    def show_position(self, position: float, start: float) -> None:
        """Show a value and the starting value without reporting a movement.

        Args:
            position: Place of the value, from 0 to 1.
            start: Place of the starting value, from 0 to 1.
        """
        if not self.is_dragging:
            self.position = position
        self.start = start
        self.update()

    # -- input ---------------------------------------------------------------

    def _x(self, position: float) -> float:
        return _MARGIN + position * (self.width() - 2 * _MARGIN)

    def _move_by(self, step: float) -> None:
        position = min(1.0, max(0.0, self.position + step))
        if position != self.position:
            self.position = position
            self.update()
            self.moved.emit(position)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        """Grab the handle, or bring it to the pointer."""
        if event.button() != Qt.MouseButton.LeftButton:
            super().mousePressEvent(event)
            return
        self._rest.stop()
        x = event.position().x()
        self._drag_x = x
        self._jumped = abs(x - self._x(self.position)) > _HANDLE + 2
        if self._jumped:
            travel = self.width() - 2 * _MARGIN
            self._move_by((x - _MARGIN) / travel - self.position)
        self.update()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        """Move with the pointer, ten times finer with Shift."""
        if self._drag_x is None:
            return
        x = event.position().x()
        step = (x - self._drag_x) / (self.width() - 2 * _MARGIN)
        self._drag_x = x
        fine = event.modifiers() & Qt.KeyboardModifier.ShiftModifier
        self._move_by(step * (_FINE if fine else 1))

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        """End the movement."""
        if self._drag_x is not None and event.button() == Qt.MouseButton.LeftButton:
            self._drag_x = None
            self.update()
            self.released.emit()

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        """Return to the start, unless the first click moved the handle here."""
        if event.button() == Qt.MouseButton.LeftButton and not self._jumped:
            self.resetRequested.emit()

    def wheelEvent(self, event: QWheelEvent) -> None:
        """Move one step if the slider has the focus, else let the panel scroll."""
        if not self.hasFocus() or not event.angleDelta().y():
            event.ignore()
            return
        fine = event.modifiers() & Qt.KeyboardModifier.ShiftModifier
        self._move_by(event.angleDelta().y() / 120 * _STEP * (_FINE if fine else 1))
        self._rest.start()
        event.accept()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        """Move with the arrow and page keys."""
        key = event.key()
        if key == Qt.Key.Key_Home:
            self._rest.stop()
            self.resetRequested.emit()
        elif key == Qt.Key.Key_Escape and (self.is_dragging or self._rest.isActive()):
            self._rest.stop()
            self._drag_x = None
            self.cancelled.emit()
        elif key in _KEY_STEPS:
            fine = event.modifiers() & Qt.KeyboardModifier.ShiftModifier
            self._move_by(_KEY_STEPS[key] * _STEP * (_FINE if fine else 1))
            self._rest.start()
        else:
            super().keyPressEvent(event)

    def focusInEvent(self, event: QFocusEvent) -> None:
        """Show the focus ring."""
        super().focusInEvent(event)
        self.update()

    def focusOutEvent(self, event: QFocusEvent) -> None:
        """End a movement by keys at once."""
        super().focusOutEvent(event)
        if self._rest.isActive():
            self._rest.stop()
            self.released.emit()
        self.update()

    # -- painting --------------------------------------------------------------

    def paintEvent(self, event: QPaintEvent) -> None:
        """Paint the track, the way from the start, its mark and the handle."""
        theme = current_theme()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        middle = self.height() / 2
        here, start = self._x(self.position), self._x(self.start)
        accent = theme.color("accent" if self.isEnabled() else "text-disabled")
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(theme.color("border-strong"))
        track = QRectF(QPointF(self._x(0), middle - 1.5), QPointF(self._x(1), 0))
        track.setHeight(3)
        painter.drawRoundedRect(track, 1.5, 1.5)
        painter.setBrush(accent)
        painter.drawRect(QRectF(min(here, start), middle - 1.5, abs(here - start), 3))
        painter.setBrush(theme.color("text-secondary"))
        painter.drawRoundedRect(QRectF(start - 1, middle - 8, 2, 16), 1, 1)
        radius = _HANDLE if self.is_dragging else _HANDLE - 1
        if self.hasFocus():
            ring = QColor(theme.color("focus-ring"))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(ring, 1.5))
            painter.drawEllipse(QPointF(here, middle), radius + 2.5, radius + 2.5)
        painter.setPen(QPen(theme.color("surface-0"), 1.5))
        painter.setBrush(accent)
        painter.drawEllipse(QPointF(here, middle), radius, radius)
        painter.end()
