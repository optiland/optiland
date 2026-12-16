"""Ring-motif busy indicator.

:class:`RingSpinner` draws a faint track ring with an ``accent`` arc that
turns at one revolution per second. With reduce-motion enabled in the theme
the arc is drawn static. The animation runs only while the widget is visible.
"""

from __future__ import annotations

import contextlib

from PySide6.QtCore import QEasingCurve, QRectF, QSize, Qt, QVariantAnimation
from PySide6.QtGui import QPainter, QPaintEvent, QPen
from PySide6.QtWidgets import QWidget

from optiland_gui.theme.engine import ThemeEngine, current_theme

_REVOLUTION_MS = 1000
_ARC_SPAN_DEG = 100


class RingSpinner(QWidget):
    """A small ring with a rotating accent arc.

    Attributes:
        animation: The looping angle animation (running only while visible
            and reduce-motion is off).
    """

    def __init__(self, size: int = 20, parent: QWidget | None = None) -> None:
        """Create the spinner.

        Args:
            size: Edge length in pixels.
            parent: Optional parent widget.
        """
        super().__init__(parent)
        self._size = int(size)
        self._angle = 0.0
        self.setFixedSize(self._size, self._size)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.animation = QVariantAnimation(self)
        self.animation.setStartValue(0.0)
        self.animation.setEndValue(360.0)
        self.animation.setDuration(_REVOLUTION_MS)
        self.animation.setLoopCount(-1)
        self.animation.setEasingCurve(QEasingCurve.Type.Linear)
        self.animation.valueChanged.connect(self._on_angle)
        self._engine: ThemeEngine = current_theme()
        self._engine.themeChanged.connect(self._on_theme_changed)

    def sizeHint(self) -> QSize:
        """Return the fixed size."""
        return QSize(self._size, self._size)

    def is_static(self) -> bool:
        """Return ``True`` when reduce-motion is on (no rotation)."""
        return bool(self._engine.reduce_motion)

    def _on_angle(self, value: float) -> None:
        self._angle = float(value)
        self.update()

    def _on_theme_changed(self) -> None:
        self._sync_animation()
        self.update()

    def _sync_animation(self) -> None:
        running = self.animation.state() == QVariantAnimation.State.Running
        should_run = self.isVisible() and not self.is_static()
        if should_run and not running:
            self.animation.start()
        elif not should_run and running:
            self.animation.stop()
            self._angle = 0.0

    def showEvent(self, event) -> None:  # noqa: ANN001
        """Start rotating when shown (re-binding to the current theme engine)."""
        super().showEvent(event)
        engine = current_theme()
        if engine is not self._engine:
            # The old engine may already be destroyed.
            with contextlib.suppress(RuntimeError, TypeError):
                self._engine.themeChanged.disconnect(self._on_theme_changed)
            self._engine = engine
            engine.themeChanged.connect(self._on_theme_changed)
        self._sync_animation()

    def hideEvent(self, event) -> None:  # noqa: ANN001
        """Stop rotating when hidden."""
        super().hideEvent(event)
        self.animation.stop()

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: ANN001
        """Paint the track ring and the accent arc."""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        width = max(1.5, self._size / 9.0)
        inset = width / 2.0 + 0.5
        rect = QRectF(self.rect()).adjusted(inset, inset, -inset, -inset)
        track = self._engine.color("border")
        painter.setPen(QPen(track, width))
        painter.drawEllipse(rect)
        pen = QPen(self._engine.color("accent"), width)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        start = 90.0 - self._angle
        # Static ring: a fixed, longer arc so the state still reads as "busy".
        span = 270.0 if self.is_static() else float(_ARC_SPAN_DEG)
        painter.drawArc(rect, round(start * 16), round(-span * 16))
        painter.end()
