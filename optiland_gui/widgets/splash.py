"""Startup splash: a wide branded card with real load stages.

The splash is created by the application entry point and receives progress
from :class:`~optiland_gui.main_window.MainWindow` through a plain callback,
so core code never imports this module. It only appears when startup is
slower than :data:`SHOW_AFTER_MS`, fades out into the main window over the
``dur-slow`` motion token and never sets ``WindowStaysOnTopHint`` (that would
hide error dialogs).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _dist_version

from PySide6.QtCore import (
    QEasingCurve,
    QPropertyAnimation,
    QRectF,
    Qt,
    QTimer,
)
from PySide6.QtGui import QFont, QGuiApplication, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QWidget

from optiland_gui.theme.engine import current_theme
from optiland_gui.theme.icons import icon

#: A startup shorter than this never shows the splash.
SHOW_AFTER_MS = 400
CARD_SIZE = (640, 360)

#: The real startup stages, in order.
STAGES: tuple[str, ...] = (
    "Loading Python modules",
    "Loading glass catalogs",
    "Building workspace",
    "Opening design",
)

ProgressCallback = Callable[[str, float], None]


def package_version() -> str:
    """Return the installed Optiland version, or ``""`` if it is unknown.

    ``optiland`` exposes no ``__version__`` attribute, so the installed
    distribution metadata is read instead (without importing the package).
    """
    try:
        return _dist_version("optiland")
    except PackageNotFoundError:
        return ""


class SplashCard(QWidget):
    """The 640x360 card that shows the logo, version, stage and progress.

    Args:
        version: Version string shown under the wordmark.
    """

    def __init__(self, version: str | None = None) -> None:
        super().__init__(
            None,
            Qt.WindowType.SplashScreen
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.NoDropShadowWindowHint,
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self.setFixedSize(*CARD_SIZE)
        self._version = package_version() if version is None else version
        self._stage = ""
        self._fraction = 0.0
        self.setWindowTitle("Optiland")

    @property
    def stage(self) -> str:
        """The stage line currently shown."""
        return self._stage

    @property
    def fraction(self) -> float:
        """Progress shown by the bar, from 0 to 1."""
        return self._fraction

    def set_progress(self, stage: str, fraction: float) -> None:
        """Update the stage line and progress bar.

        Args:
            stage: Text of the stage line.
            fraction: Progress from 0 to 1.
        """
        self._stage = stage
        self._fraction = min(1.0, max(0.0, fraction))
        self.update()

    def paintEvent(self, event) -> None:  # noqa: ANN001, N802
        """Draw the card, ring, wordmark, version, stage line and bar."""
        theme = current_theme()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        width, height = self.width(), self.height()
        radius = float(theme.token("radius-lg").removesuffix("px")) * 2
        card = QRectF(0.5, 0.5, width - 1, height - 1)
        path = QPainterPath()
        path.addRoundedRect(card, radius, radius)
        painter.fillPath(path, theme.color("surface-1"))
        painter.setPen(QPen(theme.color("border"), 1))
        painter.drawPath(path)

        ring = icon("home", "accent", size=72).pixmap(72, 72)
        wordmark = QFont(self.font())
        wordmark.setPixelSize(44)
        wordmark.setWeight(QFont.Weight.DemiBold)
        painter.setFont(wordmark)
        text_width = painter.fontMetrics().horizontalAdvance("Optiland")
        gap = 14
        total = ring.deviceIndependentSize().width() + gap + text_width
        left = (width - total) / 2
        top = 78
        painter.drawPixmap(int(left), top, ring)
        painter.setPen(theme.color("text-primary"))
        painter.drawText(
            QRectF(left + 72 + gap, top, text_width + 4, 72),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            "Optiland",
        )

        small = QFont(self.font())
        small.setPixelSize(13)
        painter.setFont(small)
        painter.setPen(theme.color("text-muted"))
        if self._version:
            painter.drawText(
                QRectF(0, top + 84, width, 22),
                Qt.AlignmentFlag.AlignCenter,
                f"Version {self._version}",
            )
        painter.setPen(theme.color("text-secondary"))
        painter.drawText(
            QRectF(48, height - 64, width - 96, 20),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            self._stage,
        )
        track = QRectF(48, height - 36, width - 96, 4)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(theme.color("surface-3"))
        painter.drawRoundedRect(track, 2, 2)
        painter.setBrush(theme.color("accent"))
        painter.drawRoundedRect(
            QRectF(track.x(), track.y(), track.width() * self._fraction, 4), 2, 2
        )
        painter.end()


class StartupSplash:
    """Shows :class:`SplashCard` only if startup is slow, then fades it out.

    Args:
        clock: Monotonic clock in seconds; inject a fake one in tests.
        show_after_ms: Startup time after which the card appears.
        pump: Called after the card changes so it repaints during the blocking
            startup; defaults to repainting the card directly.
        version: Version text; defaults to :func:`package_version`.
    """

    def __init__(
        self,
        clock: Callable[[], float] = time.monotonic,
        show_after_ms: int = SHOW_AFTER_MS,
        pump: Callable[[], None] | None = None,
        version: str | None = None,
    ) -> None:
        self._clock = clock
        self._show_after = show_after_ms / 1000.0
        self._pump = pump if pump is not None else self._process_events
        self._version = version
        self._started = clock()
        self._stage = ""
        self._fraction = 0.0
        self._finished = False
        self._card: SplashCard | None = None
        self._animation: QPropertyAnimation | None = None
        self._timer = QTimer()
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._maybe_show)
        self._timer.start(show_after_ms)

    def _process_events(self) -> None:
        """Repaint the card directly, without running the event loop.

        ``QApplication.processEvents`` would also deliver user input and queued
        events to a half-built main window, so only the card is repainted.
        """
        if self._card is not None:
            self._card.repaint()

    @property
    def card(self) -> SplashCard | None:
        """The card widget, or ``None`` while it was never needed."""
        return self._card

    @property
    def visible(self) -> bool:
        """Whether the card is currently on screen."""
        if self._card is None:
            return False
        try:
            return self._card.isVisible()
        except RuntimeError:  # the card closed and was deleted
            return False

    def report(self, stage: str, fraction: float) -> None:
        """Record a startup stage; shows the card if startup is already slow.

        Args:
            stage: Human-readable stage, one of :data:`STAGES`.
            fraction: Progress from 0 to 1.
        """
        self._stage, self._fraction = stage, fraction
        if self._card is None and self._clock() - self._started >= self._show_after:
            self._maybe_show()
        if self._card is not None:
            self._card.set_progress(stage, fraction)
            self._pump()

    def _maybe_show(self) -> None:
        if self._finished or self._card is not None:
            return
        if self._clock() - self._started < self._show_after:
            return
        card = SplashCard(self._version)
        card.set_progress(self._stage, self._fraction)
        screen = QGuiApplication.primaryScreen()
        if screen is not None:
            area = screen.availableGeometry()
            card.move(
                area.x() + (area.width() - card.width()) // 2,
                area.y() + (area.height() - card.height()) // 2,
            )
        self._card = card
        card.show()
        self._pump()

    def finish(self) -> None:
        """Stop the timer and fade the card out (no fade if motion is reduced)."""
        self._finished = True
        self._timer.stop()
        card = self._card
        if card is None:
            return
        duration = int(current_theme().token("dur-slow"))
        if duration <= 0:
            card.close()
            return
        animation = QPropertyAnimation(card, b"windowOpacity", card)
        animation.setDuration(duration)
        animation.setStartValue(1.0)
        animation.setEndValue(0.0)
        animation.setEasingCurve(QEasingCurve.Type.OutCubic)
        animation.finished.connect(card.close)
        self._animation = animation
        animation.start()
