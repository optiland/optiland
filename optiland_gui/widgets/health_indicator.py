"""Status-bar health indicator ring and issue popover."""

from __future__ import annotations

import contextlib
from typing import Any

from PySide6.QtCore import (
    QEasingCurve,
    QPoint,
    QRectF,
    QSize,
    Qt,
    QVariantAnimation,
    Signal,
    Slot,
)
from PySide6.QtGui import QColor, QMouseEvent, QPainter, QPaintEvent, QPen
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from optiland_gui.theme.engine import ThemeEngine, current_theme

_RING_SIZE = 14
_ARC_SPAN_DEG = 100
_REVOLUTION_MS = 1000
_POPOVER_WIDTH = 340
_POPOVER_MAX_HEIGHT = 320


def _summarize_checks(checks: list[dict]) -> tuple[str, int, int]:
    """Return ``(overall_level, error_count, warning_count)`` for *checks*."""
    errors = sum(1 for c in checks if c.get("level") == "bad")
    warnings = sum(1 for c in checks if c.get("level") == "warn")
    if errors > 0:
        return "bad", errors, warnings
    if warnings > 0:
        return "warn", errors, warnings
    return "ok", 0, 0


class _RingGlyph(QWidget):
    """Small QPainter ring that reflects health severity or spins while busy."""

    def __init__(self, size: int = _RING_SIZE, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._size = int(size)
        self._level = "ok"
        self._computing = False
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
        return QSize(self._size, self._size)

    def is_static(self) -> bool:
        """Return ``True`` when reduce-motion is enabled."""
        return bool(self._engine.reduce_motion)

    def set_state(self, level: str, computing: bool) -> None:
        self._level = level
        self._computing = bool(computing)
        self._sync_animation()
        self.update()

    @Slot(object)
    def _on_angle(self, value: Any) -> None:
        self._angle = float(value)
        self.update()

    @Slot()
    def _on_theme_changed(self) -> None:
        engine = current_theme()
        if engine is not self._engine:
            with contextlib.suppress(RuntimeError, TypeError):
                self._engine.themeChanged.disconnect(self._on_theme_changed)
            self._engine = engine
            engine.themeChanged.connect(self._on_theme_changed)
        self._sync_animation()
        self.update()

    def _sync_animation(self) -> None:
        running = self.animation.state() == QVariantAnimation.State.Running
        should_run = self._computing and self.isVisible() and not self.is_static()
        if should_run and not running:
            self.animation.start()
        elif not should_run and running:
            self.animation.stop()
            self._angle = 0.0

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self._on_theme_changed()

    def hideEvent(self, event) -> None:  # noqa: N802
        super().hideEvent(event)
        self.animation.stop()

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        engine = self._engine
        stroke = 2.0
        inset = stroke / 2.0 + 0.5
        rect = QRectF(self.rect()).adjusted(inset, inset, -inset, -inset)

        if self._computing:
            track = QColor(engine.token("border-strong"))
            track.setAlphaF(0.4)
            painter.setPen(QPen(track, stroke))
            painter.drawEllipse(rect)

            accent = QColor(engine.token("accent"))
            pen = QPen(accent, stroke)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            painter.setPen(pen)
            painter.drawArc(
                rect,
                int(round((90.0 - self._angle) * 16)),
                -_ARC_SPAN_DEG * 16,
            )
            painter.end()
            return

        token_name = {
            "bad": "danger",
            "warn": "warning",
        }.get(self._level, "border-strong")
        ring_color = QColor(engine.token(token_name))
        painter.setPen(QPen(ring_color, stroke))
        painter.drawEllipse(rect)
        painter.end()


class _SeverityDot(QWidget):
    """Small colored circle for a popover issue row."""

    def __init__(self, level: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._level = level
        self.setFixedSize(10, 10)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        token_name = {
            "bad": "danger",
            "warn": "warning",
            "ok": "success",
        }.get(self._level, "border-strong")
        color = QColor(current_theme().token(token_name))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(color)
        painter.drawEllipse(QRectF(1.0, 1.0, 8.0, 8.0))
        painter.end()


class _IssueRow(QFrame):
    """Clickable row inside the health popover representing one check."""

    clicked = Signal(dict)

    def __init__(self, check: dict, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._check = dict(check)
        self.setObjectName("HealthIssueRow")
        self.setCursor(Qt.CursorShape.PointingHandCursor)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(8)

        dot_wrap = QWidget(self)
        dot_layout = QVBoxLayout(dot_wrap)
        dot_layout.setContentsMargins(0, 3, 0, 0)
        dot_layout.addWidget(_SeverityDot(self._check.get("level", "ok"), dot_wrap))
        dot_layout.addStretch(1)
        layout.addWidget(dot_wrap)

        text_col = QVBoxLayout()
        text_col.setContentsMargins(0, 0, 0, 0)
        text_col.setSpacing(2)

        title = QLabel(str(self._check.get("label", "")), self)
        title.setObjectName("HealthIssueTitle")
        text_col.addWidget(title)

        detail_text = str(self._check.get("detail", ""))
        if detail_text:
            detail = QLabel(detail_text, self)
            detail.setObjectName("HealthIssueDetail")
            detail.setWordWrap(True)
            text_col.addWidget(detail)

        layout.addLayout(text_col, 1)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(
            event.pos()
        ):
            self.clicked.emit(dict(self._check))
        super().mouseReleaseEvent(event)


class _HealthPopover(QFrame):
    """Styled popup listing all health checks."""

    issueClicked = Signal(dict)

    def __init__(self, checks: list[dict], parent: QWidget | None = None) -> None:
        super().__init__(
            parent,
            Qt.WindowType.Popup | Qt.WindowType.FramelessWindowHint,
        )
        self.setObjectName("HealthPopover")
        self.setFixedWidth(_POPOVER_WIDTH)
        self._apply_style()

        outer = QVBoxLayout(self)
        outer.setContentsMargins(8, 8, 8, 8)
        outer.setSpacing(6)

        header = QLabel("System Health", self)
        header.setObjectName("HealthPopoverHeader")
        outer.addWidget(header)

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setMaximumHeight(_POPOVER_MAX_HEIGHT)

        container = QWidget(scroll)
        col = QVBoxLayout(container)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(4)

        if not checks:
            empty = QLabel("No health checks available yet.", container)
            empty.setObjectName("HealthIssueDetail")
            empty.setWordWrap(True)
            col.addWidget(empty)
        else:
            # Show errors and warnings first, then passing checks.
            order = {"bad": 0, "warn": 1, "ok": 2}
            ordered = sorted(
                checks, key=lambda c: order.get(str(c.get("level", "ok")), 2)
            )
            for check in ordered:
                row = _IssueRow(check, container)
                row.clicked.connect(self._on_row_clicked)
                col.addWidget(row)

        col.addStretch(1)
        scroll.setWidget(container)
        outer.addWidget(scroll)

    def _apply_style(self) -> None:
        engine = current_theme()
        bg = engine.token("surface-popover")
        border = engine.token("border")
        fg = engine.token("text-primary")
        muted = engine.token("text-muted")
        hover = engine.token("surface-2")
        self.setStyleSheet(
            f"#HealthPopover {{ background: {bg}; border: 1px solid {border}; "
            f"border-radius: 6px; }}"
            f"#HealthPopoverHeader {{ color: {fg}; font-weight: 600; "
            f"padding: 2px 4px; }}"
            f"#HealthIssueRow {{ border-radius: 4px; background: transparent; }}"
            f"#HealthIssueRow:hover {{ background: {hover}; }}"
            f"#HealthIssueTitle {{ color: {fg}; font-weight: 600; }}"
            f"#HealthIssueDetail {{ color: {muted}; font-size: 11px; }}"
        )

    @Slot(dict)
    def _on_row_clicked(self, check: dict) -> None:
        self.close()
        self.issueClicked.emit(check)


class HealthIndicator(QWidget):
    """Status-bar ring glyph with issue count and clickable health popover.

    Signals:
        issueClicked: Emitted with the check ``dict`` when an issue row is clicked.
        surfaceSelected: Emitted with the first affected surface index when a
            clicked issue references one or more surfaces.
    """

    issueClicked = Signal(dict)
    surfaceSelected = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        """Create the status-bar health indicator.

        Args:
            parent: Optional parent widget.
        """
        super().__init__(parent)
        self.setObjectName("HealthIndicator")
        self.setCursor(Qt.CursorShape.PointingHandCursor)

        self._checks: list[dict] = []
        self._computing = False
        self._level = "ok"
        self._error_count = 0
        self._warning_count = 0
        self._popover: _HealthPopover | None = None

        layout = QHBoxLayout(self)
        layout.setContentsMargins(6, 2, 6, 2)
        layout.setSpacing(5)

        self._ring = _RingGlyph(_RING_SIZE, self)
        self._count_label = QLabel("", self)
        self._count_label.setObjectName("HealthIndicatorCount")
        self._count_label.hide()

        layout.addWidget(self._ring)
        layout.addWidget(self._count_label)

        self._engine = current_theme()
        self._engine.themeChanged.connect(self._apply_label_style)
        self._sync_ui()

    @property
    def checks(self) -> list[dict]:
        """Return the currently displayed health checks."""
        return list(self._checks)

    @property
    def is_computing(self) -> bool:
        """Return ``True`` while the indicator is in the spinning state."""
        return self._computing

    @property
    def level(self) -> str:
        """Return the worst severity level: ``'ok'``, ``'warn'``, or ``'bad'``."""
        return self._level

    @property
    def error_count(self) -> int:
        """Return the number of checks with level ``'bad'``."""
        return self._error_count

    @property
    def warning_count(self) -> int:
        """Return the number of checks with level ``'warn'``."""
        return self._warning_count

    @property
    def popover(self) -> _HealthPopover | None:
        """Return the currently open popover, if any."""
        return self._popover

    def is_static_spinner(self) -> bool:
        """Return ``True`` when reduce-motion keeps the spinner static."""
        return self._ring.is_static()

    @Slot(list)
    def set_checks(self, checks: list[dict]) -> None:
        """Update the displayed checks and severity summary."""
        self._checks = list(checks or [])
        self._level, self._error_count, self._warning_count = _summarize_checks(
            self._checks
        )
        self._sync_ui()

    @Slot(bool)
    def set_computing(self, computing: bool) -> None:
        """Toggle the computing spinner state."""
        self._computing = bool(computing)
        self._sync_ui()

    @Slot()
    def _apply_label_style(self) -> None:
        engine = current_theme()
        self._engine = engine
        token_name = {
            "bad": "danger-text",
            "warn": "warning-text",
        }.get(self._level, "text-muted")
        color = engine.token(token_name)
        self._count_label.setStyleSheet(
            f"color: {color}; font-weight: 600; font-size: 11px;"
        )

    def _sync_ui(self) -> None:
        self._ring.set_state(self._level, self._computing)
        self._apply_label_style()

        if self._computing:
            self.setToolTip("Checking system health\u2026")
        elif self._error_count > 0:
            self.setToolTip(
                f"System health: {self._error_count} error(s), "
                f"{self._warning_count} warning(s)"
            )
        elif self._warning_count > 0:
            self.setToolTip(f"System health: {self._warning_count} warning(s)")
        else:
            self.setToolTip("System health: all clear")

        if self._error_count > 0:
            self._count_label.setText(str(self._error_count))
            self._count_label.show()
        elif self._warning_count > 0:
            self._count_label.setText(str(self._warning_count))
            self._count_label.show()
        else:
            self._count_label.setText("")
            self._count_label.hide()

    def open_popover(self) -> _HealthPopover:
        """Open the health-issues popover anchored to this indicator."""
        self.close_popover()
        pop = _HealthPopover(self._checks, self)
        pop.issueClicked.connect(self._on_issue_clicked)
        pop.adjustSize()

        global_pos = self.mapToGlobal(QPoint(0, 0))
        x = global_pos.x() + self.width() - pop.width()
        y = global_pos.y() - pop.height() - 6
        screen = self.screen()
        if screen is not None:
            avail = screen.availableGeometry()
            x = max(avail.left() + 4, min(x, avail.right() - pop.width() - 4))
            if y < avail.top() + 4:
                y = global_pos.y() + self.height() + 6
        pop.move(x, y)
        pop.show()
        self._popover = pop
        return pop

    def close_popover(self) -> None:
        """Close the popover if it is open."""
        if self._popover is not None:
            self._popover.close()
            self._popover.deleteLater()
            self._popover = None

    @Slot(dict)
    def _on_issue_clicked(self, check: dict) -> None:
        self.issueClicked.emit(check)
        surfaces = check.get("surfaces") or []
        if surfaces:
            self.surfaceSelected.emit(int(surfaces[0]))

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(
            event.pos()
        ):
            self.open_popover()
        super().mouseReleaseEvent(event)
