"""Building blocks of the Dash hero strip.

This module holds the pure value logic (formatting and the better/worse
semantics of a change) and the small widgets that show it: :class:`MetricTile`
with a counting number, a delta chip and a sparkline, :class:`HealthChip`, a
shimmering :class:`SkeletonWidget` and the generic :class:`ReflowGrid`.

Custom-painted pieces read their colours from :data:`PALETTES` (``QPainter`` does
not see the Qt style sheet); frames and plain labels are styled by QSS.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from PySide6.QtCore import (
    QEasingCurve,
    QPointF,
    QRectF,
    QSize,
    Qt,
    QTimer,
    QVariantAnimation,
)
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetrics,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
)
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from optiland_gui.theme.engine import current_theme
from optiland_gui.theme.motion import NumberTween, is_reduce_motion, motion_duration

if TYPE_CHECKING:
    from collections.abc import Sequence

Better = Literal["lower", "higher"] | None
Verdict = Literal["good", "bad", "neutral", "flat"]

#: Colours for the custom-painted widgets, per theme.
PALETTES: dict[str, dict[str, str]] = {
    "dark": {
        "good": "#5CC77A",
        "bad": "#F0707A",
        "warn": "#E8B04A",
        "neutral": "#5BA8E6",
        "flat": "#8B929B",
        "muted": "#8B929B",
        "fg": "#E6E8EB",
        "skeleton": "#343A42",
        "shine": "#444B55",
    },
    "light": {
        "good": "#1E8E3E",
        "bad": "#C62828",
        "warn": "#B26A00",
        "neutral": "#0B6FB8",
        "flat": "#6C757D",
        "muted": "#6C757D",
        "fg": "#212529",
        "skeleton": "#E4E8EC",
        "shine": "#F4F6F8",
    },
}

#: Relative change below which a metric counts as unchanged (0.05 %).
FLAT_TOLERANCE = 5e-4
#: Duration of the number count animation in milliseconds.
COUNT_MS = 300


@dataclass(frozen=True)
class MetricSpec:
    """Description of one hero metric.

    Attributes:
        key: Identifier used in the Dash result.
        label: Short caption shown above the number.
        unit: Unit text beside the number (may be empty).
        digits: Decimals shown.
        better: ``"lower"`` or ``"higher"`` when a direction is an improvement;
            ``None`` for specifications (EFL, F/#...) where neither is "better".
        description: Tooltip sentence explaining the metric.
    """

    key: str
    label: str
    unit: str = ""
    digits: int = 2
    better: Better = None
    description: str = ""


@dataclass(frozen=True)
class Delta:
    """Change of a metric against its baseline.

    Attributes:
        pct: Relative change in percent (``None`` when the baseline is zero).
        arrow: ``"▲"``, ``"▼"`` or ``"•"`` (unchanged).
        verdict: ``"good"``, ``"bad"``, ``"neutral"`` (no preferred direction) or
            ``"flat"`` (unchanged).
        text: Chip text such as ``"▼ 2.3%"``.
    """

    pct: float | None
    arrow: str
    verdict: Verdict
    text: str


def format_value(value: float | None, digits: int = 2) -> str:
    """Format a metric number; ``None`` and non-finite values become an em dash.

    Args:
        value: The number.
        digits: Decimals for ordinary magnitudes.

    Returns:
        The text without unit. Large numbers drop decimals and tiny non-zero
        numbers switch to scientific notation.
    """
    if value is None or not math.isfinite(value):
        return "—"
    magnitude = abs(value)
    if magnitude >= 1e6 or (0 < magnitude < 10 ** -(digits + 1)):
        return f"{value:.2e}"
    if magnitude >= 1000:
        return f"{value:,.{max(digits - 2, 0)}f}"
    return f"{value:.{digits}f}"


def _pct_text(pct: float) -> str:
    magnitude = abs(pct)
    if magnitude >= 1000:
        return ">999%"
    if magnitude >= 100:
        return f"{magnitude:.0f}%"
    if magnitude >= 1:
        return f"{magnitude:.1f}%"
    return f"{magnitude:.2f}%"


def delta_info(
    value: float | None, baseline: float | None, better: Better = None
) -> Delta | None:
    """Describe the change from ``baseline`` to ``value``.

    The colour follows whether the change is better or worse for this metric,
    not the sign: a falling RMS spot is ``"good"``, a falling MTF is ``"bad"``.

    Args:
        value: Current value.
        baseline: Reference value.
        better: Direction that counts as an improvement, or ``None``.

    Returns:
        A :class:`Delta`, or ``None`` when either number is unavailable.
    """
    if value is None or baseline is None:
        return None
    if not (math.isfinite(value) and math.isfinite(baseline)):
        return None
    change = value - baseline
    scale = abs(baseline)
    if scale < 1e-12:
        if abs(change) < 1e-12:
            return Delta(0.0, "•", "flat", "• 0.0%")
        pct = None
    else:
        pct = 100.0 * change / scale
    if pct is not None and abs(pct) < 100 * FLAT_TOLERANCE:
        return Delta(0.0, "•", "flat", "• 0.0%")
    up = change > 0
    arrow = "▲" if up else "▼"
    if better is None:
        verdict: Verdict = "neutral"
    elif (better == "higher") == up:
        verdict = "good"
    else:
        verdict = "bad"
    text = f"{arrow} {_pct_text(pct)}" if pct is not None else arrow
    return Delta(pct, arrow, verdict, text)


class DeltaChip(QWidget):
    """A small rounded chip showing a :class:`Delta`, tinted by its verdict."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("MetricDelta")
        self.delta: Delta | None = None
        self.theme = "dark"
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

    def _font(self) -> QFont:
        font = QFont(self.font())
        font.setPixelSize(11)
        font.setWeight(QFont.Weight.DemiBold)
        return font

    def text(self) -> str:
        """Return the chip text (empty when there is no baseline change)."""
        return self.delta.text if self.delta else ""

    def set_delta(self, delta: Delta | None) -> None:
        """Show ``delta``; ``None`` leaves an empty placeholder of the same size."""
        self.delta = delta
        self.updateGeometry()
        self.update()

    def set_theme(self, theme: str) -> None:
        """Switch to the colours of ``"dark"`` or ``"light"``."""
        self.theme = theme
        self.update()

    def sizeHint(self) -> QSize:
        metrics = QFontMetrics(self._font())
        text = self.delta.text if self.delta else "▲ 00.0%"
        return QSize(metrics.horizontalAdvance(text) + 14, 18)

    def paintEvent(self, _event) -> None:  # noqa: N802
        if self.delta is None:
            return
        palette = PALETTES.get(self.theme, PALETTES["dark"])
        color = QColor(palette[self.delta.verdict])
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        background = QColor(color)
        background.setAlpha(40)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(background)
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        painter.drawRoundedRect(rect, rect.height() / 2, rect.height() / 2)
        painter.setPen(color)
        painter.setFont(self._font())
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, self.delta.text)
        painter.end()


class Sparkline(QWidget):
    """A tiny filled line chart of the recent values of one metric."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.values: list[float] = []
        self.verdict: Verdict = "neutral"
        self.theme = "dark"
        self.setFixedHeight(22)
        self.setMinimumWidth(48)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def set_series(self, values: Sequence[float], verdict: Verdict = "neutral") -> None:
        """Install the series to draw and the colour verdict of its trend."""
        self.values = [float(v) for v in values if math.isfinite(v)]
        self.verdict = verdict
        self.update()

    def set_theme(self, theme: str) -> None:
        """Switch to the colours of ``"dark"`` or ``"light"``."""
        self.theme = theme
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802
        palette = PALETTES.get(self.theme, PALETTES["dark"])
        color = QColor(palette["flat" if self.verdict == "flat" else self.verdict])
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(self.rect()).adjusted(2, 3, -3, -3)
        if len(self.values) < 2:
            # One sample: a flat dotted baseline so the slot never looks broken.
            pen = QPen(color, 1.0, Qt.PenStyle.DotLine)
            color.setAlpha(110)
            pen.setColor(color)
            painter.setPen(pen)
            y = rect.center().y()
            painter.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))
            painter.end()
            return
        low, high = min(self.values), max(self.values)
        span = high - low
        count = len(self.values)

        def point(i: int, v: float) -> QPointF:
            fraction = 0.5 if span <= 0 else (v - low) / span
            return QPointF(
                rect.left() + rect.width() * i / (count - 1),
                rect.bottom() - rect.height() * fraction,
            )

        points = [point(i, v) for i, v in enumerate(self.values)]
        line = QPainterPath(points[0])
        for p in points[1:]:
            line.lineTo(p)
        area = QPainterPath(line)
        area.lineTo(QPointF(points[-1].x(), self.height()))
        area.lineTo(QPointF(points[0].x(), self.height()))
        area.closeSubpath()
        gradient = QLinearGradient(0, rect.top(), 0, self.height())
        top = QColor(color)
        top.setAlpha(70)
        bottom = QColor(color)
        bottom.setAlpha(0)
        gradient.setColorAt(0, top)
        gradient.setColorAt(1, bottom)
        painter.fillPath(area, gradient)
        painter.setPen(QPen(color, 1.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.drawPath(line)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(color)
        painter.drawEllipse(points[-1], 2.2, 2.2)
        painter.end()


class MetricTile(QFrame):
    """One hero metric: caption, big counting number, delta chip, sparkline.

    Args:
        spec: What the tile shows.
        parent: Optional parent widget.
    """

    def __init__(self, spec: MetricSpec, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("MetricTile")
        self.spec = spec
        self.value: float | None = None
        self.displayed: float | None = None
        self.unit = spec.unit
        self.theme = "dark"
        self.setToolTip(spec.description)
        self.setMinimumWidth(130)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 9, 12, 9)
        layout.setSpacing(2)
        self.caption = QLabel(spec.label.upper())
        self.caption.setObjectName("MetricTileCaption")
        layout.addWidget(self.caption)

        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(4)
        self.number = QLabel("—")
        self.number.setObjectName("MetricTileValue")
        self.unit_label = QLabel(spec.unit)
        self.unit_label.setObjectName("MetricTileUnit")
        self.number.setSizePolicy(
            QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Preferred
        )
        self.unit_label.setSizePolicy(
            QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Preferred
        )
        row.addWidget(self.number, 0, Qt.AlignmentFlag.AlignBottom)
        row.addWidget(self.unit_label, 0, Qt.AlignmentFlag.AlignBottom)
        row.addStretch(1)
        layout.addLayout(row)

        footer = QHBoxLayout()
        footer.setContentsMargins(0, 2, 0, 0)
        footer.setSpacing(8)
        self.chip = DeltaChip()
        self.spark = Sparkline()
        footer.addWidget(self.chip)
        footer.addWidget(self.spark, 1)
        layout.addLayout(footer)

        self._tween = NumberTween(self)
        self._flash_color: QColor | None = None
        self._flash_alpha = 0.0
        self._flash_anim = QVariantAnimation(self)
        self._flash_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._flash_anim.valueChanged.connect(self._on_flash_step)
        self._flash_anim.finished.connect(self._on_flash_finished)

    # ------------------------------------------------------------------
    def text(self) -> str:
        """Return the number text currently shown (mid-animation too)."""
        return self.number.text()

    @property
    def target_text(self) -> str:
        """The number text the tile shows once any animation has finished."""
        return format_value(self.value, self.spec.digits)

    @property
    def animating(self) -> bool:
        """Whether the number is currently counting."""
        return self._tween.running

    @property
    def flashing(self) -> bool:
        """Whether the background delta flash is currently active."""
        return self._flash_anim.state() == QVariantAnimation.State.Running

    def set_theme(self, theme: str) -> None:
        """Switch the custom-painted parts to ``"dark"`` or ``"light"``."""
        self.theme = theme
        self.chip.set_theme(theme)
        self.spark.set_theme(theme)

    def set_unit(self, unit: str) -> None:
        """Replace the unit text (used when it depends on the optic)."""
        self.unit = unit
        self.unit_label.setText(unit)

    def update_metric(
        self,
        value: float | None,
        baseline: float | None,
        history: Sequence[float],
        animate: bool = True,
    ) -> Delta | None:
        """Show a new value with its change against ``baseline``.

        Args:
            value: Current value (``None`` shows an em dash).
            baseline: Reference for the delta chip.
            history: Recent values, oldest first, for the sparkline.
            animate: Count to the value over :data:`COUNT_MS` when it changed.

        Returns:
            The delta that is displayed, if any.
        """
        previous = self.displayed
        previous_value = self.value
        self.value = value
        delta = delta_info(value, baseline, self.spec.better)
        self.chip.set_delta(delta)
        verdict: Verdict = delta.verdict if delta else "neutral"
        self.spark.set_series(history, verdict)
        tip = [self.spec.description] if self.spec.description else []
        if value is not None:
            tip.append(f"Now: {format_value(value, self.spec.digits + 2)} {self.unit}")
        if baseline is not None:
            tip.append(
                f"Baseline: {format_value(baseline, self.spec.digits + 2)} {self.unit}"
            )
        self.setToolTip("\n".join(tip).strip())

        self._tween.stop()
        if value is None:
            self.displayed = None
            self.number.setText("—")
        elif (
            animate
            and previous is not None
            and self.isVisible()
            and abs(previous - value) > 0.5 * 10**-self.spec.digits
        ):
            self._tween.start(
                float(previous),
                float(value),
                lambda v: format_value(v, self.spec.digits),
                self.number.setText,
                on_step=self._on_step,
                on_finished=self._on_finished,
            )
        else:
            self.displayed = value
            self.number.setText(format_value(value, self.spec.digits))

        self._maybe_flash(previous_value, value, animate)
        return delta

    def finish_animation(self) -> None:
        """Jump to the end of a running count animation."""
        self._tween.finish()

    def _on_step(self, current: float) -> None:
        self.displayed = float(current)

    def _on_finished(self) -> None:
        self.displayed = self.value
        self.number.setText(self.target_text)

    def _maybe_flash(
        self,
        previous_value: float | None,
        new_value: float | None,
        animate: bool,
    ) -> None:
        """Flash the tile background when an edited metric improves or worsens."""
        if (
            not animate
            or not self.isVisible()
            or self.spec.better is None
            or previous_value is None
            or new_value is None
            or is_reduce_motion()
        ):
            return
        dur = motion_duration("dur-slow")
        if dur <= 0:
            return
        step = delta_info(new_value, previous_value, self.spec.better)
        if step is None or step.verdict in ("flat", "neutral"):
            return
        token_name = "success-bg" if step.verdict == "good" else "warning-bg"
        self._flash_anim.stop()
        self._flash_color = current_theme().color(token_name)
        self._flash_alpha = 1.0
        self._flash_anim.setDuration(dur)
        self._flash_anim.setStartValue(1.0)
        self._flash_anim.setEndValue(0.0)
        self._flash_anim.start()
        self.update()

    def _on_flash_step(self, alpha: object) -> None:
        self._flash_alpha = float(alpha)  # type: ignore[arg-type]
        self.update()

    def _on_flash_finished(self) -> None:
        self._flash_color = None
        self._flash_alpha = 0.0
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        super().paintEvent(event)
        if self._flash_color is not None and self._flash_alpha > 0.0:
            painter = QPainter(self)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            color = QColor(self._flash_color)
            color.setAlpha(round(color.alpha() * self._flash_alpha))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(color)
            rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
            painter.drawRoundedRect(rect, 6, 6)
            painter.end()


class HealthChip(QWidget):
    """A status pill: glyph, short label and a tooltip with the detail.

    Args:
        key: Identifier of the check.
        label: Text of the chip.
        parent: Optional parent widget.
    """

    GLYPH = {"ok": "✓", "warn": "!", "bad": "✕"}

    def __init__(self, key: str, label: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("HealthChip")
        self.key = key
        self.label = label
        self.level = "ok"
        self.theme = "dark"
        self.setFixedHeight(26)
        self.setMinimumWidth(110)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def set_state(self, level: str, detail: str) -> None:
        """Set the severity (``ok``, ``warn`` or ``bad``) and tooltip text."""
        self.level = level
        self.setToolTip(detail)
        self.update()

    def set_theme(self, theme: str) -> None:
        """Switch to the colours of ``"dark"`` or ``"light"``."""
        self.theme = theme
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802
        palette = PALETTES.get(self.theme, PALETTES["dark"])
        key = {"ok": "good", "warn": "warn", "bad": "bad"}.get(self.level, "flat")
        color = QColor(palette[key])
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        background = QColor(color)
        background.setAlpha(34)
        border = QColor(color)
        border.setAlpha(90)
        painter.setPen(QPen(border, 1.0))
        painter.setBrush(background)
        painter.drawRoundedRect(rect, rect.height() / 2, rect.height() / 2)
        dot = QRectF(rect.left() + 6, rect.center().y() - 8, 16, 16)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(color)
        painter.drawEllipse(dot)
        font = QFont(self.font())
        font.setPixelSize(10)
        font.setBold(True)
        painter.setFont(font)
        painter.setPen(QColor("#10141A"))
        painter.drawText(
            dot, Qt.AlignmentFlag.AlignCenter, self.GLYPH.get(self.level, "?")
        )
        font.setBold(False)
        font.setPixelSize(12)
        painter.setFont(font)
        painter.setPen(QColor(palette["fg"]))
        text_rect = QRectF(
            dot.right() + 7, rect.top(), rect.right() - dot.right() - 12, rect.height()
        )
        elided = QFontMetrics(font).elidedText(
            self.label, Qt.TextElideMode.ElideRight, int(text_rect.width())
        )
        painter.drawText(
            text_rect,
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            elided,
        )
        painter.end()


class SkeletonWidget(QWidget):
    """Placeholder bars with a moving highlight, shown while a card loads.

    The shimmer timer only runs while the widget is visible.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("DashSkeleton")
        self.theme = "dark"
        self.phase = 0.0
        self.setMinimumHeight(110)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._timer = QTimer(self)
        self._timer.setInterval(33)
        self._timer.timeout.connect(self._tick)

    def set_theme(self, theme: str) -> None:
        """Switch to the colours of ``"dark"`` or ``"light"``."""
        self.theme = theme
        self.update()

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        if is_reduce_motion():
            self._timer.stop()
        else:
            self._timer.start()

    def hideEvent(self, event) -> None:  # noqa: N802
        super().hideEvent(event)
        self._timer.stop()

    def _tick(self) -> None:
        self.phase = (self.phase + 0.018) % 1.6
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802
        palette = PALETTES.get(self.theme, PALETTES["dark"])
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        base, shine = QColor(palette["skeleton"]), QColor(palette["shine"])
        width, height = self.width(), self.height()
        gradient = QLinearGradient(
            -width * 0.6 + self.phase * width * 1.6, 0, self.phase * width * 1.6, 0
        )
        gradient.setColorAt(0.0, base)
        gradient.setColorAt(0.5, shine)
        gradient.setColorAt(1.0, base)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(gradient)
        bars = ((0.0, 0.62), (0.0, 0.9), (0.0, 0.48))
        bar_height = 12.0
        gap = 12.0
        block = QRectF(0, 0, width, height)
        total = len(bars) * bar_height + (len(bars) - 1) * gap
        top = block.center().y() - total / 2
        for index, (_, fraction) in enumerate(bars):
            painter.drawRoundedRect(
                QRectF(
                    0, top + index * (bar_height + gap), width * fraction, bar_height
                ),
                6,
                6,
            )
        painter.end()


class ReflowGrid(QWidget):
    """Place widgets in a grid whose column count follows the width.

    Args:
        min_cell: Minimum width of one cell in pixels.
        allowed: Permitted column counts, ascending. ``None`` allows ``1..max``.
        max_columns: Upper bound when ``allowed`` is ``None``.
        parent: Optional parent widget.
    """

    def __init__(
        self,
        min_cell: int,
        allowed: Sequence[int] | None = None,
        max_columns: int = 8,
        spacing: int = 10,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.min_cell = min_cell
        self.allowed = tuple(allowed) if allowed else tuple(range(1, max_columns + 1))
        self.items: list[QWidget] = []
        self.columns = 0
        self._grid = QGridLayout(self)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setSpacing(spacing)
        # The widget's minimum width is one cell (see minimumSizeHint), so the
        # grid can always reflow to fewer columns when the panel narrows.
        self._grid.setSizeConstraint(QGridLayout.SizeConstraint.SetNoConstraint)

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        """Allow shrinking to one cell so the grid can reflow to fewer columns."""
        hint = super().minimumSizeHint()
        return QSize(min(hint.width(), self.min_cell), hint.height())

    def add(self, widget: QWidget) -> None:
        """Append ``widget``; it is placed on the next reflow."""
        self.items.append(widget)
        self.reflow(force=True)

    def set_items(self, widgets: Sequence[QWidget]) -> None:
        """Replace the placed widgets (the caller hides the ones left out)."""
        for widget in self.items:
            self._grid.removeWidget(widget)
        self.items = list(widgets)
        self.reflow(force=True)

    def columns_for(self, width: int) -> int:
        """Return the column count used for a content width."""
        fit = max(
            1, (width + self._grid.spacing()) // (self.min_cell + self._grid.spacing())
        )
        chosen = self.allowed[0]
        for option in self.allowed:
            if option <= fit:
                chosen = option
        return chosen

    def reflow(self, force: bool = False) -> None:
        """Re-place the items for the current width."""
        columns = self.columns_for(self.width())
        if columns == self.columns and not force:
            return
        self.columns = columns
        for widget in self.items:
            self._grid.removeWidget(widget)
        for index, widget in enumerate(self.items):
            self._grid.addWidget(widget, index // columns, index % columns)
        for index in range(max(self.allowed) + 1):
            self._grid.setColumnStretch(index, 1 if index < columns else 0)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self.reflow()
