"""The Dash workspace: a glanceable summary of the current optical system.

:class:`DashPanel` shows a grid of cards (first-order properties, layout, spot
diagram, FFT MTF, system summary and, when operands exist, a merit summary).
Everything numerical is computed by the shared calculation process through
:mod:`optiland_gui.services.dash_tasks`; the panel only submits a detached
snapshot, debounces document changes and paints the returned arrays with
``QPainter``. The Qt main thread never traces a ray.
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Any

import numpy as np
from PySide6.QtCore import (
    QEasingCurve,
    QPointF,
    QPropertyAnimation,
    QRectF,
    QSize,
    Qt,
    QTimer,
    Signal,
    Slot,
)
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import (
    QFrame,
    QGraphicsOpacityEffect,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from optiland_gui.configurations.active import active_goals
from optiland_gui.services.job_records import OpticSnapshot
from optiland_gui.theme.motion import is_reduce_motion, motion_duration
from optiland_gui.theme.tokens import MODES, resolve_tokens
from optiland_gui.utils.variants import set_variant
from optiland_gui.widgets.merit_table import operand_display_name
from optiland_gui.widgets.metric_tile import (
    HealthChip,
    MetricSpec,
    MetricTile,
    ReflowGrid,
    SkeletonWidget,
)
from optiland_gui.widgets.spectrum_strip import SpectrumStrip

if TYPE_CHECKING:
    from optiland_gui.optiland_connector import OptilandConnector
    from optiland_gui.services.job_records import JobResult

logger = logging.getLogger(__name__)

TARGET = "dash"
HANDLER = "optiland_gui.services.dash_tasks:prepare_dash"
DEBOUNCE_MS = 350


def _plot_colors(mode: str) -> dict[str, Any]:
    """Return the mini-plot colours for *mode*, resolved from the design tokens.

    QPainter does not read the Qt style sheet, so the plots take their colours
    from the token table directly.
    """
    t = resolve_tokens(mode if mode in MODES else "dark")
    return {
        "fg": t["text-primary"],
        "muted": t["text-muted"],
        "grid": t["border"],
        "accent": t["accent"],
        "lens": t["border-strong"],
        "series": [t[f"plot-cycle-{i}"] for i in range(1, 6)],
    }


#: The hero strip: what a lens designer checks first. ``better`` decides the
#: colour of the change chip; specifications (EFL, F/#, field, BFL) have none.
HERO_SPECS: tuple[MetricSpec, ...] = (
    MetricSpec("efl", "EFL", "mm", 2, None, "Effective focal length"),
    MetricSpec("fno", "F/#", "", 2, None, "Paraxial F-number (focal length / pupil)"),
    MetricSpec("field", "Max field", "\u00b0", 1, None, "Largest field coordinate"),
    MetricSpec("ttl", "Total track", "mm", 2, "lower", "First to image surface"),
    MetricSpec("bfl", "Back focus", "mm", 2, None, "Last surface to image"),
    MetricSpec(
        "rms_axis",
        "RMS spot \u00b7 axis",
        "\u00b5m",
        2,
        "lower",
        "RMS spot radius on axis, primary wavelength",
    ),
    MetricSpec(
        "rms_edge",
        "RMS spot \u00b7 edge",
        "\u00b5m",
        2,
        "lower",
        "RMS spot radius at the largest field, primary wavelength",
    ),
    MetricSpec(
        "mtf",
        "MTF \u00b7 30 lp/mm",
        "",
        3,
        "higher",
        "Mean of tangential and sagittal FFT MTF on axis at 30 cycles/mm",
    ),
)
#: Length of the per-metric history kept for the sparklines.
HISTORY_LENGTH = 40
#: Health chips in display order.
HEALTH_ORDER = ("vignetting", "rays", "thickness", "edge", "glass")
HEALTH_LABELS = {
    "vignetting": "Vignetting",
    "rays": "Ray failures",
    "thickness": "Negative thickness",
    "edge": "Thin edge",
    "glass": "Glass range",
}

# Width (px) at which the grid gains a column.
_COLUMN_WIDTH = 330
_MAX_COLUMNS = 3


def _fmt(value: float | None, digits: int = 3, unit: str = "") -> str:
    """Format ``value`` for a metric tile; ``None`` becomes an em dash."""
    if value is None:
        return "—"
    if abs(value) >= 1e5 or (value != 0 and abs(value) < 1e-3):
        text = f"{value:.2e}"
    else:
        text = f"{value:.{digits}f}"
    return f"{text} {unit}".strip()


def nice_extent(value: float) -> float:
    """Round ``value`` up to 1, 2, 5 times a power of ten."""
    if not math.isfinite(value) or value <= 0:
        return 1.0
    power = 10 ** math.floor(math.log10(value))
    for step in (1, 2, 5, 10):
        if value <= step * power:
            return step * power
    return 10 * power


class _MiniPlot(QWidget):
    """Base class for the small QPainter plots; subclasses implement ``paint``."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.colors = _plot_colors("dark")
        self.data: Any = None
        self.setMinimumHeight(150)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def sizeHint(self) -> QSize:
        return QSize(280, 170)

    def set_theme(self, theme: str) -> None:
        """Switch to the colours of ``"dark"`` or ``"light"``."""
        self.colors = _plot_colors(theme)
        self.update()

    def set_data(self, data: Any) -> None:
        """Install new plot data and repaint."""
        self.data = data
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self.data:
            self.paint(painter, QRectF(self.rect()).adjusted(2, 2, -2, -2))
        painter.end()

    def paint(self, painter: QPainter, rect: QRectF) -> None:
        """Draw the plot inside ``rect``."""

    def _text(self, painter: QPainter, x: float, y: float, text: str, align=None):
        painter.setPen(QColor(self.colors["muted"]))
        font = QFont(painter.font())
        font.setPixelSize(10)
        painter.setFont(font)
        if align is None:
            rect = QRectF(x - 60, y - 7, 120, 14)
            align = Qt.AlignmentFlag.AlignCenter
        else:  # right aligned: the text ends at ``x``
            rect = QRectF(x - 120, y - 7, 120, 14)
        painter.drawText(rect, align, text)


class LayoutPlot(_MiniPlot):
    """Equal-aspect 2D cross-section drawn from prepared layout primitives."""

    def paint(self, painter: QPainter, rect: QRectF) -> None:
        primitives = self.data["primitives"]
        points = [p["xy"] for p in primitives if len(p["xy"])]
        if not points:
            return
        everything = np.vstack(points)
        x0, y0 = everything.min(axis=0)
        x1, y1 = everything.max(axis=0)
        width, height = max(x1 - x0, 1e-9), max(y1 - y0, 1e-9)
        margin = 6.0
        inner = rect.adjusted(margin, margin, -margin, -margin)
        scale = min(inner.width() / width, inner.height() / height)
        ox = inner.center().x() - scale * (x0 + x1) / 2
        oy = inner.center().y() + scale * (y0 + y1) / 2

        def map_points(xy: np.ndarray) -> list[QPointF]:
            return [QPointF(ox + scale * x, oy - scale * y) for x, y in xy]

        series = self.colors["series"]
        fill = QColor(self.colors["lens"])
        fill.setAlpha(110)
        edge = QPen(QColor(self.colors["muted"]), 1.0)
        for item in primitives:
            if item["kind"] == "polygon":
                painter.setPen(edge)
                painter.setBrush(fill)
                painter.drawPolygon(QPolygonF(map_points(item["xy"])))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for item in primitives:
            if item["kind"] != "line" or len(item["xy"]) < 2:
                continue
            if item["role"] == "ray":
                color = QColor(series[item["color_index"] % len(series)])
                painter.setPen(QPen(color, 1.0))
            else:
                painter.setPen(edge)
            path = QPainterPath()
            mapped = map_points(item["xy"])
            path.moveTo(mapped[0])
            for point in mapped[1:]:
                path.lineTo(point)
            painter.drawPath(path)


class SpotPlot(_MiniPlot):
    """One small spot plot per field, all at a common scale.

    The data are ``{"fields": [...]}`` as ``spot_summary`` returns them. With
    ``"start"``, the fields of an earlier lens, its spots are drawn behind in
    the color of muted text.
    """

    MAX_FIELDS = 5

    def _kept(self, fields: list[dict]) -> list[dict]:
        if len(fields) <= self.MAX_FIELDS:
            return fields
        keep = np.unique(np.linspace(0, len(fields) - 1, self.MAX_FIELDS).round())
        return [fields[int(i)] for i in keep]

    @staticmethod
    def _dots(painter: QPainter, box: QRectF, field: dict, extent: float) -> None:
        half = box.width() / 2
        for x, y in zip(field["x"], field["y"], strict=False):
            if not np.isfinite(x + y):
                continue
            center = box.center() + QPointF(half * x / extent, -half * y / extent)
            painter.drawEllipse(center, 1.6, 1.6)

    def paint(self, painter: QPainter, rect: QRectF) -> None:
        fields = self._kept(self.data["fields"])
        start = self._kept(self.data.get("start") or [])
        reach = [np.abs(f[axis]) for f in (*fields, *start) for axis in "xy"]
        reach = np.concatenate([np.zeros(1), *reach])
        # A field that lost all rays has no dots, and must not stop the others.
        extent = nice_extent(reach[np.isfinite(reach)].max() or 1.0)
        gap = 6.0
        cell = (rect.width() - gap * (len(fields) - 1)) / len(fields)
        side = min(cell, rect.height() - 44)  # room for three lines of text
        if side <= 8:
            return
        top = rect.top() + 4
        series = self.colors["series"]
        for i, field in enumerate(fields):
            left = rect.left() + i * (cell + gap) + (cell - side) / 2
            box = QRectF(left, top, side, side)
            grid = QPen(QColor(self.colors["grid"]), 1.0)
            painter.setPen(grid)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(box)
            painter.drawLine(
                QPointF(box.center().x(), box.top()),
                QPointF(box.center().x(), box.bottom()),
            )
            painter.drawLine(
                QPointF(box.left(), box.center().y()),
                QPointF(box.right(), box.center().y()),
            )
            painter.setPen(Qt.PenStyle.NoPen)
            if i < len(start):
                behind = QColor(self.colors["muted"])
                behind.setAlphaF(0.55)
                painter.setBrush(behind)
                self._dots(painter, box, start[i], extent)
            painter.setBrush(QColor(series[i % len(series)]))
            self._dots(painter, box, field, extent)
            label = (
                f"{field['field'][1]:g}"
                if field["field"][0] == 0
                else (f"{field['field'][0]:g},{field['field'][1]:g}")
            )
            self._text(painter, box.center().x(), box.bottom() + 9, f"H {label}")
            size = field["rms"]
            if math.isfinite(size):
                size = f"{size:.1f} µm"
            else:
                size = "rays lost" if np.isfinite(field["x"]).any() else "no rays"
            self._text(painter, box.center().x(), box.bottom() + 21, size)
        self._text(
            painter,
            rect.center().x(),
            rect.bottom() - 2,
            f"±{extent:g} µm box · RMS radius",
        )


class MtfPlot(_MiniPlot):
    """Tangential (solid) and sagittal (dashed) MTF curves per field."""

    def paint(self, painter: QPainter, rect: QRectF) -> None:
        curves = self.data["curves"]
        cutoff = self.data["cutoff"] or 1.0
        plot = rect.adjusted(30, 6, -8, -30)
        if plot.width() < 20 or plot.height() < 20:
            return
        grid = QPen(QColor(self.colors["grid"]), 1.0)
        painter.setPen(grid)
        for level in (0.0, 0.5, 1.0):
            painter.setPen(grid)  # ``_text`` below changes the pen
            y = round(plot.bottom() - plot.height() * level) + 0.5
            painter.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
            self._text(
                painter,
                plot.left() - 15,
                y,
                f"{level:g}",
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
            )
        for fraction in (0.0, 0.5, 1.0):
            x = plot.left() + plot.width() * fraction
            self._text(painter, x, plot.bottom() + 9, f"{cutoff * fraction:.0f}")
        self._text(painter, plot.center().x(), plot.bottom() + 21, "cycles / mm")
        series = self.colors["series"]
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for i, curve in enumerate(curves):
            color = QColor(series[i % len(series)])
            for key, style in (
                ("tangential", Qt.PenStyle.SolidLine),
                ("sagittal", Qt.PenStyle.DashLine),
            ):
                values = np.clip(curve[key], 0.0, 1.0)
                freq = curve["freq"]
                path = QPainterPath()
                for j, (f, m) in enumerate(zip(freq, values, strict=False)):
                    point = QPointF(
                        plot.left() + plot.width() * min(f / cutoff, 1.0),
                        plot.bottom() - plot.height() * m,
                    )
                    if j == 0:
                        path.moveTo(point)
                    else:
                        path.lineTo(point)
                pen = QPen(color, 1.4, style)
                painter.setPen(pen)
                painter.drawPath(path)


class DashCard(QFrame):
    """A titled card with a body widget, a loading skeleton and an error line.

    The header row holds the title and, when ``key`` is given, a small button
    that asks for the matching full analysis (:attr:`openRequested`).

    Args:
        title: Card title.
        body: The content widget.
        parent: Optional parent widget.
        key: Identifier emitted by :attr:`openRequested`; empty for no button.
    """

    openRequested = Signal(str)  # noqa: N815

    FADE_MS = 240

    def __init__(
        self,
        title: str,
        body: QWidget,
        parent: QWidget | None = None,
        key: str = "",
    ):
        super().__init__(parent)
        self.setObjectName("DashCard")
        self.body = body
        self.key = key
        self.state = "body"
        self._fade: QPropertyAnimation | None = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 10, 14, 14)
        layout.setSpacing(8)
        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(6)
        self.title = QLabel(title.upper())
        self.title.setObjectName("DashCardTitle")
        header.addWidget(self.title, 1)
        self.action = QToolButton()
        self.action.setObjectName("DashCardAction")
        self.action.setText("Open  \u2197")
        self.action.setToolTip(f"Open the full {title.lower()} analysis")
        self.action.setCursor(Qt.CursorShape.PointingHandCursor)
        self.action.setAutoRaise(True)
        set_variant(self.action, "ghost")
        self.action.clicked.connect(lambda: self.openRequested.emit(self.key))
        if not key:
            self.action.hide()
        header.addWidget(self.action)
        self.note = QLabel("")
        self.note.setObjectName("DashCardNote")
        self.note.setWordWrap(True)
        self.note.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.note.hide()
        self.skeleton = SkeletonWidget()
        self.skeleton.hide()
        layout.addLayout(header)
        layout.addWidget(self.note, 1)
        layout.addWidget(self.skeleton, 1)
        layout.addWidget(body, 1)

    def _set_state(self, state: str) -> None:
        self.state = state
        self.note.setVisible(state == "note")
        self.skeleton.setVisible(state == "skeleton")
        self.body.setVisible(state == "body")

    def show_state(self, text: str, kind: str) -> None:
        """Replace the body with a message (``kind``: ``loading`` or ``error``)."""
        self.note.setText(text)
        self.note.setProperty("kind", kind)
        style = self.note.style()
        style.unpolish(self.note)
        style.polish(self.note)
        self._set_state("note")

    def show_skeleton(self) -> None:
        """Replace the body with a shimmering placeholder."""
        if self.state != "skeleton":
            self._set_state("skeleton")

    def show_body(self, animate: bool = True) -> None:
        """Show the card content; it fades in if it was not showing already."""
        landing = self.state != "body"
        self._set_state("body")
        if landing and animate and self.isVisible():
            self._fade_in()

    def _fade_in(self) -> None:
        if is_reduce_motion():
            self.body.setGraphicsEffect(None)
            return
        effect = QGraphicsOpacityEffect(self.body)
        effect.setOpacity(0.0)
        self.body.setGraphicsEffect(effect)
        animation = QPropertyAnimation(effect, b"opacity", self)
        animation.setDuration(motion_duration("dur-slow") or self.FADE_MS)
        animation.setStartValue(0.0)
        animation.setEndValue(1.0)
        animation.setEasingCurve(QEasingCurve.Type.OutCubic)
        animation.finished.connect(lambda: self.body.setGraphicsEffect(None))
        self._fade = animation
        animation.start()

    def set_theme(self, theme: str) -> None:
        """Switch the skeleton to the colours of ``"dark"`` or ``"light"``."""
        self.skeleton.set_theme(theme)


_APERTURE_NAMES = {
    "EPD": ("Entrance pupil Ø", " mm"),
    "imageFNO": ("Image F/#", ""),
    "objectNA": ("Object NA", ""),
    "float_by_stop_size": ("Stop semi-diameter", " mm"),
}


def _aperture_text(kind: str | None, value: float | None) -> str:
    """Readable aperture, e.g. ``"Entrance pupil Ø 10 mm"``."""
    if not kind or value is None:
        return "not set"
    name, unit = _APERTURE_NAMES.get(kind, (kind, ""))
    return f"{name} {value:g}{unit}"


class _Metrics(QWidget):
    """A two-column grid of label/value tiles."""

    def __init__(self, keys: list[tuple[str, str]], parent: QWidget | None = None):
        super().__init__(parent)
        self.values: dict[str, QLabel] = {}
        grid = QGridLayout(self)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(8)
        for index, (key, label) in enumerate(keys):
            tile = QWidget()
            column = QVBoxLayout(tile)
            column.setContentsMargins(0, 0, 0, 0)
            column.setSpacing(0)
            caption = QLabel(label)
            caption.setObjectName("DashMetricLabel")
            value = QLabel("—")
            value.setObjectName("DashMetricValue")
            value.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            value.setWordWrap(True)
            column.addWidget(caption)
            column.addWidget(value)
            grid.addWidget(tile, index // 2, index % 2)
            self.values[key] = value
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)

    def set_values(self, texts: dict[str, str]) -> None:
        """Set the text of each tile by key."""
        for key, text in texts.items():
            self.values[key].setText(text)


class _Flow(QWidget):
    """Lay out cards in as many equal columns as the width allows."""

    # LCM of 1, 2 and 3 columns so a partial last row can span evenly.
    _GRID_UNITS = 6

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("DashCards")
        self._grid = QGridLayout(self)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setSpacing(12)
        # Never let the cards' content pin the width: the grid reflows instead.
        self._grid.setSizeConstraint(QGridLayout.SizeConstraint.SetNoConstraint)
        self._cards: list[DashCard] = []
        self._columns = 0
        self._visible_count = -1

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        """Allow shrinking to a single column."""
        hint = super().minimumSizeHint()
        return QSize(min(hint.width(), _COLUMN_WIDTH - 40), hint.height())

    def add_card(self, card: DashCard) -> None:
        """Append ``card``; it is placed on the next reflow."""
        self._cards.append(card)
        self.reflow(force=True)

    def columns_for(self, width: int) -> int:
        """Return the column count for a content width."""
        return max(1, min(_MAX_COLUMNS, width // _COLUMN_WIDTH))

    def reflow(self, force: bool = False) -> None:
        """Place the visible cards into the grid for the current width."""
        columns = self.columns_for(self.width())
        visible = [
            card
            for card in self._cards
            if not (card.isHidden() and not getattr(card, "wanted", True))
        ]
        if (
            columns == self._columns
            and len(visible) == self._visible_count
            and not force
        ):
            return
        self._columns = columns
        self._visible_count = len(visible)
        for card in self._cards:
            self._grid.removeWidget(card)
        rows = (len(visible) + columns - 1) // columns if visible else 0
        for index, card in enumerate(visible):
            row = index // columns
            col_in_row = index % columns
            is_last_row = row == rows - 1
            cards_in_row = len(visible) - row * columns if is_last_row else columns
            span = self._GRID_UNITS // cards_in_row
            self._grid.addWidget(card, row, col_in_row * span, 1, span)
        for index in range(self._GRID_UNITS):
            self._grid.setColumnStretch(index, 1)
        for index in range(len(self._cards) + 1):
            self._grid.setRowStretch(index, 1 if index < rows else 0)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self.reflow()


class DashPanel(QWidget):
    """Dashboard of first-order data, layout, spot, MTF and merit.

    Args:
        connector: The application connector (document, jobs and operands).
        parent: Optional parent widget.
    """

    analysisRequested = Signal(str)  # noqa: N815

    def __init__(
        self, connector: OptilandConnector, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self.setObjectName("DashPanel")
        self.connector = connector
        self.theme = "dark"
        self._request = None
        self._dirty = True
        self._ever_shown = False
        self._operand_key: Any = None
        self.last_result: dict | None = None
        self.state = "idle"
        self.baseline: dict[str, float | None] | None = None
        self.history: dict[str, list[float]] = {}
        self._new_document = True

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        header = QHBoxLayout()
        header.setContentsMargins(16, 12, 16, 4)
        header.setSpacing(8)
        self.title = QLabel("System summary")
        self.title.setObjectName("DashTitle")
        self.status = QLabel("")
        self.status.setObjectName("DashStatus")
        self.refresh_button = QPushButton("Refresh")
        self.refresh_button.setObjectName("DashRefresh")
        set_variant(self.refresh_button, "secondary")
        self.refresh_button.clicked.connect(lambda: self.refresh(immediate=True))
        header.addWidget(self.title)
        header.addStretch(1)
        header.addWidget(self.status)
        header.addWidget(self.refresh_button)
        outer.addLayout(header)

        self.scroll = QScrollArea()
        self.scroll.setObjectName("DashScroll")
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        content = QWidget()
        content.setObjectName("DashContent")
        column = QVBoxLayout(content)
        column.setContentsMargins(16, 4, 16, 16)
        column.setSpacing(10)

        hero_header = QHBoxLayout()
        hero_header.setContentsMargins(0, 0, 0, 0)
        self.hero_title = QLabel("KEY METRICS")
        self.hero_title.setObjectName("DashSectionTitle")
        self.baseline_note = QLabel("Change vs. when opened")
        self.baseline_note.setObjectName("DashBaselineNote")
        # The note yields its space first when the panel is narrow.
        self.baseline_note.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        self.baseline_note.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        self.baseline_button = QPushButton("Reset baseline")
        self.baseline_button.setObjectName("DashLinkButton")
        set_variant(self.baseline_button, "ghost")
        self.baseline_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.baseline_button.setToolTip(
            "Use the current values as the reference for the change chips"
        )
        self.baseline_button.clicked.connect(self.reset_baseline)
        hero_header.addWidget(self.hero_title)
        hero_header.addStretch(1)
        hero_header.addWidget(self.baseline_note)
        hero_header.addWidget(self.baseline_button)
        column.addLayout(hero_header)

        self.hero = ReflowGrid(min_cell=150, allowed=(2, 4, 8), spacing=10)
        self.hero.setObjectName("DashHero")
        self.tiles: dict[str, MetricTile] = {}
        for spec in HERO_SPECS:
            tile = MetricTile(spec)
            self.tiles[spec.key] = tile
            self.hero.add(tile)
        column.addWidget(self.hero)

        self.health = ReflowGrid(min_cell=125, max_columns=5, spacing=8)
        self.health.setObjectName("DashHealth")
        self.chips: dict[str, HealthChip] = {}
        for key in HEALTH_ORDER:
            chip = HealthChip(key, HEALTH_LABELS[key])
            chip.hide()
            self.chips[key] = chip
        column.addWidget(self.health)
        self.flow = _Flow()
        column.addWidget(self.flow, 1)
        self.scroll.setWidget(content)
        outer.addWidget(self.scroll, 1)

        self.metrics = _Metrics(
            [
                ("efl", "Effective focal length"),
                ("fno", "F-number"),
                ("na", "Image-space NA"),
                ("bfl", "Back focal length"),
                ("ttl", "Total track"),
                ("image_height", "Paraxial image height"),
                ("max_field", "Max field"),
                ("epd", "Entrance pupil Ø"),
                ("epl", "Entrance pupil pos."),
                ("xpd", "Exit pupil Ø"),
                ("xpl", "Exit pupil pos."),
            ]
        )
        self.layout_plot = LayoutPlot()
        self.spot_plot = SpotPlot()
        self.mtf_plot = MtfPlot()
        self.system_metrics = _Metrics(
            [
                ("aperture", "Aperture"),
                ("surfaces", "Surfaces"),
                ("fields", "Fields"),
                ("wavelengths", "Wavelengths (µm)"),
            ]
        )
        self.spectrum = SpectrumStrip()
        system_body = QWidget()
        system_column = QVBoxLayout(system_body)
        system_column.setContentsMargins(0, 0, 0, 0)
        system_column.setSpacing(12)
        system_column.addWidget(self.system_metrics)
        system_column.addWidget(self.spectrum)
        system_column.addStretch(1)
        self.merit_metrics = _Metrics(
            [
                ("merit", "Merit"),
                ("count", "Operands"),
                ("top", "Largest contributors"),
            ]
        )
        merit_body = QWidget()
        merit_column = QVBoxLayout(merit_body)
        merit_column.setContentsMargins(0, 0, 0, 0)
        merit_column.addWidget(self.merit_metrics)
        merit_column.addStretch(1)

        self.cards: dict[str, DashCard] = {
            "first_order": DashCard("First-order", self.metrics),
            "layout": DashCard("Layout", self.layout_plot, key="layout"),
            "spot": DashCard("Spot diagram", self.spot_plot, key="spot"),
            "mtf": DashCard("FFT MTF", self.mtf_plot, key="mtf"),
            "system": DashCard("Aperture, fields and wavelengths", system_body),
            "merit": DashCard("Merit function", merit_body, key="merit"),
        }
        for card in self.cards.values():
            card.wanted = True
            card.openRequested.connect(self.analysisRequested)
            self.flow.add_card(card)
        self.cards["merit"].wanted = False
        self.cards["merit"].hide()
        self.flow.reflow(force=True)
        self._show_idle()

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(DEBOUNCE_MS)
        self._timer.timeout.connect(self._submit)

        self.jobs = connector.calculation_jobs
        self._health_service = None
        self.jobs.finished.connect(self._on_finished)
        connector.document_state.committed.connect(self._on_document_committed)
        connector.opticLoaded.connect(self._on_optic_loaded)
        connector.opticLoaded.connect(self.refresh)
        self.set_theme(self.theme)

    def set_health_service(self, service) -> None:
        """Attach the shared :class:`HealthService` to sync Dash and status bar."""
        if self._health_service is service:
            return
        if self._health_service is not None:
            self._health_service.updated.disconnect(self._present_health)
        self._health_service = service
        if service is not None:
            service.updated.connect(self._present_health)
            if service.checks:
                self._present_health(service.checks)

    # ------------------------------------------------------------------
    # Visibility and refresh scheduling
    # ------------------------------------------------------------------
    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self._ever_shown = True
        self.jobs.set_target_visible(TARGET, True)
        if self._dirty or self._operands_changed():
            self.refresh()

    def hideEvent(self, event) -> None:  # noqa: N802
        super().hideEvent(event)
        # A hidden Dash does no work: pending and running jobs are revoked.
        self._timer.stop()
        self._request = None
        self.jobs.set_target_visible(TARGET, False)
        self._dirty = True

    def _operands(self) -> list[dict]:
        try:
            return list(active_goals(self.connector))
        except Exception:
            logger.debug("No operands for the Dash.", exc_info=True)
            return []

    def _operands_changed(self) -> bool:
        return repr(self._operands()) != self._operand_key

    @Slot()
    def _on_optic_loaded(self) -> None:
        """A different document was opened: the next result becomes the baseline."""
        self._new_document = True

    @Slot(object)
    def _on_document_committed(self, change) -> None:
        if getattr(change, "affects_optics", True):
            self.refresh()

    @Slot()
    def refresh(self, immediate: bool = False) -> None:
        """Schedule a recomputation; calls within the debounce window coalesce.

        Args:
            immediate: Skip the debounce delay.
        """
        self._dirty = True
        if not self.isVisible():
            return
        self._set_state("loading")
        if self.last_result is None and self.connector.get_optic() is not None:
            for card in self.cards.values():
                if card.wanted:
                    card.show_skeleton()
        if immediate:
            self._timer.stop()
            self._submit()
        else:
            self._timer.start()

    # ------------------------------------------------------------------
    # Job lifecycle
    # ------------------------------------------------------------------
    @Slot()
    def _submit(self) -> None:
        if not self.isVisible():
            return
        optic = self.connector.get_optic()
        if optic is None:
            self._show_idle()
            return
        operands = self._operands()
        try:
            snapshot = OpticSnapshot.capture(optic)
            metadata = self.connector.optimization_service.OPERAND_METADATA
            self.jobs.set_target_visible(TARGET, True)
            self._request = self.jobs.submit(
                TARGET,
                HANDLER,
                snapshot,
                {"operands": operands, "operand_metadata": metadata},
            )
        except Exception as error:
            logger.debug("Could not submit the Dash calculation.", exc_info=True)
            self._fail(str(error))
            return
        self._operand_key = repr(operands)
        self._dirty = False
        self._set_state("loading")
        if self.last_result is None:
            for card in self.cards.values():
                if card.wanted:
                    card.show_skeleton()

    @Slot(object)
    def _on_finished(self, result: JobResult) -> None:
        request = self._request
        if request is None or result.request.job_id != request.job_id:
            return
        if result.status == "cancelled":
            return  # superseded or hidden; a newer job reports for itself
        self._request = None
        if result.status != "succeeded":
            self._fail(result.error or "The calculation failed.")
            return
        if not self.jobs.is_current(result.request):
            self.refresh()
            return
        self.present(result.data, document_token=result.request.document)

    def _fail(self, message: str) -> None:
        self._set_state("error")
        short = message.strip().splitlines()[-1] if message.strip() else "Failed"
        self.status.setToolTip(message)
        for card in self.cards.values():
            if card.wanted:
                card.show_state(f"Could not calculate.\n{short}", "error")

    def _set_state(self, state: str) -> None:
        self.state = state
        text = {"loading": "Updating…", "error": "Update failed", "ready": ""}
        self.status.setText(text.get(state, ""))
        self.status.setProperty("state", state)
        style = self.status.style()
        style.unpolish(self.status)
        style.polish(self.status)

    def _show_idle(self) -> None:
        self._set_state("idle")
        for card in self.cards.values():
            if card.wanted:
                card.show_state("Open or create a lens to see its summary.", "loading")

    # ------------------------------------------------------------------
    # Presentation
    # ------------------------------------------------------------------
    def present(self, data: dict, document_token=None) -> None:
        """Install a finished calculation into the cards.

        Args:
            data: The dict returned by
                :func:`optiland_gui.services.dash_tasks.prepare_dash`.
        """
        self.last_result = data
        errors = data.get("errors", {})
        self._set_state("ready")
        self.status.setToolTip("")

        def section(name: str, apply) -> None:
            card = self.cards[name]
            if name in errors or data.get(name) is None:
                card.show_state(errors.get(name, "No data."), "error")
                return
            apply(data[name])
            card.show_body()

        section("first_order", self._present_first_order)
        section("layout", self.layout_plot.set_data)
        section("spot", self.spot_plot.set_data)
        section("mtf", self.mtf_plot.set_data)
        section("system", self._present_system)
        self._present_hero(data.get("hero"), data.get("system"))
        health = data.get("health")
        if health is not None and self._health_service is not None:
            self._health_service.publish(health, document_token=document_token)
        else:
            self._present_health(health)
        merit = data.get("merit")
        merit_card = self.cards["merit"]
        merit_card.wanted = merit is not None or "merit" in errors
        merit_card.setVisible(merit_card.wanted)
        if merit_card.wanted:
            section("merit", self._present_merit)
        self.flow.reflow(force=True)

    def _present_hero(self, hero: dict | None, system: dict | None) -> None:
        """Update the hero tiles, history and baseline from a finished result."""
        if not hero:
            for tile in self.tiles.values():
                tile.update_metric(None, None, [], animate=False)
            return
        first = self.baseline is None or self._new_document
        if first:
            self.baseline = dict(hero)
            self.history = {}
            self._new_document = False
        field_type = (system or {}).get("field_type", "angle")
        self.tiles["field"].set_unit("\u00b0" if field_type == "angle" else "mm")
        for key, tile in self.tiles.items():
            value = hero.get(key)
            series = self.history.setdefault(key, [])
            if value is not None and (not series or abs(series[-1] - value) > 1e-12):
                series.append(value)
                del series[:-HISTORY_LENGTH]
            tile.update_metric(
                value, (self.baseline or {}).get(key), series, animate=not first
            )

    @Slot()
    def reset_baseline(self) -> None:
        """Use the current values as the reference for the change chips."""
        if not self.last_result or not self.last_result.get("hero"):
            return
        self.baseline = dict(self.last_result["hero"])
        for key, tile in self.tiles.items():
            tile.finish_animation()
            tile.update_metric(
                self.baseline.get(key),
                self.baseline.get(key),
                self.history.get(key, []),
                animate=False,
            )

    def _present_health(self, checks: list[dict] | None) -> None:
        """Show one chip per check that applies to this system."""
        shown = []
        for check in checks or []:
            chip = self.chips.get(check["key"])
            if chip is None:
                continue
            chip.set_state(check["level"], check["detail"])
            shown.append(chip)
        order = [c for key in HEALTH_ORDER if (c := self.chips[key]) in shown]
        self.health.set_items(order)  # parents the chips before they are shown
        for chip in self.chips.values():
            chip.setVisible(chip in order)
        self.health.setVisible(bool(order))

    def _present_first_order(self, d: dict) -> None:
        self.metrics.set_values(
            {
                "efl": _fmt(d["efl"], 3, "mm"),
                "fno": _fmt(d["fno"], 3),
                "na": _fmt(d["na"], 4),
                "bfl": _fmt(d["bfl"], 3, "mm"),
                "ttl": _fmt(d["ttl"], 3, "mm"),
                "image_height": _fmt(d["image_height"], 3, "mm"),
                "max_field": _fmt(d["max_field"], 3),
                "epd": _fmt(d["epd"], 3, "mm"),
                "epl": _fmt(d["epl"], 3, "mm"),
                "xpd": _fmt(d["xpd"], 3, "mm"),
                "xpl": _fmt(d["xpl"], 3, "mm"),
            }
        )

    def _present_system(self, d: dict) -> None:
        angle = d["field_type"] == "angle"
        unit = "°" if angle else " mm"
        fields = ", ".join(
            f"{y:g}{unit}" if x == 0 else f"({x:g}, {y:g}){unit}"
            for x, y in d["fields"]
        )
        kind = "angle" if angle else d["field_type"].replace("_", " ")
        waves = ", ".join(
            f"{w['value']:.4g}{' ★' if w['primary'] else ''}" for w in d["wavelengths"]
        )
        self.system_metrics.set_values(
            {
                "aperture": _aperture_text(d["aperture_type"], d["aperture_value"]),
                "surfaces": str(d["num_surfaces"]),
                "fields": f"{fields} ({kind})" if fields else "none",
                "wavelengths": waves or "none",
            }
        )
        primary = next((i for i, w in enumerate(d["wavelengths"]) if w["primary"]), -1)
        self.spectrum.set_wavelengths([w["value"] for w in d["wavelengths"]], primary)

    def _present_merit(self, d: dict) -> None:
        top = "\n".join(
            f"{t['share']:.0f}%  {operand_display_name(t['label'].split('. ', 1)[-1])}"
            for t in d["top"]
        )
        self.merit_metrics.set_values(
            {
                "merit": f"{d['merit']:.4g}",
                "count": str(d["count"]),
                "top": top or "—",
            }
        )

    def set_theme(self, theme: str) -> None:
        """Apply plot colours for ``"dark"`` or ``"light"``."""
        self.theme = theme
        for plot in (self.layout_plot, self.spot_plot, self.mtf_plot):
            plot.set_theme(theme)
        for tile in self.tiles.values():
            tile.set_theme(theme)
        for chip in self.chips.values():
            chip.set_theme(theme)
        for card in self.cards.values():
            card.set_theme(theme)

    update_theme = set_theme
