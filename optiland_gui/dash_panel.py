"""The Dash workspace: a glanceable summary of the current optical system.

:class:`DashPanel` shows a grid of cards (first-order properties, layout, spot
diagram, FFT MTF, system summary and, when operands exist, a merit summary).
Everything numerical is computed by the shared calculation process through
:mod:`optiland_gui.services.dash_tasks`; the panel only submits a detached
snapshot, debounces document changes and paints the returned arrays with
``QPainter``. The Qt main thread never traces a ray.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QTimer, Slot
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from optiland_gui.services.job_records import OpticSnapshot

if TYPE_CHECKING:
    from optiland_gui.optiland_connector import OptilandConnector
    from optiland_gui.services.job_records import JobResult

TARGET = "dash"
HANDLER = "optiland_gui.services.dash_tasks:prepare_dash"
DEBOUNCE_MS = 350

# Plot colours per theme (QPainter does not read the Qt style sheet).
THEMES: dict[str, dict[str, Any]] = {
    "dark": {
        "fg": "#D6DAE0",
        "muted": "#8B929B",
        "grid": "#3A3F46",
        "accent": "#007ACC",
        "lens": "#5B7C99",
        "series": ["#4FC3F7", "#FFB74D", "#81C784", "#E57373", "#BA68C8"],
    },
    "light": {
        "fg": "#212529",
        "muted": "#6C757D",
        "grid": "#DEE2E6",
        "accent": "#007ACC",
        "lens": "#9DB4C8",
        "series": ["#0277BD", "#EF6C00", "#2E7D32", "#C62828", "#6A1B9A"],
    },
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
        self.colors = THEMES["dark"]
        self.data: Any = None
        self.setMinimumHeight(150)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def sizeHint(self) -> QSize:
        return QSize(280, 170)

    def set_theme(self, theme: str) -> None:
        """Switch to the colours of ``"dark"`` or ``"light"``."""
        self.colors = THEMES.get(theme, THEMES["dark"])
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
    """One small spot plot per field, all at a common scale."""

    MAX_FIELDS = 5

    def paint(self, painter: QPainter, rect: QRectF) -> None:
        fields = self.data["fields"]
        if len(fields) > self.MAX_FIELDS:
            keep = np.unique(np.linspace(0, len(fields) - 1, self.MAX_FIELDS).round())
            fields = [fields[int(i)] for i in keep]
        extent = nice_extent(
            max(
                (max(np.abs(f["x"]).max(), np.abs(f["y"]).max()) for f in fields),
                default=1.0,
            )
        )
        gap = 6.0
        cell = (rect.width() - gap * (len(fields) - 1)) / len(fields)
        side = min(cell, rect.height() - 34)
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
            painter.setBrush(QColor(series[i % len(series)]))
            half = side / 2
            for x, y in zip(field["x"], field["y"], strict=False):
                painter.drawEllipse(
                    QPointF(
                        box.center().x() + half * x / extent,
                        box.center().y() - half * y / extent,
                    ),
                    1.6,
                    1.6,
                )
            label = (
                f"{field['field'][1]:g}"
                if field["field"][0] == 0
                else (f"{field['field'][0]:g},{field['field'][1]:g}")
            )
            self._text(painter, box.center().x(), box.bottom() + 9, f"H {label}")
            self._text(
                painter, box.center().x(), box.bottom() + 21, f"{field['rms']:.1f} µm"
            )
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
            y = plot.bottom() - plot.height() * level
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
    """A titled card with a body widget and a loading / error state line."""

    def __init__(self, title: str, body: QWidget, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("DashCard")
        self.body = body
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 12)
        layout.setSpacing(8)
        self.title = QLabel(title.upper())
        self.title.setObjectName("DashCardTitle")
        self.note = QLabel("")
        self.note.setObjectName("DashCardNote")
        self.note.setWordWrap(True)
        self.note.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.note.hide()
        layout.addWidget(self.title)
        layout.addWidget(self.note, 1)
        layout.addWidget(body, 1)

    def show_state(self, text: str, kind: str) -> None:
        """Replace the body with a message (``kind``: ``loading`` or ``error``)."""
        self.note.setText(text)
        self.note.setProperty("kind", kind)
        style = self.note.style()
        style.unpolish(self.note)
        style.polish(self.note)
        self.note.show()
        self.body.hide()

    def show_body(self) -> None:
        """Show the card content again."""
        self.note.hide()
        self.body.show()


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

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("DashContent")
        self._grid = QGridLayout(self)
        self._grid.setContentsMargins(16, 8, 16, 16)
        self._grid.setSpacing(12)
        self._cards: list[DashCard] = []
        self._columns = 0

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
        if columns == self._columns and not force:
            return
        self._columns = columns
        for card in self._cards:
            self._grid.removeWidget(card)
        row = column = 0
        for card in self._cards:
            if card.isHidden() and not getattr(card, "wanted", True):
                continue
            self._grid.addWidget(card, row, column)
            column += 1
            if column == columns:
                row, column = row + 1, 0
        for index in range(max(columns, 3)):
            self._grid.setColumnStretch(index, 1 if index < columns else 0)
        rows = row + (1 if column else 0)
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
        self.flow = _Flow()
        self.scroll.setWidget(self.flow)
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
        self.system_label = QLabel("")
        self.system_label.setObjectName("DashSystemText")
        self.system_label.setWordWrap(True)
        self.system_label.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.merit_label = QLabel("")
        self.merit_label.setObjectName("DashSystemText")
        self.merit_label.setWordWrap(True)
        self.merit_label.setAlignment(Qt.AlignmentFlag.AlignTop)

        self.cards: dict[str, DashCard] = {
            "first_order": DashCard("First-order", self.metrics),
            "layout": DashCard("Layout", self.layout_plot),
            "spot": DashCard("Spot diagram", self.spot_plot),
            "mtf": DashCard("FFT MTF", self.mtf_plot),
            "system": DashCard("Aperture, fields and wavelengths", self.system_label),
            "merit": DashCard("Merit function", self.merit_label),
        }
        for card in self.cards.values():
            card.wanted = True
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
        self.jobs.finished.connect(self._on_finished)
        connector.document_state.committed.connect(self._on_document_committed)
        connector.opticLoaded.connect(self.refresh)
        self.set_theme(self.theme)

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
            return list(self.connector.get_optimization_operands())
        except Exception:
            return []

    def _operands_changed(self) -> bool:
        return repr(self._operands()) != self._operand_key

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
            metadata = self.connector._optimization_service.OPERAND_METADATA
            self.jobs.set_target_visible(TARGET, True)
            self._request = self.jobs.submit(
                TARGET,
                HANDLER,
                snapshot,
                {"operands": operands, "operand_metadata": metadata},
            )
        except Exception as error:
            self._fail(str(error))
            return
        self._operand_key = repr(operands)
        self._dirty = False
        self._set_state("loading")
        if self.last_result is None:
            for card in self.cards.values():
                card.show_state("Calculating…", "loading")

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
        self.present(result.data)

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
    def present(self, data: dict) -> None:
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
        merit = data.get("merit")
        merit_card = self.cards["merit"]
        merit_card.wanted = merit is not None or "merit" in errors
        merit_card.setVisible(merit_card.wanted)
        if merit_card.wanted:
            section("merit", self._present_merit)
        self.flow.reflow(force=True)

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
        waves = ", ".join(
            f"{w['value']:g}µm{'*' if w['primary'] else ''}" for w in d["wavelengths"]
        )
        fields = ", ".join(
            f"{y:g}" if x == 0 else f"({x:g}, {y:g})" for x, y in d["fields"]
        )
        aperture = (
            f"{d['aperture_type']} {d['aperture_value']:g}"
            if d["aperture_type"] and d["aperture_value"] is not None
            else "not set"
        )
        self.system_label.setText(
            f"Aperture: {aperture}\n"
            f"Fields ({d['field_type']}): {fields or 'none'}\n"
            f"Wavelengths: {waves or 'none'}  (* primary)\n"
            f"Surfaces: {d['num_surfaces']}"
        )

    def _present_merit(self, d: dict) -> None:
        lines = [
            f"Merit {d['merit']:.4g} from {d['count']} operand"
            f"{'s' if d['count'] != 1 else ''}"
        ]
        lines += [f"{t['label']}: {t['share']:.0f}%" for t in d["top"]]
        self.merit_label.setText("\n".join(lines))

    def set_theme(self, theme: str) -> None:
        """Apply plot colours for ``"dark"`` or ``"light"``."""
        self.theme = theme
        for plot in (self.layout_plot, self.spot_plot, self.mtf_plot):
            plot.set_theme(theme)

    update_theme = set_theme
