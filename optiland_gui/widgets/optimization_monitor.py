"""Live, in-GUI monitor for a running optimization.

The :class:`OptimizationMonitor` is embedded in the Optimization panel. It shows
the merit history, a cross-section of the current candidate over a faded ghost
of the starting design, and a Start / Current / change table of the variables.
The :class:`OptimizationResultBar` offers Apply, Discard or Undo once a run ends.

Both widgets only display data that the optimization service already delivers on
the GUI thread; nothing here calculates optics.
"""

from __future__ import annotations

import math
from typing import Any

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.patches import Polygon
from PySide6.QtCore import QPointF, QRect, QSize, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStackedLayout,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from optiland_gui.layout_presenter import present_2d

ACCENT = "#007ACC"
GOOD = "#4CAF50"

#: Plot colors per theme: figure background, text, muted lines, grid.
_PALETTE = {
    "dark": {
        "bg": "#202020",
        "fg": "#E0E0E0",
        "muted": "#8D969F",
        "grid": "#3A3A3A",
    },
    "light": {
        "bg": "#F8F9FA",
        "fg": "#212529",
        "muted": "#6C757D",
        "grid": "#DEE2E6",
    },
}

_HISTORY_LIMIT = 240
_WIDE_LAYOUT_WIDTH = 620
_FLOOR = 1e-300


def _fmt(value: float | None) -> str:
    """Format a number compactly for a table cell or label."""
    if value is None or not math.isfinite(value):
        return "—"
    return f"{value:.5g}"


def _repolish(widget: QWidget) -> None:
    widget.style().unpolish(widget)
    widget.style().polish(widget)


class SparklineDelegate(QStyledItemDelegate):
    """Draws a tiny trend line from the list stored under ``Qt.UserRole``."""

    def paint(
        self, painter: QPainter, option: QStyleOptionViewItem, index: Any
    ) -> None:
        """Paint the cell background, then the normalised polyline."""
        super().paint(painter, option, index)
        values = index.data(Qt.ItemDataRole.UserRole)
        if not values or len(values) < 2:
            return
        rect: QRect = option.rect.adjusted(6, 5, -6, -5)
        if rect.width() < 8 or rect.height() < 4:
            return
        low, high = min(values), max(values)
        span = high - low
        n = len(values) - 1
        path = QPainterPath()
        point = QPointF()
        for i, value in enumerate(values):
            frac = 0.5 if span <= 0 else (value - low) / span
            point = QPointF(
                rect.left() + rect.width() * i / n,
                rect.bottom() - rect.height() * frac,
            )
            if i == 0:
                path.moveTo(point)
            else:
                path.lineTo(point)
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        pen = QPen(QColor(ACCENT), 1.4)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        painter.drawPath(path)
        painter.setBrush(QColor(ACCENT))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(point, 2.2, 2.2)
        painter.restore()

    def sizeHint(self, option: QStyleOptionViewItem, index: Any) -> QSize:
        """Return a compact fixed-width hint."""
        return QSize(72, 22)


class _NoToolbar:
    """Stand-in for the navigation toolbar that ``present_2d`` expects."""

    def finish_navigation(self) -> None:  # noqa: D102
        return


class _LayoutViewer:
    """Minimal viewer protocol so ``present_2d`` can draw into the monitor."""

    def __init__(self, figure: Figure, canvas: FigureCanvasQTAgg) -> None:
        self.figure = figure
        self.canvas = canvas
        self.ax = figure.add_subplot()
        self.toolbar = _NoToolbar()
        self.current_theme = "dark"
        self.preserve_zoom = False
        self._preserve_next = False
        self._user_initiated_view_change = False
        self._is_plotting = False


class OptimizationMonitor(QWidget):
    """Merit history, live layout and variable table for one optimization run.

    Call :meth:`begin_run` when a run starts and feed every progress message to
    :meth:`update_progress`. Call :meth:`finish` when the run ends; the last run
    stays visible until the next :meth:`begin_run`.

    Args:
        parent: Parent widget.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("OptimizationMonitor")
        self._theme = "dark"
        self._wide: bool | None = None
        self._reset_data()

        self._stack = QStackedLayout(self)
        self._stack.setContentsMargins(0, 0, 0, 0)
        self._empty = QLabel("Run an optimization to see its progress here.")
        self._empty.setObjectName("OptMonitorEmpty")
        self._empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._empty.setWordWrap(True)
        self._stack.addWidget(self._empty)
        self._content = QWidget()
        self._content.setObjectName("OptMonitorContent")
        # Scrolls instead of forcing the dock taller when space runs out.
        self._scroll = QScrollArea()
        self._scroll.setObjectName("OptMonitorScroll")
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._scroll.setWidget(self._content)
        self._scroll.viewport().setAutoFillBackground(False)
        self._stack.addWidget(self._scroll)
        self._build_content()
        self._stack.setCurrentWidget(self._empty)
        self._style_merit_axes()
        self._style_layout_axes()

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def _reset_data(self) -> None:
        self._evals: list[float] = []
        self._merits: list[float] = []
        self._start_merit: float | None = None
        self._best: tuple[float, float] | None = None
        self._ghost: dict | None = None
        self._last_scene: tuple[dict, dict] | None = None
        self._bounds: list[float] | None = None
        self._start_values: list[float | None] = []
        self._var_history: list[list[float]] = []
        self._running = False

    def _build_content(self) -> None:
        root = QVBoxLayout(self._content)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(6)

        header = QFrame()
        header.setObjectName("OptMonitorHeader")
        grid = QGridLayout(header)
        grid.setContentsMargins(10, 6, 10, 6)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(0)
        self.lblStatus = QLabel("Idle")
        self.lblStatus.setObjectName("OptMonitorStatus")
        self.lblStatus.setProperty("state", "idle")
        self.lblProgress = QLabel("")
        self.lblProgress.setObjectName("OptMonitorMuted")
        self.lblMerit = QLabel("—")
        self.lblMerit.setObjectName("OptMonitorMerit")
        self.lblChange = QLabel("")
        self.lblChange.setObjectName("OptMonitorChange")
        grid.addWidget(self.lblStatus, 0, 0)
        grid.addWidget(self.lblProgress, 0, 1, Qt.AlignmentFlag.AlignRight)
        grid.addWidget(self.lblMerit, 1, 0)
        grid.addWidget(self.lblChange, 1, 1, Qt.AlignmentFlag.AlignRight)
        grid.setColumnStretch(0, 1)
        root.addWidget(header)

        self._plots = QGridLayout()
        self._plots.setContentsMargins(0, 0, 0, 0)
        self._plots.setSpacing(6)

        self._merit_figure = Figure(figsize=(3, 2), layout="constrained")
        self._merit_canvas = FigureCanvasQTAgg(self._merit_figure)
        self._merit_canvas.setMinimumSize(120, 100)
        self._merit_canvas.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self._merit_ax = self._merit_figure.add_subplot()
        (self._merit_line,) = self._merit_ax.plot([], [], color=ACCENT, lw=1.6)
        self._start_line = self._merit_ax.axhline(
            1.0, color="gray", ls="--", lw=1.0, visible=False
        )
        (self._best_marker,) = self._merit_ax.plot(
            [], [], "o", color=GOOD, ms=6, mec="none"
        )
        self._merit_ax.set_yscale("log")
        self._merit_card = self._card("Merit", self._merit_canvas)

        self._layout_figure = Figure(figsize=(3, 2), layout="constrained")
        self._layout_canvas = FigureCanvasQTAgg(self._layout_figure)
        self._layout_canvas.setMinimumSize(120, 100)
        self._layout_canvas.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self._viewer = _LayoutViewer(self._layout_figure, self._layout_canvas)
        self._layout_card = self._card("Layout  ·  dashed = start", self._layout_canvas)
        root.addLayout(self._plots, 3)

        self.tblVars = QTableWidget(0, 5)
        self.tblVars.setObjectName("OptMonitorVariables")
        self.tblVars.setHorizontalHeaderLabels(
            ["Variable", "Start", "Current", "Δ %", "Trend"]
        )
        self.tblVars.verticalHeader().setVisible(False)
        self.tblVars.verticalHeader().setDefaultSectionSize(24)
        self.tblVars.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.tblVars.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.tblVars.setShowGrid(False)
        self.tblVars.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.tblVars.setItemDelegateForColumn(4, SparklineDelegate(self.tblVars))
        hdr = self.tblVars.horizontalHeader()
        hdr.setStretchLastSection(False)
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for col in (1, 2, 3):
            hdr.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.Fixed)
        self.tblVars.setColumnWidth(4, 72)
        self.tblVars.setMinimumHeight(70)
        root.addWidget(self.tblVars, 2)

        self._arrange_plots(wide=False)

    def _card(self, title: str, canvas: QWidget) -> QFrame:
        card = QFrame()
        card.setObjectName("OptMonitorCard")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(8, 6, 8, 4)
        layout.setSpacing(2)
        label = QLabel(title)
        label.setObjectName("OptMonitorSection")
        layout.addWidget(label)
        layout.addWidget(canvas, 1)
        return card

    def _arrange_plots(self, wide: bool) -> None:
        """Place the plot cards side by side when wide, stacked when narrow."""
        if wide == self._wide:
            return
        self._wide = wide
        for card in (self._merit_card, self._layout_card):
            self._plots.removeWidget(card)
        self._plots.addWidget(self._merit_card, 0, 0)
        if wide:
            self._plots.addWidget(self._layout_card, 0, 1)
        else:
            self._plots.addWidget(self._layout_card, 1, 0)
        self._plots.setColumnStretch(0, 1)
        self._plots.setColumnStretch(1, 1 if wide else 0)
        self._plots.setRowStretch(0, 1)
        self._plots.setRowStretch(1, 0 if wide else 1)

    def resizeEvent(self, event: Any) -> None:
        """Switch between the stacked and side-by-side plot arrangement."""
        super().resizeEvent(event)
        self._arrange_plots(self.width() >= _WIDE_LAYOUT_WIDTH)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def is_running(self) -> bool:
        """``True`` between :meth:`begin_run` and :meth:`finish`."""
        return self._running

    @property
    def has_run(self) -> bool:
        """``True`` once a run has started (the empty state is gone)."""
        return self._stack.currentWidget() is self._scroll

    def begin_run(
        self,
        labels: list[str],
        start_values: list[float | None],
        *,
        live_layout: bool = True,
    ) -> None:
        """Clear the previous run and prepare for a new one.

        Args:
            labels: One display name per optimization variable.
            start_values: Each variable's physical value before the run.
            live_layout: Whether layout previews will be delivered.
        """
        self._reset_data()
        self._running = True
        self._start_values = list(start_values)
        self._var_history = [[v] if v is not None else [] for v in self._start_values]
        self._merit_line.set_data([], [])
        self._best_marker.set_data([], [])
        self._start_line.set_visible(False)
        self._layout_card.setVisible(live_layout)
        self._viewer.ax.clear()
        self._style_layout_axes()
        self._set_status("Running", "running")
        self.lblProgress.setText("")
        self.lblMerit.setText("—")
        self.lblChange.setText("")

        self.tblVars.setRowCount(len(labels))
        for row, label in enumerate(labels):
            start = self._start_values[row] if row < len(self._start_values) else None
            self._set_cell(row, 0, label)
            self._set_cell(row, 1, _fmt(start), align_right=True)
            self._set_cell(row, 2, _fmt(start), align_right=True)
            self._set_cell(row, 3, "—", align_right=True)
            trend = QTableWidgetItem()
            self.tblVars.setItem(row, 4, trend)
        self._merit_canvas.draw_idle()
        self._layout_canvas.draw_idle()
        self._stack.setCurrentWidget(self._scroll)

    def update_progress(self, details: dict, context: dict | None = None) -> None:
        """Consume one progress message from the optimization service.

        Args:
            details: The ``progressChanged`` payload.
            context: Surface identities for ``present_2d``; needed to draw a
                ``details["preview"]`` scene.
        """
        if not self.has_run:
            return
        merit = details.get("merit")
        if merit is not None and math.isfinite(merit):
            self._add_merit(float(details.get("evaluations", len(self._merits))), merit)
            self._update_header(details)
        variables = details.get("variables")
        if variables:
            self._update_variables(variables)
        scene = details.get("preview")
        if scene is not None and context is not None:
            self._draw_layout(scene, context)

    def finish(
        self, status: str = "finished", final_merit: float | None = None
    ) -> None:
        """Mark the run as ended and keep its data on screen.

        Args:
            status: ``"finished"``, ``"stopped"`` or ``"failed"``.
            final_merit: Final merit reported by the run, if any.
        """
        if not self.has_run:
            return
        self._running = False
        text, state = {
            "finished": ("Finished", "done"),
            "stopped": ("Stopped", "stopped"),
            "failed": ("Failed", "failed"),
        }.get(status, (status.capitalize(), "done"))
        self._set_status(text, state)
        if final_merit is not None and math.isfinite(final_merit):
            self._show_merit(final_merit)

    def set_theme(self, theme: str) -> None:
        """Restyle both plots for ``"dark"`` or ``"light"`` and redraw them."""
        self._theme = theme if theme in _PALETTE else "dark"
        self._viewer.current_theme = self._theme
        self._style_merit_axes()
        if self._last_scene is not None:
            self._draw_layout(*self._last_scene)
        else:
            self._style_layout_axes()
        self._merit_canvas.draw_idle()
        self._layout_canvas.draw_idle()

    # ------------------------------------------------------------------
    # Merit history
    # ------------------------------------------------------------------

    def _set_status(self, text: str, state: str) -> None:
        self.lblStatus.setText(text)
        self.lblStatus.setProperty("state", state)
        _repolish(self.lblStatus)

    def _add_merit(self, evals: float, merit: float) -> None:
        if self._start_merit is None:
            self._start_merit = merit
            self._start_line.set_ydata([max(merit, _FLOOR)] * 2)
            self._start_line.set_visible(True)
        if self._evals and evals <= self._evals[-1]:
            self._merits[-1] = merit
        else:
            self._evals.append(evals)
            self._merits.append(merit)
        if len(self._evals) > 4 * _HISTORY_LIMIT:
            keep = slice(None, None, 2)
            self._evals = self._evals[keep] + [self._evals[-1]]
            self._merits = self._merits[keep] + [self._merits[-1]]
        index = min(range(len(self._merits)), key=self._merits.__getitem__)
        self._best = (self._evals[index], self._merits[index])
        ys = [max(m, _FLOOR) for m in self._merits]
        self._merit_line.set_data(self._evals, ys)
        self._best_marker.set_data([self._best[0]], [max(self._best[1], _FLOOR)])
        self._merit_ax.relim()
        self._merit_ax.autoscale_view()
        self._merit_canvas.draw_idle()

    def _update_header(self, details: dict) -> None:
        self._show_merit(self._merits[-1])
        parts = []
        if "evaluations" in details:
            parts.append(f"{int(details['evaluations'])} evals")
        if "elapsed" in details:
            parts.append(f"{details['elapsed']:.1f} s")
        self.lblProgress.setText("  ·  ".join(parts))

    def _show_merit(self, merit: float) -> None:
        self.lblMerit.setText(_fmt(merit))
        start = self._start_merit
        if start and start > 0:
            pct = (merit - start) / start * 100.0
            self.lblChange.setText(f"{pct:+.1f} % vs start")
            self.lblChange.setProperty("trend", "good" if pct < 0 else "flat")
            _repolish(self.lblChange)

    # ------------------------------------------------------------------
    # Variables
    # ------------------------------------------------------------------

    def _set_cell(
        self, row: int, col: int, text: str, *, align_right: bool = False
    ) -> None:
        item = QTableWidgetItem(text)
        if align_right:
            item.setTextAlignment(
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
            )
        self.tblVars.setItem(row, col, item)

    def _update_variables(self, values: list[float]) -> None:
        for row, value in enumerate(values[: self.tblVars.rowCount()]):
            start = self._start_values[row] if row < len(self._start_values) else None
            history = self._var_history[row]
            history.append(value)
            if len(history) > _HISTORY_LIMIT:
                del history[1 : len(history) - _HISTORY_LIMIT + 1]
            self.tblVars.item(row, 2).setText(_fmt(value))
            delta = "—"
            if start is not None and start != 0:
                delta = f"{(value - start) / abs(start) * 100.0:+.1f}"
            self.tblVars.item(row, 3).setText(delta)
            self.tblVars.item(row, 4).setData(Qt.ItemDataRole.UserRole, list(history))
        self.tblVars.viewport().update()

    # ------------------------------------------------------------------
    # Plot styling
    # ------------------------------------------------------------------

    def _style_merit_axes(self) -> None:
        pal = _PALETTE[self._theme]
        fig, ax = self._merit_figure, self._merit_ax
        fig.set_facecolor(pal["bg"])
        ax.set_facecolor(pal["bg"])
        ax.grid(True, which="major", color=pal["grid"], lw=0.6)
        ax.tick_params(colors=pal["muted"], labelsize=7, length=2)
        ax.tick_params(axis="y", which="minor", labelleft=False)
        ax.set_xlabel("Evaluation", color=pal["muted"], fontsize=7, labelpad=1)
        for spine in ax.spines.values():
            spine.set_color(pal["grid"])
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        self._start_line.set_color(pal["muted"])

    def _style_layout_axes(self) -> None:
        pal = _PALETTE[self._theme]
        ax = self._viewer.ax
        self._layout_figure.set_facecolor(pal["bg"])
        ax.set_facecolor(pal["bg"])
        ax.set_title("")
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.grid(False)
        ax.set_axis_off()

    # ------------------------------------------------------------------
    # Live layout
    # ------------------------------------------------------------------

    def _draw_layout(self, scene: dict, context: dict) -> None:
        """Redraw the candidate over the ghost of the starting design."""
        if self._ghost is None:
            self._ghost = scene
        self._last_scene = (scene, context)
        viewer = self._viewer
        viewer.current_theme = self._theme
        present_2d(viewer, scene, context, reset=True)
        self._style_layout_axes()
        ax = viewer.ax
        pal = _PALETTE[self._theme]
        for item in self._ghost["primitives"]:
            if item["kind"] != "polygon":
                continue
            ax.add_patch(
                Polygon(
                    item["xy"],
                    closed=True,
                    fill=False,
                    edgecolor=pal["fg"],
                    linestyle="--",
                    linewidth=1.1,
                    alpha=0.75,
                    zorder=3,
                )
            )
        ax.relim()
        ax.autoscale_view()
        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        if self._bounds is None:
            self._bounds = [x0, x1, y0, y1]
        else:
            b = self._bounds
            self._bounds = [min(b[0], x0), max(b[1], x1), min(b[2], y0), max(b[3], y1)]
        ax.set_xlim(self._bounds[0], self._bounds[1])
        ax.set_ylim(self._bounds[2], self._bounds[3])
        ax.set_aspect("equal", adjustable="box")
        self._layout_canvas.draw_idle()


class OptimizationResultBar(QFrame):
    """Inline outcome of a run with Apply / Discard / Undo actions.

    Signals:
        applyClicked: Apply pressed.
        applyConfirmed: Apply confirmed after :meth:`ask_confirm`.
        discardClicked: Discard pressed.
        undoClicked: Undo pressed.

    Args:
        parent: Parent widget.
    """

    applyClicked = Signal()
    applyConfirmed = Signal()
    discardClicked = Signal()
    undoClicked = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("OptResultBar")
        self.setProperty("state", "none")
        self._confirming = False
        self._outcome: dict = {"state": "none"}
        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 6, 6, 6)
        layout.setSpacing(6)
        self.lblText = QLabel()
        self.lblText.setObjectName("OptResultText")
        self.lblText.setWordWrap(True)
        self.lblText.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        layout.addWidget(self.lblText, 1)
        self.btnApply = QPushButton("Apply")
        self.btnApply.setObjectName("OptResultPrimary")
        self.btnDiscard = QPushButton("Discard")
        self.btnUndo = QPushButton("Undo")
        for button in (self.btnApply, self.btnDiscard, self.btnUndo):
            layout.addWidget(button)
        self.btnApply.clicked.connect(self._on_apply)
        self.btnDiscard.clicked.connect(self._on_discard)
        self.btnUndo.clicked.connect(self.undoClicked)
        self.setVisible(False)

    def show_outcome(self, outcome: dict, *, can_undo: bool = True) -> None:
        """Show the outcome dict emitted by ``OptimizationService.outcomeChanged``.

        Args:
            outcome: ``{"state", "initial_merit", "final_merit", "stale"}``.
            can_undo: Whether Undo is still valid for an applied result.
        """
        state = outcome.get("state", "none")
        self._outcome = outcome
        self._confirming = False
        if state == "none":
            self.setVisible(False)
            self._set_state("none")
            return
        merits = (
            f"merit {_fmt(outcome['initial_merit'])} → {_fmt(outcome['final_merit'])}"
        )
        applied = state == "applied"
        if applied:
            self.lblText.setText(f"Applied · {merits}")
        else:
            note = " Document changed since the run." if outcome.get("stale") else ""
            self.lblText.setText(f"Candidate retained: {merits}.{note}")
        self.btnApply.setText("Apply")
        self.btnApply.setVisible(not applied)
        self.btnDiscard.setText("Discard")
        self.btnDiscard.setVisible(not applied)
        self.btnUndo.setVisible(applied and can_undo)
        self._set_state(state)
        self.setVisible(True)

    def set_undo_available(self, available: bool) -> None:
        """Show or hide Undo for an applied result."""
        if self.property("state") == "applied":
            self.btnUndo.setVisible(available)

    def ask_confirm(self) -> None:
        """Replace the text with a one-line confirmation for a stale Apply."""
        self._confirming = True
        self.lblText.setText("The document changed since this run. Apply anyway?")
        self.btnApply.setText("Apply anyway")
        self.btnDiscard.setText("Cancel")

    def _on_apply(self) -> None:
        if self._confirming:
            self._confirming = False
            self.applyConfirmed.emit()
        else:
            self.applyClicked.emit()

    def _on_discard(self) -> None:
        if self._confirming:
            # Cancel: back to the plain retained-candidate message.
            self.show_outcome(self._outcome)
        else:
            self.discardClicked.emit()

    def _set_state(self, state: str) -> None:
        self.setProperty("state", state)
        _repolish(self)
