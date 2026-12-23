"""Scroll a native subplot grid when its labels need more room than the dock."""

from __future__ import annotations

from math import ceil
from typing import TYPE_CHECKING

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QFrame, QScrollArea, QSizePolicy
from shiboken6 import isValid

if TYPE_CHECKING:
    from .retained_analysis_canvas import RetainedAnalysisCanvas


class AnalysisCanvasViewport(QScrollArea):
    """Keep the dock shrinkable and leave plot sizing and export to Matplotlib."""

    def __init__(self, canvas: RetainedAnalysisCanvas, rows: int, columns: int):
        super().__init__()
        self.canvas = canvas
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName("Analysis plot viewport")
        self.setAccessibleDescription(
            "Focus this area to scroll with arrow or page keys."
        )
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.setWidgetResizable(True)

        # Measure once per prepared figure in logical pixels. Native layout owns
        # every subsequent resize. Leave space for tick labels and a useful data
        # rectangle even when a cell has a short title or a multiline heading.
        renderer = canvas.get_renderer()
        axes = canvas.figure.axes
        em = max(renderer.points_to_pixels(ax.xaxis.label.get_size()) for ax in axes)
        titles = [ax.title.get_window_extent(renderer) for ax in axes]
        ylabels = [ax.yaxis.label.get_window_extent(renderer) for ax in axes]
        cell_width = max(12 * em, max(title.width for title in titles) + 5 * em)
        cell_height = max(title.height for title in titles) + max(
            7 * em, max(label.height for label in ylabels) + 3 * em
        )
        if any(ax.get_aspect() != "auto" for ax in axes):
            # Square data rectangles still need space for coordinate ticks in
            # both directions, including a multi-line defocus heading.
            cell_width = max(cell_width, 22 * em)
            cell_height = max(
                cell_height, max(title.height for title in titles) + 14 * em
            )
        self._cell = (cell_width, cell_height)
        self._legend_extent = [
            legend.get_window_extent(renderer) for legend in canvas.figure.legends
        ]
        self._em = em
        self._shape = (rows, columns)
        # A single row (or column) of panels is a sequence, so its wrapping can
        # follow the viewport's shape without changing what any panel shows.
        self._reflowable = (rows == 1 or columns == 1) and len(axes) >= 3
        self._apply_minimum_size(rows, columns)
        self.setWidget(canvas)

    def _apply_minimum_size(self, rows: int, columns: int) -> None:
        """Set the canvas minimum so every cell keeps its readable size."""
        cell_width, cell_height = self._cell
        width, height = columns * cell_width, rows * cell_height
        for bounds in self._legend_extent:
            width = max(width, bounds.width + 2 * self._em)
            height += bounds.height + self._em
        ratio = self.canvas.device_pixel_ratio
        self.canvas.setMinimumSize(ceil(width / ratio), ceil(height / ratio))

    def best_shape(
        self, available_width: float, available_height: float
    ) -> tuple[int, int]:
        """Return the ``(rows, columns)`` wrapping that avoids scrolling.

        The current wrapping is kept whenever it already fits, and also when no
        wrapping fits, so a plot never changes shape without a gain.

        Args:
            available_width: Widget width in device pixels.
            available_height: Widget height in device pixels.
        """
        count = len(self.canvas.figure.axes)
        cell_width, cell_height = self._cell
        extra = sum(b.height + self._em for b in self._legend_extent)

        def fits(rows: int, columns: int) -> bool:
            return (
                columns * cell_width <= available_width
                and rows * cell_height + extra <= available_height
            )

        if fits(*self._shape):
            return self._shape
        # Fewest rows first: a wide strip is easier to compare across panels.
        for rows in range(1, count + 1):
            columns = ceil(count / rows)
            if fits(rows, columns):
                return rows, columns
        return self._shape

    def resizeEvent(self, event) -> None:
        """Re-wrap a panel sequence to suit the new viewport shape."""
        super().resizeEvent(event)
        if self._reflowable:
            ratio = self.canvas.device_pixel_ratio
            # The full widget size, not the viewport: scroll bars appearing or
            # disappearing must not feed back into the wrapping decision.
            self._reflow(*self.best_shape(self.width() * ratio, self.height() * ratio))

    def _reflow(self, rows: int, columns: int) -> None:
        """Move the existing axes into a ``rows`` x ``columns`` grid."""
        if (rows, columns) == self._shape:
            return
        figure = self.canvas.figure
        grid = figure.add_gridspec(rows, columns)
        # Keep each panel's place in the sequence while the wrapping changes.
        for rank, ax in enumerate(
            sorted(figure.axes, key=lambda a: a.get_subplotspec().num1)
        ):
            ax.set_subplotspec(grid[rank])
        self._shape = (rows, columns)
        # Resizing the canvas inside this widget's own resize event would
        # nest two resize passes, so apply the new minimum on the next turn.
        QTimer.singleShot(0, self._finish_reflow)

    def _finish_reflow(self) -> None:
        """Apply the minimum size of the current wrapping and redraw."""
        if not isValid(self.canvas):
            return
        self._apply_minimum_size(*self._shape)
        self.canvas.refit()
        self.canvas.draw_idle()
