"""Matplotlib glass map used when the WebGL view is unavailable.

Implements :class:`optiland_gui.services.glass_map_surface.MapSurface` with a
static scatter: hover tooltip, click to select, double-click to activate and
design markers. There is no dragging and no compass. A one-line notice names
the missing component.
"""

from __future__ import annotations

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Signal
from PySide6.QtGui import QCursor
from PySide6.QtWidgets import QLabel, QToolTip, QVBoxLayout, QWidget

from optiland_gui.utils.plot_theme import style_figure

#: Pixel radius within which the pointer picks a glass.
PICK_RADIUS_PX = 8.0
_DEFAULT_THEME = {
    "bg": "#262626",
    "fg": "#D0D0D0",
    "muted": "#8D969F",
    "grid": "#3A3F44",
    "accent": "#3EA6F2",
    "model": "#2BB3A3",
    "user": "#9B7FD1",
    "marker": "#F0F0F0",
}


class GlassMapFallback(QWidget):
    """A ``MapSurface`` drawn with matplotlib.

    Signals:
        hovered: Key under the pointer, or None.
        clicked: Key of a clicked glass.
        activated: Key of a double-clicked glass.
        markerDragged: Never emitted (no drag support).
        markerReleased: Never emitted (no drag support).
        fallbackRequested: Never emitted (this is the fallback).
    """

    hovered = Signal(object)
    clicked = Signal(str)
    activated = Signal(str)
    markerDragged = Signal(int, float, float)
    markerReleased = Signal(int, float, float)
    fallbackRequested = Signal(str)

    def __init__(self, parent: QWidget | None = None, notice: str = "") -> None:
        """Create the map.

        Args:
            parent: Parent widget.
            notice: One line naming the missing component, shown above the map.
        """
        super().__init__(parent)
        self.setObjectName("GlassMapFallback")
        self._theme = dict(_DEFAULT_THEME)
        self._scene: dict = {}
        self._keys: list[str] = []
        self._labels: list[str] = []
        self._xy = np.empty((0, 2))
        self._highlight: list[str] = []
        self._markers: list[dict] = []
        self._hover: str | None = None
        self._tips: list[str] = []
        self.notice_label = QLabel(notice)
        self.notice_label.setObjectName("GlassMapNotice")
        self.notice_label.setWordWrap(True)
        self.notice_label.setVisible(bool(notice))
        self.figure = style_figure(Figure(figsize=(5, 4), tight_layout=True))
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.axes = self.figure.add_subplot(111)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        layout.addWidget(self.notice_label)
        layout.addWidget(self.canvas, 1)
        self.canvas.mpl_connect("motion_notify_event", self._on_motion)
        self.canvas.mpl_connect("button_press_event", self._on_press)
        self._draw()

    # -- MapSurface -----------------------------------------------------

    def set_scene(self, scene: dict) -> None:
        """Replace all points, markers and axes."""
        self._scene = scene
        points = scene.get("points", [])
        self._keys = [p["key"] for p in points]
        self._labels = [p["name"] for p in points]
        self._tips = [
            f"{p['name']} ({p['catalog']})\n{scene['axes']['y']['key']} = "
            f"{p['y']:.4f}   Vd = {p['x']:.2f}"
            + (f"   dPgF = {p['dpgf']:+.4f}" if p.get("dpgf") is not None else "")
            for p in points
        ]
        self._xy = np.array([[p["x"], p["y"]] for p in points], dtype=float).reshape(
            -1, 2
        )
        self._markers = list(scene.get("markers", []))
        self._highlight = []
        self._draw()

    def set_theme(self, theme: dict) -> None:
        """Apply theme tokens."""
        self._theme = {**_DEFAULT_THEME, **{k: v for k, v in theme.items() if v}}
        self._draw()

    def highlight(self, keys: list[str]) -> None:
        """Emphasise these points; empty clears."""
        self._highlight = list(keys)
        self._draw()

    def set_design_markers(self, markers: list[dict]) -> None:
        """Replace only the design markers."""
        self._markers = list(markers)
        self._draw()

    def set_drag_enabled(self, enabled: bool, reason: str = "") -> None:
        """Accepted for the protocol; the fallback never drags."""

    # -- drawing --------------------------------------------------------

    def _draw(self) -> None:
        t = self._theme
        ax = self.axes
        ax.clear()
        self.figure.set_facecolor(t["bg"])
        ax.set_facecolor(t["bg"])
        points = self._scene.get("points", [])
        if len(points):
            inside = np.array([p["in_palette"] for p in points], dtype=bool)
            kinds = np.array([p["kind"] == "user" for p in points], dtype=bool)
            xy = self._xy
            for mask, color, alpha, size in (
                (~inside, t["muted"], 0.25, 8),
                (inside & ~kinds, t["accent"], 0.9, 14),
                (inside & kinds, t["user"], 0.95, 22),
            ):
                if mask.any():
                    ax.scatter(
                        xy[mask, 0], xy[mask, 1], s=size, c=color, alpha=alpha, lw=0
                    )
            if self._highlight:
                wanted = set(self._highlight)
                mask = np.array([k in wanted for k in self._keys], dtype=bool)
                if mask.any():
                    ax.scatter(
                        xy[mask, 0],
                        xy[mask, 1],
                        s=60,
                        facecolors="none",
                        edgecolors=t["fg"],
                        lw=1.5,
                    )
        line = self._scene.get("normal_line")
        if line:
            ax.plot(*zip(*line, strict=True), color=t["muted"], lw=1, ls="--")
        for marker in self._markers:
            color = t["model"] if marker.get("kind") == "model" else t["marker"]
            ax.scatter(
                [marker["x"]],
                [marker["y"]],
                s=110 if marker.get("focused") else 70,
                facecolors="none",
                edgecolors=color,
                lw=2.2 if marker.get("focused") else 1.3,
                marker="P" if marker.get("kind") == "model" else "o",
            )
            ax.annotate(
                f"S{marker['surface']}",
                (marker["x"], marker["y"]),
                xytext=(6, 6),
                textcoords="offset points",
                color=color,
                fontsize=8,
            )
        axes = self._scene.get("axes", {})
        x_axis, y_axis = axes.get("x", {}), axes.get("y", {})
        ax.set_xlabel(x_axis.get("label", "Vd"), color=t["fg"])
        ax.set_ylabel(y_axis.get("label", "nd"), color=t["fg"])
        if x_axis.get("reversed", True) and len(points):
            ax.invert_xaxis()
        ax.tick_params(colors=t["muted"], labelsize=8)
        ax.grid(True, color=t["grid"], lw=0.5)
        for spine in ax.spines.values():
            spine.set_color(t["grid"])
        self.canvas.draw_idle()

    # -- interaction ----------------------------------------------------

    def pick(self, x_pixel: float, y_pixel: float) -> str | None:
        """Return the key of the glass nearest a display position, if close."""
        if not len(self._xy):
            return None
        display = self.axes.transData.transform(self._xy)
        distance = np.hypot(display[:, 0] - x_pixel, display[:, 1] - y_pixel)
        index = int(np.argmin(distance))
        return self._keys[index] if distance[index] <= PICK_RADIUS_PX else None

    def _on_motion(self, event) -> None:
        key = (
            self.pick(event.x, event.y)
            if event.inaxes is self.axes and event.x is not None
            else None
        )
        if key != self._hover:
            self._hover = key
            self.hovered.emit(key)
            if key is None:
                QToolTip.hideText()
            else:
                QToolTip.showText(
                    QCursor.pos(), self._tips[self._keys.index(key)], self
                )

    def _on_press(self, event) -> None:
        if event.button != 1 or event.inaxes is not self.axes:
            return
        key = self.pick(event.x, event.y)
        if key is None:
            return
        (self.activated if event.dblclick else self.clicked).emit(key)
