"""The "All" view: every configuration below the others in the 2D layout.

The 2D viewer draws the stack with its ordinary job view and presenter. This
module only chooses the worker function and its parameters, and adds what a
single layout does not have: names, clicks and the reasons of failures.
"""

from __future__ import annotations

import itertools
from typing import TYPE_CHECKING, Any

from matplotlib.lines import Line2D
from PySide6.QtCore import QObject, Slot
from PySide6.QtWidgets import QComboBox

from optiland_gui.services.configuration_tasks import ALIGN_FIRST, ALIGN_IMAGE
from optiland_gui.theme.tokens import resolve_tokens

if TYPE_CHECKING:
    from optiland_gui.viewer_panel import ViewerPanel
    from optiland_gui.widgets.configuration_strip import ConfigurationStrip

#: Layouts that are drawn at once.
MAX_SHOWN = 6
_HANDLER = "optiland_gui.services.configuration_tasks:prepare_stack"
#: A press and release this close together, in pixels, is a click.
_CLICK_SLOP = 4
_MAX_NAME = 16
_MAX_REASON = 70
#: Marks the artists of the lines between neighbouring layouts.
GUIDE = "stack-guide"


def shown_ids(ids: list[str], active_id: str) -> list[str]:
    """Return the active configuration and its nearest neighbours, in order."""
    start = ids.index(active_id) - (MAX_SHOWN - 1) // 2
    start = max(0, min(start, len(ids) - MAX_SHOWN))
    return ids[start : start + MAX_SHOWN]


def _short(text: str, limit: int) -> str:
    return text if len(text) <= limit else f"{text[: limit - 1]}…"


class StackView(QObject):
    """Shows all configurations in the 2D viewer while "All" is chosen.

    Args:
        panel: The viewer panel.
        strip: Chooses "All".
    """

    def __init__(self, panel: ViewerPanel, strip: ConfigurationStrip) -> None:
        super().__init__(panel)
        self._panel = panel
        self._viewer = panel.viewer2D
        self._strip = strip
        self._service = self._viewer.connector.configurations
        self._job = self._viewer.layout_job
        self._single = (self._job.handler, self._job.parameters)
        self._names: dict[str, Any] = {}
        self._shown: list[dict] = []
        #: z range of the layouts and canvas width of the present fit.
        self._extent = (0.0, 0.0)
        self._width = 0
        self._press: tuple[float, float] | None = None

        self.align = QComboBox()
        self.align.setObjectName("stack_alignment")
        self.align.setProperty("helpKey", "configurations.align")
        self.align.addItem("First surface", ALIGN_FIRST)
        self.align.addItem("Image", ALIGN_IMAGE)
        self.align.setToolTip("Where the stacked layouts have the same z")
        self.align.currentIndexChanged.connect(self._job.request)
        self._viewer.settings_form_layout.addRow("Align at:", self.align)
        self._viewer.settings_form_layout.setRowVisible(self.align, False)

        self._viewer.scene.decorate = self._decorate
        strip.stackedChanged.connect(self._set_stacked)
        self._service.changed.connect(self._on_table_changed)
        self._viewer.connector.opticLoaded.connect(self._leave)
        panel.tabWidget.currentChanged.connect(self._leave_2d)
        canvas = self._viewer.canvas
        canvas.mpl_connect("button_press_event", self._on_press)
        canvas.mpl_connect("button_release_event", self._on_release)
        canvas.mpl_connect("motion_notify_event", self._on_motion)
        canvas.mpl_connect("resize_event", self._on_resize)

    # ------------------------------------------------------------------
    # Mode
    # ------------------------------------------------------------------

    @Slot(bool)
    def _set_stacked(self, stacked: bool) -> None:
        if stacked:
            self._panel.tabWidget.setCurrentIndex(0)
            self._job.handler, self._job.parameters = _HANDLER, self._parameters
        else:
            self._job.handler, self._job.parameters = self._single
        self._viewer.settings_form_layout.setRowVisible(self.align, stacked)
        # A zoom into one layout means nothing for the other view.
        self._viewer.forget_view_change()
        self._job.request()

    @Slot()
    def _leave(self) -> None:
        self._strip.set_stacked(False)  # another lens was opened

    @Slot(int)
    def _leave_2d(self, index: int) -> None:
        # Only the 2D tab shows the stack; the others show the open configuration.
        if index != 0:
            self._strip.set_stacked(False)

    @Slot()
    def _on_table_changed(self) -> None:
        if not self._strip.stacked:
            return
        self._mark_active()
        # An edit of the table alone leaves the document, and so the layout,
        # as it was. The job view reads the table when the edit is complete.
        self._job.invalidate()

    def _parameters(self) -> dict:
        table = self._service.configurations
        ids = [c.id for c in table.configurations]
        return {
            **self._single[1](),
            "configurations": table.to_dict(),
            "ids": shown_ids(ids, table.active_id),
            "align": self.align.currentData(),
        }

    # ------------------------------------------------------------------
    # Drawing
    # ------------------------------------------------------------------

    def _decorate(self, data: dict) -> None:
        self._names = {}
        self._shown = data.get("layouts", [])
        if not self._shown:
            return
        viewer, axes = self._viewer, self._viewer.ax
        tokens = resolve_tokens(viewer.current_theme)
        z0 = min(layout["bounds"][0] for layout in self._shown)
        z1 = max(layout["bounds"][1] for layout in self._shown)
        for layout in self._shown:
            self._names[layout["id"]] = axes.annotate(
                _short(layout["label"], _MAX_NAME),
                xy=(z0, layout["y"]),
                xytext=(-8, 0),
                textcoords="offset points",
                ha="right",
                va="center",
                annotation_clip=False,
                parse_math=False,  # a "$" in a name is a "$"
                color=tokens["text-secondary"],
            )
        self._mark_active()
        self._join_layouts(tokens["text-muted"])
        axes.set_title("\n".join(self._title_lines(data)), parse_math=False)
        # A y position in the stack means nothing, and its numbers would run
        # into the names.
        axes.set_ylabel("")
        axes.tick_params(axis="y", left=False, labelleft=False)
        if not viewer.scene.user_changed_view:
            self._fit(z0, z1)

    def _join_layouts(self, color: str) -> None:
        """Join the surfaces beside each gap that differs, to show how they move."""
        beside = {
            surface
            for key in self._service.configurations.keys
            if key.name == "thickness" and key.surface is not None
            for surface in (key.surface, key.surface + 1)
        }
        for upper, lower in itertools.pairwise(self._shown):
            for surface in beside & upper["edges"].keys() & lower["edges"].keys():
                (z0, y0), (z1, y1) = (
                    upper["edges"][surface][0],
                    lower["edges"][surface][1],
                )
                line = Line2D(
                    (z0, z1), (y0, y1), color=color, linewidth=0.7, linestyle=":"
                )
                line.set_gid(GUIDE)
                self._viewer.ax.add_artist(line)

    def _title_lines(self, data: dict) -> list[str]:
        table = self._service.configurations
        lines = [data["name"]] if data.get("name") else []
        total = len(table.configurations)
        if total > MAX_SHOWN:
            lines.append(f"{len(self._shown) + len(data['errors'])} of {total} shown")
        names = {c.id: c.name for c in table.configurations}
        for configuration_id, reason in data["errors"].items():
            name = names.get(configuration_id, "A configuration")
            reason = _short(" ".join(reason.split()), _MAX_REASON)
            lines.append(f"{name} cannot be drawn: {reason}")
        return lines

    def _fit(self, z0: float, z1: float) -> None:
        """Make room for the names at the left, without distorting the lens."""
        viewer, axes = self._viewer, self._viewer.ax
        self._extent, self._width = (z0, z1), viewer.canvas.get_width_height()[0]
        renderer = viewer.canvas.get_renderer()
        widest = max(t.get_window_extent(renderer).width for t in self._names.values())
        # The axes can be at most this wide; the names must fit beside the data.
        width = viewer.figure.bbox.width * 0.775
        width_of_names = min(widest + 16, 0.4 * width)
        pad = 0.02 * (z1 - z0)
        margin = (z1 - z0 + pad) * width_of_names / (width - width_of_names)
        viewer.scene.drawing = True
        try:
            axes.set_aspect("equal", adjustable="box")
            axes.set_xlim(z0 - margin, z1 + pad)
        finally:
            viewer.scene.drawing = False

    def _mark_active(self) -> None:
        tokens = resolve_tokens(self._viewer.current_theme)
        active = self._service.configurations.active_id
        for configuration_id, name in self._names.items():
            chosen = configuration_id == active
            name.set_fontweight("bold" if chosen else "normal")
            name.set_color(tokens["accent" if chosen else "text-secondary"])
        self._viewer.canvas.draw_idle()

    def _on_resize(self, _event: Any) -> None:
        # Only the width decides the room for the names. The canvas height changes
        # with every status text, which must not draw the stack again.
        if self._viewer.canvas.get_width_height()[0] == self._width:
            return
        if self._drawing() and not self._viewer.scene.user_changed_view:
            self._fit(*self._extent)

    # ------------------------------------------------------------------
    # Pointer
    # ------------------------------------------------------------------

    def name_extent(self, configuration_id: str) -> Any:
        """Return the canvas box of the name of a shown layout."""
        return self._names[configuration_id].get_window_extent()

    def _clicked(self, x: float, y: float) -> str | None:
        """Return the layout under a canvas point: its drawing or its name."""
        for configuration_id in self._names:
            if self.name_extent(configuration_id).contains(x, y):
                return configuration_id
        if not self._viewer.ax.bbox.contains(x, y):
            return None
        z, y = self._viewer.ax.transData.inverted().transform((x, y))
        for layout in self._shown:
            z0, z1, low, high = layout["bounds"]
            if z0 <= z <= z1 and low <= y <= high:
                return layout["id"]
        return None

    def _layout_at(self, y: float) -> dict:
        def distance(layout: dict) -> float:
            _z0, _z1, low, high = layout["bounds"]
            return max(low - y, y - high, 0.0)

        return min(self._shown, key=distance)

    def _drawing(self) -> bool:
        """Whether the stack is what the canvas shows."""
        return self._strip.stacked and bool(self._names) and not self._previewing()

    def _previewing(self) -> bool:
        return self._viewer.scene.preview is not None

    def _on_press(self, event: Any) -> None:
        self._press = None
        if event.button == 1 and not event.dblclick and not self._viewer.toolbar.mode:
            self._press = (event.x, event.y)

    def _on_release(self, event: Any) -> None:
        press, self._press = self._press, None
        if press is None or not self._drawing() or event.button != 1:
            return
        if max(abs(event.x - press[0]), abs(event.y - press[1])) > _CLICK_SLOP:
            return
        configuration_id = self._clicked(event.x, event.y)
        if configuration_id is not None:
            self._service.activate(configuration_id)

    def _on_motion(self, event: Any) -> None:
        label = self._viewer.cursor_coord_label
        if not self._drawing() or event.inaxes is not self._viewer.ax:
            return
        if self._viewer.toolbar.is_dragging:
            return
        layout = self._layout_at(event.ydata)
        z, y = event.xdata - layout["z"], event.ydata - layout["y"]
        label.setText(f"{layout['label']}: (Z, Y) = ({z:.3f}, {y:.3f})")
        label.adjustSize()
