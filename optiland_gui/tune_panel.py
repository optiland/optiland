"""The Live Tune panel: sliders on a few parameters, with the lens responding."""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import QPoint, QSignalBlocker, QSize, Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLayout,
    QMenu,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from optiland_gui.configuration_marks import VariesMarks
from optiland_gui.services.surface_parameters import get_descriptor
from optiland_gui.services.tune_model import MAX_KNOBS
from optiland_gui.surface_inspector import format_value
from optiland_gui.theme.icons import icon
from optiland_gui.utils.variants import set_variant
from optiland_gui.widgets.requirements_header import text_label
from optiland_gui.widgets.tune_readout import TuneReadout
from optiland_gui.widgets.tune_row import TuneRow

if TYPE_CHECKING:
    from PySide6.QtGui import QResizeEvent

    from optiland_gui.optiland_connector import OptilandConnector
    from optiland_gui.services.tune_service import TuneService
    from optiland_gui.services.tune_session import Knob
    from optiland_gui.surface_interaction import SurfaceInteractionState

_EMPTY_TEXT = (
    "Pick up to six radii, thicknesses, conics or coefficients. Drag a slider to "
    "see the layout, the spots and the key values follow. The lens changes when "
    "you release it, and Undo brings it back."
)


def _plain() -> QWidget:
    widget = QWidget()
    widget.setObjectName("TunePlain")
    return widget


class TunePanel(QWidget):
    """Shows a tuning session and calls it for every action.

    Attributes:
        service: The session.
        rows: The sliders.
    """

    def __init__(
        self,
        connector: OptilandConnector,
        service: TuneService,
        interaction: SurfaceInteractionState,
        parent: QWidget | None = None,
    ) -> None:
        """Build the panel.

        Args:
            connector: Application connector, to read the open lens.
            service: The tuning session.
            interaction: Selected surface, offered first when adding.
            parent: Optional parent widget.
        """
        super().__init__(parent)
        self._connector = connector
        self.service = service
        self._interaction = interaction
        self._stacked: bool | None = None
        self._marks = VariesMarks(connector)
        connector.configurations.changed.connect(self._show_varies)
        self.rows: list[TuneRow] = []
        self.setObjectName("TunePanel")
        self.setProperty("helpKey", "tune.panel")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)

        self.add_menu = QMenu(self)
        self.add_menu.aboutToShow.connect(self._fill_menu)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 5, 10, 5)
        layout.setSpacing(6)
        # The minimum size is that of the narrow form, not of the present one.
        layout.setSizeConstraint(QLayout.SizeConstraint.SetNoConstraint)
        layout.addWidget(self._build_empty())
        layout.addWidget(self._build_session(), 1)

        service.knobsChanged.connect(self._rebuild)
        service.valuesChanged.connect(self._show_values)
        service.holdsChanged.connect(self._show_holds)
        service.frames.changed.connect(self._show_frame)
        self.set_theme("dark")
        self._rebuild()

    # -- building -------------------------------------------------------------

    def _build_empty(self) -> QWidget:
        self.empty = QFrame()
        self.empty.setObjectName("TuneEmpty")
        self.empty_add_button = QPushButton("Add parameter")
        self.empty_add_button.setMenu(self.add_menu)
        set_variant(self.empty_add_button, "primary")
        self.variables_button = QPushButton("Use free variables")
        self.variables_button.setToolTip(
            "Add the parameters that are free for optimization"
        )
        self.variables_button.clicked.connect(self.service.add_free_variables)
        set_variant(self.variables_button, "secondary")
        buttons = QHBoxLayout()
        buttons.addWidget(self.empty_add_button)
        buttons.addWidget(self.variables_button)
        buttons.addStretch(1)
        layout = QVBoxLayout(self.empty)
        layout.setContentsMargins(16, 12, 16, 14)
        layout.setSpacing(8)
        layout.addWidget(text_label("TuneTitle", "See the lens respond as you edit it"))
        layout.addWidget(text_label("TuneText", _EMPTY_TEXT, wrap=True))
        layout.addLayout(buttons)
        return self.empty

    def _build_session(self) -> QWidget:
        self.session = _plain()
        self._sliders = _plain()
        column = QVBoxLayout(self._sliders)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(4)
        self._list = QVBoxLayout()
        self._list.setSpacing(0)
        column.addLayout(self._list)
        self.note = text_label("TuneNote", wrap=True)
        column.addWidget(self.note)
        column.addStretch(1)
        self._holds = self._build_holds()
        self._actions = self._build_actions()
        self.readout = TuneReadout()
        self._body = QGridLayout(self.session)
        self._body.setContentsMargins(0, 0, 0, 0)
        self._body.setHorizontalSpacing(12)
        self._body.setVerticalSpacing(4)
        return self.session

    def _build_holds(self) -> QWidget:
        service = self.service
        self.focus_box = QCheckBox("Hold focus")
        self.focus_box.setProperty("helpKey", "tune.hold_focus")
        self.focus_box.toggled.connect(service.set_hold_focus)
        self.efl_box = QCheckBox("Hold focal length")
        self.efl_box.setProperty("helpKey", "tune.hold_efl")
        self.efl_box.toggled.connect(service.set_hold_efl)
        self.efl_combo = QComboBox()
        self.efl_combo.setObjectName("TuneChoice")
        self.efl_combo.setAccessibleName("Surface that holds the focal length")
        self.efl_combo.activated.connect(
            lambda index: service.set_efl_row(self.efl_combo.itemData(index))
        )
        holds = _plain()
        layout = QHBoxLayout(holds)
        layout.setContentsMargins(8, 0, 4, 0)
        layout.setSpacing(10)
        layout.addWidget(self.focus_box)
        layout.addWidget(self.efl_box)
        layout.addWidget(self.efl_combo)
        layout.addStretch(1)
        return holds

    def _build_actions(self) -> QWidget:
        self.add_button = QPushButton("Add")
        self.add_button.setAccessibleName("Add parameter")
        self.add_button.setMenu(self.add_menu)
        self.back_button = QPushButton("Back to start")
        self.back_button.setToolTip("Undo everything tuned here in one step")
        self.back_button.clicked.connect(self.service.back_to_start)
        self.start_button = QPushButton("Set as start")
        self.start_button.setToolTip("Compare with the lens as it is now")
        self.start_button.clicked.connect(self.service.set_start)
        actions = _plain()
        layout = QHBoxLayout(actions)
        layout.setContentsMargins(8, 0, 4, 0)
        for button in (self.add_button, self.back_button, self.start_button):
            set_variant(button, "secondary")
            layout.addWidget(button)
        layout.addStretch(1)
        return actions

    def set_theme(self, theme: str) -> None:
        """Draw icons and plots in the colors of ``"dark"`` or ``"light"``."""
        self.readout.set_theme(theme)
        self.add_button.setIcon(icon("plus", role="text-primary"))
        for row in self.rows:
            row.refresh_icons()

    def resizeEvent(self, event: QResizeEvent) -> None:
        """Put the readout beside the sliders if there is room."""
        super().resizeEvent(event)
        self._arrange()

    def minimumSizeHint(self) -> QSize:
        """Return the size of the narrow form, which the panel can always take."""
        hint = super().minimumSizeHint()
        if not self.rows:
            return hint
        margins = self.layout().contentsMargins()
        width = max(self._column_widths()) + margins.left() + margins.right()
        return QSize(width, hint.height())

    def _column_widths(self) -> tuple[int, int]:
        """Return the least widths of the slider side and the readout side."""
        columns = ((self._holds, self._sliders), (self._actions, self.readout))
        left, right = (
            max(part.minimumSizeHint().width() for part in column) for column in columns
        )
        return left, right

    def _arrange(self) -> None:
        room = self.layout().contentsRect().width() - self._body.horizontalSpacing()
        stacked = room < sum(self._column_widths())
        if stacked == self._stacked:
            return
        self._stacked = stacked
        parts = (self._holds, self._actions, self._sliders, self.readout)
        cells = (
            ((1, 0), (0, 0), (2, 0), (3, 0))
            if stacked
            else ((0, 0), (0, 1), (1, 0), (1, 1))
        )
        for part, (row, column) in zip(parts, cells, strict=True):
            self._body.addWidget(part, row, column)
        self._body.setColumnStretch(0, 1)
        self._body.setColumnStretch(1, 0 if stacked else 1)
        for row in range(4):
            self._body.setRowStretch(row, int(row == cells[3][0]))

    # -- choosing parameters -------------------------------------------------------

    def _fill_menu(self) -> None:
        """Offer the selected surface first, then all surfaces."""
        menu = self.add_menu
        menu.clear()
        if len(self.service.knobs) >= MAX_KNOBS:
            menu.addAction(f"At most {MAX_KNOBS} parameters").setEnabled(False)
            return
        state = self._interaction
        for surface in state.selected_surfaces[:1]:
            row = state.index_of(surface)
            if row >= 0:
                menu.addSection(f"Surface {row}, selected")
                self._add_choices(menu, row)
                menu.addSection("All surfaces")
        for row in range(self._connector.get_surface_count()):
            submenu = QMenu(f"Surface {row}", menu)
            self._add_choices(submenu, row)
            if not submenu.isEmpty():
                menu.addMenu(submenu)

    def _add_choices(self, menu: QMenu, row: int) -> None:
        for item in self.service.choices(row):
            action = menu.addAction(item.label)
            action.triggered.connect(
                lambda _=False, key=item.key: self.service.add(row, key)
            )

    # -- showing ---------------------------------------------------------------------

    def _rebuild(self) -> None:
        """Show the rows of the pinned parameters."""
        focused = next(
            (i for i, row in enumerate(self.rows) if row.slider.hasFocus()), -1
        )
        for row in self.rows:
            self._list.removeWidget(row)
            row.hide()
            row.deleteLater()
        self.rows = []
        for index, knob in enumerate(self.service.knobs):
            row = TuneRow(knob, self._sliders)
            row.valueMoved.connect(
                lambda value, i=index: self.service.set_value(i, value)
            )
            row.released.connect(self.service.commit)
            row.cancelled.connect(self.service.cancel)
            row.removeRequested.connect(lambda i=index: self.service.remove(i))
            row.menuRequested.connect(lambda at, k=knob: self._show_menu(k, at))
            self._list.addWidget(row)
            row.show()
            self.rows.append(row)
        # The tracks line up, so that the sliders read as one group.
        width = max((row.label.sizeHint().width() for row in self.rows), default=0)
        for row in self.rows:
            row.label.setFixedWidth(width)
        if 0 <= focused < len(self.rows):  # a new range must not end key input
            self.rows[focused].slider.setFocus(Qt.FocusReason.OtherFocusReason)
        self.empty.setVisible(not self.rows)
        self.session.setVisible(bool(self.rows))
        free = self._connector.get_optimization_variables()
        self.variables_button.setVisible(bool(free))
        self._show_holds()
        self._show_frame()
        self._show_varies()
        self._arrange()

    def _show_varies(self) -> None:
        for row in self.rows:
            row.show_varies(self._marks.tooltip(row.knob.row, row.knob.key))

    def _show_menu(self, knob: Knob, position: QPoint) -> None:
        menu = QMenu(self)
        self._marks.add_actions(menu, knob.row, knob.key)
        if not menu.isEmpty():
            menu.exec(position)

    def _show_values(self) -> None:
        for row, knob in zip(self.rows, self.service.knobs, strict=True):
            row.show_knob(knob)

    def _show_holds(self) -> None:
        holds, paused = self.service.holds, self.service.paused
        for box, checked, blocker in (
            (self.focus_box, holds.focus, holds.focus_blocker),
            (self.efl_box, holds.efl, holds.efl_blocker),
        ):
            with QSignalBlocker(box):
                box.setChecked(checked)
            box.setEnabled(not blocker and not paused)
            box.setToolTip(blocker)
        with QSignalBlocker(self.efl_combo):
            self.efl_combo.clear()
            for row in holds.efl_choices:
                self.efl_combo.addItem(f"with S{row} radius", row)
            self.efl_combo.setCurrentIndex(self.efl_combo.findData(holds.efl_row))
        self.efl_combo.setVisible(holds.efl)
        self.efl_combo.setEnabled(not paused)
        for row in self.rows:
            row.setEnabled(not paused)
        self.add_button.setEnabled(not paused)
        self.empty_add_button.setEnabled(not paused)
        self.variables_button.setEnabled(not paused)
        self._show_note()

    def _show_frame(self) -> None:
        frames = self.service.frames
        self.readout.show_frames(frames.current, frames.start)
        self._show_note()

    def _show_note(self) -> None:
        """Say what is wrong, or what the holds change besides the sliders."""
        service = self.service
        error = service.frames.error
        if service.paused:
            text = "Paused while the optimization runs."
        elif error:
            text = error
        else:
            text = self._adjusted_text()
        self.note.setProperty("state", "error" if error else "")
        self.note.style().unpolish(self.note)
        self.note.style().polish(self.note)
        self.note.setText(text)
        changed = not service.paused and service.is_changed
        self.back_button.setEnabled(changed)
        self.start_button.setEnabled(changed)

    def _adjusted_text(self) -> str:
        frame = self.service.frames.current
        if frame is None or not self.service.is_moving:
            return ""
        optic = self._connector.get_optic()
        parts = []
        for row, key, value in frame["adjusted"]:
            item = get_descriptor(optic, row, key)
            if item is not None:
                number = f"{format_value(value)} {item.unit}".rstrip()
                parts.append(f"S{row} {item.label.lower()} {number}")
        return f"Also moves: {', '.join(parts)}" if parts else ""
