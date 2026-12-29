"""One pinned parameter of Live Tune: name, slider, value and remove button."""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import QPoint, QSize, Qt, Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLineEdit, QToolButton, QWidget

from optiland_gui.configuration_marks import VariesMark
from optiland_gui.surface_inspector import format_value
from optiland_gui.theme.icons import icon
from optiland_gui.utils.variants import set_variant
from optiland_gui.widgets.requirements_header import text_label
from optiland_gui.widgets.tune_slider import TuneSlider

if TYPE_CHECKING:
    from optiland_gui.services.tune_session import Knob


class TuneRow(QFrame):
    """Shows one knob and reports what the user does with it.

    Signals:
        valueMoved: The user moved the parameter; the lens must not change yet.
        released: The movement ended.
        cancelled: The movement was given up.
        removeRequested: Unpin the parameter.
        menuRequested: The context menu was asked for at this global position.
    """

    valueMoved = Signal(float)
    released = Signal()
    cancelled = Signal()
    removeRequested = Signal()
    menuRequested = Signal(QPoint)

    def __init__(self, knob: Knob, parent: QWidget | None = None) -> None:
        """Build the row.

        Args:
            knob: The pinned parameter.
            parent: Optional parent widget.
        """
        super().__init__(parent)
        self.setObjectName("TuneRow")
        self.knob = knob
        name = f"Surface {knob.row}, {knob.label}"
        surface = text_label("TuneSurface", f"S{knob.row}")
        self.label = text_label("TuneLabel", knob.label)
        self.label.setToolTip(name)
        self.slider = TuneSlider()
        self.slider.setProperty("helpKey", "tune.slider")
        self.slider.moved.connect(self._on_slider_moved)
        self.slider.released.connect(self.released)
        self.slider.cancelled.connect(self.cancelled)
        self.slider.resetRequested.connect(self.reset)
        self.edit = QLineEdit()
        self.edit.setObjectName("TuneValue")
        self.edit.setAccessibleName(f"{name}, value")
        self.edit.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.edit.setFixedWidth(78)
        self.edit.editingFinished.connect(self._on_typed)
        unit = text_label("TuneUnit", knob.unit)
        unit.setFixedWidth(22)
        self.remove_button = QToolButton()
        self.remove_button.setAccessibleName(f"Remove {name}")
        self.remove_button.setToolTip("Remove from Live Tune. The value stays.")
        self.remove_button.setIconSize(QSize(14, 14))
        self.remove_button.clicked.connect(self.removeRequested)
        set_variant(self.remove_button, "ghost")

        layout = QHBoxLayout(self)
        layout.setContentsMargins(8, 1, 4, 1)
        layout.setSpacing(6)
        self.mark = VariesMark()
        self.mark.hide()
        layout.addWidget(self.mark, 0, Qt.AlignmentFlag.AlignTop)
        layout.addWidget(surface)
        layout.addWidget(self.label)
        layout.addWidget(self.slider, 1)
        layout.addWidget(self.edit)
        layout.addWidget(unit)
        layout.addWidget(self.remove_button)
        self._name = name
        self.refresh_icons()
        self.show_knob(knob)

    def show_knob(self, knob: Knob) -> None:
        """Show new values of the same parameter.

        Args:
            knob: The parameter.
        """
        self.knob = knob
        self.slider.show_position(
            knob.scale.position(knob.value), knob.scale.position(knob.start)
        )
        value, start = format_value(knob.value), format_value(knob.start)
        if self.edit.text() != value:
            self.edit.setText(value)
            self.edit.setModified(False)
        self.edit.setToolTip(f"Started at {start} {knob.unit}".rstrip())
        self.slider.setAccessibleName(
            f"{self._name}: {value} {knob.unit}, started at {start}"
        )

    def show_varies(self, tooltip: str) -> None:
        """Mark a value that differs per configuration; ``""`` removes it."""
        self.mark.setVisible(bool(tooltip))
        self.label.setToolTip("\n\n".join(filter(None, (self._name, tooltip))))

    def contextMenuEvent(self, event) -> None:  # noqa: N802 - Qt API
        """Report where the menu was asked for."""
        self.menuRequested.emit(event.globalPos())

    def reset(self) -> None:
        """Return this parameter to its starting value."""
        self.valueMoved.emit(self.knob.start)
        self.released.emit()

    def refresh_icons(self) -> None:
        """Draw the icons in the colors of the current theme."""
        self.remove_button.setIcon(icon("x"))
        self.slider.update()

    def _on_slider_moved(self, position: float) -> None:
        self.valueMoved.emit(self.knob.scale.value(position))

    def _on_typed(self) -> None:
        if not self.edit.isModified():
            return  # leaving the field must not round the value to its text
        self.edit.setModified(False)
        try:
            value = float(self.edit.text().replace(",", ".").replace("∞", "inf"))
        except ValueError:
            value = float("nan")
        may_be_flat = self.knob.scale.is_curvature and value in (float("inf"), 0.0)
        if may_be_flat:
            value = float("inf")
        elif not abs(value) < float("inf"):
            self.show_knob(self.knob)
            return
        self.valueMoved.emit(value)
        self.released.emit()
