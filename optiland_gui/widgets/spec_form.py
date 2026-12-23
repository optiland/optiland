"""Base of the forms of the Requirements panel: fields, errors and buttons."""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import QPainter, QPen
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from optiland_gui.services import requirements_text as wording
from optiland_gui.theme.engine import current_theme
from optiland_gui.utils.variants import set_variant

if TYPE_CHECKING:
    from PySide6.QtGui import QKeyEvent, QPaintEvent

    from optiland.design import LensSpec

_COLUMNS = 4
#: Fields that say how to measure; they start a row below the limit.
_OPTIONS = ("frequency", "wavelength")


class FieldError(ValueError):
    """Input that cannot be used, with the name of its field."""

    def __init__(self, field: str, message: str) -> None:
        """Store the field and the sentence to show next to it."""
        super().__init__(message)
        self.field = field


class ChoiceBox(QComboBox):
    """A combo box with a visible arrow, which the application style leaves out."""

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("RequirementChoice")
        policy = QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        self.setSizeAdjustPolicy(policy)
        self.setMinimumContentsLength(8)

    def paintEvent(self, event: QPaintEvent) -> None:
        """Paint the box and a chevron at its right end."""
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(current_theme().color("text-secondary"), 1.5))
        x, y = self.width() - 13.0, self.height() / 2
        painter.drawPolyline(
            [QPointF(x - 4, y - 2), QPointF(x, y + 2), QPointF(x + 4, y - 2)]
        )
        painter.end()


class FormField(QWidget):
    """A caption, an input with its unit, and the reason it is not accepted."""

    def __init__(
        self, caption: str, control: QWidget, unit: str, parent: QWidget
    ) -> None:
        super().__init__(parent)
        self.setObjectName("RequirementsPlain")
        self.control = control
        self.caption = QLabel(caption)
        self.caption.setObjectName("RequirementCaption")
        self.caption.setBuddy(control)
        self.unit = QLabel(unit)
        self.unit.setObjectName("RequirementUnit")
        self.error = QLabel()
        self.error.setObjectName("RequirementFieldError")
        self.error.setWordWrap(True)
        self.error.hide()
        control.setAccessibleName(caption)
        line = QHBoxLayout()
        line.setSpacing(6)
        line.addWidget(control, 1)
        line.addWidget(self.unit)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        layout.addWidget(self.caption)
        layout.addLayout(line)
        layout.addWidget(self.error)
        layout.addStretch(1)

    def set_error(self, message: str) -> None:
        """Show or clear the reason below the input."""
        self.error.setText(message)
        self.error.setVisible(bool(message))
        self.control.setAccessibleDescription(message)
        self.control.setProperty("invalid", bool(message))
        self.control.style().unpolish(self.control)
        self.control.style().polish(self.control)


class SpecForm(QFrame):
    """Base of the forms; a subclass adds fields and builds the new spec.

    Signals:
        submitted: The new :class:`~optiland.design.LensSpec`.
        cancelled: Cancel button or Escape.
    """

    submitted = Signal(object)
    cancelled = Signal()

    def __init__(self, title: str, save: str, parent: QWidget | None = None) -> None:
        """Create the form without fields.

        Args:
            title: Heading of the form.
            save: Text of the button that accepts the input.
            parent: Optional parent widget.
        """
        super().__init__(parent)
        self.setObjectName("RequirementForm")
        self.setProperty("helpKey", "requirements.form")
        self.edits: dict[str, QLineEdit] = {}
        self._fields: dict[str, FormField] = {}
        self._unused: set[str] = set()
        self._compact = False
        heading = QLabel(title)
        heading.setObjectName("RequirementTitle")
        self.save_button = QPushButton(save)
        self.save_button.clicked.connect(self.submit)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.clicked.connect(self.cancelled)
        set_variant(self.save_button, "primary")
        set_variant(self.cancel_button, "ghost")
        buttons = QHBoxLayout()
        buttons.setSpacing(8)
        buttons.addStretch(1)
        buttons.addWidget(self.cancel_button)
        buttons.addWidget(self.save_button)
        self._grid = QGridLayout()
        self._grid.setHorizontalSpacing(16)
        self._grid.setVerticalSpacing(10)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(10)
        layout.addWidget(heading)
        layout.addLayout(self._grid)
        layout.addLayout(buttons)

    def _add_edit(
        self, name: str, caption: str, unit: str = "", value: float | None = None
    ) -> QLineEdit:
        edit = QLineEdit("" if value is None else f"{value:.10g}")
        edit.setMinimumWidth(56)
        edit.returnPressed.connect(self.submit)
        edit.textChanged.connect(lambda _text: self._fields[name].set_error(""))
        self.edits[name] = edit
        self._fields[name] = FormField(caption, edit, unit, self)
        return edit

    def _add_box(self, name: str, caption: str, items: list | tuple) -> QComboBox:
        box = ChoiceBox()
        for label, data in items:
            box.addItem(label, data)
        self._fields[name] = FormField(caption, box, "", self)
        return box

    def set_compact(self, compact: bool) -> None:
        """Use two columns instead of four for a narrow panel."""
        self._compact = compact
        side = 12 if compact else 16
        self.layout().setContentsMargins(side, 12, side, 12)
        self._grid.setHorizontalSpacing(side)
        self._place()

    def _place(self) -> None:
        while self._grid.count():
            self._grid.takeAt(0)
        columns = 2 if self._compact else _COLUMNS
        place = 0
        for name, field in self._fields.items():
            field.setVisible(name not in self._unused)
            if name in self._unused:
                continue
            if name in _OPTIONS and place % columns and not self._on_options_row(name):
                place += columns - place % columns
            self._grid.addWidget(field, place // columns, place % columns)
            place += 1
        for column in range(_COLUMNS):
            self._grid.setColumnStretch(column, int(column < columns))

    def _on_options_row(self, name: str) -> bool:
        """Whether another option comes first and has started the row."""
        earlier = _OPTIONS[: _OPTIONS.index(name)]
        return any(
            option in self._fields and option not in self._unused for option in earlier
        )

    def start(self) -> None:
        """Lay out the fields and put the cursor in the first empty one."""
        self._place()
        used = [edit for name, edit in self.edits.items() if name not in self._unused]
        first = next((edit for edit in used if not edit.text()), used[0])
        first.setFocus(Qt.FocusReason.OtherFocusReason)
        first.selectAll()

    def error_for(self, name: str) -> str:
        """Return the message shown next to a field."""
        return self._fields[name].error.text()

    def build(self) -> LensSpec:
        """Return the spec with the input.

        Raises:
            FieldError: If a field cannot be used.
        """
        raise NotImplementedError

    def submit(self) -> None:
        """Emit the new spec, or explain what is wrong with the input."""
        for field in self._fields.values():
            field.set_error("")
        try:
            spec = self.build()
        except FieldError as error:
            self._fields[error.field].set_error(str(error))
            self._fields[error.field].control.setFocus()
        except ValueError as error:
            name = next(iter(self.edits))
            self._fields[name].set_error(wording.plain(str(error)))
        else:
            self.submitted.emit(spec)

    def _number(self, name: str, *, above: float = -float("inf")) -> float:
        try:
            value = wording.parse_number(self.edits[name].text())
        except ValueError as error:
            raise FieldError(name, str(error)) from error
        if value <= above:
            raise FieldError(name, f"Enter a number more than {above:g}.")
        return value

    def _angle(self, name: str) -> float:
        value = self._number(name, above=0)
        if value >= 90:
            raise FieldError(name, "Enter an angle below 90°.")
        return value

    def keyPressEvent(self, event: QKeyEvent) -> None:
        """Close the form on Escape."""
        if event.key() == Qt.Key.Key_Escape:
            event.accept()
            self.cancelled.emit()
        else:
            super().keyPressEvent(event)
