"""One requirement of the Requirements panel: limit, value and margin."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QToolButton,
    QWidget,
)

from optiland_gui.services import requirements_model as model
from optiland_gui.services import requirements_text as wording
from optiland_gui.theme.icons import icon
from optiland_gui.utils.variants import set_variant
from optiland_gui.widgets.margin_gauge import MarginGauge, StatusMark

if TYPE_CHECKING:
    from PySide6.QtGui import QKeyEvent, QMouseEvent

_WORDS = {
    "pass": "Met",
    "fail": "Not met",
    "error": "Could not be checked",
    "": "Not checked yet",
}
_VALUE_WIDTH = 190
_GAUGE_WIDTH = 200
_STEPS = {
    Qt.Key.Key_Up: -1,
    Qt.Key.Key_Down: 1,
    Qt.Key.Key_Home: -1_000,
    Qt.Key.Key_End: 1_000,
}


class RequirementRow(QFrame):
    """Shows one row of a spec and its result.

    Signals:
        selected: The row was clicked or got the focus.
        moveRequested: Arrow, Home or End key; the number of rows to move.
        editRequested: Double click, Enter, F2 or the edit button.
        deleteRequested: Delete key or the delete button.
    """

    selected = Signal()
    moveRequested = Signal(int)
    editRequested = Signal()
    deleteRequested = Signal()

    def __init__(self, row: model.SpecRow, parent: QWidget | None = None) -> None:
        """Create the row without a result.

        Args:
            row: The requirement to show.
            parent: Optional parent widget.
        """
        super().__init__(parent)
        self.row = row
        self._compact: bool | None = None
        self.setObjectName("RequirementRow")
        self.setProperty("stale", False)
        self.setProperty("selected", False)
        self.setProperty("helpKey", "requirements.row")
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)

        self.mark = StatusMark(18)
        self.title = self._label("RequirementTitle", row.title)
        self.title.setWordWrap(True)
        self.limit = self._label("RequirementLimit", row.limit)
        self.detail = self._label("RequirementDetail")
        self.value = self._label("RequirementValue")
        self.location = self._label("RequirementDetail")
        self.margin = self._label("RequirementMargin")
        self.message = self._label("RequirementMessage")
        self.message.setWordWrap(True)
        self.gauge = MarginGauge()

        self.limits = self._plain()
        limits = QHBoxLayout(self.limits)
        limits.setContentsMargins(0, 0, 0, 0)
        limits.setSpacing(10)
        limits.addWidget(self.limit)
        limits.addWidget(self.detail)
        limits.addStretch(1)

        self.edit_button = self._button("pencil", f"Edit {row.title}")
        self.edit_button.clicked.connect(self.editRequested)
        self.delete_button = self._button("x", f"Delete {row.title}")
        self.delete_button.clicked.connect(self.deleteRequested)
        self.delete_button.setEnabled(row.removable)
        self.buttons = self._plain()
        buttons = QHBoxLayout(self.buttons)
        buttons.setContentsMargins(0, 0, 0, 0)
        buttons.setSpacing(2)
        buttons.addWidget(self.edit_button)
        buttons.addWidget(self.delete_button)
        self.buttons.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

        self._grid = QGridLayout(self)
        self._grid.setHorizontalSpacing(14)
        self._grid.setVerticalSpacing(1)
        self.set_compact(False)
        self.refresh_icons()
        self.set_result(None, wording.FieldScale(0.0, "°"), None)

    def _plain(self) -> QWidget:
        widget = QWidget(self)
        widget.setObjectName("RequirementsPlain")
        return widget

    def _label(self, name: str, text: str = "") -> QLabel:
        label = QLabel(text, self)
        label.setObjectName(name)
        label.setTextFormat(Qt.TextFormat.PlainText)
        return label

    def _button(self, glyph: str, name: str) -> QToolButton:
        button = QToolButton(self)
        button.setObjectName("RequirementButton")
        button.setProperty("glyph", glyph)
        button.setAccessibleName(name)
        button.setToolTip(name)
        button.setIconSize(QSize(14, 14))
        button.setFixedSize(26, 26)
        button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        set_variant(button, "ghost")
        return button

    def refresh_icons(self) -> None:
        """Draw the button icons in the colors of the current theme."""
        for button in (self.edit_button, self.delete_button):
            button.setIcon(icon(button.property("glyph")))

    # -- layout ------------------------------------------------------------

    def set_compact(self, compact: bool) -> None:
        """Stack the parts of the row for a narrow panel.

        Args:
            compact: True for a panel that has no room for three columns.
        """
        if compact == self._compact:
            return
        self._compact = compact
        grid = self._grid
        while grid.count():
            grid.takeAt(0)
        right = Qt.AlignmentFlag.AlignRight
        middle = Qt.AlignmentFlag.AlignVCenter
        grid.addWidget(self.mark, 0, 0, 1 if compact else 2, 1, middle)
        grid.addWidget(self.title, 0, 1)
        grid.addWidget(self.limits, 1, 1)
        grid.addWidget(self.value, 0, 2, right | middle)
        if compact:
            grid.setContentsMargins(12, 8, 6, 8)
            grid.addWidget(self.margin, 1, 2, 1, 2, right | middle)
            grid.addWidget(self.gauge, 2, 1, 1, 3)
            grid.addWidget(self.buttons, 0, 3, middle)
        else:
            grid.setContentsMargins(16, 7, 10, 7)
            grid.addWidget(self.location, 1, 2, right | middle)
            grid.addWidget(self.gauge, 0, 3)
            grid.addWidget(self.margin, 1, 3)
            grid.addWidget(self.buttons, 0, 4, 2, 1, middle)
        side = Qt.AlignmentFlag.AlignLeft if compact else right
        self.message.setAlignment(side | middle)
        # In line with the start of the gauge, which leaves room for its marker.
        self.margin.setIndent(0 if compact else 8)
        grid.setColumnStretch(1, 1)
        grid.setColumnMinimumWidth(2, 0 if compact else _VALUE_WIDTH)
        grid.setColumnMinimumWidth(3, 0 if compact else _GAUGE_WIDTH)
        self.message.setFixedWidth(_VALUE_WIDTH + _GAUGE_WIDTH + 14)
        if compact:
            self.message.setMinimumWidth(0)
            self.message.setMaximumWidth(16_777_215)
        self._show_parts()

    def _show_parts(self) -> None:
        """Hide what is empty or has no room."""
        failed = bool(self.message.text())
        # Only while shown: a hidden item across columns removes their spacing.
        self._grid.removeWidget(self.message)
        if failed:
            cell = (2, 1, 1, 3) if self._compact else (0, 2, 2, 2)
            self._grid.addWidget(self.message, *cell)
        self.message.setVisible(failed)
        for widget in (self.value, self.gauge, self.margin):
            widget.setVisible(not failed)
        self.location.setVisible(not (failed or self._compact))
        self.detail.setVisible(bool(self.detail.text()) and not self._compact)

    # -- content -------------------------------------------------------------

    def set_result(
        self,
        entry: dict[str, Any] | None,
        scale: wording.FieldScale,
        primary: float | None,
    ) -> None:
        """Show a result.

        Args:
            entry: The result of this row, or None if there is none yet.
            scale: Turns normalized fields into units of the lens.
            primary: Primary wavelength of the lens in µm, if known.
        """
        status = "" if entry is None else entry["status"]
        self._status = status
        value = margin = location = message = ""
        if entry is None:
            value = "–"
        elif status == "error":
            message = wording.error_text(entry, scale)
        else:
            unit = wording.unit_symbol(entry["unit"])
            value = wording.quantity(entry["value"], unit)
            margin = wording.margin_text(entry)
            location = wording.location_text(entry, scale)
        self.value.setText(value)
        self.margin.setText(margin)
        self.location.setText(location)
        self.message.setText(message)
        self.detail.setText(self.row.detail(primary))
        self.gauge.set_result(entry)
        self.margin.setProperty("status", status)
        self._show_parts()
        parts = [value, location, margin, message]
        spoken = ", ".join(part for part in parts if part and part != "–")
        word = _WORDS[status]
        if status and self.property("stale"):
            word = f"Out of date: {word.lower()}"
        name = f"{self.row.title}, {self.row.limit}. {word}"
        self.setAccessibleName(f"{name}: {spoken}" if spoken else name)
        self.setToolTip(f"Worst value {location}" if location else "")
        self.set_stale(bool(self.property("stale")))

    def set_stale(self, stale: bool) -> None:
        """Dim the result while it is being recalculated."""
        self.setProperty("stale", stale)
        self.gauge.set_stale(stale)
        self.mark.set_status(self._status, stale)
        self._repolish()

    def set_selected(self, selected: bool) -> None:
        """Highlight the row and make it the one that Tab reaches."""
        self.setProperty("selected", selected)
        policy = Qt.FocusPolicy
        self.setFocusPolicy(policy.StrongFocus if selected else policy.ClickFocus)
        self._repolish()

    def _repolish(self) -> None:
        for widget in (self, *self.findChildren(QLabel)):
            widget.style().unpolish(widget)
            widget.style().polish(widget)

    # -- input -----------------------------------------------------------------

    def focusInEvent(self, event: Any) -> None:
        """Select the row that gets the focus."""
        super().focusInEvent(event)
        self.selected.emit()

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        """Edit the row."""
        self.editRequested.emit()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        """Move, edit or delete with the keyboard."""
        key = event.key()
        if key in _STEPS:
            self.moveRequested.emit(_STEPS[key])
        elif key in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_F2):
            self.editRequested.emit()
        elif key == Qt.Key.Key_Delete:
            self.deleteRequested.emit()
        else:
            super().keyPressEvent(event)
