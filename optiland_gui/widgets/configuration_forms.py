"""Small popups of the configurations: bounds, weights, new rows and zoom setup."""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import QPoint, QRect, Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from optiland_gui.configurations.model import Freedom
from optiland_gui.configurations.zoom import air_gaps, set_up_zoom
from optiland_gui.utils.variants import set_variant

from .link_popover import LinkPopover
from .spec_form import FieldError, FormField, SpecForm

if TYPE_CHECKING:
    from collections.abc import Iterable

    from optiland_gui.configurations.parameters import ConfigurableParameter
    from optiland_gui.configurations.zoom import Gap
    from optiland_gui.optiland_connector import OptilandConnector

_PICKER_SIZE = (320, 380)
#: More positions than this make a table that nobody can read.
_MAX_POSITIONS = 50
_GAP_LIST_HEIGHT = 140


class BoundsForm(SpecForm):
    """Edits the bounds of free cells; an empty field is no bound.

    Args:
        title: What the bounds belong to.
        freedom: The present bounds.
        unit: Unit of the value.
    """

    def __init__(self, title: str, freedom: Freedom, unit: str) -> None:
        super().__init__(title, "Set bounds")
        self.setProperty("helpKey", "configurations.bounds")
        self._add_edit("low", "Minimum", unit, freedom.min_val)
        self._add_edit("high", "Maximum", unit, freedom.max_val)
        self.set_compact(True)

    def build(self) -> Freedom:
        """Return the bounds.

        Raises:
            FieldError: If a field cannot be used.
        """
        low, high = (
            self._number(name) if self.edits[name].text().strip() else None
            for name in ("low", "high")
        )
        if low is not None and high is not None and low >= high:
            raise FieldError("high", "Enter more than the minimum.")
        return Freedom(low, high)


class WeightForm(SpecForm):
    """Edits the weight of a configuration or of one of its goals.

    Args:
        title: What the weight belongs to.
        weight: The present weight.
    """

    def __init__(self, title: str, weight: float) -> None:
        super().__init__(title, "Set weight")
        self.setProperty("helpKey", "configurations.weight")
        self._add_edit("weight", "Weight", "", weight)
        self.set_compact(True)

    def build(self) -> float:
        """Return the weight.

        Raises:
            FieldError: If it is not a number from 0 up.
        """
        value = self._number("weight")
        if value < 0:
            raise FieldError("weight", "Enter 0 or more.")
        return value


class ZoomForm(SpecForm):
    """Asks for the number of zoom positions and the gaps that move.

    Args:
        gaps: The air gaps of the lens. A blocked one cannot be chosen.
    """

    def __init__(self, gaps: Iterable[Gap]) -> None:
        super().__init__("Set up zoom", "Set up")
        self.setProperty("helpKey", "configurations.zoom")
        self._add_edit("positions", "Positions", "", 3)
        self.gaps = QListWidget()
        self.gaps.setMaximumHeight(_GAP_LIST_HEIGHT)
        for gap in gaps:
            where = "Object distance" if gap.surface == 0 else f"Surface {gap.surface}"
            item = QListWidgetItem(f"{where}: {gap.value:.6g}", self.gaps)
            item.setData(Qt.ItemDataRole.UserRole, gap.surface)
            item.setCheckState(Qt.CheckState.Unchecked)
            item.setToolTip(gap.reason)
            if gap.reason:
                item.setFlags(Qt.ItemFlag.NoItemFlags)
        self._fields["gaps"] = FormField("Gaps that move", self.gaps, "", self)
        self.set_compact(True)

    def _place(self) -> None:
        super()._place()
        # The list needs the whole width.
        field = self._fields["gaps"]
        self._grid.removeWidget(field)
        self._grid.addWidget(field, 1, 0, 1, 2)

    def build(self) -> tuple[int, list[int]]:
        """Return the number of positions and the surfaces of the chosen gaps.

        Raises:
            FieldError: If a field cannot be used.
        """
        positions = self._number("positions")
        if not (positions.is_integer() and 2 <= positions <= _MAX_POSITIONS):
            raise FieldError(
                "positions", f"Enter a whole number from 2 to {_MAX_POSITIONS}."
            )
        items = (self.gaps.item(i) for i in range(self.gaps.count()))
        surfaces = [
            item.data(Qt.ItemDataRole.UserRole)
            for item in items
            if item.checkState() == Qt.CheckState.Checked
        ]
        if not surfaces:
            raise FieldError("gaps", "Check at least one gap that moves.")
        return int(positions), surfaces


def open_form(form: SpecForm, parent: QWidget, where: QRect) -> LinkPopover:
    """Show a form beside a cell; it closes when the input is accepted.

    Args:
        form: The form.
        parent: The widget that shows the cell.
        where: The cell in global coordinates.
    """
    popover = LinkPopover(form, parent)
    form.cancelled.connect(popover.close)
    form.submitted.connect(lambda _value: popover.close())
    popover.open_at(where)
    return popover


class ZoomButton(QPushButton):
    """Opens the zoom form beside itself and sets up the zoom.

    Args:
        connector: The connector of the application.
    """

    def __init__(self, connector: OptilandConnector) -> None:
        super().__init__("Set up zoom…")
        self.setProperty("helpKey", "configurations.zoom")
        self._connector = connector
        set_variant(self, "secondary")
        self.clicked.connect(self._open)
        connector.configurations.blockerChanged.connect(self._follow_blocker)
        self._follow_blocker()

    def _follow_blocker(self) -> None:
        reason = self._connector.configurations.blocker
        self.setEnabled(not reason)
        self.setToolTip(reason)

    def _open(self) -> None:
        connector = self._connector
        service, optic = connector.configurations, connector.get_optic()
        token = connector.document_state.edit_token
        form = ZoomForm(air_gaps(optic))

        def submit(answer: tuple[int, list[int]]) -> None:
            if connector.document_state.edit_token != token:  # the gaps may differ
                service.refuse("Zoom not set up", "The lens has changed.")
                return
            set_up_zoom(service, optic, connector.optimization_service, *answer)

        form.submitted.connect(submit)
        open_form(form, self, QRect(self.mapToGlobal(QPoint()), self.size()))


class ParameterPicker(QFrame):
    """Searchable list of the values that can differ per configuration.

    Args:
        entries: Each parameter with the reason why it cannot be a row, or
            ``""``. A blocked one is listed, but cannot be chosen.
        parent: Parent widget.

    Signals:
        picked: The key of the chosen parameter.
    """

    picked = Signal(object)

    def __init__(
        self,
        entries: Iterable[tuple[ConfigurableParameter, str]],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent, Qt.WindowType.Popup)
        self.setObjectName("LinkPopover")
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search, such as “thickness 5”")
        self.search.setAccessibleName("Search parameters")
        self.search.setClearButtonEnabled(True)
        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setRootIsDecorated(False)
        self.tree.setIndentation(12)
        self.tree.setUniformRowHeights(True)
        self.tree.setAccessibleName("Parameters")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)
        layout.addWidget(self.search)
        layout.addWidget(self.tree, 1)
        self.resize(*_PICKER_SIZE)
        self._fill(entries)
        self.search.textChanged.connect(self._filter)
        self.search.returnPressed.connect(self._pick_current)
        self.tree.itemActivated.connect(self._pick)
        self.tree.itemClicked.connect(self._pick)

    def _fill(self, entries: Iterable[tuple[ConfigurableParameter, str]]) -> None:
        groups: dict[int | None, QTreeWidgetItem] = {}
        for parameter, reason in entries:
            surface = parameter.key.surface
            if surface not in groups:
                title = "System" if surface is None else f"Surface {surface}"
                group = groups[surface] = QTreeWidgetItem(self.tree, [title])
                group.setFlags(Qt.ItemFlag.ItemIsEnabled)
                font = group.font(0)
                font.setBold(True)
                group.setFont(0, font)
            text = f"{parameter.label} · {reason}" if reason else parameter.label
            item = QTreeWidgetItem(groups[surface], [text])
            item.setToolTip(0, reason)
            item.setData(0, Qt.ItemDataRole.UserRole, parameter.key)
            item.setDisabled(bool(reason))
        self.tree.expandAll()

    def _filter(self, text: str) -> None:
        """Show the entries that have every typed word."""
        words = text.lower().split()
        first = None
        for g in range(self.tree.topLevelItemCount()):
            group = self.tree.topLevelItem(g)
            shown = 0
            for i in range(group.childCount()):
                item = group.child(i)
                known = f"{group.text(0)} {item.text(0)}".lower()
                hit = all(word in known for word in words)
                item.setHidden(not hit)
                shown += hit
                if hit and first is None and not item.isDisabled():
                    first = item
            group.setHidden(not shown)
        self.tree.setCurrentItem(first)

    def _pick_current(self) -> None:
        item = self.tree.currentItem()
        if item is not None and not item.isHidden():
            self._pick(item)

    def _pick(self, item: QTreeWidgetItem, _column: int = 0) -> None:
        key = item.data(0, Qt.ItemDataRole.UserRole)
        if key is not None and not item.isDisabled():
            self.close()
            self.picked.emit(key)

    def open_at(self, corner: QPoint) -> None:
        """Show the list with its top left corner at a global position."""
        area = self.screen().availableGeometry()
        x = max(area.left(), min(corner.x(), area.right() - self.width()))
        y = max(area.top(), min(corner.y(), area.bottom() - self.height()))
        self.move(x, y)
        self.show()
        self.search.setFocus()
