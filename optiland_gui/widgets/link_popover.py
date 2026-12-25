"""Popover that creates, edits and removes the link of a lens table cell."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from PySide6.QtCore import QPoint, QRect, Qt, QTimer
from PySide6.QtWidgets import (
    QCheckBox,
    QFrame,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from optiland_gui.services.link_solver import measure
from optiland_gui.services.surface_links import (
    SOLVE_KINDS,
    FollowSpec,
    LinkError,
    SolveSpec,
    format_number,
    linkable_sources,
    read_value,
)
from optiland_gui.utils.variants import set_variant

from .spec_form import FieldError, SpecForm

if TYPE_CHECKING:
    from collections.abc import Callable

    from optiland_gui.services.link_service import LinkService
    from optiland_gui.services.surface_links import Link

_PREVIEW_DELAY_MS = 120
_UNITS = {"radius": "mm", "thickness": "mm", "conic": ""}
_WIDTH = 352


def value_text(value: float, parameter: str) -> str:
    """Return a cell value with its unit, for the preview."""
    if math.isinf(value):
        return "flat" if parameter == "radius" else "infinite"
    return f"{format_number(value)} {_UNITS[parameter]}".strip()


class LinkForm(SpecForm):
    """Base of the link forms: a live preview, errors in place, and removal.

    Args:
        service: Tries and applies the link.
        row: Surface of the cell.
        parameter: Parameter of the cell.
        editing: Whether the cell already has this link.
    """

    def __init__(
        self, service: LinkService, row: int, parameter: str, *, editing: bool
    ) -> None:
        self._replaces = service.variable_index(row, parameter) is not None
        save = "Replace variable" if self._replaces else "Save" if editing else "Link"
        super().__init__(f"Surface {row} {parameter}", save)
        self.setProperty("helpKey", "lde.link")
        self.service = service
        self.row = row
        self.parameter = parameter
        self._editing = editing
        self.preview_label = QLabel()
        self.preview_label.setObjectName("LinkPreview")
        self.preview_label.setWordWrap(True)
        self.note = QLabel(
            "This value is free for optimization. A link takes its place, so the "
            "optimizer no longer varies it."
        )
        self.note.setObjectName("LinkNote")
        self.note.setWordWrap(True)
        self.remove_button = QPushButton("Remove link")
        set_variant(self.remove_button, "ghost")
        self.remove_button.clicked.connect(self._remove)
        layout = self.layout()
        layout.insertWidget(2, self.preview_label)
        layout.insertWidget(3, self.note)
        layout.itemAt(layout.count() - 1).layout().insertWidget(0, self.remove_button)
        # Only now: a widget without a parent would open as a window of its own.
        self.note.setVisible(self._replaces)
        self.remove_button.setVisible(editing)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(_PREVIEW_DELAY_MS)
        self._timer.timeout.connect(self.update_preview)
        self.submitted.connect(self._apply)

    def _finish(self) -> None:
        """Lay out the fields of the subclass and show the first preview."""
        for edit in self.edits.values():
            edit.textEdited.connect(self._timer.start)
        self.set_compact(True)
        self.update_preview()

    def update_preview(self) -> None:
        """Try the input on a copy of the lens and show the result or the reason."""
        self._timer.stop()
        for field in self._fields.values():
            field.set_error("")
        try:
            preview = self.service.preview(self.build())
        except FieldError as error:
            self._refuse(str(error), error.field)
        except LinkError as error:
            self._refuse(str(error), error.field)
        else:
            before = value_text(preview.before, self.parameter)
            after = value_text(preview.after, self.parameter)
            text = f"{before}  \u2192  {after}" if before != after else f"Stays {after}"
            self._show_preview(text, "ok", preview.warning)
        self.save_button.setEnabled(self.preview_label.property("status") == "ok")

    def _refuse(self, message: str, field: str | None) -> None:
        """Show why the input does not work, next to its field if it has one."""
        if field in self._fields:
            self._fields[field].set_error(message)
            self._show_preview("No result yet", "none")
        else:
            self._show_preview(message, "error")

    def _show_preview(self, text: str, status: str, warning: str = "") -> None:
        self.preview_label.setText(f"{text}\n{warning}" if warning else text)
        self.preview_label.setProperty("status", status)
        self.preview_label.style().unpolish(self.preview_label)
        self.preview_label.style().polish(self.preview_label)
        window = self.window()
        if isinstance(window, LinkPopover):
            window.fit()

    def submit(self) -> None:
        """Apply the link, unless the preview shows that it does not work."""
        self.update_preview()
        if self.save_button.isEnabled():
            super().submit()

    def _apply(self, spec: FollowSpec | SolveSpec) -> None:
        try:
            self.service.apply(spec, replace=self._editing or self._replaces)
        except LinkError as error:
            self._refuse(str(error), error.field)
            self.save_button.setEnabled(False)
        else:
            self.cancelled.emit()

    def _remove(self) -> None:
        self.service.remove(self.row, self.parameter)
        self.cancelled.emit()


class FollowForm(LinkForm):
    """Form for a cell that follows another surface.

    Args:
        service: Tries and applies the link.
        row: Surface of the cell.
        parameter: Parameter of the cell.
        spec: The present link, or None for a new one.
    """

    def __init__(
        self,
        service: LinkService,
        row: int,
        parameter: str,
        spec: FollowSpec | None = None,
    ) -> None:
        super().__init__(service, row, parameter, editing=spec is not None)
        optic = service.optic

        def label(surface: int) -> str:
            value = format_number(read_value(optic, surface, parameter))
            return f"Surface {surface} \u00b7 {value}"

        sources = linkable_sources(optic, row, parameter)
        self.source_box = self._add_box(
            "source",
            "Follow",
            [(label(i), i) for i in sources],
        )
        before = [i for i in sources if i < row]
        self.source_box.setCurrentIndex(
            self.source_box.findData(
                spec.source if spec else before[-1] if before else sources[0]
            )
        )
        self._add_edit("scale", "Scale", "\u00d7", spec.scale if spec else 1.0)
        self._add_edit(
            "offset", "Offset", _UNITS[parameter], spec.offset if spec else 0.0
        )
        self.opposite_box = QCheckBox("Opposite sign")
        self.opposite_box.setToolTip(
            "Scale \u22121: the mirror image of the other radius"
        )
        self._finish()
        if parameter == "radius":
            self._grid.addWidget(self.opposite_box, 1, 1, Qt.AlignmentFlag.AlignBottom)
        else:
            self.opposite_box.setParent(self)
            self.opposite_box.hide()
        self._sync_opposite()
        self.source_box.currentIndexChanged.connect(self.update_preview)
        self.edits["scale"].textChanged.connect(self._sync_opposite)
        self.opposite_box.clicked.connect(self._flip)

    def _scale(self) -> float | None:
        try:
            return self._number("scale")
        except FieldError:
            return None

    def _sync_opposite(self) -> None:
        self.opposite_box.setChecked((self._scale() or 0) < 0)

    def _flip(self, opposite: bool) -> None:
        scale = abs(self._scale() or 1.0)
        self.edits["scale"].setText(f"{-scale if opposite else scale:.10g}")
        self.update_preview()

    def build(self) -> FollowSpec:
        """Return the link with the input.

        Raises:
            FieldError: If a number cannot be read.
        """
        return FollowSpec(
            self.row,
            self.parameter,
            self.source_box.currentData(),
            self._number("scale"),
            self._number("offset"),
        )


class SolveForm(LinkForm):
    """Form for a cell that is computed by a paraxial solve.

    Args:
        service: Tries and applies the link.
        row: Surface of the cell.
        kind: Key of the solve to start with.
        spec: The present link, or None for a new one.
    """

    def __init__(
        self,
        service: LinkService,
        row: int,
        kind: str,
        spec: SolveSpec | None = None,
    ) -> None:
        parameter = SOLVE_KINDS[kind].parameter
        super().__init__(service, row, parameter, editing=spec is not None)
        self._typed = spec is not None
        self.kind_box = self._add_box(
            "kind",
            "Solve for",
            [
                (k.label, k.key)
                for k in SOLVE_KINDS.values()
                if k.parameter == parameter
            ],
        )
        self.kind_box.setCurrentIndex(self.kind_box.findData(kind))
        target = spec.target if spec else self._start_value(kind)
        edit = self._add_edit("target", "", "", target)
        edit.textEdited.connect(self._on_typed)
        self._name_target()
        self._finish()
        self.kind_box.currentIndexChanged.connect(self._on_kind_changed)

    def _on_typed(self) -> None:
        self._typed = True

    def _start_value(self, kind: str) -> float:
        """Return a value to start from: focus at the image, else the present one."""
        optic = self.service.optic
        if kind == "marginal_ray_height" and self.row == len(optic.surfaces) - 2:
            return 0.0
        try:
            value = measure(optic, SolveSpec(self.row, kind))
        except LinkError:  # The preview explains what is wrong.
            return 0.0
        # Rounding also turns the numerical noise of a ray at the axis into 0.
        return float(f"{round(value, 9) + 0.0:.6g}") if math.isfinite(value) else 0.0

    def _name_target(self) -> None:
        solve = SOLVE_KINDS[self.kind_box.currentData()]
        caption = f"{solve.target.capitalize()} {solve.place(self.row)}"
        field = self._fields["target"]
        field.caption.setText(caption)
        field.control.setAccessibleName(caption)
        field.unit.setText(solve.unit)

    def _on_kind_changed(self) -> None:
        self._name_target()
        if not self._typed:
            value = self._start_value(self.kind_box.currentData())
            self.edits["target"].setText(f"{value:.10g}")
        self.update_preview()

    def build(self) -> SolveSpec:
        """Return the link with the input.

        Raises:
            FieldError: If the target cannot be read.
        """
        return SolveSpec(self.row, self.kind_box.currentData(), self._number("target"))


class LinkInfo(QFrame):
    """Shows a link that the table cannot edit, with the choice to remove it.

    Args:
        link: The link.
        remove: Removes it.
        close: Closes the popover.
    """

    def __init__(
        self, link: Link, remove: Callable[[], None], close: Callable[[], None]
    ) -> None:
        super().__init__()
        self.setObjectName("RequirementForm")
        self.setProperty("helpKey", "lde.link")
        title = QLabel(f"Surface {link.row} {link.parameter}")
        title.setObjectName("RequirementTitle")
        text = QLabel(
            f"{link.description}.\n\nThis kind of link came with the lens. It stays "
            "active, but it cannot be edited here."
        )
        text.setObjectName("LinkNote")
        text.setWordWrap(True)
        self.remove_button = QPushButton("Remove link")
        set_variant(self.remove_button, "ghost")
        self.remove_button.clicked.connect(lambda: (remove(), close()))
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)
        layout.addWidget(title)
        layout.addWidget(text)
        layout.addWidget(self.remove_button, 0, Qt.AlignmentFlag.AlignLeft)


class LinkPopover(QFrame):
    """Popup next to a cell that holds one link form.

    Args:
        content: The form.
        parent: The widget that shows the cell.
    """

    def __init__(self, content: QWidget, parent: QWidget | None = None) -> None:
        super().__init__(parent, Qt.WindowType.Popup)
        self.setObjectName("LinkPopover")
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.content = content
        self._cell = QRect()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(content)
        self.setFixedWidth(_WIDTH)
        if isinstance(content, LinkForm):
            content.cancelled.connect(self.close)

    def fit(self) -> None:
        """Take the height of the form, and stay beside the cell and on screen."""
        self.layout().activate()
        border = self.height() - self.contentsRect().height()
        height = self.layout().heightForWidth(_WIDTH - border)
        self.setFixedHeight(max(height, self.layout().minimumSize().height()) + border)
        screen = self.screen()
        if self._cell.isNull() or screen is None:
            return
        area = screen.availableGeometry()
        below = self._cell.bottomLeft() + QPoint(0, 4)
        if below.y() + self.height() > area.bottom():
            below.setY(self._cell.top() - 4 - self.height())
        below.setX(min(below.x(), area.right() - self.width()))
        self.move(max(below.x(), area.left()), max(below.y(), area.top()))

    def open_at(self, cell: QRect) -> None:
        """Show the popover beside a cell.

        Args:
            cell: The cell in global coordinates.
        """
        self._cell = cell
        self.fit()
        self.show()
        if isinstance(self.content, SpecForm):
            self.content.start()
        # The style sheet applies from here on. It changes the sizes, and those of
        # the input with the focus once more.
        self.fit()


def open_link_editor(
    service: LinkService,
    cell: tuple[int, str],
    parent: QWidget,
    where: QRect,
    kind: str | None = None,
) -> LinkPopover:
    """Open the popover for a cell.

    Args:
        service: Applies the link.
        cell: Surface and parameter.
        parent: The widget that owns the popover.
        where: The cell in global coordinates.
        kind: The solve to create; None follows another surface. An existing link
            decides for itself.
    """
    row, parameter = cell
    link = service.link(row, parameter)
    spec = link.spec if link is not None else None
    if link is not None and spec is None:
        popover = LinkPopover(
            LinkInfo(
                link,
                lambda: service.remove(row, parameter),
                lambda: popover.close(),
            ),
            parent,
        )
    elif isinstance(spec, SolveSpec) or (spec is None and kind is not None):
        form = SolveForm(service, row, spec.kind if spec else kind, spec)
        popover = LinkPopover(form, parent)
    else:
        popover = LinkPopover(FollowForm(service, row, parameter, spec), parent)
    popover.open_at(where)
    return popover
