"""The Requirements panel: what the lens must achieve, and whether it does."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from optiland.design import LensSpec
from optiland_gui.services import requirements_model as model
from optiland_gui.services import requirements_text as wording
from optiland_gui.utils.variants import set_variant
from optiland_gui.widgets.requirement_form import (
    GoalForm,
    RequirementForm,
    SpecForm,
    StartForm,
)
from optiland_gui.widgets.requirement_row import RequirementRow
from optiland_gui.widgets.requirements_header import (
    ContentScrollArea,
    RequirementsHeader,
    StartPage,
    plain_widget,
    text_label,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from PySide6.QtGui import QResizeEvent

    from optiland_gui.services.requirements_service import RequirementsService

#: Below this width the rows and forms stack their parts.
_COMPACT_BELOW = 720
#: Wider rows would put the value too far from its name to read across.
_CONTENT_WIDTH = 1080
_FILES = "Requirements (*.json);;All files (*)"
_SINGLE_PRECISION = (
    "Calculated in single precision. Wavefront error, MTF and distortion can be "
    "wrong for a lens with long paths. Choose double precision in Settings for a "
    "result you can rely on."
)


class RequirementsPanel(QWidget):
    """Lists the limits of the lens spec with their values and margins.

    The panel shows what :class:`RequirementsService` holds and calls it for
    every edit. It never evaluates anything itself.
    """

    def __init__(
        self, service: RequirementsService, parent: QWidget | None = None
    ) -> None:
        """Build the panel and show the current spec.

        Args:
            service: Owner of the spec and its report.
            parent: Optional parent widget.
        """
        super().__init__(parent)
        self._service = service
        self.rows: list[RequirementRow] = []
        self.form: SpecForm | None = None
        self.current_key: str | None = None
        self._edited_key: str | None = None
        self._compact = False
        self._file_error = ""
        self.setObjectName("RequirementsPanel")
        self.setProperty("helpKey", "requirements.panel")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)

        content = plain_widget()
        content.setMaximumWidth(_CONTENT_WIDTH)
        column = QVBoxLayout(content)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(10)
        self.header = RequirementsHeader()
        self.header.addRequested.connect(self.add_row)
        self.header.openRequested.connect(self.open_file)
        self.header.saveRequested.connect(self.save_file)
        self.header.clearRequested.connect(self.clear)
        column.addWidget(self.header)
        column.addWidget(self._build_notice())
        # Not a stack: a stack is as wide as its widest page, even if hidden.
        self.start_page = StartPage()
        self.start_page.startRequested.connect(self.start_from_lens)
        self.start_page.openRequested.connect(self.open_file)
        column.addWidget(self.start_page, 1000)
        column.addWidget(self._build_list())
        self.note_label = text_label("RequirementsNote", wrap=True)
        column.addWidget(self.note_label)
        column.addStretch(1)
        outer = QHBoxLayout(self)
        outer.setContentsMargins(12, 12, 12, 10)
        outer.addStretch(1)
        outer.addWidget(content, 1000)
        outer.addStretch(1)

        service.specChanged.connect(self._rebuild)
        service.reportChanged.connect(self._show_results)
        service.stateChanged.connect(self._show_results)
        self.set_theme()
        self._rebuild()

    # -- building -----------------------------------------------------------

    def _build_notice(self) -> QWidget:
        self.notice = QFrame()
        self.notice.setObjectName("RequirementsNotice")
        self.notice_label = text_label("RequirementsNoticeText", wrap=True)
        self.retry_button = QPushButton("Try again")
        self.retry_button.clicked.connect(self._service.refresh)
        set_variant(self.retry_button, "secondary")
        layout = QHBoxLayout(self.notice)
        layout.setContentsMargins(12, 8, 8, 8)
        layout.addWidget(self.notice_label, 1)
        layout.addWidget(self.retry_button)
        return self.notice

    def _build_list(self) -> QWidget:
        self._card = QFrame()
        self._card.setObjectName("RequirementsCard")
        self._list = QVBoxLayout(self._card)
        self._list.setContentsMargins(1, 1, 1, 1)
        self._list.setSpacing(0)
        body = plain_widget()
        layout = QVBoxLayout(body)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._card)
        layout.addStretch(1)
        self._scroll = ContentScrollArea()
        self._scroll.setObjectName("RequirementsScroll")
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._scroll.setWidget(body)
        self._scroll.verticalScrollBar().rangeChanged.connect(self._reveal_form)
        return self._scroll

    def set_theme(self, _theme: str = "") -> None:
        """Draw the icons in the colors of the current theme."""
        self.header.refresh_icons()
        for row in self.rows:
            row.refresh_icons()
        self.update()

    # -- showing ---------------------------------------------------------------

    def _rebuild(self) -> None:
        """Show the rows of a new spec, keeping the selection where it was."""
        self.close_form()
        had_focus = any(row.hasFocus() for row in self.rows)
        for row in self.rows:
            self._list.removeWidget(row)
            row.hide()
            row.deleteLater()
        spec = self._service.spec
        self.rows = []
        for index, spec_row in enumerate([] if spec is None else model.spec_rows(spec)):
            row = RequirementRow(spec_row, self._card)
            row.setProperty("first", index == 0)
            row.set_compact(self._compact)
            row.selected.connect(self._select_from(spec_row.key))
            row.moveRequested.connect(self._move)
            row.editRequested.connect(self._call(self.edit_row, spec_row.key))
            row.deleteRequested.connect(self._call(self.delete_row, spec_row.key))
            self._list.addWidget(row)
            row.show()
            self.rows.append(row)
        self.start_page.setVisible(spec is None)
        self._scroll.setVisible(spec is not None)
        self.header.setVisible(spec is not None)
        if self.rows:
            keys = [row.row.key for row in self.rows]
            key = self.current_key if self.current_key in keys else keys[-1]
            self.select_row(key, focus=had_focus)
        self._show_results()

    @staticmethod
    def _call(action: Callable[[str], None], key: str) -> Callable[[], None]:
        return lambda: action(key)

    def _select_from(self, key: str) -> Callable[[], None]:
        return lambda: self.select_row(key, focus=False)

    def _show_results(self, *_: object) -> None:
        """Show the report, the state of the calculation and any problem."""
        service = self._service
        report = service.report
        stale = service.state != "ready"
        scale = wording.FieldScale.of(report)
        primary = None if report is None else report["primary_wavelength"]
        for row in self.rows:
            row.setProperty("stale", stale)
            row.set_result(model.find_result(report, row.row), scale, primary)
        self._show_verdict(report)
        if service.goals is None and isinstance(self.form, StartForm):
            self.close_form()  # it was filled in for another lens
        self.start_page.set_goals(service.goals)
        failed = service.state == "failed"
        problem = wording.plain(service.error) if failed else self._file_error
        self.notice_label.setText(problem)
        self.retry_button.setVisible(failed)
        self.notice.setVisible(bool(problem))
        note = ""
        if report is not None and self.rows:
            note = wording.conditions_text(report, scale)
            if report["precision"] < 64:
                note = f"{note}\n{_SINGLE_PRECISION}"
        self.note_label.setText(note)
        self.note_label.setVisible(bool(note))

    def _show_verdict(self, report: dict[str, Any] | None) -> None:
        rows = [row.row for row in self.rows]
        complete = all(model.find_result(report, row) is not None for row in rows)
        if rows and self._service.state == "failed":
            verdict = model.Verdict("", "The lens could not be checked")
        elif rows and complete:
            verdict = model.verdict(report, rows)
        else:
            verdict = model.Verdict("", "Requirements")
        self.header.show_verdict(verdict, self._service.state)

    # -- selection ---------------------------------------------------------------

    def select_row(self, key: str, focus: bool = True) -> None:
        """Make a row the current one.

        Args:
            key: Key of the row.
            focus: Whether to move the keyboard focus to it.
        """
        self.current_key = key
        for row in self.rows:
            row.set_selected(row.row.key == key)
            if row.row.key == key:
                if focus:
                    row.setFocus(Qt.FocusReason.OtherFocusReason)
                self._scroll.ensureWidgetVisible(row, 0, 8)

    def _move(self, step: int) -> None:
        keys = [row.row.key for row in self.rows]
        index = keys.index(self.current_key) + step
        self.select_row(keys[max(0, min(len(keys) - 1, index))])

    # -- editing -------------------------------------------------------------------

    def start_from_lens(self) -> None:
        """Start a spec from the goals of the lens, asking for missing ones."""
        goals = self._service.goals or {}
        if all(goals.get(key) is not None for key in model.GOALS):
            self._apply(LensSpec(**goals), "Start requirements")
            return
        self._open_form(StartForm(goals), self.start_page.column, 1)
        self.start_page.card.hide()

    def add_row(self) -> None:
        """Open the form for a new requirement below the rows."""
        spec = self._service.spec
        if spec is not None:
            self._open_form(RequirementForm(spec), self._list, self._list.count())

    def edit_row(self, key: str) -> None:
        """Open a form in the place of a row.

        Args:
            key: Key of the row.
        """
        row = next(row for row in self.rows if row.row.key == key)
        make = RequirementForm if row.row.removable else GoalForm
        self.select_row(key, focus=False)
        self._open_form(
            make(self._service.spec, row.row), self._list, self._list.indexOf(row)
        )
        self._edited_key = key
        row.hide()

    def delete_row(self, key: str) -> None:
        """Remove a requirement; the goals stay.

        Args:
            key: Key of the row.
        """
        place = [row.row.key for row in self.rows].index(key)
        if not self.rows[place].row.removable:
            return
        # Positions shift, so the neighbour is found again by its place.
        self._apply(model.remove_row(self._service.spec, key), "Delete requirement")
        self.select_row(self.rows[min(place, len(self.rows) - 1)].row.key)

    def clear(self) -> None:
        """Remove all requirements; undo brings them back."""
        self._apply(None, "Remove all requirements")

    def _apply(self, spec: LensSpec | None, label: str) -> None:
        self._file_error = ""
        self._service.edit(spec, label)

    def _open_form(self, form: SpecForm, layout: QVBoxLayout, index: int) -> None:
        self.close_form()
        self.form = form
        form.set_compact(self._compact)
        form.submitted.connect(self._accept)
        form.cancelled.connect(self._cancel)
        layout.insertWidget(index, form)
        form.show()
        form.start()
        self.header.add_button.setEnabled(False)
        self._reveal_form()

    def _reveal_form(self, *_: int) -> None:
        """Scroll to the form when it opens or grows by an error message."""
        if self.form is not None and self._scroll.isAncestorOf(self.form):
            self._scroll.ensureWidgetVisible(self.form, 0, 8)

    def close_form(self) -> None:
        """Close the open form without using its input."""
        form, self.form = self.form, None
        if form is None:
            return
        form.hide()
        form.setParent(None)
        form.deleteLater()
        self._edited_key = None
        self.start_page.card.show()
        for row in self.rows:
            row.show()
        self.header.add_button.setEnabled(True)

    def _cancel(self) -> None:
        self.close_form()
        if self.current_key is not None and self.rows:
            self.select_row(self.current_key)

    def _accept(self, spec: LensSpec) -> None:
        before = [row.row.requirement for row in self.rows]
        label = "Edit requirement" if self._edited_key else "Add requirement"
        self._apply(spec, label)
        self.close_form()
        changed = [r.row.key for r in self.rows if r.row.requirement not in before]
        self.select_row(changed[0] if before and changed else self.current_key)

    # -- files -----------------------------------------------------------------------

    def open_file(self) -> None:
        """Ask for a JSON file and use its requirements."""
        path, _ = QFileDialog.getOpenFileName(self, "Open requirements", "", _FILES)
        if not path:
            return
        self._file_error = ""
        try:
            self._service.open_file(path)
        except OSError as error:
            self._file_error = f"The file could not be opened: {error.strerror}."
        except (ValueError, TypeError, KeyError):
            self._file_error = (
                "The file does not contain requirements that this version can read."
            )
        self._show_results()

    def save_file(self) -> None:
        """Ask for a file name and save the requirements as JSON."""
        path, _ = QFileDialog.getSaveFileName(
            self, "Save requirements", "requirements.json", _FILES
        )
        if not path:
            return
        self._file_error = ""
        try:
            self._service.save_file(path)
        except OSError as error:
            self._file_error = f"The file could not be saved: {error.strerror}."
        self._show_results()

    # -- events -----------------------------------------------------------------------

    def resizeEvent(self, event: QResizeEvent) -> None:
        """Stack the parts of the rows if there is no room side by side."""
        super().resizeEvent(event)
        compact = self.width() < _COMPACT_BELOW
        if compact == self._compact:
            return
        self._compact = compact
        self.header.set_compact(compact)
        for row in self.rows:
            row.set_compact(compact)
        if self.form is not None:
            self.form.set_compact(compact)
