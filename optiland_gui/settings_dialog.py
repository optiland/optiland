"""Settings dialog, built from the preferences registry.

The dialog shows one page per section (see
:data:`optiland_gui.services.preferences.SECTIONS`) with one row per
registered :class:`~optiland_gui.services.preferences.Pref`. Changes apply
live: every control writes to the preferences service as soon as it changes,
and the service's ``changed`` signal drives the effect. Rows marked
``restart=True`` show "Applies after restart" and raise a banner with a
*Restart now* button once they differ from their value at launch.

Features add rows by calling
:func:`~optiland_gui.services.preferences.register_pref`; a dialog that is
already open picks them up.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from PySide6.QtCore import QEvent, QObject, Qt, Signal, Slot
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from optiland_gui.help.tooltip import active_help_filter
from optiland_gui.services import preferences as prefs
from optiland_gui.utils.variants import set_variant

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

__all__ = ["SettingsDialog"]


class _IgnoreWheelUnlessFocused(QObject):
    """Stop an idle control from changing value while the page scrolls."""

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:  # noqa: N802
        """Swallow wheel events for controls that do not have focus."""
        if event.type() == QEvent.Type.Wheel and not obj.hasFocus():
            event.ignore()
            return True
        return False


class SettingsDialog(QDialog):
    """Modeless settings window.

    Attributes:
        restartRequested: Emitted when the user presses *Restart now*.
    """

    restartRequested = Signal()

    def __init__(
        self,
        service: prefs.Preferences | None = None,
        handlers: Mapping[str, Callable[[], object]] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        """Create the dialog.

        Args:
            service: Preferences service; defaults to the process-wide one.
            handlers: Callbacks for ``SettingsAction`` rows, keyed by action
                id. A row without a handler is disabled.
            parent: Parent window (it supplies the stylesheet).
        """
        super().__init__(parent)
        self.setObjectName("SettingsDialog")
        self.setWindowTitle("Settings")
        self.setMinimumSize(640, 420)
        self.resize(800, 540)
        self._prefs = service or prefs.preferences()
        self._handlers = dict(handlers or {})
        self._controls: dict[str, QWidget] = {}
        self._rows: dict[str, list[QWidget]] = {}
        self._pages: dict[str, QWidget] = {}
        self._wheel_filter = _IgnoreWheelUnlessFocused(self)
        self._build_frame()
        self.rebuild()
        self._prefs.changed.connect(self._on_changed)
        prefs.registry_events().registered.connect(self._on_registered)

    # ------------------------------------------------------------------ frame

    def _build_frame(self) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        self.sections = QListWidget()
        self.sections.setObjectName("SettingsSections")
        self.sections.setFixedWidth(180)
        self.sections.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.sections.setAccessibleName("Settings sections")
        root.addWidget(self.sections)

        right = QVBoxLayout()
        right.setContentsMargins(20, 16, 20, 16)
        right.setSpacing(12)
        root.addLayout(right, 1)

        self.title = QLabel()
        self.title.setObjectName("SettingsSectionTitle")
        right.addWidget(self.title)

        self.stack = QStackedWidget()
        self.stack.setObjectName("SettingsStack")
        self.stack.setStyleSheet(
            "QStackedWidget#SettingsStack { background: transparent; }"
        )
        right.addWidget(self.stack, 1)

        self.banner = QFrame()
        self.banner.setObjectName("SettingsRestartBanner")
        banner_row = QHBoxLayout(self.banner)
        banner_row.setContentsMargins(12, 8, 12, 8)
        banner_row.addWidget(QLabel("Some changes apply after restart."), 1)
        self.restart_button = QPushButton("Restart now")
        set_variant(self.restart_button, "primary")
        self.restart_button.clicked.connect(self.restartRequested)
        banner_row.addWidget(self.restart_button)
        right.addWidget(self.banner)
        self.banner.hide()

        footer = QHBoxLayout()
        footer.addStretch(1)
        self.close_button = QPushButton("Close")
        self.close_button.clicked.connect(self.close)
        footer.addWidget(self.close_button)
        right.addLayout(footer)

        self.sections.currentRowChanged.connect(self._show_section)

    # ------------------------------------------------------------ build / sync

    def rebuild(self) -> None:
        """Rebuild every page from the registry, keeping the current section."""
        keep = self.current_section()
        self.sections.blockSignals(True)
        self.sections.clear()
        while self.stack.count():
            page = self.stack.widget(0)
            self.stack.removeWidget(page)
            page.deleteLater()
        self._controls.clear()
        self._rows.clear()
        self._pages.clear()

        entries: dict[str, list[Any]] = {}
        for pref in prefs.registered_prefs():
            entries.setdefault(pref.section, []).append(pref)
        for action in prefs.registered_actions():
            entries.setdefault(action.section, []).append(action)
        ordered = [s for s in prefs.SECTIONS if s in entries]
        ordered += [s for s in entries if s not in prefs.SECTIONS]

        for section in ordered:
            self.sections.addItem(section)
            self._add_page(section, entries[section])
        self.sections.blockSignals(False)
        row = ordered.index(keep) if keep in ordered else 0
        if ordered:
            self.sections.setCurrentRow(row)
            self._show_section(row)
        self._refresh_all()

    def current_section(self) -> str:
        """Return the name of the visible section, or an empty string."""
        item = self.sections.currentItem()
        return item.text() if item is not None else ""

    def section_names(self) -> list[str]:
        """Return the section names currently listed."""
        return [self.sections.item(i).text() for i in range(self.sections.count())]

    def control(self, key: str) -> QWidget | None:
        """Return the control for preference *key*, if the dialog has one."""
        return self._controls.get(key)

    def _show_section(self, row: int) -> None:
        if 0 <= row < self.stack.count():
            self.stack.setCurrentIndex(row)
            self.title.setText(self.sections.item(row).text())

    def _add_page(self, section: str, entries: list[Any]) -> None:
        content = QWidget()
        content.setObjectName("SettingsPage")
        grid = QGridLayout(content)
        grid.setContentsMargins(0, 0, 12, 0)
        grid.setHorizontalSpacing(20)
        grid.setVerticalSpacing(14)
        grid.setColumnMinimumWidth(0, 170)
        grid.setColumnStretch(1, 1)
        for i, entry in enumerate(entries):
            if isinstance(entry, prefs.Pref):
                self._add_pref_row(grid, i, entry)
            else:
                self._add_action_row(grid, i, entry)
        grid.setRowStretch(len(entries), 1)

        scroll = QScrollArea()
        scroll.setObjectName("SettingsScroll")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidget(content)
        # Inline so the page stays transparent whatever generic widget rules say.
        scroll.setStyleSheet(
            "QScrollArea#SettingsScroll, QWidget#qt_scrollarea_viewport,"
            " QWidget#SettingsPage { background: transparent; border: none; }"
        )
        scroll.viewport().setAutoFillBackground(False)
        content.setAutoFillBackground(False)
        self.stack.addWidget(scroll)
        self._pages[section] = scroll

    @staticmethod
    def _small_label(text: str, name: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName(name)
        label.setWordWrap(True)
        return label

    def _add_pref_row(self, grid: QGridLayout, row: int, pref: prefs.Pref) -> None:
        label = QLabel(pref.label)
        label.setWordWrap(True)
        label.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        control = self._make_control(pref)
        control.setProperty("helpKey", pref.help_key)
        help_filter = active_help_filter()
        if help_filter is not None:
            help_filter.watch(control)
        control.setAccessibleName(pref.label)
        label.setBuddy(control)
        self._controls[pref.key] = control

        cell = QVBoxLayout()
        cell.setSpacing(4)
        cell.addWidget(control, 0, Qt.AlignmentFlag.AlignLeft)
        extras: list[QWidget] = [label, control]
        for text, name in (
            (pref.description, "SettingsDescription"),
            ("Applies after restart" if pref.restart else "", "SettingsRestartTag"),
        ):
            if text:
                note = self._small_label(text, name)
                cell.addWidget(note)
                extras.append(note)
        reason = self._small_label("", "SettingsReason")
        reason.setProperty("reasonFor", pref.key)
        reason.hide()
        cell.addWidget(reason)
        extras.append(reason)
        self._rows[pref.key] = extras

        grid.addWidget(label, row, 0, Qt.AlignmentFlag.AlignTop)
        grid.addLayout(cell, row, 1)

    def _add_action_row(
        self, grid: QGridLayout, row: int, action: prefs.SettingsAction
    ) -> None:
        label = QLabel(action.label)
        label.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        button = QPushButton(action.button_text)
        button.setEnabled(action.id in self._handlers)
        button.clicked.connect(lambda _=False, a=action: self._run_action(a))
        self._controls[f"action:{action.id}"] = button
        cell = QVBoxLayout()
        cell.setSpacing(4)
        cell.addWidget(button, 0, Qt.AlignmentFlag.AlignLeft)
        if action.description:
            cell.addWidget(self._small_label(action.description, "SettingsDescription"))
        grid.addWidget(label, row, 0, Qt.AlignmentFlag.AlignTop)
        grid.addLayout(cell, row, 1)

    def _make_control(self, pref: prefs.Pref) -> QWidget:
        value = self._prefs.get(pref.key)
        if pref.choices:
            combo = QComboBox()
            for choice, text in pref.choices:
                combo.addItem(text, choice)
            combo.setCurrentIndex(max(0, combo.findData(value)))
            combo.currentIndexChanged.connect(
                lambda _i, c=combo, k=pref.key: self._write(k, c.currentData())
            )
            control: QWidget = combo
        elif pref.type is bool:
            box = QCheckBox()
            box.setChecked(bool(value))
            box.toggled.connect(lambda on, k=pref.key: self._write(k, on))
            control = box
        elif pref.type in (int, float):
            spin: QSpinBox | QDoubleSpinBox = (
                QSpinBox() if pref.type is int else QDoubleSpinBox()
            )
            if pref.minimum is not None:
                spin.setMinimum(pref.type(pref.minimum))
            if pref.maximum is not None:
                spin.setMaximum(pref.type(pref.maximum))
            spin.setSuffix(pref.suffix)
            spin.setKeyboardTracking(False)
            spin.setValue(value)
            spin.setMinimumWidth(110)
            spin.valueChanged.connect(lambda v, k=pref.key: self._write(k, v))
            control = spin
        else:
            edit = QLineEdit(str(value))
            edit.setMinimumWidth(220)
            edit.editingFinished.connect(
                lambda e=edit, k=pref.key: self._write(k, e.text())
            )
            control = edit
        control.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        if isinstance(control, QComboBox | QSpinBox | QDoubleSpinBox):
            control.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            control.installEventFilter(self._wheel_filter)
        return control

    # ------------------------------------------------------------ interaction

    def _write(self, key: str, value: Any) -> None:
        try:
            self._prefs.set(key, value)
        except ValueError:
            self._refresh_control(prefs.get_pref(key))

    def _run_action(self, action: prefs.SettingsAction) -> None:
        handler = self._handlers.get(action.id)
        if handler is None:
            return
        if action.confirm:
            answer = QMessageBox.question(
                self,
                action.button_text,
                action.confirm,
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        handler()

    def set_handler(self, action_id: str, handler: Callable[[], object]) -> None:
        """Register or replace the callback of an action row.

        Args:
            action_id: Id of a registered ``SettingsAction``.
            handler: Called when the user presses the row's button.
        """
        self._handlers[action_id] = handler
        button = self._controls.get(f"action:{action_id}")
        if button is not None:
            button.setEnabled(True)

    @Slot(str)
    def _on_registered(self, _name: str) -> None:
        self.rebuild()

    @Slot(str)
    def _on_changed(self, key: str) -> None:
        try:
            pref = prefs.get_pref(key)
        except KeyError:
            return
        self._refresh_control(pref)
        self._refresh_enabled()

    # ---------------------------------------------------------------- refresh

    def _refresh_all(self) -> None:
        for pref in prefs.registered_prefs():
            self._refresh_control(pref)
        self._refresh_enabled()

    def _refresh_control(self, pref: prefs.Pref) -> None:
        control = self._controls.get(pref.key)
        if control is None:
            return
        value = self._prefs.get(pref.key)
        control.blockSignals(True)
        try:
            if isinstance(control, QComboBox):
                control.setCurrentIndex(max(0, control.findData(value)))
            elif isinstance(control, QCheckBox):
                control.setChecked(bool(value))
            elif isinstance(control, QSpinBox | QDoubleSpinBox):
                control.setValue(value)
            elif isinstance(control, QLineEdit):
                control.setText(str(value))
        finally:
            control.blockSignals(False)

    def _refresh_enabled(self) -> None:
        for pref in prefs.registered_prefs():
            control = self._controls.get(pref.key)
            if control is None:
                continue
            enabled = True
            reasons: list[str] = []
            if pref.enabled_by:
                enabled = bool(self._prefs.get(pref.enabled_by))
            whole = pref.unavailable_reason() if pref.unavailable_reason else ""
            if whole:
                enabled = False
                reasons.append(whole)
            if isinstance(control, QComboBox) and pref.choice_reasons:
                model = control.model()
                disabled = pref.choice_reasons()
                for index in range(control.count()):
                    item = model.item(index)
                    if item is None:
                        continue
                    choice = control.itemData(index)
                    why = disabled.get(choice, "")
                    item.setEnabled(not why)
                    item.setToolTip(why)
                    if why:
                        reasons.append(f"{control.itemText(index)}: {why}")
            control.setEnabled(enabled)
            self._set_reason(pref.key, " ".join(reasons))
        pending = self._prefs.restart_pending()
        self.banner.setVisible(bool(pending))

    def _set_reason(self, key: str, text: str) -> None:
        for widget in self._rows.get(key, ()):
            if widget.property("reasonFor") == key:
                assert isinstance(widget, QLabel)
                widget.setText(text)
                widget.setVisible(bool(text))
