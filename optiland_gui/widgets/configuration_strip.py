"""Shows which configuration is open, and switches between them."""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QLabel, QSizePolicy, QTabBar

if TYPE_CHECKING:
    from optiland_gui.configurations.service import ConfigurationService


class ConfigurationStrip(QTabBar):
    """One entry per configuration and "All", hidden while the lens has only one.

    Args:
        service: Owns the configurations.

    Signals:
        changed: The entries or the open configuration changed.
        stackedChanged: :attr:`stacked` changed, or "All" or an entry was chosen.
    """

    changed = Signal()
    stackedChanged = Signal(bool)

    def __init__(self, service: ConfigurationService) -> None:
        super().__init__()
        self.setObjectName("ConfigurationStrip")
        self.setProperty("helpKey", "configurations.strip")
        self.setAccessibleName("Open configuration")
        self.setExpanding(False)
        self.setDrawBase(False)
        self.setUsesScrollButtons(True)
        self.setElideMode(Qt.TextElideMode.ElideRight)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self._service = service
        self._ids: list[str] = []
        #: Whether "All" is chosen. The open configuration does not change.
        self.stacked = False
        self.currentChanged.connect(self._activate)
        service.changed.connect(self.refresh)
        service.blockerChanged.connect(self._show_blocker)
        self.refresh()

    def refresh(self) -> None:
        """Show the present configurations."""
        table = self._service.configurations
        self._ids = [c.id for c in table.configurations]
        blocked = self.blockSignals(True)
        labels = [
            f"{i + 1} {c.name}".replace("&", "&&")
            for i, c in enumerate(table.configurations)
        ] + ["All"]
        while self.count() > len(labels):
            self.removeTab(self.count() - 1)
        for i, label in enumerate(labels):
            if i == self.count():
                self.addTab("")
            self.setTabText(i, label)
        was_stacked, self.stacked = self.stacked, self.stacked and not table.is_single
        self.setCurrentIndex(
            len(self._ids) if self.stacked else self._ids.index(table.active_id)
        )
        self.blockSignals(blocked)
        self.setVisible(not table.is_single)
        if was_stacked != self.stacked:
            self.stackedChanged.emit(self.stacked)
        self._show_blocker()
        self.changed.emit()

    def _show_blocker(self) -> None:
        reason = self._service.blocker
        self.setEnabled(not reason)
        tips = [c.name for c in self._service.configurations.configurations]
        tips.append("Show all configurations below each other")
        for i, tip in enumerate(tips[: self.count()]):
            self.setTabToolTip(i, reason or tip)

    def set_stacked(self, stacked: bool) -> None:
        """Choose "All", or go back to the open configuration."""
        if stacked != self.stacked:
            self.stacked = stacked
            self.refresh()
            self.stackedChanged.emit(self.stacked)

    def _activate(self, index: int) -> None:
        if index == len(self._ids):
            self.stacked = True
            self.stackedChanged.emit(True)
        elif 0 <= index < len(self._ids):
            was_stacked, self.stacked = self.stacked, False
            if not self._service.activate(self._ids[index]):
                self.stacked = was_stacked
                self.refresh()
            elif was_stacked:
                self.stackedChanged.emit(False)


class ActiveConfigurationLabel(QLabel):
    """Names the configuration that a panel shows; hidden if there is one only.

    Args:
        service: Owns the configurations.
    """

    def __init__(self, service: ConfigurationService) -> None:
        super().__init__()
        self.setObjectName("ActiveConfigurationLabel")
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Maximum)
        self._service = service
        service.changed.connect(self.refresh)
        self.refresh()

    def refresh(self) -> None:
        """Show the present name."""
        name = self._service.active_view.name
        self.setText(name)
        self.setToolTip(f"This panel shows the configuration {name}." if name else "")
        self.setVisible(bool(name))
