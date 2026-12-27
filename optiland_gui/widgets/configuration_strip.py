"""Shows which configuration is open, and switches between them."""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QLabel, QSizePolicy, QTabBar

if TYPE_CHECKING:
    from optiland_gui.configurations.service import ConfigurationService


class ConfigurationStrip(QTabBar):
    """One entry per configuration, hidden while the lens has only one.

    Args:
        service: Owns the configurations.

    Signals:
        changed: The entries or the open configuration changed.
    """

    changed = Signal()

    def __init__(self, service: ConfigurationService) -> None:
        super().__init__()
        self.setObjectName("ConfigurationStrip")
        self.setAccessibleName("Open configuration")
        self.setExpanding(False)
        self.setDrawBase(False)
        self.setUsesScrollButtons(True)
        self.setElideMode(Qt.TextElideMode.ElideRight)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self._service = service
        self._ids: list[str] = []
        self.currentChanged.connect(self._activate)
        service.changed.connect(self.refresh)
        service.blockerChanged.connect(self._show_blocker)
        self.refresh()

    def refresh(self) -> None:
        """Show the present configurations."""
        table = self._service.configurations
        self._ids = [c.id for c in table.configurations]
        blocked = self.blockSignals(True)
        while self.count() > len(self._ids):
            self.removeTab(self.count() - 1)
        for i, configuration in enumerate(table.configurations):
            if i == self.count():
                self.addTab("")
            self.setTabText(i, f"{i + 1} {configuration.name}".replace("&", "&&"))
        self.setCurrentIndex(self._ids.index(table.active_id))
        self.blockSignals(blocked)
        self.setVisible(not table.is_single)
        self._show_blocker()
        self.changed.emit()

    def _show_blocker(self) -> None:
        reason = self._service.blocker
        self.setEnabled(not reason)
        for i, configuration in enumerate(self._service.configurations.configurations):
            if i < self.count():
                self.setTabToolTip(i, reason or configuration.name)

    def _activate(self, index: int) -> None:
        if 0 <= index < len(self._ids) and not self._service.activate(self._ids[index]):
            self.refresh()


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
