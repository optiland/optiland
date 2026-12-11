"""Provides the main sidebar navigation widget for the application.

This module defines :class:`SidebarWidget`, which is a
:class:`~PySide6.QtWidgets.QWidget` that serves as the primary navigation
control for the Optiland GUI.  It features a series of tool buttons for
selecting different application panels (e.g. Design, Analysis) and
automatically collapses to an icon-only view when resized below a threshold.

Author: Manuel Fragata Mendes, 2025
"""

from __future__ import annotations

from PySide6.QtCore import QEvent, QSize, Qt, Signal
from PySide6.QtGui import QHideEvent, QIcon, QPainter, QPixmap, QResizeEvent
from PySide6.QtWidgets import (
    QButtonGroup,
    QDockWidget,
    QMainWindow,
    QSizePolicy,
    QStyle,
    QStyleOptionToolButton,
    QStylePainter,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

COLLAPSE_THRESHOLD_WIDTH = 80
SIDEBAR_MIN_WIDTH = 60
SIDEBAR_MAX_WIDTH = 150


class SidebarButton(QToolButton):
    """Paint hover across the button, including paths with a missing Qt Enter."""

    def __init__(self) -> None:
        super().__init__()
        self._pointer_inside = False
        self.setAttribute(Qt.WidgetAttribute.WA_Hover)

    def event(self, event: QEvent) -> bool:
        kind = event.type()
        if kind in (
            QEvent.Type.HoverEnter,
            QEvent.Type.HoverMove,
            QEvent.Type.HoverLeave,
            QEvent.Type.Hide,
        ):
            inside = kind in (
                QEvent.Type.HoverEnter,
                QEvent.Type.HoverMove,
            ) and self.rect().contains(event.position().toPoint())
            if inside != self._pointer_inside:
                self._pointer_inside = inside
                self.update()
        return super().event(event)

    def paintEvent(self, event) -> None:
        option = QStyleOptionToolButton()
        self.initStyleOption(option)
        # Windows can deliver HoverMove over the icon without setting
        # underMouse(). Keep the native style and layout, using local hit bounds.
        if self._pointer_inside:
            option.state |= QStyle.StateFlag.State_MouseOver
        else:
            option.state &= ~QStyle.StateFlag.State_MouseOver
        painter = QStylePainter(self)
        painter.drawComplexControl(QStyle.ComplexControl.CC_ToolButton, option)


class SidebarDockWidget(QDockWidget):
    """Native navigation dock that remembers its width across visibility toggles."""

    def __init__(self, parent: QMainWindow) -> None:
        super().__init__("NavigationSidebar", parent)
        self._main_window = parent
        self._hidden_width: int | None = None
        self.setObjectName("SidebarDockWidget")
        self.setFeatures(
            QDockWidget.DockWidgetClosable
            | QDockWidget.DockWidgetMovable
            | QDockWidget.DockWidgetFloatable
        )
        self.setAllowedAreas(Qt.LeftDockWidgetArea | Qt.RightDockWidgetArea)
        self.setTitleBarWidget(QWidget())
        self.toggleViewAction().triggered.connect(self._restore_width)

    def hideEvent(self, event: QHideEvent) -> None:
        """Remember an explicit dock hide, excluding ancestor hides and floating."""
        if self.isHidden() and not self.isFloating():
            self._hidden_width = self.width()
        super().hideEvent(event)

    def _restore_width(self, visible: bool) -> None:
        """Restore on user toggles, leaving Qt workspace restoration authoritative."""
        if not visible or self.isFloating() or self._hidden_width is None:
            return
        minimum, maximum = self.minimumWidth(), self.maximumWidth()
        width = max(minimum, min(maximum, self._hidden_width))
        # resizeDocks treats widths as weights and can undershoot. Constrain
        # this one layout pass, then release the original limits immediately.
        self.setFixedWidth(width)
        try:
            self._main_window.resizeDocks([self], [width], Qt.Horizontal)
            self._main_window.layout().activate()
        finally:
            self.setMinimumWidth(minimum)
            self.setMaximumWidth(maximum)


class SidebarWidget(QWidget):
    """A collapsible sidebar widget for main panel navigation.

    Displays a vertical list of tool buttons that emit a signal when a menu
    item is selected.  Automatically collapses to an icon-only mode when its
    width falls below :data:`COLLAPSE_THRESHOLD_WIDTH`, and links to external
    resources via the title bar's buttons.

    Signals:
        menuSelected (str): Emitted when a navigation button is clicked,
            carrying the internal name of the selected menu.
        showWipMessage (str): Emitted when a work-in-progress button is
            clicked, carrying a description to show in a toast notification.

    Args:
        parent: Optional parent widget.
    """

    menuSelected = Signal(str)
    showWipMessage = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        # Buttons that are not yet implemented. They stay visible but subdued;
        # a workspace that goes live is enabled by removing its name here and
        # calling :meth:`refresh_wip_state`.
        self._wip_buttons = [
            "dash",
            "materials",
            "tolerancing",
        ]
        self._last_checked_button: QToolButton | None = None
        self.setObjectName("SidebarWidget")
        self.setMinimumWidth(SIDEBAR_MIN_WIDTH)
        self.setMaximumWidth(SIDEBAR_MAX_WIDTH)

        self._is_collapsed = False
        self._button_group = QButtonGroup(self)
        self._button_group.setExclusive(True)

        self._main_layout = QVBoxLayout(self)
        self._main_layout.setContentsMargins(4, 12, 4, 12)
        self._main_layout.setSpacing(4)

        self._buttons_list: list[dict] = []
        self.current_theme = "dark"

        button_definitions = [
            ("dash", "Dash", "dash.svg"),
            ("design", "Design", "design.svg"),
            ("analysis", "Analysis", "analysis.svg"),
            ("optimization", "Optimization", "optimization.svg"),
            ("materials", "Materials", "materials.svg"),
            ("tolerancing", "Tolerancing", "tolerancing.svg"),
            ("scripts", "Scripts", "terminal.svg"),
        ]

        for name, text, icon_filename in button_definitions:
            button = SidebarButton()
            button.setObjectName(f"sidebar-btn-{name}")
            button.setText(text)
            button.setIconSize(QSize(24, 24))
            button.setCheckable(True)
            button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
            button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            button.setFixedHeight(65)

            self._main_layout.addWidget(button)
            self._button_group.addButton(button)
            self._buttons_list.append(
                {
                    "widget": button,
                    "name": name,
                    "text": text,
                    "icon_filename": icon_filename,
                }
            )
            button.clicked.connect(self._handle_button_click)

        self._main_layout.addStretch(1)
        self.update_icons()
        self.refresh_wip_state()

        # Pre-select the "design" button as the default navigation target
        design_item = next(
            (item for item in self._buttons_list if item["name"] == "design"), None
        )
        if design_item:
            design_item["widget"].setChecked(True)
            self._last_checked_button = design_item["widget"]

    def _handle_button_click(self) -> None:
        """Handle clicks on navigation buttons.

        Shows a WIP toast for unimplemented features; emits
        :attr:`menuSelected` for implemented ones.
        """
        checked_button = self._button_group.checkedButton()
        if not checked_button:
            return

        button_name = next(
            (b["name"] for b in self._buttons_list if b["widget"] == checked_button),
            None,
        )

        if button_name in self._wip_buttons:
            title = next(
                (b["text"] for b in self._buttons_list if b["name"] == button_name),
                button_name,
            )
            self.showWipMessage.emit(f"{title} is under development and coming soon.")
            checked_button.setChecked(False)
            if self._last_checked_button:
                self._last_checked_button.setChecked(True)
            return

        if button_name:
            self.menuSelected.emit(button_name)
            self._last_checked_button = checked_button

    @staticmethod
    def _dimmed(icon: QIcon, opacity: float = 0.4) -> QIcon:
        """Return ``icon`` at reduced opacity, for coming-soon destinations."""
        size = QSize(24, 24)
        pixmap = icon.pixmap(size)
        dimmed = QPixmap(pixmap.size())
        dimmed.setDevicePixelRatio(pixmap.devicePixelRatio())
        dimmed.fill(Qt.GlobalColor.transparent)
        painter = QPainter(dimmed)
        painter.setOpacity(opacity)
        painter.drawPixmap(0, 0, pixmap)
        painter.end()
        return QIcon(dimmed)

    def refresh_wip_state(self) -> None:
        """Subdue buttons listed in ``_wip_buttons`` and tooltip them.

        Reads the current ``_wip_buttons`` list, so call it again after
        removing a name from it.
        """
        for item in self._buttons_list:
            button = item["widget"]
            wip = item["name"] in self._wip_buttons
            button.setProperty("wip", wip)
            button.setToolTip("Coming soon" if wip else "")
            # Properties are only re-polished on request.
            button.style().unpolish(button)
            button.style().polish(button)
        self.update_icons(self.current_theme)
        self._apply_tooltips()

    def _apply_tooltips(self) -> None:
        """Collapsed buttons name themselves; coming-soon ones say so."""
        for item in self._buttons_list:
            if item["name"] in self._wip_buttons:
                item["widget"].setToolTip("Coming soon")
            elif self._is_collapsed:
                item["widget"].setToolTip(item["text"])
            else:
                item["widget"].setToolTip("")

    def select(self, name: str) -> None:
        """Highlight a button without emitting :attr:`menuSelected`.

        Args:
            name: Internal button name, e.g. ``"analysis"``.
        """
        for item in self._buttons_list:
            if item["name"] == name and name not in self._wip_buttons:
                item["widget"].setChecked(True)
                self._last_checked_button = item["widget"]
                return

    def set_collapsed(self, collapsed: bool) -> None:
        """Set the collapsed state of the sidebar.

        In the collapsed state buttons show only icons; in the expanded state
        they show icons and text below them.

        Args:
            collapsed: ``True`` to collapse to icon-only mode.
        """
        if self._is_collapsed == collapsed:
            return

        self._is_collapsed = collapsed
        if collapsed:
            for item in self._buttons_list:
                item["widget"].setText("")
                item["widget"].setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        else:
            for item in self._buttons_list:
                item["widget"].setText(item["text"])
                item["widget"].setToolButtonStyle(
                    Qt.ToolButtonStyle.ToolButtonTextUnderIcon
                )
        self._apply_tooltips()
        self.updateGeometry()

    def resizeEvent(self, event: QResizeEvent) -> None:
        """Automatically collapse or expand based on available width."""
        super().resizeEvent(event)
        current_width = event.size().width()

        if current_width <= COLLAPSE_THRESHOLD_WIDTH and not self._is_collapsed:
            self.set_collapsed(True)
        elif current_width > COLLAPSE_THRESHOLD_WIDTH and self._is_collapsed:
            self.set_collapsed(False)

    def force_set_collapse_state(self, collapse: bool) -> None:
        """Force a specific collapse state, bypassing the width check.

        Args:
            collapse: The desired collapse state.
        """
        self.set_collapsed(collapse)

    def update_icons(self, theme: str = "dark") -> None:
        """Update all button icons to match *theme*.

        Args:
            theme: The theme name (``"dark"`` or ``"light"``).
        """
        self.current_theme = theme
        for item in self._buttons_list:
            icon_path = f":/icons/{self.current_theme}/{item['icon_filename']}"
            icon = QIcon(icon_path)
            if item["name"] in self._wip_buttons:
                icon = self._dimmed(icon)
            item["widget"].setIcon(icon)
