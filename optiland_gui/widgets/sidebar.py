"""Provides the navigation rail of the application.

This module defines :class:`SidebarWidget`, a fixed-width
:class:`~PySide6.QtWidgets.QWidget` holding one tool button per workspace (a
20 px icon with its label always visible) and, at the bottom, the Layout and
Settings buttons.

Author: Manuel Fragata Mendes, 2025
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import QEvent, QSize, Qt, Signal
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

from optiland_gui.theme.fonts import load_fonts, make_app_font
from optiland_gui.theme.icons import icon
from optiland_gui.theme.tokens import DEFAULT_DENSITY, SIZING

if TYPE_CHECKING:
    from PySide6.QtGui import QFont, QHideEvent

#: The rail has one fixed width.
RAIL_WIDTH = 86
SIDEBAR_MIN_WIDTH = RAIL_WIDTH
SIDEBAR_MAX_WIDTH = RAIL_WIDTH
ICON_PX = 20


def _label_font() -> QFont:
    """The bundled UI font at the size the stylesheet gives rail labels."""
    load_fonts()
    font = make_app_font()
    font.setPixelSize(int(SIZING[DEFAULT_DENSITY]["font-size-sm"].removesuffix("px")))
    return font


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
    """The navigation rail: one button per workspace plus Layout and Settings.

    Signals:
        menuSelected (str): Emitted when a navigation button is clicked,
            carrying the internal name of the selected workspace.
        selectionChanged (str): Emitted whenever the highlighted workspace
            changes, by click or by :meth:`select`.
        showWipMessage (str): Emitted when a work-in-progress button is
            clicked, carrying a description to show in a toast notification.
        layoutRequested (): Emitted when the Layout button is clicked.
        settingsRequested (): Emitted when the Settings button is clicked.

    Args:
        parent: Optional parent widget.
    """

    menuSelected = Signal(str)
    selectionChanged = Signal(str)
    showWipMessage = Signal(str)
    layoutRequested = Signal()
    settingsRequested = Signal()

    #: ``(name, label, glyph, visible)``; Home appears with the start screen.
    BUTTONS: tuple[tuple[str, str, str, bool], ...] = (
        ("home", "Home", "home", False),
        ("dash", "Dash", "dash", True),
        ("design", "Design", "design", True),
        ("configurations", "Configs", "configurations", True),
        ("analysis", "Analysis", "analysis", True),
        ("optimization", "Optimize", "optimization", True),
        ("materials", "Materials", "materials", True),
        ("tolerancing", "Tolerancing", "tolerancing", True),
        ("scripts", "Scripts", "scripts", True),
    )

    #: Full names for tooltips where the rail label is abbreviated.
    TITLES: dict[str, str] = {
        "configurations": "Configurations",
        "optimization": "Optimization",
    }

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        # Buttons that are not yet implemented. They stay visible but subdued;
        # a workspace that goes live is enabled by removing its name here and
        # calling :meth:`refresh_wip_state`.
        self._wip_buttons: list[str] = []
        self._last_checked_button: QToolButton | None = None
        self.setObjectName("SidebarWidget")
        self.setFixedWidth(RAIL_WIDTH)
        # The labels must fit the fixed width even before the stylesheet is
        # applied, when an inherited system or fallback font could be wider.
        self.setFont(_label_font())

        self._button_group = QButtonGroup(self)
        self._button_group.setExclusive(True)

        self._main_layout = QVBoxLayout(self)
        self._main_layout.setContentsMargins(4, 4, 4, 4)
        self._main_layout.setSpacing(1)

        self._buttons_list: list[dict] = []
        self.current_theme = "dark"

        for name, text, icon_filename, visible in self.BUTTONS:
            button = SidebarButton()
            button.setObjectName(f"sidebar-btn-{name}")
            button.setText(text)
            button.setCheckable(True)
            self._style_button(button)
            if not visible:
                button.hide()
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
            button.toggled.connect(self._on_toggled)

        self._main_layout.addStretch(1)
        self.layout_button = self._bottom_button(
            "layout", "Layout", "layout-grid", "Window layouts"
        )
        self.layout_button.clicked.connect(self.layoutRequested.emit)
        self.settings_button = self._bottom_button(
            "settings", "Settings", "settings", "Settings"
        )
        self.settings_button.clicked.connect(self.settingsRequested.emit)
        self.update_icons()
        self.refresh_wip_state()

        # Pre-select the "design" button as the default navigation target
        design_item = next(
            (item for item in self._buttons_list if item["name"] == "design"), None
        )
        if design_item:
            design_item["widget"].setChecked(True)
            self._last_checked_button = design_item["widget"]

    @staticmethod
    def _style_button(button: QToolButton) -> None:
        button.setIconSize(QSize(ICON_PX, ICON_PX))
        button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
        button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        button.setFixedHeight(45)

    def _bottom_button(
        self, key: str, text: str, glyph: str, tooltip: str
    ) -> QToolButton:
        button = SidebarButton()
        button.setObjectName(f"rail-btn-{key}")
        button.setText(text)
        button.setToolTip(tooltip)
        button.setAccessibleName(tooltip)
        self._style_button(button)
        self._main_layout.addWidget(button)
        self._bottom_glyphs = getattr(self, "_bottom_glyphs", {})
        self._bottom_glyphs[button] = glyph
        return button

    def _on_toggled(self, checked: bool) -> None:
        """Tint a checked button's icon with the accent colour."""
        self._refresh_button_icons()
        if checked:
            sender = self.sender()
            name = next(
                (i["name"] for i in self._buttons_list if i["widget"] is sender), None
            )
            if name:
                self.selectionChanged.emit(name)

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

    def refresh_wip_state(self) -> None:
        """Subdue buttons listed in ``_wip_buttons`` and tooltip them.

        Reads the current ``_wip_buttons`` list, so call it again after
        removing a name from it.
        """
        for item in self._buttons_list:
            button = item["widget"]
            wip = item["name"] in self._wip_buttons
            button.setProperty("wip", wip)
            # Properties are only re-polished on request.
            button.style().unpolish(button)
            button.style().polish(button)
        self._refresh_button_icons()
        self._apply_tooltips()

    def _apply_tooltips(self) -> None:
        """Coming-soon buttons say so; the others repeat their label."""
        for item in self._buttons_list:
            wip = item["name"] in self._wip_buttons
            item["widget"].setToolTip(
                "Coming soon" if wip else self.TITLES.get(item["name"], item["text"])
            )

    def set_home_visible(self, visible: bool) -> None:
        """Show or hide the Home item (it is wired up with the start screen).

        Args:
            visible: ``True`` to show Home at the top of the rail.
        """
        for item in self._buttons_list:
            if item["name"] == "home":
                item["widget"].setVisible(visible)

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

    def update_icons(self, theme: str = "dark") -> None:
        """Re-tint every icon for *theme* (unselected grey, selected accent).

        Args:
            theme: The theme name (``"dark"`` or ``"light"``).
        """
        self.current_theme = theme
        self._refresh_button_icons()

    def _refresh_button_icons(self) -> None:
        for item in self._buttons_list:
            button = item["widget"]
            wip = item["name"] in self._wip_buttons
            role = (
                "text-disabled"
                if wip
                else "accent"
                if button.isChecked()
                else "text-secondary"
            )
            button.setIcon(icon(item["icon_filename"], role, mode=self.current_theme))
        for button, glyph in getattr(self, "_bottom_glyphs", {}).items():
            button.setIcon(icon(glyph, "text-secondary", mode=self.current_theme))
