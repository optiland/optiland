"""Provides a custom title bar for the main application window.

This module defines :class:`CustomTitleBar`, a :class:`~PySide6.QtWidgets.QWidget`
that replaces the default window title bar. It holds the ring mark, the main
menu bar, compact Open and Save buttons, the centered document title, the
settings gear and the window controls. On macOS the window controls stand at
the left end, elsewhere at the right.

Author: Manuel Fragata Mendes, 2025
"""

from __future__ import annotations

import sys

from PySide6.QtCore import QEvent, QSize, Qt, Signal
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QMenuBar,
    QPushButton,
    QSizePolicy,
    QSpacerItem,
    QToolButton,
    QWidget,
)

from optiland_gui.theme.icons import icon

_BTN_SIZE = QSize(30, 30)
_MARK_PX = 20
#: Gap kept between the centered title and its neighbours.
_TITLE_GAP = 16


class CustomTitleBar(QWidget):
    """A custom title bar for the main application window.

    Hosts the ring mark, the main menu bar, Open and Save icon buttons, the
    centered document title, the settings gear and custom-styled minimize,
    maximize and close buttons. The frameless window owns title dragging.
    On macOS the close, minimize and maximize buttons stand at the left end.

    Signals:
        minimize_requested: Emitted when the minimize button is clicked.
        maximize_restore_requested: Emitted when the maximize/restore button
            is clicked.
        close_requested: Emitted when the close button is clicked.
        settings_requested: Emitted when the settings button is clicked.

    Args:
        main_menu_bar_instance: The :class:`~PySide6.QtWidgets.QMenuBar` to
            embed in the title bar.
        parent: Optional parent widget.
    """

    minimize_requested = Signal()
    maximize_restore_requested = Signal()
    close_requested = Signal()
    settings_requested = Signal()

    def __init__(
        self, main_menu_bar_instance: QMenuBar, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self.current_theme = "dark"
        self.setObjectName("CustomTitleBar")
        self.setFixedHeight(40)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setAutoFillBackground(True)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 0, 5, 0)
        layout.setSpacing(4)

        # The ring mark; kept as ``title_label`` for the title bar's identity.
        self.title_label = QLabel()
        self.title_label.setObjectName("TitleBarOptilandLabel")
        self.title_label.setFixedSize(_MARK_PX + 6, _MARK_PX + 6)
        self.title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.title_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.title_label.setAccessibleName("Optiland")
        layout.addWidget(self.title_label)
        layout.addSpacing(6)

        self.main_menu_bar = main_menu_bar_instance
        if self.main_menu_bar:
            self.main_menu_bar.setObjectName("TitleBarMenuBar")
            self.main_menu_bar.setSizePolicy(
                QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred
            )
            layout.addWidget(self.main_menu_bar, 0, Qt.AlignmentFlag.AlignCenter)
        layout.addSpacing(8)

        self.open_button = self._file_button("TitleBarOpenButton", "Open")
        layout.addWidget(self.open_button)
        self.save_button = self._file_button("TitleBarSaveButton", "Save")
        layout.addWidget(self.save_button)
        self._file_actions: dict[QToolButton, tuple[QAction, str]] = {}

        layout.addStretch(1)

        # The document title is centered on the whole bar, so it sits outside
        # the layout and is placed in :meth:`_position_title`.
        self.project_label = QLabel(self)
        self.project_label.setObjectName("TitleBarProjectLabel")
        self.project_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.project_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.set_project_name("")

        self.settings_button = QToolButton()
        self.settings_button.setObjectName("TitleBarSettingsButton")
        self.settings_button.setFixedSize(_BTN_SIZE)
        self.settings_button.setToolTip("Settings")
        self.settings_button.setAccessibleName("Settings")
        self.settings_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.settings_button.clicked.connect(self.settings_requested.emit)
        layout.addWidget(self.settings_button)

        # Window management buttons (minimize, maximize/restore, close)
        self.minimize_button = QPushButton()
        self.minimize_button.setObjectName("TitleBarMinimizeButton")
        self.minimize_button.setFixedSize(_BTN_SIZE)
        self.minimize_button.setToolTip("Minimize")
        self.minimize_button.clicked.connect(self.minimize_requested.emit)

        self.maximize_button = QPushButton()
        self.maximize_button.setObjectName("TitleBarMaximizeButton")
        self.maximize_button.setFixedSize(_BTN_SIZE)
        self.maximize_button.setCheckable(True)
        self.maximize_button.setToolTip("Maximize")
        self.maximize_button.clicked.connect(self.maximize_restore_requested.emit)

        self.close_button = QPushButton()
        self.close_button.setObjectName("TitleBarCloseButton")
        self.close_button.setFixedSize(_BTN_SIZE)
        self.close_button.setToolTip("Close")
        self.close_button.clicked.connect(self.close_requested.emit)

        gap = QSpacerItem(12, 0, QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Minimum)
        # Added from left to right, so that the Tab key follows what is seen.
        if sys.platform == "darwin":
            buttons = (self.close_button, self.minimize_button, self.maximize_button)
            for place, button in enumerate(buttons):
                layout.insertWidget(place, button)
            layout.insertSpacerItem(len(buttons), gap)
        else:
            layout.addSpacerItem(gap)
            for button in (
                self.minimize_button,
                self.maximize_button,
                self.close_button,
            ):
                layout.addWidget(button)

        self.update_theme_icons()

    @staticmethod
    def _file_button(object_name: str, label: str) -> QToolButton:
        button = QToolButton()
        button.setObjectName(object_name)
        button.setFixedSize(_BTN_SIZE)
        button.setAccessibleName(label)
        button.setToolTip(label)
        # Ctrl+O / Ctrl+S and the File menu are the keyboard routes.
        button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        return button

    def set_file_actions(self, open_action: QAction, save_action: QAction) -> None:
        """Wire the Open and Save buttons to the shared file actions.

        The tooltips show the actions' shortcuts and follow their enabled state.

        Args:
            open_action: The File > Open action.
            save_action: The File > Save action.
        """
        self._file_actions = {
            self.open_button: (open_action, "Open"),
            self.save_button: (save_action, "Save"),
        }
        for button, (action, _label) in self._file_actions.items():
            button.clicked.connect(lambda _=False, a=action: a.trigger())
            action.changed.connect(self._refresh_file_buttons)
        self._refresh_file_buttons()

    def _refresh_file_buttons(self) -> None:
        for button, (action, label) in self._file_actions.items():
            tip = label
            shortcut = action.shortcut().toString(
                QKeySequence.SequenceFormat.NativeText
            )
            if shortcut:
                tip = f"{label} ({shortcut})"
            button.setToolTip(tip)
            button.setEnabled(action.isEnabled())

    def update_theme_icons(self, theme: str = "dark") -> None:
        """Update all button icons to match *theme*.

        Args:
            theme: The theme name (``"dark"`` or ``"light"``).
        """
        self.current_theme = theme
        self.minimize_button.setIcon(icon("minimize", mode=theme))
        self.close_button.setIcon(icon("close", mode=theme))
        self.update_maximize_button_state(self.maximize_button.isChecked())
        self.settings_button.setIcon(icon("settings", mode=theme))
        self.open_button.setIcon(icon("folder-open", mode=theme))
        self.save_button.setIcon(icon("save", mode=theme))
        self.title_label.setPixmap(
            icon("home", "accent", size=_MARK_PX, mode=theme).pixmap(_MARK_PX, _MARK_PX)
        )

    def set_project_name(self, name: str, tooltip: str | None = None) -> None:
        """Set the centered document title.

        Args:
            name: The document name.  Falls back to ``"UnnamedProject.opds"``
                if empty.
            tooltip: Tooltip text, for example the full file path; defaults
                to *name*.
        """
        if not name:
            name = "UnnamedProject.opds"
        self.project_label.setText(name)
        self.project_label.setToolTip(tooltip or name)
        self._position_title()

    def _position_title(self) -> None:
        """Center the title on the bar, clear of the buttons on either side."""
        label = getattr(self, "project_label", None)
        if label is None or not hasattr(self, "settings_button"):
            return
        left = self.save_button.geometry().right() + _TITLE_GAP
        right = self.settings_button.geometry().left() - _TITLE_GAP
        available = max(0, right - left)
        wanted = label.fontMetrics().horizontalAdvance(label.text()) + 8
        width = min(wanted, available)
        x = (self.width() - width) // 2
        x = max(left, min(x, right - width))
        label.setGeometry(x, 0, width, self.height())

    def resizeEvent(self, event) -> None:  # noqa: ANN001, N802
        """Keep the document title centered when the bar is resized."""
        super().resizeEvent(event)
        self._position_title()

    def event(self, event: QEvent) -> bool:
        """Re-place the title once the layout has settled."""
        handled = super().event(event)
        if event.type() in (QEvent.Type.LayoutRequest, QEvent.Type.Show):
            self._position_title()
        return handled

    def update_maximize_button_state(self, is_maximized: bool) -> None:
        """Update the visual state and tooltip of the maximize/restore button.

        Args:
            is_maximized: ``True`` if the window is currently maximized.
        """
        self.maximize_button.setChecked(is_maximized)
        self.maximize_button.setToolTip("Restore" if is_maximized else "Maximize")
        icon_name = "maximize_restore" if is_maximized else "maximize"
        self.maximize_button.setIcon(icon(icon_name, mode=self.current_theme))

    def mousePressEvent(self, event) -> None:  # noqa: ANN001
        """Pass background presses to the frame's single gesture controller."""
        event.ignore()

    def mouseMoveEvent(self, event) -> None:  # noqa: ANN001
        """Pass movement to the frame without a second position update."""
        event.ignore()

    def mouseReleaseEvent(self, event) -> None:  # noqa: ANN001
        """Let the frame finish or snap its gesture."""
        event.ignore()

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: ANN001
        """Let the frame own title double-clicks along with its other gestures."""
        event.ignore()
