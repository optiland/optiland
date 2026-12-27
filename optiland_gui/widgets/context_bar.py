"""Per-workspace context bar shown under the title bar.

The bar is one slim :class:`~PySide6.QtWidgets.QToolBar` whose actions swap
when a workspace becomes active. It never owns behaviour: every entry is a
:class:`~PySide6.QtGui.QAction` registered in the
:class:`~optiland_gui.action_manager.ActionManager`, so menus, shortcuts and
the command palette trigger the same code.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from PySide6.QtCore import QEvent, QObject, QSize, Qt
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QAbstractButton,
    QToolBar,
    QToolButton,
    QWidget,
    QWidgetAction,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

PRIMARY = "primary"
STOP = "stop"
ICON_ONLY = "icon"
SEPARATOR = "|"


@dataclass(frozen=True)
class ContextItem:
    """One entry of a workspace's context bar.

    Attributes:
        action: Registry key of the action in the action manager, or
            :data:`SEPARATOR`.
        role: ``""`` (secondary), :data:`PRIMARY` (the one filled button of the
            bar) or :data:`STOP` (neutral while disabled, ``danger`` while
            enabled, i.e. while its lane runs).
        style: ``""`` for icon beside text or :data:`ICON_ONLY`.
    """

    action: str
    role: str = ""
    style: str = ""


def _items(*entries: str | tuple[str, ...]) -> tuple[ContextItem, ...]:
    out: list[ContextItem] = []
    for entry in entries:
        if isinstance(entry, str):
            out.append(ContextItem(entry))
        else:
            out.append(ContextItem(*entry))
    return tuple(out)


#: Context bar contents per workspace key (the rail names).
CONTEXT_LAYOUTS: dict[str, tuple[ContextItem, ...]] = {
    "dash": _items("dash_refresh", "dash_reset_baseline"),
    "design": _items(
        "surface_add",
        "surface_insert_before",
        "surface_remove",
        SEPARATOR,
        ("undo", "", ICON_ONLY),
        ("redo", "", ICON_ONLY),
    ),
    "configurations": _items(
        "configuration_add",
        "configuration_duplicate",
        "configuration_delete",
        SEPARATOR,
        "configuration_parameter",
        SEPARATOR,
        ("undo", "", ICON_ONLY),
        ("redo", "", ICON_ONLY),
    ),
    "analysis": _items(
        "analysis_picker",
        ("analysis_run", PRIMARY),
        "analysis_run_all",
        ("analysis_stop", STOP),
    ),
    "optimization": _items(
        ("optimization_run", PRIMARY),
        ("optimization_stop", STOP),
        "optimization_reset",
    ),
    "materials": _items(
        "materials_library",
        "materials_import",
        SEPARATOR,
        "materials_keep_power",
    ),
    "tolerancing": _items(
        ("tolerancing_sensitivity", PRIMARY),
        "tolerancing_monte_carlo",
        ("tolerancing_stop", STOP),
        "tolerancing_export",
    ),
    "scripts": _items(
        "script_new",
        "script_open",
        "script_save",
        ("script_run", PRIMARY),
    ),
}


class ButtonMirror(QObject):
    """Keep a :class:`QAction` in step with a push button it stands for.

    The action is enabled exactly when the button is, and triggering the action
    clicks the button, so the panel's own validation and busy handling stay the
    single source of truth.

    Args:
        button: The button to mirror.
        action: The action that proxies it.
        click: If ``True`` (default) triggering the action clicks the button.
    """

    def __init__(
        self, button: QAbstractButton, action: QAction, click: bool = True
    ) -> None:
        super().__init__(action)
        self._button = button
        self._action = action
        button.installEventFilter(self)
        if click:
            action.triggered.connect(lambda _checked=False: button.click())
        self.sync()

    def sync(self) -> None:
        """Copy the button's enabled state to the action."""
        self._action.setEnabled(self._button.isEnabled())

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
        """Re-sync when the button's enabled state changes."""
        if event.type() == QEvent.Type.EnabledChange:
            self.sync()
        return False


def proxy_action(source: QAction, text: str, parent: QObject) -> QAction:
    """Return an action that triggers *source* and follows its enabled state.

    Used where a menu entry and a context-bar entry share behaviour but need
    different labels (for example "Run analysis" and "Run").

    Args:
        source: The action that does the work.
        text: Label of the proxy.
        parent: Owner of the new action.

    Returns:
        The proxy action, with the icon and tooltip of *source*.
    """
    proxy = QAction(source.icon(), text, parent)
    proxy.setToolTip(source.toolTip())
    proxy.setEnabled(source.isEnabled())
    proxy.triggered.connect(lambda _checked=False: source.trigger())
    source.changed.connect(
        lambda: (
            proxy.setEnabled(source.isEnabled()),
            proxy.setIcon(source.icon()),
        )
    )
    return proxy


class ContextBar(QToolBar):
    """Slim tool bar whose contents follow the active workspace.

    Args:
        resolve: Callable mapping a registry key to its :class:`QAction`
            (``None`` when absent).
        layouts: Contents per workspace; defaults to :data:`CONTEXT_LAYOUTS`.
        parent: Optional parent widget.
    """

    def __init__(
        self,
        resolve: Callable[[str], QAction | None],
        layouts: Mapping[str, Sequence[ContextItem]] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__("Context", parent)
        self.setObjectName("ContextBar")
        self.setMovable(False)
        self.setFloatable(False)
        self.setAllowedAreas(Qt.ToolBarArea.TopToolBarArea)
        self.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.setIconSize(QSize(16, 16))
        self.setFixedHeight(36)
        self.toggleViewAction().setEnabled(False)
        self._resolve = resolve
        self._layouts = dict(CONTEXT_LAYOUTS if layouts is None else layouts)
        self._separators: list[QAction] = []
        self._current: str | None = None
        self._tracked: list[tuple[QAction, QToolButton, str]] = []
        self._icon_only: set[QAction] = set()
        # A QToolBar has no per-side padding, so a fixed spacer insets the items.
        self._inset = QWidget(self)
        self._inset.setFixedWidth(8)
        self._inset.setObjectName("ContextBarInset")
        self._inset_action = QWidgetAction(self)
        self._inset_action.setDefaultWidget(self._inset)

    def content_actions(self) -> list[QAction]:
        """Return the shown actions, without separators and the inset spacer."""
        return [
            a
            for a in self.actions()
            if not a.isSeparator() and a is not self._inset_action
        ]

    @property
    def workspace(self) -> str | None:
        """Key of the workspace whose actions are shown, if any."""
        return self._current

    def visible_action_keys(self) -> list[str]:
        """Return the registry keys currently shown, in order."""
        keys = self._layouts.get(self._current or "", ())
        return [i.action for i in keys if i.action != SEPARATOR]

    def set_workspace(self, name: str | None) -> None:
        """Swap the bar's actions for those of workspace *name*.

        The bar hides itself for a workspace without entries.

        Args:
            name: Workspace key such as ``"design"``; ``None`` empties the bar.
        """
        self._current = name
        for tracked, _button, _role in self._tracked:
            tracked.changed.disconnect(self._refresh_roles)
        self._tracked = []
        for action in list(self.actions()):
            self.removeAction(action)
        for separator in self._separators:
            separator.deleteLater()
        self._separators = []
        entries = self._layouts.get(name or "", ())
        self.addAction(self._inset_action)
        shown = 0
        for item in entries:
            if item.action == SEPARATOR:
                if shown:
                    self._separators.append(self.addSeparator())
                continue
            action = self._resolve(item.action)
            if action is None:
                continue
            self.addAction(action)
            shown += 1
            button = self.widgetForAction(action)
            if isinstance(button, QToolButton):
                if action.menu() is not None:
                    button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
                if item.style == ICON_ONLY:
                    self._icon_only.add(action)
                    button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
                else:
                    button.setToolButtonStyle(
                        Qt.ToolButtonStyle.ToolButtonTextBesideIcon
                    )
                button.setAutoRaise(False)
                self._tracked.append((action, button, item.role))
                action.changed.connect(self._refresh_roles)
        self._refresh_roles()
        self.setVisible(shown > 0)

    def _refresh_roles(self) -> None:
        for action, button, role in self._tracked:
            variant = "ghost" if action in self._icon_only else "secondary"
            if role == PRIMARY:
                variant = "primary"
            elif role == STOP and action.isEnabled():
                variant = "danger"
            if button.property("variant") != variant:
                button.setProperty("variant", variant)
                style = button.style()
                style.unpolish(button)
                style.polish(button)
