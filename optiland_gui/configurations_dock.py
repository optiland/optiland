"""Connects the configurations to the window: dock, workspace and commands."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .configuration_stack import StackView
from .configurations_panel import ConfigurationsPanel
from .widgets.command_palette import PaletteCommand
from .widgets.configuration_strip import ActiveConfigurationLabel, ConfigurationStrip

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from PySide6.QtGui import QAction
    from PySide6.QtWidgets import QDockWidget

    from .main_window import MainWindow
    from .panel_manager import PanelManager, WorkspaceSpec
    from .services.size_class import SizeClass

WORKSPACE = "configurations"

#: Docks that show results of the open configuration only.
_NAMED_DOCKS = {
    "analysis",
    "dash",
    "optimization",
    "requirements",
    "tolerancing",
    "tolerancing_results",
}
#: Icon of each command that the context bar shows.
_GLYPHS = {
    "configuration_add": "plus",
    "configuration_duplicate": "copy",
    "configuration_delete": "minus",
    "configuration_parameter": "list-plus",
}


def create_configurations_panel(
    manager: PanelManager,
    create_dock: Callable[..., QDockWidget],
    variants: dict[SizeClass, WorkspaceSpec],
) -> None:
    """Create the panel with its workspace, and name the open configuration in headers.

    The panel becomes ``manager.configurations_panel``.

    Args:
        manager: Panel manager that already has the other docks.
        create_dock: Makes a dock from a widget, an object name and a title.
        variants: The workspace of the panel for every window size.
    """
    service = manager.connector.configurations
    strip = ConfigurationStrip(service)
    manager.viewer_dock.titleBarWidget().add_widget(strip)
    if hasattr(manager.viewer_panel, "tabWidget"):  # there is a 2D tab to use
        StackView(manager.viewer_panel, strip)
    docks = manager.dock_registry()
    for key in _NAMED_DOCKS & docks.keys():
        docks[key].titleBarWidget().add_widget(ActiveConfigurationLabel(service))
    panel = manager.configurations_panel = ConfigurationsPanel(manager.connector)
    # A shortcut works only while its action belongs to a visible widget.
    for name in ("configuration_next", "configuration_previous"):
        manager.main_window.addAction(panel.commands[name])
    dock = create_dock(panel, "ConfigurationsDock", "Configurations")
    # Not the panel's show event: Qt also shows the docks of hidden tabs.
    dock.visibilityChanged.connect(panel.evaluator.set_active)
    manager.register_dock(WORKSPACE, dock)
    manager.register_workspace(WORKSPACE, variants["regular"], variants=variants)


def configuration_actions(
    manager: PanelManager,
) -> Iterator[tuple[str, QAction, str | None]]:
    """Yield name, action and icon of every command for the action manager.

    Args:
        manager: Panel manager with the panel.
    """
    for name, action in manager.configurations_panel.commands.items():
        yield name, action, _GLYPHS.get(name)


def register_configuration_commands(window: MainWindow) -> None:
    """Add the configurations to the command palette.

    Args:
        window: The main window.
    """
    panel = getattr(window.panel_manager, "configurations_panel", None)
    if panel is None:
        return
    commands = panel.commands

    def run(action: QAction) -> None:
        if action.isEnabled():
            action.trigger()

    entries = [
        ("Configurations", "Edit zoom positions, scan angles or conjugates", None)
    ] + [
        (commands[name].text(), description, commands[name])
        for name, description in (
            ("configuration_add", "Add a copy of the open configuration"),
            ("configuration_next", "Open the next configuration"),
            ("configuration_previous", "Open the previous configuration"),
        )
    ]
    for name, description, action in entries:
        window.command_registry.register(
            PaletteCommand(
                name,
                description,
                (lambda: window.show_workspace(WORKSPACE))
                if action is None
                else (lambda a=action: run(a)),
                keywords=["zoom", "multi", "position", "configuration"],
                shortcut="" if action is None else action.shortcut().toString(),
                category="Configurations",
            )
        )
