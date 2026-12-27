"""The application's entries in the command palette."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .configurations_dock import register_configuration_commands
from .tune_dock import show_live_tune
from .widgets.command_palette import PaletteCommand

if TYPE_CHECKING:
    from collections.abc import Callable

    from .main_window import MainWindow


def register_palette_commands(window: MainWindow) -> None:
    """Populate the :class:`CommandRegistry` with app-level commands.

    Args:
        window: The main window.
    """
    reg = window.command_registry
    am = window.action_manager

    # --- File actions ---
    _file_cmds = [
        ("New", "Create a new optical system", "new", "Ctrl+N", "File"),
        ("Open", "Open an existing system file", "open", "Ctrl+O", "File"),
        ("Save", "Save the current system", "save", "Ctrl+S", "File"),
        ("Save As", "Save to a new file", "save_as", "", "File"),
    ]
    for name, desc, action_key, shortcut, cat in _file_cmds:
        action = am.get_action(action_key)
        if action:
            reg.register(
                PaletteCommand(
                    name=name,
                    description=desc,
                    callback=action.trigger,
                    shortcut=shortcut,
                    category=cat,
                )
            )

    # --- View / theme ---
    dark_action = am.get_action("dark_theme")
    light_action = am.get_action("light_theme")
    if dark_action:
        reg.register(
            PaletteCommand(
                "Dark Theme",
                "Switch to dark mode",
                dark_action.trigger,
                category="Settings",
            )
        )
    if light_action:
        reg.register(
            PaletteCommand(
                "Light Theme",
                "Switch to light mode",
                light_action.trigger,
                category="Settings",
            )
        )

    reset_action = am.get_action("reset_layout")
    if reset_action:
        reg.register(
            PaletteCommand(
                "Reset Layout",
                "Reset to default dock layout",
                reset_action.trigger,
                category="Settings",
            )
        )

    register_workspace_commands(window)
    _register_tolerancing_commands(window)
    register_configuration_commands(window)
    reg.register(
        PaletteCommand(
            "Live Tune",
            "Drag parameters and watch the lens respond",
            lambda: show_live_tune(window.panel_manager),
            keywords=["slider", "tune", "hold"],
            category="View",
        )
    )

    # --- Analysis types ---
    if hasattr(window, "panel_manager") and window.panel_manager.analysis_panel:
        registry = window.connector.analysis_runner.get_analysis_registry()
        for _, analysis_name, _ in registry:
            reg.register(
                PaletteCommand(
                    name=f"Run {analysis_name}",
                    description=f"Open Analysis panel and run {analysis_name}",
                    callback=lambda n=analysis_name: _run_analysis(window, n),
                    keywords=["analysis", analysis_name.lower()],
                    category="Analysis",
                )
            )


def _register_tolerancing_commands(window: MainWindow) -> None:
    """Add the tolerancing actions to the command palette."""
    manager = getattr(window, "panel_manager", None)
    if getattr(manager, "tolerancing_service", None) is None:
        return
    service, panel = manager.tolerancing_service, manager.tolerancing_panel

    def open_then(action: Callable[[], object]) -> Callable[[], None]:
        def run() -> None:
            manager.activate_workspace("tolerancing")
            action()

        return run

    for name, description, action in (
        (
            "Tolerancing: Run sensitivity",
            "Perturb one tolerance at a time",
            service.run_sensitivity,
        ),
        (
            "Tolerancing: Run Monte Carlo",
            "Simulate as-built lenses",
            service.run_monte_carlo,
        ),
        (
            "Tolerancing: Apply grade table…",
            "Fill the setup from a table",
            panel.open_apply_table_dialog,
        ),
        (
            "Tolerancing: Export report…",
            "HTML or PDF report",
            window.export_tolerance_report_action,
        ),
    ):
        window.command_registry.register(
            PaletteCommand(
                name=name,
                description=description,
                callback=open_then(action),
                keywords=["tolerancing", "tolerance"],
                category="Tolerancing",
            )
        )


def register_workspace_commands(window: MainWindow) -> None:
    """Refresh searchable names while keeping workspace command IDs stable.

    Args:
        window: The main window.
    """
    reg, am = window.command_registry, window.action_manager
    for key, name, description in (
        (
            "arrange_two_panes",
            "Arrange Two Panes",
            "Design/viewer and analysis/scripts",
        ),
        (
            "arrange_four_panes",
            "Arrange Four Panes",
            "Design, viewer, analysis and scripts",
        ),
        ("equalize_panes", "Equalize Split Panes", "Balance visible panel sizes"),
        ("load_layout_1", "Restore Workspace 1", "Restore saved workspace 1"),
        ("load_layout_2", "Restore Workspace 2", "Restore saved workspace 2"),
        (
            "save_layout_1",
            "Save Workspace 1",
            "Save the current layout to workspace 1",
        ),
        (
            "save_layout_2",
            "Save Workspace 2",
            "Save the current layout to workspace 2",
        ),
    ):
        action = am.get_action(key)
        if action:
            slot = 1 if key.endswith("_1") else 2 if key.endswith("_2") else None
            keywords = []
            if slot is not None:
                workspace_name = window.layouts.slot_name(slot)
                description = f"{description}: {workspace_name}"
                keywords.append(workspace_name)
            reg.register(
                PaletteCommand(
                    name,
                    description,
                    action.trigger,
                    keywords=keywords,
                    category="Workspace",
                )
            )


def _run_analysis(window: MainWindow, analysis_name: str) -> None:
    """Show the analysis panel and run *analysis_name*."""
    pm = window.panel_manager
    if hasattr(pm, "analysis_dock") and pm.analysis_dock:
        pm.analysis_dock.show()
        pm.analysis_dock.raise_()
    if hasattr(pm, "analysis_panel") and pm.analysis_panel:
        ap = pm.analysis_panel
        ap.analysisTypeCombo.setCurrentText(analysis_name)
        ap.run_analysis_slot()
