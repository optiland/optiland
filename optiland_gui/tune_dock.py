"""Connects Live Tune to the layout view, the requirements and the window."""

from __future__ import annotations

from typing import TYPE_CHECKING

from optiland_gui.services.tune_service import TuneService
from optiland_gui.tune_panel import TunePanel

if TYPE_CHECKING:
    from typing import Any

    from optiland_gui.panel_manager import PanelManager


def create_tune_panel(manager: PanelManager) -> TunePanel:
    """Return the panel of a new tuning session that previews in the 2D view.

    Args:
        manager: Panel manager that already has the viewer and the requirements.
    """
    requirements = manager.requirements_service

    def spec() -> dict[str, Any] | None:
        return None if requirements.spec is None else requirements.spec.to_dict()

    service = TuneService(manager.connector, spec, manager.main_window)
    manager.viewer_panel.viewer2D.follow_tuning(service)
    return TunePanel(manager.connector, service, manager.surface_interaction)


def show_live_tune(manager: PanelManager) -> None:
    """Bring the panel to the front, below the layout it moves.

    Args:
        manager: Panel manager of the window.
    """
    if manager.current_workspace != "design":
        manager.activate_workspace("design")
    dock = manager.dock_registry()["tune"]
    dock.show()
    dock.raise_()
