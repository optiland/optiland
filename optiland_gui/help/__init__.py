"""Help registry, rich tooltips and the keyboard shortcut sheet."""

from __future__ import annotations

from optiland_gui.help.keys import apply_help_keys
from optiland_gui.help.registry import HelpEntry, analysis_key, get_help, lde_key
from optiland_gui.help.shortcuts import (
    ShortcutKeyFilter,
    ShortcutSheet,
    collect_shortcuts,
)
from optiland_gui.help.tooltip import (
    HELP_ROLE,
    HelpPopover,
    HelpTooltipFilter,
    active_help_filter,
    install_help_tooltips,
    release_help_tooltips,
)

__all__ = [
    "HELP_ROLE",
    "HelpEntry",
    "HelpPopover",
    "HelpTooltipFilter",
    "ShortcutKeyFilter",
    "ShortcutSheet",
    "active_help_filter",
    "analysis_key",
    "apply_help_keys",
    "collect_shortcuts",
    "get_help",
    "install_help_tooltips",
    "lde_key",
    "release_help_tooltips",
]
