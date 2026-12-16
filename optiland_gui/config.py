"""Configuration constants for the Optiland GUI.

This module holds shared constants (file paths and application settings)
to avoid circular import issues between other modules.
"""

from __future__ import annotations

import os

from PySide6.QtWidgets import QTabWidget

# Shared presentation default; future settings should control this policy.
DEFAULT_TAB_POSITION = QTabWidget.TabPosition.North

# --- Theme and Style Paths ---
GUI_BASE_DIR = os.path.dirname(__file__)
RESOURCES_DIR = os.path.join(GUI_BASE_DIR, "resources")
STYLES_DIR = os.path.join(RESOURCES_DIR, "styles")

# The legacy QSS files were merged into ``app.qss.tmpl`` (rendered by
# ``optiland_gui.theme``). These constants remain as opaque theme identifiers:
# the files need not exist and are never read: only the names matter, and they
# must contain "dark" / "light". Do not open them as stylesheets.
THEME_DARK_PATH = os.path.join(STYLES_DIR, "dark_theme.qss")
THEME_LIGHT_PATH = os.path.join(STYLES_DIR, "light_theme.qss")
SIDEBAR_QSS_PATH = os.path.join(STYLES_DIR, "sidebar.qss")
QSS_TEMPLATE_PATH = os.path.join(STYLES_DIR, "app.qss.tmpl")
ICONS_DIR = os.path.join(RESOURCES_DIR, "icons")
OPTILAND_ICON_PATH = ":/icons/optiland_icon.png"


# --- Application Info ---
ORGANIZATION_NAME = "OptilandProject"
APPLICATION_NAME = "OptilandGUI"
