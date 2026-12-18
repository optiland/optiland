"""Attach help keys to existing widgets without editing their modules."""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtWidgets import QComboBox, QWidget

from optiland_gui.help.registry import get_help, slug
from optiland_gui.help.tooltip import HELP_ROLE, active_help_filter

if TYPE_CHECKING:
    from PySide6.QtWidgets import QMainWindow

#: Panel attribute name -> help key, per editor class name.
PANEL_KEYS: dict[str, dict[str, str]] = {
    "ApertureEditor": {
        "cmbApertureType": "sysprops.aperture.type",
        "spnApertureValue": "sysprops.aperture.value",
    },
    "FieldsEditor": {
        "cmbFieldType": "sysprops.fields.type",
        "tableFields": "sysprops.fields.table",
        "btnAddField": "sysprops.fields.add",
        "btnRemoveField": "sysprops.fields.remove",
    },
    "WavelengthsEditor": {
        "tableWavelengths": "sysprops.wavelengths.table",
        "btnAddWavelength": "sysprops.wavelengths.add",
        "btnRemoveWavelength": "sysprops.wavelengths.remove",
        "btnSetPrimary": "sysprops.wavelengths.primary",
    },
    "PolarizationEditor": {"cmbMode": "sysprops.polarization.mode"},
}


def _set(widget: object, key: str) -> None:
    if isinstance(widget, QWidget) and get_help(key) is not None:
        widget.setProperty("helpKey", key)


def _tag_combo(combo: QComboBox, prefix: str, use_data: bool, norm=str.lower) -> None:
    for i in range(combo.count()):
        data = combo.itemData(i)
        name = data if use_data and isinstance(data, str) else combo.itemText(i)
        key = f"{prefix}.{norm(name)}"
        if get_help(key) is not None:
            combo.setItemData(i, key, HELP_ROLE)


def apply_help_keys(window: QMainWindow) -> None:
    """Tag rail items, actions, panels and tables of *window* with help keys.

    Safe to call again after panels are rebuilt. Attributes that a panel no
    longer has are skipped.

    Args:
        window: The main window.
    """
    am = getattr(window, "action_manager", None)
    for name, action in am.actions.items() if am else ():
        key = f"action.{name}"
        if hasattr(action, "setProperty") and get_help(key) is not None:
            action.setProperty("helpKey", key)
    sidebar = getattr(window, "sidebar", None) or window.findChild(
        QWidget, "SidebarWidget"
    )
    if sidebar is not None:
        for item in getattr(sidebar, "_buttons_list", ()):
            _set(item["widget"], f"rail.{item['name']}")
        for child in sidebar.findChildren(QWidget):
            if child.objectName().startswith("rail-btn-"):
                _set(child, f"rail.{child.objectName()[len('rail-btn-') :]}")
    for combo in window.findChildren(QComboBox, "AnalysisTypeCombo"):
        _tag_combo(combo, "analysis", False, slug)
    for widget in window.findChildren(QWidget):
        cls = type(widget).__name__
        for attr, key in PANEL_KEYS.get(cls, {}).items():
            _set(getattr(widget, attr, None), key)
        if cls == "ApertureEditor":
            combo = getattr(widget, "cmbApertureType", None)
            if isinstance(combo, QComboBox):
                _tag_combo(combo, "sysprops.aperture", False)
        elif cls == "FieldsEditor":
            combo = getattr(widget, "cmbFieldType", None)
            if isinstance(combo, QComboBox):
                _tag_combo(combo, "sysprops.fields", True)
        for tile_key, label in getattr(widget, "_tiles", {}).items():
            _set(label, f"sysprops.derived.{tile_key}")
            _set(label.parentWidget(), f"sysprops.derived.{tile_key}")
        table = getattr(widget, "tableWidget", None) if cls == "LensEditor" else None
        if table is not None:
            table.horizontalHeader().setProperty("helpPrefix", "lde")
    help_filter = active_help_filter()
    if help_filter is not None:
        help_filter.watch_tree(window)
