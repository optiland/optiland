"""Generate GUI documentation screenshots at 1600x1000 in offscreen mode.

Run from the repository root with ``PYTHONPATH=.``::

    QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg QT_QPA_FONTDIR=C:/Windows/Fonts \
        python docs/_scripts/generate_gui_screenshots.py
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("QT_QPA_FONTDIR", "C:/Windows/Fonts")

from PySide6.QtCore import QPoint, QRect  # noqa: E402
from PySide6.QtWidgets import QScrollArea  # noqa: E402

from optiland.samples.objectives import CookeTriplet  # noqa: E402
from optiland_gui import config  # noqa: E402
from optiland_gui.main_window import MainWindow  # noqa: E402
from optiland_gui.run_gui import create_application  # noqa: E402
from optiland_gui.settings_dialog import SettingsDialog  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent.parent / "_static"
WIDTH = 1600
HEIGHT = 1000


def pump(app, seconds: float = 2.0) -> None:
    """Process Qt events for *seconds*.

    Args:
        app: The running ``QApplication`` instance.
        seconds: Duration in seconds to pump events.
    """
    deadline = time.time() + seconds
    while time.time() < deadline:
        app.processEvents()
        time.sleep(0.05)


def pump_until_idle(
    app,
    window: MainWindow,
    *,
    min_seconds: float = 2.0,
    timeout: float = 45.0,
) -> None:
    """Pump Qt events until background calculation jobs finish.

    Args:
        app: The running ``QApplication`` instance.
        window: Main window whose ``connector.calculation_jobs`` is monitored.
        min_seconds: Minimum time to pump before checking for idle state.
        timeout: Maximum time in seconds to wait.
    """
    start = time.time()
    jobs = getattr(window.connector, "calculation_jobs", None)
    while True:
        app.processEvents()
        time.sleep(0.05)
        elapsed = time.time() - start
        if elapsed >= timeout:
            break
        if elapsed >= min_seconds and (jobs is None or not jobs.running):
            break
    pump(app, 0.5)


def save_grab(widget, filename: str) -> None:
    """Grab *widget* and save it to ``docs/_static/<filename>``.

    Args:
        widget: Qt widget to capture.
        filename: Target PNG filename inside :data:`OUT_DIR`.
    """
    target = OUT_DIR / filename
    widget.grab().save(str(target))
    print(f"Saved {target}", flush=True)


def save_dock_grab(window: MainWindow, dock, filename: str) -> None:
    """Capture *dock* from *window* so parent styling and backgrounds match.

    Args:
        window: Main window hosting *dock*.
        dock: Dock widget to crop from *window*.
        filename: Target PNG filename inside :data:`OUT_DIR`.
    """
    top_left = dock.mapTo(window, QPoint(0, 0))
    rect = QRect(top_left, dock.size())
    target = OUT_DIR / filename
    window.grab(rect).save(str(target))
    print(f"Saved {target}", flush=True)


def unwrap_dock_widget(dock):
    """Return the inner panel widget of *dock*, unwrapping ``QScrollArea``.

    Args:
        dock: Dock widget to inspect.

    Returns:
        The inner panel widget, or ``None`` if unset.
    """
    widget = dock.widget()
    if isinstance(widget, QScrollArea):
        return widget.widget()
    return widget


def select_system_property(panel, name: str) -> None:
    """Select a System Properties navigation entry by *name*.

    Args:
        panel: ``SystemPropertiesPanel`` instance.
        name: Visible item text (for example ``"Wavelengths"``).
    """
    nav = getattr(panel, "navTree", None)
    if nav is None:
        return
    for idx in range(nav.topLevelItemCount()):
        item = nav.topLevelItem(idx)
        if item is not None and item.text(0) == name:
            nav.setCurrentItem(item)
            panel.on_nav_item_clicked(item, 0)
            return


def main() -> None:
    """Render and save all GUI documentation screenshots."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    app = create_application(["generate_gui_screenshots"])
    window = MainWindow()
    window.setMinimumSize(WIDTH, HEIGHT)
    window.resize(WIDTH, HEIGHT)
    window.switch_theme(config.THEME_DARK_PATH)
    window.load_stylesheets()
    window.show()
    pump(app, 3.0)

    # 1. Home workspace (Start templates, Recent, Gallery).
    window.panel_manager.activate_workspace("home")
    pump_until_idle(app, window, min_seconds=4.0, timeout=30.0)
    save_grab(window, "gui_home.png")

    # Load CookeTriplet and switch to Design workspace.
    window.connector.load_optic_from_object(CookeTriplet())
    window.panel_manager.activate_workspace("design")
    lens_editor = unwrap_dock_widget(window.panel_manager.lens_editor_dock)
    if lens_editor is not None and hasattr(lens_editor, "table_view"):
        lens_editor.table_view.selectRow(1)
    pump_until_idle(app, window, min_seconds=3.0, timeout=45.0)

    # 2. Full Design workspace overview.
    save_grab(window, "gui_overview.png")

    # 3. Individual Design docks.
    save_dock_grab(
        window, window.panel_manager.lens_editor_dock, "gui_lens_data_editor.png"
    )
    save_dock_grab(window, window.panel_manager.viewer_dock, "gui_viewer_panel.png")

    sys_props = unwrap_dock_widget(window.panel_manager.system_properties_dock)
    select_system_property(sys_props, "Wavelengths")
    pump(app, 1.0)
    save_dock_grab(
        window,
        window.panel_manager.system_properties_dock,
        "gui_system_properties.png",
    )

    # 4. Analysis workspace with a completed RMS Spot Size vs Field plot.
    window.panel_manager.activate_workspace("analysis")
    pump(app, 1.5)
    analysis_panel = unwrap_dock_widget(window.panel_manager.analysis_dock)
    if analysis_panel is not None:
        target_name = "RMS Spot Size vs Field"
        if analysis_panel.analysisTypeCombo.currentText() != target_name:
            analysis_panel.analysisTypeCombo.setCurrentText(target_name)
        else:
            analysis_panel.run_analysis_slot()
        pump_until_idle(app, window, min_seconds=3.0, timeout=45.0)
    save_dock_grab(window, window.panel_manager.analysis_dock, "gui_analysis_panel.png")

    # 5. Settings dialog (registry-driven preferences).
    settings_dialog = SettingsDialog(parent=window)
    settings_dialog.resize(760, 540)
    settings_dialog.show()
    pump(app, 1.5)
    save_grab(settings_dialog, "gui_settings.png")
    settings_dialog.hide()

    # 6. Light theme overview.
    window.switch_theme(config.THEME_LIGHT_PATH)
    window.load_stylesheets()
    window.panel_manager.activate_workspace("design")
    pump_until_idle(app, window, min_seconds=3.0, timeout=45.0)
    save_grab(window, "gui_switch_theme.png")

    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
