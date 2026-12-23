"""The ``iface`` object of the integrated Python console."""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtWidgets import QTabWidget

if TYPE_CHECKING:
    from optiland_gui.analysis_panel import AnalysisPanel
    from optiland_gui.lens_editor import LensEditor
    from optiland_gui.main_window import MainWindow
    from optiland_gui.viewer_panel import ViewerPanel


class OptilandInterface:
    """A high-level interface for controlling the Optiland GUI via scripting.

    This object is made available in the integrated Python console as 'iface',
    allowing users to programmatically interact with the main application
    components, such as opening panels, refreshing views, and accessing data.

    Args:
        main_window (MainWindow): A reference to the main application window.
    """

    def __init__(self, main_window: MainWindow) -> None:
        self._win = main_window

    def get_main_window(self) -> MainWindow:
        """Returns the main application window instance.

        Returns:
            MainWindow: The main QMainWindow instance.
        """
        return self._win

    def get_analysis_panel(self) -> AnalysisPanel:
        """Returns the primary AnalysisPanel widget instance.

        Returns:
            AnalysisPanel: The main analysis panel widget.
        """
        return self._win.panel_manager.analysis_panel

    def get_lens_editor(self) -> LensEditor:
        """Returns the LensEditor widget instance.

        Returns:
            LensEditor: The lens data editor widget.
        """
        return self._win.panel_manager.lens_editor

    def get_viewer_panel(self) -> ViewerPanel:
        """Returns the ViewerPanel widget instance.

        Returns:
            ViewerPanel: The 2D/3D viewer panel widget.
        """
        return self._win.panel_manager.viewer_panel

    def show_lens_editor(self) -> None:
        """Brings the Lens Data Editor dock widget to the front."""
        self._win.panel_manager.lens_editor_dock.show()
        self._win.panel_manager.lens_editor_dock.raise_()

    def show_analysis_panel(self) -> None:
        """Brings the Analysis Panel dock widget to the front."""
        dock = self._win.panel_manager.analysis_dock
        dock.show()
        dock.raise_()
        # Also ensure its tab is selected
        parent_tab_widget = dock.parentWidget()
        if isinstance(parent_tab_widget, QTabWidget):
            parent_tab_widget.setCurrentWidget(dock)

    def refresh_all(self) -> None:
        """Triggers a full refresh of all GUI panels.

        This is a convenience method that emits the `opticChanged` signal from
        the connector, prompting all connected widgets to reload their data.
        """
        print("GUI refresh requested via iface.refresh_all()")
        self._win.connector.opticChanged.emit()
