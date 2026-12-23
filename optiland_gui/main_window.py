"""Defines the main window of the Optiland GUI application.

This module contains the `MainWindow` class, which serves as the main entry point
and container for all GUI elements, including the lens editor, analysis panels,
viewers, and toolbars. It manages window layout, themes, actions, and the
connection to the backend via the `OptilandConnector`.

Author: Manuel Fragata Mendes, 2025
"""

from __future__ import annotations

import contextlib
import inspect
import logging
import os
import re
from collections import defaultdict
from typing import TYPE_CHECKING

from PySide6.QtCore import (
    QByteArray,
    QEasingCurve,
    QEvent,
    QPropertyAnimation,
    QRect,
    QSettings,
    QSize,
    Qt,
    QTimer,
    QUrl,
    Slot,
)
from PySide6.QtGui import (
    QAction,
    QDesktopServices,
    QGuiApplication,
    QIcon,
    QKeySequence,
    QResizeEvent,
    QShortcut,
)
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QDockWidget,
    QFileDialog,
    QInputDialog,
    QLabel,
    QMenu,
    QMenuBar,
    QMessageBox,
    QPushButton,
    QTabWidget,
    QToolBar,
    QVBoxLayout,
)

import optiland.samples
from optiland._deprecation import deprecated
from optiland.optic import Optic
from optiland_gui.theme.icons import icon

from . import gui_plot_utils
from .action_manager import ActionManager
from .config import (
    APPLICATION_NAME,
    DEFAULT_TAB_POSITION,
    OPTILAND_ICON_PATH,
    ORGANIZATION_NAME,
    THEME_DARK_PATH,
)
from .help import (
    ShortcutKeyFilter,
    ShortcutSheet,
    apply_help_keys,
    collect_shortcuts,
    install_help_tooltips,
    release_help_tooltips,
)
from .layout_store import LayoutStore, clean_layout_name
from .optiland_connector import OptilandConnector
from .panel_manager import PanelManager, default_window_size
from .services import preferences as prefs
from .services.preference_apply import PreferenceApplier
from .services.size_class import SizeClass, available_geometry_for, resolve_size_class
from .theme import ThemeEngine, register_theme, unregister_theme
from .tolerancing_extras import TolerancingExtras
from .utils import logging_handler as _log_handler
from .utils.plot_theme import apply_plot_theme, set_active_palette
from .widgets.command_palette import (
    CommandPaletteWidget,
    CommandRegistry,
    PaletteCommand,
)
from .widgets.context_bar import ContextBar
from .widgets.custom_title_bar import CustomTitleBar
from .widgets.frameless_window import FramelessWindow
from .widgets.layout_popover import LayoutPopover
from .widgets.splash import package_version
from .widgets.toast import ToastManager

if TYPE_CHECKING:
    from collections.abc import Callable

    from .layout_store import StoredLayout

try:
    from .resources import resources_rc  # noqa: F401
except ImportError as e:
    import logging as _import_logging

    _import_logging.getLogger(__name__).warning(
        "Could not import resources_rc.py: %s", e
    )

# Bump when the dock arrangement changes incompatibly; saved workspace slots
# from other versions are then ignored instead of restored.
LAYOUT_VERSION = 3

logger = logging.getLogger(__name__)

#: Gallery names that the automatic CamelCase split gets wrong.
GALLERY_NAME_OVERRIDES: dict[str, str] = {
    "DoubleGauss": "Double Gauss",
    "EyepieceErfle": "Erfle eyepiece",
    "Edmund_49_847": "Edmund 49-847",
    "InfraredTripletF4": "Infrared triplet F/4",
    "NavarroWideAngleEye": "Navarro wide-angle eye",
    "ObjectiveUS008879901": "Objective US 8,879,901",
    "SingletStopSurf2": "Singlet, stop on surface 2",
}

_WORD_BREAKS = re.compile(
    r"(?<=[a-z])(?=[A-Z])"  # cooke|Triplet
    r"|(?<=[A-Z])(?=[A-Z][a-z])"  # UV|Projection
    r"|(?<=[A-Za-z])(?=\d)"  # Microscope|20x
    r"|(?<=\d)(?=[A-Z])"  # 48|Inch
)


def _display_name(cls: type) -> str:
    """Return the menu label of a gallery sample class.

    ``CookeTriplet`` becomes "Cooke triplet": the name is split at CamelCase and
    digit boundaries, the first word keeps its capital and later words are
    lower-cased unless they are acronyms or contain digits. Names the split
    cannot handle are listed in :data:`GALLERY_NAME_OVERRIDES`.

    Args:
        cls: The sample class (only ``__name__`` is read).

    Returns:
        The human-readable name.
    """
    name = cls.__name__
    if name in GALLERY_NAME_OVERRIDES:
        return GALLERY_NAME_OVERRIDES[name]
    words: list[str] = []
    for chunk in name.split("_"):
        words.extend(w for w in _WORD_BREAKS.split(chunk) if w)
    shaped = [
        w
        if i == 0 or (len(w) > 1 and w.isupper()) or any(c.isdigit() for c in w)
        else w.lower()
        for i, w in enumerate(words)
    ]
    return " ".join(shaped)


def _fit_rect(rectangle: QRect, available: QRect, minimum: QSize) -> QRect:
    """Return ``rectangle`` shrunk and moved to lie inside ``available``.

    The size never drops below ``minimum``; if the minimum itself exceeds the
    available area, the rectangle is aligned to the available top-left corner.

    Args:
        rectangle: The window's normal geometry.
        available: The screen's available geometry.
        minimum: The window's effective minimum size.

    Returns:
        The fitted rectangle.
    """
    width = max(minimum.width(), min(rectangle.width(), available.width()))
    height = max(minimum.height(), min(rectangle.height(), available.height()))
    x = max(available.left(), min(rectangle.x(), available.right() + 1 - width))
    y = max(available.top(), min(rectangle.y(), available.bottom() + 1 - height))
    return QRect(x, y, width, height)


def _stored_layout_problem(
    name: str, stored: StoredLayout | None
) -> tuple[str, str] | None:
    """Return why a layout cannot be restored, as message and severity.

    Args:
        name: Layout name, for the message.
        stored: The layout read from the store.
    """
    if stored is None:
        return f"No saved layout for {name}.", "info"
    # Layouts saved before versioning have no version and stay restorable.
    if stored.version not in (None, LAYOUT_VERSION):
        # Dock arrangements from older releases no longer match the
        # current panels; ignore them rather than restore a broken layout.
        return (
            f"{name} was saved with an older layout and was skipped. "
            "Save it again to keep your arrangement.",
            "info",
        )
    if not (
        isinstance(stored.geometry, QByteArray)
        and isinstance(stored.state, QByteArray)
        and (
            stored.terminal_state is None
            or isinstance(stored.terminal_state, QByteArray)
        )
    ):
        return f"Invalid layout data for {name}.", "warning"
    return None


class MainWindow(FramelessWindow):
    """The main application window for the Optiland GUI.

    This class orchestrates the entire graphical user interface. It initializes
    and manages all dockable widgets (like the Lens Editor and Analysis Panel),
    handles user actions through menus and toolbars, manages window layout and
    theming, and provides a scripting interface to control the application.

    Attributes:
        connector (OptilandConnector): The central connector for backend communication.
        iface (OptilandInterface): The scripting interface exposed to the Python
                                    console.
        all_managed_docks (list): A list of all dock widgets managed by the main
                                    window.
    """

    class OptilandInterface:
        """A high-level interface for controlling the Optiland GUI via scripting.

        This object is made available in the integrated Python console as 'iface',
        allowing users to programmatically interact with the main application
        components, such as opening panels, refreshing views, and accessing data.

        Args:
            main_window (MainWindow): A reference to the main application window.
        """

        def __init__(self, main_window):
            self._win = main_window

        def get_main_window(self):
            """Returns the main application window instance.

            Returns:
                MainWindow: The main QMainWindow instance.
            """
            return self._win

        def get_analysis_panel(self):
            """Returns the primary AnalysisPanel widget instance.

            Returns:
                AnalysisPanel: The main analysis panel widget.
            """
            return self._win.panel_manager.analysis_panel

        def get_lens_editor(self):
            """Returns the LensEditor widget instance.

            Returns:
                LensEditor: The lens data editor widget.
            """
            return self._win.panel_manager.lens_editor

        def get_viewer_panel(self):
            """Returns the ViewerPanel widget instance.

            Returns:
                ViewerPanel: The 2D/3D viewer panel widget.
            """
            return self._win.panel_manager.viewer_panel

        def show_lens_editor(self):
            """Brings the Lens Data Editor dock widget to the front."""
            self._win.panel_manager.lens_editor_dock.show()
            self._win.panel_manager.lens_editor_dock.raise_()

        def show_analysis_panel(self):
            """Brings the Analysis Panel dock widget to the front."""
            dock = self._win.panel_manager.analysis_dock
            dock.show()
            dock.raise_()
            # Also ensure its tab is selected
            parent_tab_widget = dock.parentWidget()
            if isinstance(parent_tab_widget, QTabWidget):
                parent_tab_widget.setCurrentWidget(dock)

        def refresh_all(self):
            """Triggers a full refresh of all GUI panels.

            This is a convenience method that emits the `opticChanged` signal from
            the connector, prompting all connected widgets to reload their data.
            """
            print("GUI refresh requested via iface.refresh_all()")
            self._win.connector.opticChanged.emit()

    DOCS_URL = "https://docs.optiland.org/"
    GITHUB_URL = "https://github.com/optiland/optiland"
    ISSUES_URL = "https://github.com/optiland/optiland/issues/new/choose"

    def __init__(self, progress: Callable[[str, float], None] | None = None):
        """Initializes the MainWindow by orchestrating the setup of all
        UI components.

        Args:
            progress: Optional callback ``progress(stage, fraction)`` called as
                start-up advances (used by the splash; the window never imports
                it).
        """
        super().__init__()
        self._progress = progress
        self._configure_window()
        self._report_progress("Loading glass catalogs", 0.35)
        self._init_core_components()
        self._report_progress("Building workspace", 0.5)
        self._init_ui()
        self._report_progress("Opening design", 0.9)
        self._finalize_setup()
        self._report_progress("Opening design", 1.0)

    def _report_progress(self, stage: str, fraction: float) -> None:
        """Forward a start-up stage to the progress callback, if any."""
        if self._progress is not None:
            self._progress(stage, fraction)

    def _init_ui(self):
        """Initializes the main UI components, panels, docks, and toolbars."""
        self.panel_manager.create_all_panels(self)
        self.tolerancing_extras = None
        if self.panel_manager.tolerancing_service is not None:
            self.tolerancing_extras = TolerancingExtras(self, self.panel_manager)
        self.action_manager.create_all_actions()
        self._setup_menus_and_toolbars()
        self._setup_layout()

    def _configure_window(self):
        """Sets up the main window's flags, title, and geometry."""
        self.setWindowTitle("Optiland GUI")
        self.setWindowIcon(QIcon(OPTILAND_ICON_PATH))
        screen = QGuiApplication.primaryScreen()
        if screen is not None:
            available = screen.availableGeometry()
            width, height = default_window_size(available.width(), available.height())
            width, height = (
                min(width, available.width()),
                min(height, available.height()),
            )
            self.setGeometry(
                available.x() + (available.width() - width) // 2,
                available.y() + (available.height() - height) // 2,
                width,
                height,
            )
        else:
            self.setGeometry(100, 100, 1600, 900)
        self.setTabPosition(Qt.AllDockWidgetAreas, DEFAULT_TAB_POSITION)

    def _init_core_components(self):
        """Initializes non-UI core components like settings, the connector,
        and the scripting interface."""
        self.current_theme_path = THEME_DARK_PATH
        self._ensure_theme_engine()
        self.analysis_panels = []
        self.settings = QSettings(ORGANIZATION_NAME, APPLICATION_NAME)
        self.pref_applier = PreferenceApplier(self)
        self.next_save_slot_index = self.settings.value(
            "Layouts/NextSaveSlot", 1, type=int
        )
        self.connector = OptilandConnector()
        self.iface = self.OptilandInterface(self)
        self.panel_manager = PanelManager(self, self.connector)
        self._reclassify_timer = QTimer(self)
        self._reclassify_timer.setSingleShot(True)
        self._reclassify_timer.setInterval(150)
        self._reclassify_timer.timeout.connect(self._on_reclassify_timeout)
        self._connected_screen = None
        self._screen_signals_connected = False
        self.panel_manager.size_class = self._resolve_window_size_class()
        self.action_manager = ActionManager(self, self.connector)
        self.about_dialog = None
        # These are initialised after the window is shown (needs parent geometry)
        self.toast_manager: ToastManager | None = None
        self.command_palette: CommandPaletteWidget | None = None
        self.command_registry = CommandRegistry.instance()

    def _setup_menus_and_toolbars(self):
        """Creates and populates the main menu bar, custom title bar, and toolbars."""
        # Main Menu Bar
        self._actual_menu_bar_instance = QMenuBar(self)
        self._populate_main_menu_bar(self._actual_menu_bar_instance)

        # Custom Title Bar
        self.custom_title_bar_widget = CustomTitleBar(
            self._actual_menu_bar_instance, self
        )
        self.custom_title_bar_widget.minimize_requested.connect(self.showMinimized)
        self.custom_title_bar_widget.maximize_restore_requested.connect(
            self._handle_maximize_restore
        )
        self.custom_title_bar_widget.close_requested.connect(self.close)
        self.custom_title_bar_widget.settings_requested.connect(self.show_settings)
        self.custom_title_bar_widget.set_file_actions(
            self.action_manager.get_action("open"),
            self.action_manager.get_action("save"),
        )

        self.title_bar_as_toolbar = QToolBar("CustomTitleBarToolbar")
        self.title_bar_as_toolbar.setObjectName("CustomTitleBarToolbar")
        self.title_bar_as_toolbar.setMovable(False)
        self.title_bar_as_toolbar.setFloatable(False)
        self.title_bar_as_toolbar.addWidget(self.custom_title_bar_widget)
        self.addToolBar(Qt.TopToolBarArea, self.title_bar_as_toolbar)

        # Per-workspace context bar (replaces the global quick-actions toolbar)
        self.context_bar = ContextBar(self.action_manager.get_action)
        self.addToolBarBreak(Qt.TopToolBarArea)
        self.addToolBar(Qt.TopToolBarArea, self.context_bar)
        self.context_bar.set_workspace("design")
        sidebar = self.panel_manager.sidebar_content_widget
        sidebar.selectionChanged.connect(self.context_bar.set_workspace)
        sidebar.layoutRequested.connect(self.show_layout_popover)
        sidebar.settingsRequested.connect(self.show_settings)
        self.layout_popover = LayoutPopover(self, self)

    def _setup_layout(self):
        """Set up a dock-only workspace with one separator beside navigation."""
        from .panel_manager import DEFAULT_WORKSPACE

        # An empty central widget creates two adjacent dock-area separators.
        self.setDockNestingEnabled(True)
        self.panel_manager.activate_workspace(DEFAULT_WORKSPACE, use_saved=True)
        # First-launch presentation is separate from layout recovery commands.
        viewer_panel = self.panel_manager.viewer_panel
        if viewer_panel.viewer2D and hasattr(viewer_panel.viewer2D, "plot_optic"):
            viewer_panel.viewer2D.plot_optic()
        if viewer_panel.viewer3D and hasattr(viewer_panel.viewer3D, "render_optic"):
            viewer_panel.viewer3D.render_optic()

    def _finalize_setup(self):
        """Applies stylesheets, connects signals, and sets the initial UI state."""
        self.pref_applier.apply_startup()
        self.load_stylesheets()
        dark_theme_action = self.action_manager.get_action("dark_theme")
        light_theme_action = self.action_manager.get_action("light_theme")
        if dark_theme_action and light_theme_action:
            dark_theme_action.setChecked(self.current_theme_path == THEME_DARK_PATH)
            light_theme_action.setChecked(self.current_theme_path != THEME_DARK_PATH)

        self.panel_manager.connect_signals()

        self.connector.opticLoaded.connect(self._update_project_name_in_title_bar)
        self.connector.opticChanged.connect(self._update_project_name_in_title_bar)
        self.connector.modifiedStateChanged.connect(
            self._update_project_name_in_title_bar
        )

        # Toast manager — must be created after the window exists
        self.toast_manager = ToastManager(self)
        # Expose on connector so services can call it
        self.connector.toast_manager = self.toast_manager
        from optiland_gui.widgets.file_operation_status import FileOperationStatus

        self.file_operation_status = FileOperationStatus(
            self.connector.file_operations, self
        )
        self.statusBar().addWidget(self.file_operation_status, 1)

        from optiland_gui.services.health_service import HealthService
        from optiland_gui.widgets.health_indicator import HealthIndicator

        self.health_service = HealthService(self.connector, self)
        self.panel_manager.dash_panel.set_health_service(self.health_service)
        self.health_indicator = HealthIndicator(self)
        self.statusBar().addPermanentWidget(self.health_indicator)
        self.health_service.updated.connect(self.health_indicator.set_checks)
        self.health_service.computing.connect(self.health_indicator.set_computing)
        self.health_indicator.issueClicked.connect(self._on_health_issue_clicked)
        self.connector.file_operations.completed.connect(
            self._update_project_name_in_title_bar
        )
        self.connector.file_operations.candidate_conflict.connect(
            self._resolve_file_candidate
        )

        # Logging handler: route Python WARNING+ to toasts
        self._gui_log_handler = _log_handler.install(self.toast_manager)

        # Command palette (Ctrl+K)
        self.command_palette = CommandPaletteWidget(
            self, self.command_registry, self.settings
        )
        palette_shortcut = QShortcut(QKeySequence("Ctrl+K"), self)
        palette_shortcut.activated.connect(self.command_palette.toggle)

        # Register commands
        self._register_palette_commands()

        # Help: rich tooltips, keyboard shortcut sheet and its ``?`` key
        self._shortcut_sheet: ShortcutSheet | None = None
        self._help_filter = install_help_tooltips()
        shortcuts_action = self.action_manager.get_action("shortcuts")
        if shortcuts_action is not None:
            shortcuts_action.setToolTip("")
            shortcuts_action.setEnabled(True)
            shortcuts_action.triggered.connect(self.show_shortcut_sheet)
        self._shortcut_key_filter = ShortcutKeyFilter(self.show_shortcut_sheet, self)
        # On the window, not the application: unhandled key presses propagate
        # up to it, and an application-wide Python filter crashes PySide6 on
        # C++-internal objects (QtWebEngine children) under construction.
        self.installEventFilter(self._shortcut_key_filter)
        apply_help_keys(self)

        self._initial_narrow_check_done = False
        self._update_project_name_in_title_bar()
        self._start_home()
        if self.connector.get_optic() is not None:
            self.health_service.schedule()

    @Slot(dict)
    def _on_health_issue_clicked(self, issue: dict) -> None:
        """Select the affected surface in Lens Editor when an issue is clicked."""
        surfaces = issue.get("surfaces") or []
        if not surfaces:
            return
        self.show_workspace("design")
        dock = getattr(self.panel_manager, "lens_editor_dock", None)
        if dock is not None:
            dock.show()
            dock.raise_()
        editor = getattr(self.panel_manager, "lens_editor", None)
        table = getattr(editor, "tableWidget", None)
        if table is not None:
            surface_idx = int(surfaces[0])
            mapper = getattr(editor, "map_surface_index_to_ui_row", None)
            row = mapper(surface_idx) if callable(mapper) else surface_idx
            if row is not None and 0 <= row < table.rowCount():
                table.selectRow(row)
                item = table.item(row, 0)
                if item is not None:
                    table.scrollToItem(item)

    def _start_home(self) -> None:
        """Wire the Home page and open the start-up workspace."""
        from .home_controller import HomeController

        self.home_controller = HomeController(
            self, self.panel_manager.home_panel, recent_menu=self._recent_menu
        )
        from .services.recovery import RecoveryService

        self.recovery = RecoveryService(self.connector, parent=self)
        self.home_controller.attach_recovery(self.recovery)
        launch = self.home_controller.launch_workspace()
        if launch is not None:
            self.panel_manager.activate_workspace(launch)

    def _apply_revised_default_dock_layout(self):
        """Applies the default docking layout to the main window.

        This function arranges the dock widgets in a predefined layout, splitting
        and tabbing them to create a functional and organized user interface.
        This is called on first launch and when resetting the layout.
        """
        self.panel_manager.setup_default_layout()

    def showEvent(self, event: QResizeEvent):
        """Handles the window show event.

        This overridden method performs initial setup tasks the first time the
        window is shown, such as adjusting the sidebar's collapsed state based
        on the initial window width.

        Args:
            event: The QShowEvent.
        """
        super().showEvent(event)
        if not self._initial_narrow_check_done:
            self._initial_narrow_check_done = True
            self._connect_screen_signals()
            self._fit_to_screen()
            # The window now has its real size; re-classify if needed and
            # make dock proportions follow it.
            if not self.panel_manager.set_size_class(self._resolve_window_size_class()):
                self.panel_manager.apply_workspace_sizes()

        dark_theme_action = self.action_manager.get_action("dark_theme")
        light_theme_action = self.action_manager.get_action("light_theme")
        if dark_theme_action and light_theme_action:
            is_dark = self.current_theme_path == THEME_DARK_PATH
            dark_theme_action.setChecked(is_dark)
            light_theme_action.setChecked(not is_dark)

    def _populate_main_menu_bar(self, menu_bar: QMenuBar):
        """Populates the main menu bar with actions and sub-menus.

        Args:
            menu_bar: The QMenuBar instance to populate.
        """
        am = self.action_manager
        file_menu = menu_bar.addMenu("&File")
        file_menu.addActions(am.get_actions("new", "open"))
        self._populate_sample_menu(file_menu.addMenu("Open &sample"))
        recent_menu = file_menu.addMenu("Open &recent")
        self._recent_menu = recent_menu
        file_menu.addActions(am.get_actions("save", "save_as"))
        file_menu.addSeparator()
        import_menu = file_menu.addMenu("&Import")
        import_menu.addActions(am.get_actions("import_zemax", "import_codev"))
        export_menu = file_menu.addMenu("&Export")
        export_menu.addActions(am.get_actions("export_zemax", "export_codev"))
        if getattr(self, "tolerancing_extras", None) is not None:
            export_menu.addAction(self.tolerancing_extras.report_action)
        file_menu.addSeparator()
        file_menu.addAction(am.get_action("exit"))

        edit_menu = menu_bar.addMenu("&Edit")
        edit_menu.addActions(am.get_actions("undo", "redo"))

        view_menu = menu_bar.addMenu("&View")
        view_menu.addActions(am.get_actions("dock_all", "reset_layout"))
        if getattr(self, "tolerancing_extras", None) is not None:
            view_menu.addAction(self.tolerancing_extras.heat_action)
        self._populate_workspace_menu(view_menu.addMenu("&Workspace"))
        view_menu.addSeparator()
        theme_menu = view_menu.addMenu("&Theme")
        theme_menu.addActions(am.get_actions("dark_theme", "light_theme"))
        view_menu.addSeparator()

        view_menu.addSeparator()

        # Add toggle actions for all managed docks
        if hasattr(self, "panel_manager"):
            for dock in self.panel_manager.get_all_docks():
                if dock and dock.toggleViewAction():
                    # Create a friendlier name for the menu
                    action_text = f"Toggle {dock.windowTitle()}"
                    if "Sidebar" in dock.objectName():
                        action_text = "Toggle Navigation Sidebar"
                    dock.toggleViewAction().setText(action_text)
                    view_menu.addAction(dock.toggleViewAction())

        run_menu = menu_bar.addMenu("&Run")
        run_menu.addActions(
            am.get_actions("run_analysis", "run_optimize", "run_tolerancing")
        )
        run_menu.addSeparator()
        run_menu.addAction(am.get_action("stop_all"))

        help_menu = menu_bar.addMenu("&Help")
        help_menu.addActions(am.get_actions("docs", "shortcuts", "report_issue"))
        help_menu.addSeparator()
        help_menu.addActions(am.get_actions("github", "about"))

    def _populate_workspace_menu(self, menu) -> None:
        """Expose arrangement and named saved-workspace controls in View."""
        am = self.action_manager
        for name, spec in self.panel_manager.workspaces.items():
            action = menu.addAction(spec.title)
            action.triggered.connect(
                lambda checked=False, key=name: self.panel_manager.activate_workspace(
                    key
                )
            )
        menu.addSeparator()
        menu.addActions(
            am.get_actions("arrange_two_panes", "arrange_four_panes", "equalize_panes")
        )
        menu.addSeparator()
        self._workspace_slot_menus = {}
        for slot in (1, 2):
            name = self._workspace_name(slot).replace("&", "&&")
            slot_menu = menu.addMenu(f"&{slot}: {name}")
            slot_menu.addActions(
                am.get_actions(
                    f"load_layout_{slot}",
                    f"save_layout_{slot}",
                    f"rename_layout_{slot}",
                )
            )
            self._workspace_slot_menus[slot] = slot_menu
        menu.addSeparator()
        scripts = menu.addMenu("&Scripts Terminal")
        terminal = self.panel_manager.python_terminal
        for dock in (terminal.editor_dock, terminal.console_dock):
            action = dock.toggleViewAction()
            scripts.addAction(action)
            action.triggered.connect(
                lambda checked, panel=dock: self._show_terminal_pane(panel, checked)
            )

    def _show_terminal_pane(self, dock: QDockWidget, checked: bool) -> None:
        """Show a requested script pane together with its outer terminal panel."""
        if checked:
            self.panel_manager.terminal_dock.show()
            self.panel_manager.terminal_dock.raise_()
            dock.raise_()

    def _handle_maximize_restore(self) -> None:
        """Toggle between maximized and normal window states."""
        if self.isMaximized():
            self.showNormal()
        else:
            self.showMaximized()

    def changeEvent(self, event: QEvent) -> None:
        """Update the maximize button state when the window state changes."""
        super().changeEvent(event)
        if event.type() == QEvent.Type.WindowStateChange and (
            hasattr(self, "custom_title_bar_widget") and self.custom_title_bar_widget
        ):
            self.custom_title_bar_widget.update_maximize_button_state(
                self.isMaximized()
            )

    def _ensure_theme_engine(self) -> ThemeEngine:
        """Create and register this window's :class:`ThemeEngine` on first use.

        Returns:
            The window's theme engine (dark, palette A, compact by default).
        """
        engine = getattr(self, "theme_engine", None)
        if engine is None:
            engine = self.theme_engine = ThemeEngine(mode="dark")
            register_theme(engine)
            self.destroyed.connect(lambda *_, eng=engine: unregister_theme(eng))
        return engine

    def load_stylesheets(self) -> None:
        """Render the theme for the current mode and apply it.

        The mode is derived from :attr:`current_theme_path` on every call;
        anything other than the dark identifier selects light.
        """
        is_dark = self.current_theme_path == THEME_DARK_PATH
        engine = self._ensure_theme_engine()
        engine.set_mode("dark" if is_dark else "light")
        style_str = engine.render_qss()
        self.setStyleSheet(style_str)

        theme_name = "dark" if is_dark else "light"
        self.panel_manager.sidebar.toggleViewAction().setIcon(
            icon("menu", mode=theme_name)
        )
        set_active_palette(engine.palette)
        gui_plot_utils.apply_gui_matplotlib_styles(theme=theme_name)
        # Token rcParams go after the optiland theme so they win.
        apply_plot_theme(is_dark)

        if hasattr(self, "custom_title_bar_widget"):
            self.custom_title_bar_widget.setStyleSheet(style_str)
            self.custom_title_bar_widget.update_theme_icons(theme_name)
        self.action_manager.refresh_icons()
        rail = getattr(
            getattr(self, "panel_manager", None), "sidebar_content_widget", None
        )
        if rail is not None:
            rail.update_icons(theme_name)

        dark_theme_action = self.action_manager.get_action("dark_theme")
        light_theme_action = self.action_manager.get_action("light_theme")
        if dark_theme_action and light_theme_action:
            dark_theme_action.setChecked(is_dark)
            light_theme_action.setChecked(not is_dark)

    def _update_project_name_in_title_bar(self) -> None:
        """Show ``name •`` (dirty) or ``name`` in the title bar.

        A design without a file is called *Untitled*; the tooltip carries the
        full path.
        """
        if hasattr(self, "custom_title_bar_widget") and self.custom_title_bar_widget:
            current_file = self.connector.get_current_filepath()
            name = os.path.basename(current_file) if current_file else "Untitled"
            if self.connector.is_modified():
                name += " \u2022"
            self.custom_title_bar_widget.set_project_name(
                name, os.path.abspath(current_file) if current_file else "Not saved yet"
            )

    def animate_dock_toggle(
        self, dock_widget: QDockWidget, show_state_after_toggle: bool
    ) -> None:
        """Set dock visibility immediately and bring shown panels to the front.

        This scripting entry point preserves the dock's size constraints. View
        menu actions use Qt's native ``toggleViewAction`` visibility handling.

        Args:
            dock_widget: The dock widget to show or hide.
            show_state_after_toggle: ``True`` to show, ``False`` to hide.
        """
        dock_widget.setVisible(show_state_after_toggle)
        if show_state_after_toggle:
            dock_widget.raise_()

    @Slot(str)
    def switch_theme(self, theme_path: str) -> None:
        """Switch the application theme to *theme_path*.

        Args:
            theme_path: Path to the QSS theme file to apply.
        """
        if theme_path != self.current_theme_path:
            self.current_theme_path = theme_path
            self.load_stylesheets()
            theme_name = "dark" if "dark" in theme_path else "light"

            if hasattr(self, "panel_manager"):
                self.panel_manager.update_theme(theme_name)
            if hasattr(self, "custom_title_bar_widget"):
                self.custom_title_bar_widget.update_theme_icons(theme_name)

    @Slot()
    def refresh_all_gui_panels(self) -> None:
        """Re-emit :attr:`opticChanged` to refresh all connected panels."""
        self.connector.opticChanged.emit()

    @Slot()
    def new_system_action(self) -> None:
        """Slot for the *New System* action."""
        if not self._confirm_discard_changes():
            return
        self.connector.new_system()
        self._update_project_name_in_title_bar()
        logger.debug("New System action triggered")

    @Slot()
    def open_system_action(self) -> None:
        """Slot for the *Open System* action — shows a file chooser dialog."""
        if not self._confirm_discard_changes():
            return
        filepath, _ = QFileDialog.getOpenFileName(
            self,
            "Open Optiland System",
            "",
            "Optiland JSON Files (*.json);;Zemax Files (*.zmx);;All Files (*)",
        )
        if filepath:
            self.connector.file_operations.request_load(filepath)
            self._update_project_name_in_title_bar()
            logger.debug("Open System action triggered: %s", filepath)

    @Slot()
    def save_system_action(self) -> None:
        """Slot for the *Save System* action — saves to the current file path."""
        current_path = self.connector.get_current_filepath()
        if current_path:
            self.connector.save_optic_to_file(current_path)
            self.home_controller.after_save(current_path)
            self._update_project_name_in_title_bar()
            logger.debug("Save System action triggered: %s", current_path)
        else:
            self.save_system_as_action()

    @Slot()
    def save_system_as_action(self) -> None:
        """Slot for *Save System As* — prompts for a file path."""
        filepath, selected_filter = QFileDialog.getSaveFileName(
            self,
            "Save Optiland System As...",
            "",
            "Optiland JSON Files (*.json);;All Files (*)",
        )
        if filepath:
            if (
                not filepath.lower().endswith(".json")
                and "(*.json)" in selected_filter.split(";;")[0]
            ):
                filepath += ".json"
            self.connector.save_optic_to_file(filepath)
            self.home_controller.after_save(filepath)
            self._update_project_name_in_title_bar()
            logger.debug("Save System As action triggered: %s", filepath)

    def _confirm_discard_changes(self) -> bool:
        """Offer to save unsaved changes before they are replaced or closed.

        Returns:
            ``True`` if the caller may go on (saved, discarded or nothing to
            save), ``False`` if the user cancelled or the save did not finish.
        """
        if not self.connector.is_modified():
            return True
        path = self.connector.get_current_filepath()
        name = os.path.basename(path) if path else "Untitled"
        edits = self.connector.edits_since_save()
        buttons = QMessageBox.StandardButton
        reply = QMessageBox.question(
            self,
            "Unsaved changes",
            f"Save changes to {name}?\n\n"
            f"{edits} edit{'s' if edits != 1 else ''} since last save",
            buttons.Save | buttons.Discard | buttons.Cancel,
            buttons.Save,
        )
        if reply == buttons.Save:
            self.save_system_action()
            return not self.connector.is_modified()
        return reply == buttons.Discard

    @Slot()
    def import_zemax_action(self):
        """Show a file dialog and import a Zemax .zmx file."""
        if not self._confirm_discard_changes():
            return
        filepath, _ = QFileDialog.getOpenFileName(
            self,
            "Import Zemax File",
            "",
            "Zemax Files (*.zmx);;All Files (*)",
        )
        if filepath:
            self.connector.file_operations.request_load(filepath, "zemax")
            self._update_project_name_in_title_bar()

    @Slot()
    def import_codev_action(self):
        """Show a file dialog and import a CODE V .seq file."""
        if not self._confirm_discard_changes():
            return
        filepath, _ = QFileDialog.getOpenFileName(
            self,
            "Import CODE V File",
            "",
            "CODE V Files (*.seq);;All Files (*)",
        )
        if filepath:
            self.connector.file_operations.request_load(filepath, "codev")
            self._update_project_name_in_title_bar()

    @Slot()
    def export_zemax_action(self):
        """Show a file dialog and export the current system as a Zemax .zmx file."""
        filepath, _ = QFileDialog.getSaveFileName(
            self,
            "Export to Zemax",
            "",
            "Zemax Files (*.zmx);;All Files (*)",
        )
        if filepath:
            if not filepath.lower().endswith(".zmx"):
                filepath += ".zmx"
            self.connector.export_zemax(filepath)

    @Slot()
    def export_codev_action(self):
        """Show a file dialog and export the current system as a CODE V .seq file."""
        filepath, _ = QFileDialog.getSaveFileName(
            self,
            "Export to CODE V",
            "",
            "CODE V Files (*.seq);;All Files (*)",
        )
        if filepath:
            if not filepath.lower().endswith(".seq"):
                filepath += ".seq"
            self.connector.export_codev(filepath)

    @Slot()
    def export_tolerance_report_action(self) -> None:
        """Write the tolerancing report as HTML or PDF."""
        if self.tolerancing_extras is not None:
            self.tolerancing_extras.export_report()

    @Slot()
    def show_shortcut_sheet(self) -> None:
        """Open the keyboard shortcut cheat sheet (regenerated on each open)."""
        if self._shortcut_sheet is not None:
            self._shortcut_sheet.close()
            self._shortcut_sheet.deleteLater()
        self._shortcut_sheet = ShortcutSheet(collect_shortcuts(self), self)
        self._shortcut_sheet.show()

    def about_action(self):
        if not self.about_dialog:
            self.about_dialog = QDialog(self)
            self.about_dialog.setWindowTitle("About Optiland")
            layout = QVBoxLayout(self.about_dialog)
            about_text = QLabel(
                "<p><b>Optiland</b></p>"
                "<p>A modern interface for the Optiland optical simulation package.</p>"
                f"<p>Version: {package_version() or 'unknown'}</p>"
                "<p>Built with PySide6.</p>"
                "<hr>"
                "<p><b>Icon Copyright Notice:</b></p>"
                "<p>Icons are provided under the MIT License.</p>"
                "<p>Copyright (c) 2020-2024 Paweł Kuna</p>"
            )
            about_text.setTextFormat(Qt.TextFormat.RichText)
            about_text.setAlignment(Qt.AlignmentFlag.AlignCenter)
            layout.addWidget(about_text)
            ok_button = QPushButton("OK")
            ok_button.clicked.connect(self.about_dialog.accept)
            layout.addWidget(ok_button, alignment=Qt.AlignmentFlag.AlignCenter)
            self.about_dialog.setLayout(layout)
            self.about_dialog.setMinimumSize(350, 220)
            self.about_dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
            self.about_dialog.setWindowOpacity(0.0)
            self.about_dialog_animation = QPropertyAnimation(
                self.about_dialog, b"windowOpacity"
            )
            self.about_dialog_animation.setDuration(300)
            self.about_dialog_animation.setStartValue(0.0)
            self.about_dialog_animation.setEndValue(1.0)
            self.about_dialog_animation.setEasingCurve(QEasingCurve.InOutQuad)
            self.about_dialog_animation.start(
                QPropertyAnimation.DeletionPolicy.DeleteWhenStopped
            )
        self.about_dialog.exec()

    @Slot()
    def reset_windows_action(self) -> None:
        """Reset the dock layout to the application default."""
        logger.debug("Reset Windows action triggered.")
        self.panel_manager.clear_saved_auto_layouts()
        self._apply_revised_default_dock_layout()

    @Slot()
    def arrange_two_panes(self) -> None:
        """Arrange design/viewer and analysis tools into two tabbed columns."""
        self.panel_manager.arrange_workspace("two_panes")

    @Slot()
    def arrange_four_panes(self) -> None:
        """Arrange design, viewer, analysis and scripts into four split panes."""
        self.panel_manager.arrange_workspace("four_panes")

    @Slot()
    def equalize_panes(self) -> None:
        """Balance visible outer and nested script panes within Qt constraints."""
        self.panel_manager.equalize_workspace()

    # ------------------------------------------------------------------
    # Named layouts
    # ------------------------------------------------------------------

    @property
    def layout_store(self) -> LayoutStore:
        """The named-layout store backed by this window's settings."""
        store = getattr(self, "_layout_store", None)
        if store is None:
            store = self._layout_store = LayoutStore(self.settings)
            store.migrate_legacy_slots(LAYOUT_VERSION)
        return store

    def _workspace_name(self, slot_number: int) -> str:
        return self.settings.value(
            f"Layouts/Config{slot_number}Name", f"Workspace {slot_number}", type=str
        )

    def _refresh_workspace_actions(self) -> None:
        self.action_manager.update_layout_actions()
        for slot, menu in getattr(self, "_workspace_slot_menus", {}).items():
            name = self._workspace_name(slot).replace("&", "&&")
            menu.setTitle(f"&{slot}: {name}")
        if getattr(self, "command_registry", None) is not None:
            self._register_workspace_commands()

    def named_layout_names(self) -> list[str]:
        """Return the names of the saved layouts."""
        return self.layout_store.names()

    def save_named_layout(self, name: str) -> bool:
        """Save the current window and script-dock layout under *name*.

        Args:
            name: Layout name; an existing layout of that name is replaced.

        Returns:
            ``True`` if the layout was saved.
        """
        name = clean_layout_name(name)
        if not name:
            return False
        self.layout_store.write(
            name,
            self.saveGeometry(),
            self.saveState(),
            self.panel_manager.python_terminal.dock_area.saveState(),
            LAYOUT_VERSION,
        )
        self._refresh_workspace_actions()
        if self.toast_manager:
            self.toast_manager.notify(f"Layout saved \u2014 {name}", "success")
        return True

    def prompt_save_named_layout(self) -> None:
        """Ask for a name and save the current layout under it."""
        name, accepted = QInputDialog.getText(
            self, "Save Layout", "Name for this layout:"
        )
        if accepted and name.strip():
            self.save_named_layout(name)

    def load_named_layout(self, name: str) -> bool:
        """Restore the layout saved as *name*, rolling back a failed restore.

        Args:
            name: Layout name.

        Returns:
            ``True`` if the layout was restored.
        """
        return self._restore_stored_layout(name)

    def prompt_rename_named_layout(self, name: str) -> None:
        """Ask for a new name for the layout *name* and rename it."""
        new, accepted = QInputDialog.getText(
            self, "Rename Layout", f"New name for {name}:", text=name
        )
        if accepted:
            self.rename_named_layout(name, new)

    def rename_named_layout(self, old: str, new: str) -> bool:
        """Rename a saved layout (and the legacy slot name that points at it).

        Args:
            old: Existing layout name.
            new: New name; must be non-empty and unused.

        Returns:
            ``True`` if the layout was renamed.
        """
        new = clean_layout_name(new)
        if not new or not self.layout_store.rename(old, new):
            return False
        for slot in (1, 2):
            if self._workspace_name(slot) == old:
                self.settings.setValue(f"Layouts/Config{slot}Name", new)
        self._refresh_workspace_actions()
        return True

    def delete_named_layout(self, name: str) -> None:
        """Delete the saved layout *name*."""
        self.layout_store.delete(name)
        self._refresh_workspace_actions()

    def rename_layout_slot(self, slot_number: int) -> None:
        """Rename one of the two original workspace layouts."""
        if slot_number not in (1, 2):
            raise ValueError(f"Unknown workspace slot: {slot_number}")
        old = self._workspace_name(slot_number)
        name, accepted = QInputDialog.getText(
            self,
            "Rename Workspace",
            f"Name for workspace {slot_number}:",
            text=old,
        )
        name = clean_layout_name(name) if accepted else ""
        if name:
            self.settings.setValue(f"Layouts/Config{slot_number}Name", name)
            self.layout_store.rename(old, name)
            self._refresh_workspace_actions()

    def save_named_layout_slot(self, slot_number: int) -> None:
        """Save to a specific workspace without changing the alternating save slot."""
        if slot_number not in (1, 2):
            raise ValueError(f"Unknown workspace slot: {slot_number}")
        self.save_named_layout(self._workspace_name(slot_number))

    @Slot()
    def save_layout_slot(self):
        target_slot = self.next_save_slot_index
        self.save_named_layout_slot(target_slot)
        self.next_save_slot_index = 2 if target_slot == 1 else 1
        self.settings.setValue("Layouts/NextSaveSlot", self.next_save_slot_index)
        self._refresh_workspace_actions()
        logger.debug(
            "Layout saved to slot %d. Next save will be slot %d.",
            target_slot,
            self.next_save_slot_index,
        )

    def _load_layout_from_slot(self, slot_number):
        """Restore the layout the legacy workspace slot now stands for."""
        if slot_number not in (1, 2):
            raise ValueError(f"Unknown workspace slot: {slot_number}")
        return self._restore_stored_layout(self._workspace_name(slot_number))

    def _restore_stored_layout(self, name: str) -> bool:
        """Restore outer and optional nested layout, rolling back failed restores."""
        stored = self.layout_store.read(name)
        problem = _stored_layout_problem(name, stored)
        if problem is not None:
            if self.toast_manager:
                self.toast_manager.notify(*problem)
            return False
        updates_enabled = self.updatesEnabled()
        self.setUpdatesEnabled(False)
        try:
            if not self._apply_stored_layout(stored):
                logger.warning("Failed to restore layout %r.", name)
                if self.toast_manager:
                    self.toast_manager.notify(
                        f"Could not restore {name}; the current workspace was kept.",
                        "warning",
                    )
                return False
            # A layout saved on a larger monitor must not leave the
            # window taller or wider than this screen.
            self._fit_to_screen()
            if self.toast_manager:
                self.toast_manager.notify(
                    f"Workspace restored \u2014 {name}", "success"
                )
            return True
        finally:
            self.setUpdatesEnabled(updates_enabled)

    def _apply_stored_layout(self, stored: StoredLayout) -> bool:
        """Apply a layout; put the current one back if Qt rejects a part of it."""
        terminal = self.panel_manager.python_terminal.dock_area
        previous_geometry, previous_state = (
            self.saveGeometry(),
            self.saveState(),
        )
        previous_rectangle = self.geometry()
        previous_window_state = self.windowState()
        previous_normal_rectangle = self.normalGeometry()
        previous_terminal = terminal.saveState()
        restored = self.restoreGeometry(stored.geometry) and self.restoreState(
            stored.state
        )
        if restored and stored.terminal_state is not None:
            restored = terminal.restoreState(stored.terminal_state)
        if restored:
            return True
        self.restoreGeometry(previous_geometry)
        self.restoreState(previous_state)
        terminal.restoreState(previous_terminal)
        # Retain the active state and the user's original normal
        # rectangle; restoreGeometry can clamp that rectangle.
        if previous_window_state & (Qt.WindowMaximized | Qt.WindowFullScreen):
            self.setWindowState(Qt.WindowNoState)
            self.setGeometry(previous_normal_rectangle)
            self.setWindowState(previous_window_state)
        else:
            self.setGeometry(previous_rectangle)
        return False

    def reset_workspace_action(self) -> None:
        """Re-dock and re-size the panels of the active workspace."""
        name = self.panel_manager.current_workspace
        if name is None or name not in self.panel_manager.workspaces:
            self.reset_windows_action()
            return
        self.panel_manager.activate_workspace(name)

    @Slot()
    def show_layout_popover(self) -> None:
        """Open the layout popover next to the rail's Layout button."""
        anchor = self.panel_manager.sidebar_content_widget.layout_button
        self.layout_popover.popup_above(anchor)

    def _fit_to_screen(self) -> None:
        """Keep the normal window geometry inside the screen's available area.

        Maximized and full-screen windows are left to the window manager.
        """
        if self.windowState() & (Qt.WindowMaximized | Qt.WindowFullScreen):
            return
        screen = self.screen() or QGuiApplication.primaryScreen()
        if screen is None:
            return
        minimum, _ = self._size_limits()
        fitted = _fit_rect(self.geometry(), screen.availableGeometry(), minimum)
        if fitted != self.geometry():
            self.setGeometry(fitted)

    @Slot()
    def load_layout_1_slot(self) -> None:
        """Load the first workspace layout (the migrated legacy slot 1)."""
        logger.debug("Loading layout from slot 1.")
        self._load_layout_from_slot(1)

    @Slot()
    def load_layout_2_slot(self) -> None:
        """Load the second workspace layout (the migrated legacy slot 2)."""
        logger.debug("Loading layout from slot 2.")
        self._load_layout_from_slot(2)

    # ------------------------------------------------------------------
    # Run menu and help links
    # ------------------------------------------------------------------

    def open_url_action(self, url: str) -> None:
        """Open *url* in the default browser.

        Args:
            url: The address to open.
        """
        QDesktopServices.openUrl(QUrl(url))

    def show_workspace(self, name: str) -> None:
        """Open a workspace unless it is already shown.

        Args:
            name: Workspace key.
        """
        manager = self.panel_manager
        if manager.current_workspace != name and name in manager.workspaces:
            manager.activate_workspace(name)

    @Slot()
    def run_analysis_action(self) -> None:
        """Show the Analysis workspace and run the selected analysis (F5)."""
        self.show_workspace("analysis")
        self.panel_manager.analysis_panel.btnRun.click()

    @Slot()
    def run_optimize_action(self) -> None:
        """Show the Optimization workspace and start the optimizer (F6)."""
        self.show_workspace("optimization")
        self.panel_manager.optimization_panel.run_action.trigger()

    @Slot()
    def run_tolerancing_action(self) -> None:
        """Show the Tolerancing workspace and run the sensitivity analysis (F7)."""
        panel = getattr(self.panel_manager, "tolerancing_panel", None)
        if panel is None:
            return
        self.show_workspace("tolerancing")
        panel.btnSensitivity.click()

    @Slot()
    def stop_all_action(self) -> None:
        """Stop every running calculation (Shift+F5)."""
        for key in ("analysis_stop", "optimization_stop", "tolerancing_stop"):
            action = self.action_manager.get_action(key)
            if action is not None and action.isEnabled():
                action.trigger()

    def closeEvent(self, event: QEvent) -> None:
        """Revoke calculations and wait asynchronously before destroying Qt owners."""
        if not getattr(self, "_calculation_shutdown_complete", False):
            event.ignore()
            if (
                not getattr(self, "_calculation_shutdown_requested", False)
                and self._confirm_discard_changes()
            ):
                self._calculation_shutdown_requested = True
                lanes = [self.connector.calculation_jobs]
                tolerancing = getattr(self.connector, "tolerancing_lane", None)
                if tolerancing is not None:
                    lanes.append(tolerancing)
                self._running_lanes = len(lanes)
                for lane in lanes:
                    lane.stopped.connect(self._calculations_stopped)
                    lane.shutdown()
            return
        logger.debug("Closing application.")
        if hasattr(self, "panel_manager"):
            self.panel_manager.save_current_auto_layout()
        help_filter = getattr(self, "_help_filter", None)
        if help_filter is not None:
            release_help_tooltips(help_filter)
        shortcut_filter = getattr(self, "_shortcut_key_filter", None)
        if shortcut_filter is not None:
            self.removeEventFilter(shortcut_filter)
        home_controller = getattr(self, "home_controller", None)
        if home_controller is not None:
            home_controller.shutdown()
        recovery = getattr(self, "recovery", None)
        if recovery is not None:
            recovery.shutdown()
        if hasattr(self, "panel_manager") and self.panel_manager.python_terminal:
            self.panel_manager.python_terminal.shutdown_kernel()
        event.accept()

    @Slot()
    def _calculations_stopped(self) -> None:
        self._running_lanes -= 1
        if self._running_lanes:
            return
        self._calculation_shutdown_complete = True
        QTimer.singleShot(0, self.close)

    @Slot()
    def show_settings(self) -> None:
        """Open the Settings dialog (created once, then reused)."""
        dialog = getattr(self, "settings_dialog", None)
        if dialog is None:
            from .settings_dialog import SettingsDialog

            dialog = SettingsDialog(
                handlers={"reset_all_layouts": self.pref_applier.reset_all_layouts},
                parent=self,
            )
            dialog.restartRequested.connect(self.pref_applier.restart_application)
            self.settings_dialog = dialog
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    @Slot()
    @deprecated("MainWindow.show_settings()")
    def show_settings_wip(self) -> None:
        """Open the Settings dialog (deprecated alias for :meth:`show_settings`)."""
        self.show_settings()

    def _populate_sample_menu(self, samples_menu: QMenu) -> None:
        """Fill *samples_menu* (File > Open sample) from the samples package."""
        systems_by_module = defaultdict(list)

        for _, obj_class in inspect.getmembers(optiland.samples, inspect.isclass):
            if issubclass(obj_class, Optic) and obj_class is not Optic:
                module_name = obj_class.__module__.split(".")[-1]
                systems_by_module[module_name].append(obj_class)

        if not systems_by_module:
            samples_menu.addAction("No samples found.").setEnabled(False)
            return

        for module_name, classes in sorted(systems_by_module.items()):
            submenu_name = module_name.replace("_", " ").title()
            submenu = samples_menu.addMenu(submenu_name)
            for optic_class in sorted(classes, key=lambda c: c.__name__):
                action = QAction(_display_name(optic_class), self)
                action.triggered.connect(
                    lambda checked=False, cls=optic_class: self._load_sample_action(cls)
                )
                submenu.addAction(action)

    def _register_palette_commands(self) -> None:
        """Populate the :class:`CommandRegistry` with app-level commands."""
        reg = self.command_registry
        am = self.action_manager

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

        self._register_workspace_commands()
        self._register_tolerancing_commands()

        # --- Analysis types ---
        if hasattr(self, "panel_manager") and self.panel_manager.analysis_panel:
            registry = self.connector.analysis_runner.get_analysis_registry()
            for _, analysis_name, _ in registry:
                reg.register(
                    PaletteCommand(
                        name=f"Run {analysis_name}",
                        description=f"Open Analysis panel and run {analysis_name}",
                        callback=lambda n=analysis_name: (
                            self._run_analysis_from_palette(n)
                        ),
                        keywords=["analysis", analysis_name.lower()],
                        category="Analysis",
                    )
                )

    def _register_tolerancing_commands(self) -> None:
        """Add the tolerancing actions to the command palette."""
        manager = getattr(self, "panel_manager", None)
        if getattr(manager, "tolerancing_service", None) is None:
            return
        service, panel = manager.tolerancing_service, manager.tolerancing_panel

        def open_then(action):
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
                self.export_tolerance_report_action,
            ),
        ):
            self.command_registry.register(
                PaletteCommand(
                    name=name,
                    description=description,
                    callback=open_then(action),
                    keywords=["tolerancing", "tolerance"],
                    category="Tolerancing",
                )
            )

    def _register_workspace_commands(self) -> None:
        """Refresh searchable names while keeping workspace command IDs stable."""
        reg, am = self.command_registry, self.action_manager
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
                    workspace_name = self._workspace_name(slot)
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

    def _run_analysis_from_palette(self, analysis_name: str) -> None:
        """Show the analysis panel and run *analysis_name*."""
        pm = self.panel_manager
        if hasattr(pm, "analysis_dock") and pm.analysis_dock:
            pm.analysis_dock.show()
            pm.analysis_dock.raise_()
        if hasattr(pm, "analysis_panel") and pm.analysis_panel:
            ap = pm.analysis_panel
            ap.analysisTypeCombo.setCurrentText(analysis_name)
            ap.run_analysis_slot()

    def resizeEvent(self, event: QResizeEvent) -> None:
        """Reposition toasts and schedule size-class reclassification on resize."""
        super().resizeEvent(event)
        if self.toast_manager:
            self.toast_manager.reposition()
        if self.command_palette:
            self.command_palette.reposition()
        self._schedule_reclassify()

    def _resolve_window_size_class(self) -> SizeClass:
        """Compute the effective size class from preference and window geometry."""
        pref_value = prefs.preferences().get(prefs.SIZE_CLASS.key)
        rect = (
            self.rect()
            if self.width() > 0 and self.height() > 0
            else available_geometry_for(self)
        )
        return resolve_size_class(pref_value, rect)

    def reapply_size_class(self) -> None:
        """Re-evaluate the active size class and update workspace layout if changed."""
        if hasattr(self, "panel_manager"):
            self.panel_manager.set_size_class(self._resolve_window_size_class())

    def _connect_screen_signals(self) -> None:
        if self._screen_signals_connected:
            return
        self._screen_signals_connected = True
        handle = self.windowHandle()
        if handle is not None:
            handle.screenChanged.connect(self._on_screen_changed)
        self._watch_screen(self.screen())

    def _watch_screen(self, screen) -> None:
        if self._connected_screen is screen:
            return
        if self._connected_screen is not None:
            with contextlib.suppress(RuntimeError, TypeError):
                self._connected_screen.availableGeometryChanged.disconnect(
                    self._schedule_reclassify
                )
        self._connected_screen = screen
        if screen is not None:
            screen.availableGeometryChanged.connect(self._schedule_reclassify)

    def _on_screen_changed(self, screen) -> None:
        self._watch_screen(screen)
        self._schedule_reclassify()

    def _schedule_reclassify(self, *_args) -> None:
        timer = getattr(self, "_reclassify_timer", None)
        if timer is not None:
            timer.start()

    def _on_reclassify_timeout(self) -> None:
        if QApplication.mouseButtons() != Qt.MouseButton.NoButton:
            self._reclassify_timer.start()
            return
        self.reapply_size_class()

    def _load_sample_action(self, optic_class: type[Optic]) -> bool:
        """Instantiate and load the selected sample class.

        Args:
            optic_class: The sample :class:`~optiland.optic.Optic` subclass to load.

        Returns:
            ``True`` if the sample was loaded, ``False`` if cancelled or failed.
        """
        if not self._confirm_discard_changes():
            return False
        try:
            optic_instance = optic_class()
            self.connector.load_optic_from_object(optic_instance)
            print(f"Loaded sample: {optic_class.__name__}")
            return True

        except Exception as e:
            msg = f"Could not load sample '{optic_class.__name__}': {e}"
            if self.toast_manager:
                self.toast_manager.notify(msg, "error")
            else:
                QMessageBox.critical(self, "Sample Load Error", msg)
            return False

    @Slot(str, str)
    def _resolve_file_candidate(self, identifier, path):
        token = self.connector.document_state.edit_token
        reply = QMessageBox.question(
            self,
            "Document changed while opening",
            f"The file is ready: {path}\n"
            "The current document changed while it was loading. "
            "Replace the current document with this loaded candidate?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        self.connector.file_operations.resolve_candidate(
            identifier, reply == QMessageBox.StandardButton.Yes, token
        )
