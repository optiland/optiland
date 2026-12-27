"""Manages the creation, layout, and lifecycle of dockable panels.

This module provides :class:`PanelManager`, which is responsible for
instantiating, configuring, and arranging all the
:class:`~PySide6.QtWidgets.QDockWidget` panels used in the Optiland GUI.
Decoupling panel management from :class:`~optiland_gui.main_window.MainWindow`
keeps each class focused on a single responsibility."""

from __future__ import annotations

import logging
import pickle
from dataclasses import dataclass
from typing import TYPE_CHECKING

from PySide6.QtCore import QByteArray, QPoint, QRect, Qt
from PySide6.QtWidgets import (
    QDockWidget,
    QLabel,
    QMainWindow,
    QWidget,
)

from .analysis_panel import AnalysisPanel
from .configurations_dock import create_configurations_panel
from .dash_panel import DashPanel
from .dock_adoption import NEWER_DOCKS, scroll_wrapped, show_tab_bars, tab_if_unknown
from .lens_editor import LensEditor
from .optimization_panel import OptimizationPanel
from .requirements_panel import RequirementsPanel
from .services.requirements_service import RequirementsService
from .surface_inspector import SurfaceInspector
from .surface_interaction import SurfaceInteractionState
from .system_properties_panel import SystemPropertiesPanel
from .tune_dock import create_tune_panel
from .viewer_panel import ViewerPanel
from .widgets.custom_dock_widget import CustomDockWidget
from .widgets.python_terminal import PythonTerminalWidget
from .widgets.sidebar import SidebarDockWidget, SidebarWidget

if TYPE_CHECKING:
    from .optiland_connector import OptilandConnector
    from .services.size_class import SizeClass

logger = logging.getLogger(__name__)

# Default theme applied before the user's preference is loaded.
_DEFAULT_THEME = "dark"

# Name of the workspace shown on first launch and by "Reset Window Layout".
DEFAULT_WORKSPACE = "design"

# Matches layout_controller.LAYOUT_VERSION for auto-saved per-class layouts.
_AUTO_LAYOUT_VERSION = 3
_AUTO_LAYOUT_PREFIX = "layouts/auto"

# Fraction of the screen's available area used for a freshly created window.
_SCREEN_FILL = 0.88


@dataclass(frozen=True)
class Split:
    """A row (``"h"``) or column (``"v"``) of weighted layout nodes.

    Attributes:
        orientation: ``"h"`` places the children side by side, ``"v"`` stacks
            them top to bottom.
        children: ``(weight, node)`` pairs. Weights are relative, so only
            their ratios matter.
    """

    orientation: str
    children: tuple[tuple[float, LayoutNode], ...]


@dataclass(frozen=True)
class Tabs:
    """Several docks sharing one area as tabs.

    Attributes:
        keys: Dock keys; the first one is shown unless ``active`` says otherwise.
        active: Key of the tab to raise. Defaults to the first key.
    """

    keys: tuple[str, ...]
    active: str | None = None


# A layout node is a dock key (``str``), a :class:`Tabs` group or a :class:`Split`.
LayoutNode = str | Tabs | Split


@dataclass(frozen=True)
class WorkspaceSpec:
    """A named dock arrangement that a sidebar button activates.

    Docks that do not appear in ``layout`` are hidden while the workspace is
    active; the View menu can still bring them back.

    Attributes:
        title: Human readable name, used in notifications.
        layout: The arrangement of the main (non-sidebar) docks.
        focus: Dock key that receives focus and is raised when the workspace
            opens.
    """

    title: str
    layout: LayoutNode
    focus: str


def _row(*children: tuple[float, LayoutNode]) -> Split:
    return Split("h", tuple(children))


def _column(*children: tuple[float, LayoutNode]) -> Split:
    return Split("v", tuple(children))


# Dock keys: "lens", "viewer", "properties", "inspector", "analysis",
# "optimization", "terminal", "dash". The last two are registered through
# :meth:`PanelManager.register_dock` and :meth:`PanelManager.register_workspace`,
# which is also how extensions add their own.
_CONTEXT_COLUMN = _column((55, "viewer"), (45, "lens"))
# Tuning belongs under the drawing that it moves.
_PROPERTIES = Tabs(("properties", "tune"))

DEFAULT_WORKSPACES: dict[str, WorkspaceSpec] = {
    "design": WorkspaceSpec(
        "Design",
        _row(
            # The Surface Inspector sits under the lens editor so its
            # coefficients are always in view while a surface is selected.
            (46, _column((58, "lens"), (42, "inspector"))),
            (54, _column((64, "viewer"), (36, _PROPERTIES))),
        ),
        focus="lens",
    ),
    "analysis": WorkspaceSpec(
        "Analysis", _row((34, _CONTEXT_COLUMN), (66, "analysis")), focus="analysis"
    ),
    "optimization": WorkspaceSpec(
        "Optimization",
        _row((34, _CONTEXT_COLUMN), (66, "optimization")),
        focus="optimization",
    ),
    "scripts": WorkspaceSpec(
        "Scripts", _row((34, _CONTEXT_COLUMN), (66, "terminal")), focus="terminal"
    ),
}

DEFAULT_WORKSPACE_VARIANTS: dict[str, dict[SizeClass, WorkspaceSpec]] = {
    "design": {
        "compact": WorkspaceSpec(
            "Design",
            _row(
                (66, _column((46, "viewer"), (54, "lens"))),
                (34, _column((52, _PROPERTIES), (48, "inspector"))),
            ),
            focus="lens",
        ),
        "regular": DEFAULT_WORKSPACES["design"],
        "wide": WorkspaceSpec(
            "Design",
            _row(
                (38, "lens"),
                (40, "viewer"),
                (22, _column((55, _PROPERTIES), (45, "inspector"))),
            ),
            focus="lens",
        ),
    },
    "analysis": {
        "compact": WorkspaceSpec(
            "Analysis",
            _row((30, _CONTEXT_COLUMN), (70, "analysis")),
            focus="analysis",
        ),
        "regular": DEFAULT_WORKSPACES["analysis"],
        "wide": WorkspaceSpec(
            "Analysis",
            _row((26, _CONTEXT_COLUMN), (54, "analysis"), (20, "properties")),
            focus="analysis",
        ),
    },
    "optimization": {
        "compact": WorkspaceSpec(
            "Optimization",
            _row((30, _CONTEXT_COLUMN), (70, "optimization")),
            focus="optimization",
        ),
        "regular": DEFAULT_WORKSPACES["optimization"],
        "wide": WorkspaceSpec(
            "Optimization",
            _row((26, _CONTEXT_COLUMN), (54, "optimization"), (20, "properties")),
            focus="optimization",
        ),
    },
    "scripts": {
        "compact": WorkspaceSpec(
            "Scripts",
            _row((30, _CONTEXT_COLUMN), (70, "terminal")),
            focus="terminal",
        ),
        "regular": DEFAULT_WORKSPACES["scripts"],
        "wide": WorkspaceSpec(
            "Scripts",
            _row((26, _CONTEXT_COLUMN), (54, "terminal"), (20, "properties")),
            focus="terminal",
        ),
    },
}


_CONFIGURATIONS = Tabs(("configurations", "lens"))
#: The table below the viewer, or beside it if there is room.
_CONFIGURATION_VARIANTS: dict[SizeClass, WorkspaceSpec] = {
    size: WorkspaceSpec("Configurations", layout, focus="configurations")
    for size, layout in (
        ("compact", _column((46, "viewer"), (54, _CONFIGURATIONS))),
        ("regular", _column((55, "viewer"), (45, _CONFIGURATIONS))),
        ("wide", _row((55, "viewer"), (45, _CONFIGURATIONS))),
    )
}


def default_window_size(available_width: int, available_height: int) -> tuple[int, int]:
    """Return an initial window size that scales with the screen.

    Args:
        available_width: Usable screen width in pixels.
        available_height: Usable screen height in pixels.

    Returns:
        ``(width, height)``, never smaller than 1100 x 700.
    """
    return (
        max(1100, int(available_width * _SCREEN_FILL)),
        max(700, int(available_height * _SCREEN_FILL)),
    )


class PanelManager:
    """Manages the instantiation and layout of all GUI panels.

    Args:
        main_window: The application's main window.
        connector: The central
            :class:`~optiland_gui.optiland_connector.OptilandConnector` instance.
    """

    def __init__(self, main_window: QMainWindow, connector: OptilandConnector) -> None:
        self.main_window = main_window
        self.connector = connector
        self.all_docks: list[QDockWidget] = []
        self.sidebar: QDockWidget | None = None
        self.workspaces: dict[str, WorkspaceSpec] = dict(DEFAULT_WORKSPACES)
        self._workspace_variants: dict[str, dict[SizeClass, WorkspaceSpec]] = {
            name: dict(variants)
            for name, variants in DEFAULT_WORKSPACE_VARIANTS.items()
        }
        self.size_class: SizeClass = "regular"
        self.current_workspace: str | None = None
        self._extra_docks: dict[str, QDockWidget] = {}
        self._applied_state: QByteArray | None = None
        self._restoring_auto_layout = False

    def create_all_panels(self, parent_for_iface: QWidget) -> None:
        """Create instances of all panels and their containing dock widgets.

        Args:
            parent_for_iface: The main window widget, whose ``iface`` attribute
                is injected into the scripting terminal's kernel namespace.
        """
        # Sidebar
        self.sidebar_content_widget = SidebarWidget(self.main_window)
        self.sidebar = SidebarDockWidget(self.main_window)
        self.sidebar.setWidget(self.sidebar_content_widget)

        # Main panels
        self.surface_interaction = SurfaceInteractionState(self.main_window)
        self.surface_interaction.sync_document(self.connector.get_optic())
        self.viewer_panel = ViewerPanel(self.connector)
        self.viewer_panel.viewer2D.set_interaction_state(self.surface_interaction)
        if self.viewer_panel.viewer3D is not None:
            self.viewer_panel.viewer3D.set_interaction_state(self.surface_interaction)
        self.viewer_dock = self._create_dock(
            self.viewer_panel, "ViewerDock", "System Viewer"
        )

        self.lens_editor = LensEditor(
            self.connector, interaction_state=self.surface_interaction
        )
        self.lens_editor_dock = self._create_dock(
            self.lens_editor, "LensEditorDock", "Lens Data Editor"
        )

        # Surface Inspector: below the lens editor in the Design workspace;
        # hidden in the others until the lens editor asks for it.
        self.surface_inspector = SurfaceInspector(
            self.connector, interaction_state=self.surface_interaction
        )
        self.surface_inspector_dock = self._create_dock(
            self.surface_inspector,
            "SurfaceInspectorDock",
            "Surface Inspector",
            scrollable=True,
        )
        self.lens_editor.inspectorRequested.connect(self.show_surface_inspector)
        self._inspector_height = 0
        self.surface_inspector.emptyChanged.connect(self._on_inspector_emptied)

        self.system_properties = SystemPropertiesPanel(self.connector)
        self.system_properties_dock = self._create_dock(
            self.system_properties,
            "SystemPropertiesDock",
            "System Properties",
            scrollable=True,
        )

        self.analysis_panel = AnalysisPanel(self.connector)
        self.analysis_dock = self._create_dock(
            self.analysis_panel, "AnalysisPanelDock", "Analysis", scrollable=True
        )

        self.optimization_panel = OptimizationPanel(self.connector)
        self.optimization_dock = self._create_dock(
            self.optimization_panel, "OptimizationDock", "Optimization", scrollable=True
        )

        # Scripting terminal — inject connector and iface into the kernel
        self.python_terminal = PythonTerminalWidget(
            parent_for_iface,
            custom_variables={
                "connector": self.connector,
                "iface": parent_for_iface.iface,
            },
            theme=_DEFAULT_THEME,
        )
        self.terminal_dock = self._create_dock(
            self.python_terminal, "TerminalDock", "Scripts Terminal"
        )

        self.all_docks = [
            self.sidebar,
            self.viewer_dock,
            self.lens_editor_dock,
            self.system_properties_dock,
            self.analysis_dock,
            self.optimization_dock,
            self.terminal_dock,
        ]
        self.register_dock("inspector", self.surface_inspector_dock)

        self.dash_panel = DashPanel(self.connector)
        self.dash_dock = self._create_dock(self.dash_panel, "DashDock", "Dash")
        self.register_dock("dash", self.dash_dock)
        service = self.requirements_service = RequirementsService(self.connector)
        self.requirements_panel = RequirementsPanel(service)
        self.requirements_dock = self._create_dock(
            self.requirements_panel, "RequirementsDock", "Requirements"
        )
        # Not the panel's show event: Qt also shows the docks of hidden tabs.
        self.requirements_dock.visibilityChanged.connect(service.set_active)
        self.register_dock("requirements", self.requirements_dock)
        tabs = Tabs(("dash", "requirements"))
        self.register_workspace("dash", WorkspaceSpec("Dash", tabs, focus="dash"))
        self.dash_panel.analysisRequested.connect(self.open_dash_analysis)
        panel = self.tune_panel = create_tune_panel(self)
        dock = self._create_dock(panel, "TuneDock", "Live Tune", scrollable=True)
        dock.visibilityChanged.connect(panel.service.set_active)
        self.register_dock("tune", dock)

        create_configurations_panel(self, self._create_dock, _CONFIGURATION_VARIANTS)
        self._create_home_panel()
        self._create_tolerancing_panels()
        self._create_materials_panels()

    def _create_home_panel(self) -> None:
        """Create the Home page dock and workspace and show its rail item."""
        from .home_panel import HomePanel

        self.home_panel = HomePanel()
        self.home_dock = self._create_dock(self.home_panel, "HomeDock", "Home")
        self.register_dock("home", self.home_dock)
        self.register_workspace("home", WorkspaceSpec("Home", "home", focus="home"))
        if hasattr(self.sidebar_content_widget, "set_home_visible"):
            self.sidebar_content_widget.set_home_visible(True)

    def _create_materials_panels(self) -> None:
        """Create the materials service, its four docks and their workspace."""
        self.materials_service = None
        self.materials_panel = None
        try:
            from .materials_panel import MaterialsPanel
            from .services.materials_service import MaterialsService

            self.materials_service = MaterialsService(self.connector)
            self.materials_service.attach_surface_interaction(self.surface_interaction)
            self.materials_panel = MaterialsPanel(
                self.connector, self.materials_service
            )
        except ImportError:
            logger.warning("Materials is not available", exc_info=True)
            return
        self.materials_panel.optimizeRequested.connect(
            lambda: self.activate_workspace("optimization")
        )
        widgets = self.materials_panel.dock_widgets()
        for key, name, title in (
            ("materials_design", "MaterialsDesignDock", "Glasses in Design"),
            ("materials_map", "MaterialsMapDock", "Glass Map"),
            ("materials_card", "MaterialsCardDock", "Glass Card"),
            ("materials_strip", "MaterialsStripDock", "Dispersion"),
        ):
            dock = self._create_dock(widgets[key], name, title, scrollable=True)
            setattr(self, f"{key}_dock", dock)
            self.register_dock(key, dock)
        materials_regular = WorkspaceSpec(
            "Materials",
            _row(
                (24, "materials_design"),
                (46, _column((72, "materials_map"), (28, "materials_strip"))),
                (30, "materials_card"),
            ),
            focus="materials_map",
        )
        self.register_workspace(
            "materials",
            materials_regular,
            variants={
                "compact": WorkspaceSpec(
                    "Materials",
                    _row(
                        (24, "materials_design"),
                        (48, _column((72, "materials_map"), (28, "materials_strip"))),
                        (28, "materials_card"),
                    ),
                    focus="materials_map",
                ),
                "regular": materials_regular,
                "wide": WorkspaceSpec(
                    "Materials",
                    _row(
                        (22, "materials_design"),
                        (50, _column((72, "materials_map"), (28, "materials_strip"))),
                        (28, "materials_card"),
                    ),
                    focus="materials_map",
                ),
            },
        )

    def _create_tolerancing_panels(self) -> None:
        """Create the tolerancing service, its two docks and their workspace.

        The engine is imported lazily; a missing part shows a placeholder.
        """
        self.tolerancing_service = None
        self.tolerancing_panel = self.tolerancing_results_panel = None
        try:
            from .services.tolerancing_service import TolerancingService
            from .tolerancing_panel import TolerancingPanel

            self.tolerancing_service = TolerancingService(self.connector)
            self.tolerancing_panel = TolerancingPanel(
                self.connector, self.tolerancing_service
            )
        except ImportError:
            logger.warning("Tolerancing is not available", exc_info=True)
        if self.tolerancing_service is not None:
            try:
                from .tolerancing_results_panel import TolerancingResultsPanel

                self.tolerancing_results_panel = TolerancingResultsPanel(
                    self.tolerancing_service
                )
            except ImportError:
                logger.warning("Tolerancing results are unavailable", exc_info=True)

        for key, widget, name, title, missing in (
            (
                "tolerancing",
                self.tolerancing_panel,
                "TolerancingDock",
                "Tolerancing",
                "Tolerancing is not available.",
            ),
            (
                "tolerancing_results",
                self.tolerancing_results_panel,
                "TolerancingResultsDock",
                "Tolerancing Results",
                "Tolerancing results are not available.",
            ),
        ):
            if widget is None:
                widget = QLabel(missing)
                widget.setAlignment(Qt.AlignmentFlag.AlignCenter)
                widget.setWordWrap(True)
            dock = self._create_dock(widget, name, title, scrollable=True)
            setattr(self, f"{key}_dock", dock)
            self.register_dock(key, dock)
        tolerancing_regular = WorkspaceSpec(
            "Tolerancing",
            _row(
                (34, _CONTEXT_COLUMN),
                (66, _column((56, "tolerancing"), (44, "tolerancing_results"))),
            ),
            focus="tolerancing",
        )
        self.register_workspace(
            "tolerancing",
            tolerancing_regular,
            variants={
                "compact": WorkspaceSpec(
                    "Tolerancing",
                    _row(
                        (30, _CONTEXT_COLUMN),
                        (70, _column((54, "tolerancing"), (46, "tolerancing_results"))),
                    ),
                    focus="tolerancing",
                ),
                "regular": tolerancing_regular,
                "wide": WorkspaceSpec(
                    "Tolerancing",
                    _row(
                        (25, _CONTEXT_COLUMN),
                        (39, "tolerancing"),
                        (36, "tolerancing_results"),
                    ),
                    focus="tolerancing",
                ),
            },
        )

    #: Dash card key -> (workspace, analysis display name or ``None``).
    DASH_TARGETS: dict[str, tuple[str, str | None]] = {
        "layout": ("design", None),
        "spot": ("analysis", "Spot Diagram"),
        "mtf": ("analysis", "FFT MTF"),
        "merit": ("optimization", None),
    }

    def open_dash_analysis(self, key: str) -> None:
        """Open the full view behind a Dash card.

        Args:
            key: Card key emitted by ``DashPanel.analysisRequested``
                (``"layout"``, ``"spot"``, ``"mtf"`` or ``"merit"``).
        """
        target = self.DASH_TARGETS.get(key)
        if target is None or target[0] not in self.workspaces:
            return
        workspace, analysis = target
        self.activate_workspace(workspace)
        if analysis is None:
            return
        combo = self.analysis_panel.analysisTypeCombo
        index = combo.findText(analysis)
        if index < 0:
            return
        if combo.currentIndex() != index:
            combo.setCurrentIndex(index)
        self.analysis_panel.run_analysis_slot()

    def show_surface_inspector(self, surface_index: int | None = None) -> None:
        """Show the Surface Inspector dock beside the lens editor.

        Args:
            surface_index: Surface to inspect; ``None`` keeps the selection.
        """
        window = self.main_window
        dock = self.surface_inspector_dock
        spec = self.workspaces.get(self.current_workspace or "")
        if (
            spec is not None
            and "inspector" not in self._keys(spec.layout)
            and "design" in self.workspaces
        ):
            # Only the Design workspace has room for it beside the lens editor.
            self.activate_workspace("design")
        if window.dockWidgetArea(dock) == Qt.DockWidgetArea.NoDockWidgetArea:
            # Beside the properties panels, so it never squeezes the lens editor.
            window.tabifyDockWidget(self.system_properties_dock, dock)
        dock.show()
        dock.raise_()
        if surface_index is not None:
            self.surface_inspector.set_surface(surface_index)
            self.surface_inspector.focus_content()

    def _on_inspector_emptied(self, empty: bool) -> None:
        """Give the Inspector its height back when a surface gets selected.

        The inspector caps its own height while it only shows the hint strip;
        the height it had before is restored once a surface is selected.
        """
        dock = self.surface_inspector_dock
        if empty:
            if dock.height() > dock.minimumSizeHint().height() + 40:
                self._inspector_height = dock.height()
            return
        height = self._inspector_height
        if not height or not dock.isVisible() or dock.isFloating():
            return
        self.main_window.resizeDocks([dock], [height], Qt.Orientation.Vertical)

    def _create_dock(
        self,
        widget: QWidget,
        name: str,
        title: str,
        features: QDockWidget.DockWidgetFeature | None = None,
        allowed_areas: Qt.DockWidgetArea = Qt.AllDockWidgetAreas,
        use_custom_title_bar: bool = True,
        scrollable: bool = False,
    ) -> QDockWidget:
        """Factory method for creating and configuring a :class:`QDockWidget`.

        Args:
            widget: The content widget to embed in the dock.
            name: Unique object name for state persistence.
            title: Window title shown in the title bar.
            features: Dock feature flags; defaults to Closable | Movable | Floatable.
            allowed_areas: Dock areas the widget may be placed in.
            use_custom_title_bar: If ``True``, use :class:`CustomDockWidget`;
                otherwise use a plain :class:`QDockWidget`.
            scrollable: If ``True``, embed ``widget`` in a frameless
                :class:`QScrollArea`. The panel still fills the dock when there
                is room; below the panel's minimum size the dock scrolls
                instead of forcing the main window to grow.

        Returns:
            The configured dock widget.
        """
        if scrollable:
            widget = scroll_wrapped(widget)
        if use_custom_title_bar:
            dock = CustomDockWidget(title, self.main_window)
            dock.setWidget(widget)
        else:
            dock = QDockWidget(title, self.main_window)
            dock.setWidget(widget)

        dock.setObjectName(name)
        if features is not None:
            dock.setFeatures(features)
        else:
            dock.setFeatures(
                QDockWidget.DockWidgetClosable
                | QDockWidget.DockWidgetMovable
                | QDockWidget.DockWidgetFloatable
            )
        dock.setAllowedAreas(allowed_areas)
        return dock

    def setup_default_layout(self) -> None:
        """Arrange the dock widgets into the application's default layout."""
        self.clear_saved_auto_layouts(DEFAULT_WORKSPACE, self.size_class)
        self.activate_workspace(DEFAULT_WORKSPACE, use_saved=False)

    # ------------------------------------------------------------------
    # Workspaces
    # ------------------------------------------------------------------
    def dock_registry(self) -> dict[str, QDockWidget]:
        """Return the dock key to dock mapping used by workspace layouts."""
        registry = {
            "lens": getattr(self, "lens_editor_dock", None),
            "viewer": getattr(self, "viewer_dock", None),
            "properties": getattr(self, "system_properties_dock", None),
            "analysis": getattr(self, "analysis_dock", None),
            "optimization": getattr(self, "optimization_dock", None),
            "terminal": getattr(self, "terminal_dock", None),
        }
        registry.update(self._extra_docks)
        return {key: dock for key, dock in registry.items() if dock is not None}

    def register_dock(self, key: str, dock: QDockWidget) -> None:
        """Make an additional dock addressable from workspace layouts.

        Use this for docks created outside :meth:`create_all_panels` (for
        example a dash dock). The dock is appended to :attr:`all_docks` so
        that layout resets, View-menu toggles and equalisation manage it.

        Args:
            key: Name used in :class:`WorkspaceSpec` layouts.
            dock: The dock widget to manage.
        """
        self._extra_docks[key] = dock
        if dock not in self.all_docks:
            self.all_docks.append(dock)

    def register_workspace(
        self,
        name: str,
        spec: WorkspaceSpec,
        *,
        variants: dict[SizeClass, WorkspaceSpec] | None = None,
    ) -> None:
        """Add or replace a workspace that :meth:`activate_workspace` can open.

        The name should match the sidebar button name that activates it, as
        in ``SidebarWidget.menuSelected``. To add a "dash" workspace: create
        its dock, call :meth:`register_dock` ``("dash", dock)``, call this
        method with ``WorkspaceSpec("Dash", "dash", focus="dash")`` (or any
        layout built from :class:`Split` and :class:`Tabs`), and remove
        ``"dash"`` from ``SidebarWidget._wip_buttons``.

        Args:
            name: Workspace name, equal to the sidebar button name.
            spec: The default (``"regular"``) arrangement.
            variants: Optional per-size-class overrides.
        """
        self.workspaces[name] = spec
        if variants is not None:
            self._workspace_variants[name] = dict(variants)

    def spec_for(self, name: str, size_class: SizeClass | None = None) -> WorkspaceSpec:
        """Return the :class:`WorkspaceSpec` for *name* and *size_class*."""
        sc = size_class or self.size_class
        variants = self._workspace_variants.get(name)
        if variants and sc in variants:
            return variants[sc]
        return self.workspaces[name]

    def _window_settings(self):
        return getattr(self.main_window, "settings", None)

    @staticmethod
    def _auto_layout_key(workspace: str, size_class: SizeClass, field: str) -> str:
        return f"{_AUTO_LAYOUT_PREFIX}/{workspace}/{size_class}/{field}"

    def save_current_auto_layout(self, *, force: bool = False) -> None:
        """Persist the active workspace's dock state under its size class."""
        if self.current_workspace is None or self._restoring_auto_layout:
            return
        settings = self._window_settings()
        if settings is None:
            return
        current_state = self.main_window.saveState()
        if (
            not force
            and self._applied_state is not None
            and current_state == self._applied_state
        ):
            return
        ws = self.current_workspace
        sc = self.size_class
        settings.setValue(self._auto_layout_key(ws, sc, "state"), current_state)
        terminal = getattr(self, "python_terminal", None)
        if terminal is not None and hasattr(terminal, "dock_area"):
            settings.setValue(
                self._auto_layout_key(ws, sc, "terminal_state"),
                terminal.dock_area.saveState(),
            )
        settings.setValue(
            self._auto_layout_key(ws, sc, "version"), _AUTO_LAYOUT_VERSION
        )

    def restore_auto_layout(self, name: str, size_class: SizeClass) -> bool:
        """Restore a saved per-class layout for *name*, if valid."""
        settings = self._window_settings()
        if settings is None:
            return False
        ver_key = self._auto_layout_key(name, size_class, "version")
        if not settings.contains(ver_key):
            return False
        if settings.value(ver_key, None, type=int) != _AUTO_LAYOUT_VERSION:
            return False
        state = settings.value(self._auto_layout_key(name, size_class, "state"))
        if not isinstance(state, (QByteArray, bytes, bytearray)):
            return False
        self._restoring_auto_layout = True
        try:
            if not self.main_window.restoreState(state):
                return False
            self.adopt_new_docks(state)
            term_state = settings.value(
                self._auto_layout_key(name, size_class, "terminal_state")
            )
            terminal = getattr(self, "python_terminal", None)
            if (
                terminal is not None
                and hasattr(terminal, "dock_area")
                and isinstance(term_state, (QByteArray, bytes, bytearray))
            ):
                terminal.dock_area.restoreState(term_state)
        finally:
            self._restoring_auto_layout = False
        return True

    def adopt_new_docks(self, state: QByteArray | bytes | bytearray) -> None:
        """Place docks that a restored layout is too old to know."""
        window, docks = self.main_window, self.dock_registry()
        for new, (partner, hide) in NEWER_DOCKS.items():
            tab_if_unknown(window, state, docks.get(new), docks.get(partner), hide)

    def clear_saved_auto_layouts(
        self, workspace: str | None = None, size_class: SizeClass | None = None
    ) -> None:
        """Delete saved per-class auto layouts."""
        settings = self._window_settings()
        if settings is None:
            return
        if workspace is not None and size_class is not None:
            settings.remove(f"{_AUTO_LAYOUT_PREFIX}/{workspace}/{size_class}")
        else:
            settings.remove(_AUTO_LAYOUT_PREFIX)

    def set_size_class(self, size_class: SizeClass) -> bool:
        """Switch to *size_class*, saving the old layout and applying the new."""
        if size_class == self.size_class:
            return False
        self.save_current_auto_layout()
        self.size_class = size_class
        if self.current_workspace is not None:
            self.activate_workspace(
                self.current_workspace, use_saved=True, _save_current=False
            )
        return True

    @staticmethod
    def _prune(node: LayoutNode, docks: dict[str, QDockWidget]) -> LayoutNode | None:
        """Drop dock keys that no dock backs, so minimal hosts still lay out.

        Returns ``None`` when nothing of ``node`` remains.
        """
        if isinstance(node, str):
            return node if node in docks else None
        if isinstance(node, Tabs):
            keys = tuple(key for key in node.keys if key in docks)
            if not keys:
                return None
            active = node.active if node.active in keys else None
            return keys[0] if len(keys) == 1 else Tabs(keys, active)
        children = tuple(
            (weight, kept)
            for weight, child in node.children
            if (kept := PanelManager._prune(child, docks)) is not None
        )
        if not children:
            return None
        return (
            children[0][1] if len(children) == 1 else Split(node.orientation, children)
        )

    def _layout_of(self, spec: WorkspaceSpec, docks: dict[str, QDockWidget]):
        """Return ``spec.layout`` restricted to the docks that exist."""
        return self._prune(spec.layout, docks)

    @staticmethod
    def _leaf(node: LayoutNode) -> str:
        """Return the first dock key of a layout node."""
        if isinstance(node, str):
            return node
        if isinstance(node, Tabs):
            return node.keys[0]
        return PanelManager._leaf(node.children[0][1])

    @staticmethod
    def _keys(node: LayoutNode) -> list[str]:
        if isinstance(node, str):
            return [node]
        if isinstance(node, Tabs):
            return list(node.keys)
        return [key for _, child in node.children for key in PanelManager._keys(child)]

    def _subdivide(self, node: LayoutNode, docks: dict[str, QDockWidget]) -> None:
        """Realise ``node`` once its first dock is already in place.

        Sibling cells are created before any cell is subdivided, so that a
        column split never ends up inside only one of its neighbours.
        """
        window = self.main_window
        if isinstance(node, Tabs):
            for key in node.keys[1:]:
                window.tabifyDockWidget(docks[node.keys[0]], docks[key])
            return
        if isinstance(node, str):
            return
        orientation = Qt.Horizontal if node.orientation == "h" else Qt.Vertical
        children = [child for _, child in node.children]
        previous = docks[self._leaf(children[0])]
        for child in children[1:]:
            dock = docks[self._leaf(child)]
            window.splitDockWidget(previous, dock, orientation)
            previous = dock
        for child in children:
            self._subdivide(child, docks)

    def _apply_sizes(
        self,
        node: LayoutNode,
        docks: dict[str, QDockWidget],
        width: float,
        height: float,
    ) -> None:
        """Distribute ``width`` x ``height`` among a node's weighted children."""
        if not isinstance(node, Split):
            return
        horizontal = node.orientation == "h"
        total = sum(weight for weight, _ in node.children)
        leads = [docks[self._leaf(child)] for _, child in node.children]
        extent = width if horizontal else height
        sizes = [max(1, int(extent * weight / total)) for weight, _ in node.children]
        self.main_window.resizeDocks(
            leads, sizes, Qt.Horizontal if horizontal else Qt.Vertical
        )
        for (_, child), size in zip(node.children, sizes, strict=True):
            self._apply_sizes(
                child,
                docks,
                size if horizontal else width,
                height if horizontal else size,
            )

    def apply_workspace_sizes(self) -> None:
        """Re-apply the current workspace's proportions to the window size.

        Call this once the window has its final size (for example on first
        show) so that dock sizes follow the screen rather than the size the
        window had when the layout was built.
        """
        if not self.current_workspace or self.current_workspace not in self.workspaces:
            return
        spec = self.spec_for(self.current_workspace)
        docks = self.dock_registry()
        window = self.main_window
        window.layout().activate()
        sidebar_width = self.sidebar.width() if self.sidebar is not None else 0
        # The sidebar spans the full dock-area height; fall back to the window.
        height = self.sidebar.height() if self.sidebar is not None else 0
        width = max(1, window.width() - sidebar_width)
        self._apply_sizes(
            self._layout_of(spec, docks),
            docks,
            width,
            height or window.height() - 140,
        )
        window.layout().activate()
        self._applied_state = window.saveState()

    def activate_workspace(
        self, name: str, *, use_saved: bool = True, _save_current: bool = True
    ) -> None:
        """Dock, show and size the panels of a named workspace.

        Panels outside the workspace are hidden, not destroyed, so their
        contents and results are retained. Everything else about a panel stays
        owned by the panel itself.

        Args:
            name: A key of :attr:`workspaces`.
            use_saved: If ``True``, restore a saved per-class layout when
                present instead of rebuilding from the default spec.

        Raises:
            ValueError: If ``name`` is not a registered workspace.
        """
        if name not in self.workspaces:
            raise ValueError(f"Unknown workspace: {name}")
        if _save_current:
            self.save_current_auto_layout()
        spec = self.spec_for(name)
        docks = self.dock_registry()
        layout = self._layout_of(spec, docks)
        if layout is None or spec.focus not in docks:
            raise ValueError(f"Workspace {name!r} has no available docks")
        window = self.main_window
        if (
            self.current_workspace == "materials"
            and hasattr(self, "materials_strip_dock")
            and getattr(self, "_materials_strip_applied", None) is not None
        ):
            visible_now = not self.materials_strip_dock.isHidden()
            # Only remember explicit user toggles: a change from what was applied.
            if visible_now != self._materials_strip_applied:
                self._materials_strip_remembered = visible_now
        updates_enabled = window.updatesEnabled()
        window.setUpdatesEnabled(False)
        try:
            restored = use_saved and self.restore_auto_layout(name, self.size_class)
            if not restored:
                self._detach_all_docks()
                window.addDockWidget(Qt.LeftDockWidgetArea, self.sidebar)
                window.addDockWidget(Qt.RightDockWidgetArea, docks[self._leaf(layout)])
                self._subdivide(layout, docks)
                self.sidebar.show()
                for key in self._keys(layout):
                    docks[key].show()
                self._park_unused_docks(layout, spec.focus, docks)
                # Last: hiding a parked tab brings its neighbour to the front.
                self._raise_tabs(layout, docks)
                docks[spec.focus].raise_()
                self._reset_terminal_docks()
            self.current_workspace = name
            self._remember_workspace(name)
            if not restored:
                self.apply_workspace_sizes()
            else:
                self._applied_state = window.saveState()
            show_tab_bars(window)
            if name == "materials" and getattr(self, "materials_panel", None):
                self.materials_panel.activate()
                remembered = getattr(self, "_materials_strip_remembered", None)
                auto_show = self.materials_panel.strip_should_show(
                    self.main_window.height()
                )
                show_strip = auto_show if remembered is None else remembered
                self._materials_strip_applied = show_strip
                self.materials_strip_dock.setVisible(show_strip)
            sidebar_widget = getattr(self, "sidebar_content_widget", None)
            if sidebar_widget is not None:
                sidebar_widget.select(name)
        finally:
            window.setUpdatesEnabled(updates_enabled)

    @staticmethod
    def _remember_workspace(name: str) -> None:
        """Store *name* so a launch without Home can reopen it."""
        from PySide6.QtCore import QSettings

        from .config import APPLICATION_NAME, ORGANIZATION_NAME

        QSettings(ORGANIZATION_NAME, APPLICATION_NAME).setValue(
            "layout/last_workspace", name
        )

    def _park_unused_docks(
        self, layout: LayoutNode, focus: str, docks: dict[str, QDockWidget]
    ) -> None:
        """Hide the docks a workspace does not use, but keep them in the layout.

        A parked dock is tabbed behind the focus dock and hidden. Staying in
        the layout means saved workspaces record it as hidden, and the View
        menu brings it back as a tab beside the focus dock.
        """
        used = set(self._keys(layout))
        anchor = docks[focus]
        for dock in self.all_docks:
            if dock is self.sidebar or dock in (docks[key] for key in used):
                continue
            self.main_window.tabifyDockWidget(anchor, dock)
            dock.hide()

    def _detach_all_docks(self) -> None:
        """Dock every panel and take it out of the layout, ready to rebuild it."""
        for dock in self.all_docks:
            dock.setFloating(False)
            self.main_window.removeDockWidget(dock)

    def _raise_tabs(self, node: LayoutNode, docks: dict[str, QDockWidget]) -> None:
        if isinstance(node, Tabs):
            docks[node.active or node.keys[0]].raise_()
        elif isinstance(node, Split):
            for _, child in node.children:
                self._raise_tabs(child, docks)

    def _reset_terminal_docks(self) -> None:
        """Place the script editor and console side by side in the terminal."""
        terminal = self.python_terminal
        for dock in (terminal.editor_dock, terminal.console_dock):
            dock.setFloating(False)
            terminal.dock_area.removeDockWidget(dock)
        terminal.dock_area.addDockWidget(Qt.LeftDockWidgetArea, terminal.editor_dock)
        terminal.dock_area.addDockWidget(Qt.RightDockWidgetArea, terminal.console_dock)
        terminal.editor_dock.show()
        terminal.console_dock.show()

    def arrange_workspace(self, arrangement: str) -> None:
        """Arrange existing panels into two columns or four split panes.

        Alternative panels remain accessible as tabs. This changes only Qt's
        layout; panel contents, scientific results and size constraints remain
        owned by their existing widgets.
        """
        if arrangement not in {"two_panes", "four_panes"}:
            raise ValueError(f"Unknown workspace arrangement: {arrangement}")
        window = self.main_window
        updates_enabled = window.updatesEnabled()
        window.setUpdatesEnabled(False)
        try:
            self._detach_all_docks()
            window.addDockWidget(Qt.LeftDockWidgetArea, self.sidebar)
            window.addDockWidget(Qt.RightDockWidgetArea, self.lens_editor_dock)
            window.splitDockWidget(
                self.lens_editor_dock, self.analysis_dock, Qt.Horizontal
            )
            if arrangement == "four_panes":
                window.splitDockWidget(
                    self.lens_editor_dock, self.viewer_dock, Qt.Vertical
                )
                window.splitDockWidget(
                    self.analysis_dock, self.terminal_dock, Qt.Vertical
                )
            else:
                window.tabifyDockWidget(self.lens_editor_dock, self.viewer_dock)
                window.tabifyDockWidget(self.analysis_dock, self.terminal_dock)
            window.tabifyDockWidget(self.analysis_dock, self.system_properties_dock)
            window.tabifyDockWidget(self.analysis_dock, self.optimization_dock)
            for extra in self._extra_docks.values():
                window.tabifyDockWidget(self.analysis_dock, extra)
            for dock in self.all_docks:
                dock.show()
            self.lens_editor_dock.raise_()
            self.viewer_dock.raise_()
            self.analysis_dock.raise_()
            if arrangement == "four_panes":
                self.terminal_dock.raise_()
            self._reset_terminal_docks()
            window.layout().activate()
            self.current_workspace = None
            self.equalize_workspace()
        finally:
            window.setUpdatesEnabled(updates_enabled)

    @staticmethod
    def _equalize_dock_area(window: QMainWindow, docks: list[QDockWidget]) -> None:
        """Ask Qt to balance visible splits, using one member of each tab group."""
        window.layout().activate()
        representatives = PanelManager._tab_group_representatives(window, docks)
        if len(representatives) < 2:
            return

        rectangles = [
            QRect(dock.mapTo(window, QPoint()), dock.size()) for dock in representatives
        ]
        bounds = QRect()
        for rectangle in rectangles:
            bounds = bounds.united(rectangle)

        for orientation, length, horizontal in (
            (Qt.Horizontal, bounds.width(), True),
            (Qt.Vertical, bounds.height(), False),
        ):
            size = max(
                1, length // PanelManager._simultaneous_splits(rectangles, horizontal)
            )
            window.resizeDocks(
                representatives, [size] * len(representatives), orientation
            )
        # resizeDocks preserves intrinsic min/max and the existing split tree.
        window.layout().activate()

    @staticmethod
    def _tab_group_representatives(
        window: QMainWindow, docks: list[QDockWidget]
    ) -> list[QDockWidget]:
        """Pick one on-screen visible member from each tab group of ``docks``."""
        representatives = []
        visited = set()
        for dock in docks:
            if dock in visited or dock.isFloating() or dock.isHidden():
                continue
            group = [dock, *window.tabifiedDockWidgets(dock)]
            visited.update(group)
            representative = PanelManager._visible_member_in_window(window, group)
            if representative:
                representatives.append(representative)
        return representatives

    @staticmethod
    def _visible_member_in_window(
        window: QMainWindow, group: list[QDockWidget]
    ) -> QDockWidget | None:
        """Return the first docked, shown member of ``group`` inside ``window``."""
        visible = [
            member
            for member in group
            if not member.isHidden() and not member.isFloating()
        ]
        return next(
            (
                member
                for member in visible
                if window.rect().intersects(
                    QRect(member.mapTo(window, QPoint()), member.size())
                )
            ),
            None,
        )

    @staticmethod
    def _simultaneous_splits(rectangles: list[QRect], horizontal: bool) -> int:
        """Count the most rectangles sharing one band across the split axis.

        A horizontal request balances columns sharing a vertical band;
        a vertical request balances rows sharing a horizontal band.
        """
        events = []
        for rectangle in rectangles:
            start = rectangle.top() if horizontal else rectangle.left()
            length = rectangle.height() if horizontal else rectangle.width()
            events.extend(((start, 1), (start + length, -1)))
        active = maximum = 0
        for _, change in sorted(events):
            active += change
            maximum = max(maximum, active)
        return max(1, maximum)

    def equalize_workspace(self) -> None:
        """Balance outer and Script Terminal splits without changing topology."""
        self._equalize_dock_area(
            self.main_window,
            [dock for dock in self.all_docks if dock is not self.sidebar],
        )
        terminal = self.python_terminal
        if terminal.dock_area.isVisible():
            self._equalize_dock_area(
                terminal.dock_area, [terminal.editor_dock, terminal.console_dock]
            )

    def get_all_docks(self) -> list[QDockWidget]:
        """Return a list of all managed dock widgets."""
        return self.all_docks

    def connect_signals(self) -> None:
        """Connect signals for the managed panels."""
        self.sidebar_content_widget.menuSelected.connect(self.on_sidebar_menu_selected)
        self.sidebar_content_widget.showWipMessage.connect(self._on_sidebar_wip_message)
        started = getattr(self.python_terminal, "commandStarted", None)
        if started is not None:
            started.connect(self._remember_optic)
        self.python_terminal.commandExecuted.connect(self._refresh_if_optic_changed)

    def _optic_state(self) -> bytes | None:
        """Serialize the lens to compare it around a terminal command."""
        try:
            return pickle.dumps(self.connector.get_optic().to_dict(), protocol=5)
        except Exception:  # not serializable: assume it changed
            logger.debug("Optic cannot be serialized.", exc_info=True)
            return None

    def _remember_optic(self) -> None:
        self._optic_before_command = self._optic_state()

    def _refresh_if_optic_changed(self) -> None:
        """Announce a lens change only if the command changed the lens."""
        before = getattr(self, "_optic_before_command", None)
        self._optic_before_command = None
        if before is None or before != self._optic_state():
            self.connector.opticChanged.emit()

    def _on_sidebar_wip_message(self, message: str) -> None:
        """Forward a WIP message from the sidebar to the toast manager.

        Args:
            message: The notification text to display.
        """
        tm = getattr(self.main_window, "toast_manager", None)
        if tm is not None:
            tm.notify(message, "info")

    def on_sidebar_menu_selected(self, button_name: str) -> None:
        """Open the workspace that a sidebar button stands for.

        Args:
            button_name: Internal name of the clicked sidebar button (e.g.
                ``"analysis"``, ``"design"``).
        """
        activate = getattr(self, "activate_workspace", None)
        if activate is not None and button_name in self.workspaces:
            activate(button_name)
            return
        # Without workspace support (minimal hosts), fall back to fronting
        # the single dock that belongs to the button.
        dock_map = {
            "analysis": self.analysis_dock,
            "optimization": self.optimization_dock,
            "scripts": self.terminal_dock,
            "design": self.lens_editor_dock,
        }
        dock = dock_map.get(button_name)
        if dock:
            dock.show()
            dock.raise_()

    def update_theme(self, theme_name: str) -> None:
        """Propagate a theme change to all relevant panels.

        Args:
            theme_name: Either ``"dark"`` or ``"light"``.
        """
        self.sidebar_content_widget.update_icons(theme_name)
        self.analysis_panel.update_theme(theme_name)
        self.viewer_panel.update_theme(theme_name)
        self.python_terminal.set_theme(theme_name)
        self.optimization_panel.update_theme(theme_name)
        for panel in (self.dash_panel, self.requirements_panel, self.tune_panel):
            panel.set_theme(theme_name)
        materials = getattr(self, "materials_panel", None)
        if materials is not None:
            materials.set_theme(theme_name)
        results = getattr(self, "tolerancing_results_panel", None)
        set_theme = getattr(results, "set_theme", None)
        if set_theme is not None:
            set_theme(theme_name)
