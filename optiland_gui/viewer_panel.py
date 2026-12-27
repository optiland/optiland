"""
Provides the main viewing panel for optical systems.

This module defines the `ViewerPanel`, which contains tabs for 2D and 3D
visualizations of the optical system. It includes `MatplotlibViewer` for 2D
plots and `VTKViewer` for 3D rendering.

@author: Manuel Fragata Mendes, 2025
"""

from __future__ import annotations

import logging
import sys

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from PySide6.QtCore import Qt, QTimer, Signal, Slot
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from optiland_gui.theme.icons import icon

from .opengl_probe import opengl_usable
from .widgets.spinbox_hit_areas import DoubleSpinBox, SpinBox

try:
    import vtk
    from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor

    VTK_AVAILABLE = True
except ImportError:
    VTK_AVAILABLE = False


from typing import TYPE_CHECKING, Any

from . import gui_plot_utils
from .analysis_panel import CustomMatplotlibToolbar
from .config import DEFAULT_TAB_POSITION
from .layout_highlighting import LayoutHighlightController
from .layout_highlighting_3d import LayoutHighlightController3D
from .layout_presenter import (
    present_2d,
    present_2d_preview,
    present_3d,
    present_sag,
    reset_preview_state,
    style_chief_rays,
)
from .layout_scene import LayoutScene2D, LayoutScene3D
from .services.job_records import OpticSnapshot
from .services.preferences import preferences
from .tune_preview import TunePreviewMixin
from .utils.plot_theme import style_figure
from .utils.variants import set_variant
from .viewer_prefs import (
    PREF_DISTRIBUTION,
    PREF_HIGHLIGHT_CHIEF,
    PREF_NUM_RAYS,
    PREF_QUALITY_3D,
    PREF_RAY_COLOR_MODE,
    PREF_SHOW_CHIEF,
)
from .widgets.layout_job_view import LayoutJobView
from .widgets.ray_count import RayCountSpinBox

if TYPE_CHECKING:
    from .optiland_connector import OptilandConnector

logger = logging.getLogger(__name__)


def _create_render_window() -> Any:
    """Return the render window to embed in the Qt widget, or ``None``.

    ``vtkRenderWindow()`` goes through VTK's object factory, which on Windows
    probes OpenGL support by opening and initializing a real, unparented
    ``vtkWin32OpenGLRenderWindow``. That probe is the stray second window seen
    at startup. Constructing the platform class directly skips the probe and
    lets ``QVTKRenderWindowInteractor`` embed the window in its widget.

    Returns:
        A ``vtkWin32OpenGLRenderWindow`` on Windows; ``None`` elsewhere (or when
        the class is unavailable), so the interactor uses the factory default.
    """
    if sys.platform != "win32":
        return None
    try:
        from vtkmodules.vtkRenderingOpenGL2 import vtkWin32OpenGLRenderWindow
    except ImportError:
        return None
    return vtkWin32OpenGLRenderWindow()


def _route_vtk_messages_to_stderr() -> None:
    """Stop VTK from opening its modal output window on warnings and errors."""
    window = vtk.vtkOutputWindow.GetInstance()
    if window is not None and hasattr(window, "SetDisplayModeToAlwaysStdErr"):
        window.SetDisplayModeToAlwaysStdErr()


#: Job target of the layout of an inspected tolerancing trial.
_INSPECT_TARGET = "layout-inspect"


class SagViewer(QWidget):
    """A widget for displaying a 2D sag plot of a selected optical surface."""

    def __init__(self, connector: OptilandConnector, parent=None):
        super().__init__(parent)
        self.connector = connector
        self.current_theme = "dark"

        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(5, 5, 5, 5)
        main_layout.setSpacing(25)

        # Main Plotting Area
        plot_widget = QWidget()
        plot_layout = QVBoxLayout(plot_widget)
        plot_layout.setContentsMargins(0, 0, 0, 0)
        plot_layout.setSpacing(2)
        main_layout.addWidget(plot_widget, 1)

        # --- Toolbar and Title ---
        toolbar_container = QWidget()
        toolbar_container.setObjectName("ViewerToolbarContainer")
        toolbar_container.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        toolbar_container.setMaximumHeight(60)
        toolbar_layout = QHBoxLayout(toolbar_container)
        toolbar_layout.setContentsMargins(0, 0, 0, 0)
        plot_layout.addWidget(toolbar_container)

        # --- Matplotlib Canvas ---
        self.figure = style_figure(Figure(figsize=(5, 5), dpi=100))
        self.canvas = FigureCanvas(self.figure)
        plot_layout.addWidget(self.canvas, 1)

        # --- Add Toolbar to container ---
        self.toolbar = CustomMatplotlibToolbar(self.canvas, toolbar_container)
        toolbar_layout.addWidget(self.toolbar)
        toolbar_layout.addStretch()

        # Add settings toggle button to toolbar
        self.settings_toggle_btn = QToolButton()
        self.settings_toggle_btn.setToolTip("Toggle Sag Viewer Settings")
        self.settings_toggle_btn.setCheckable(True)
        self.settings_toggle_btn.setChecked(True)
        self.settings_toggle_btn.toggled.connect(self._toggle_settings)
        self.toolbar.addWidget(self.settings_toggle_btn)

        # Re-route the toolbar's home button to our full plot refresh
        for action in self.toolbar.actions():
            if action.toolTip() == "Reset original view":
                action.triggered.disconnect()
                action.triggered.connect(self.reset_view)
                break

        # --- Cursor Coordinate Label ---
        self.cursor_coord_label = QLabel("", self.canvas)
        self.cursor_coord_label.setObjectName("CursorCoordLabel")
        self.cursor_coord_label.setVisible(False)
        self.cursor_coord_label.setAttribute(
            Qt.WidgetAttribute.WA_TransparentForMouseEvents
        )

        # Connect mouse move event
        self.canvas.mpl_connect("motion_notify_event", self.on_mouse_move_on_plot)

        # Settings Area
        self.settings_area = QWidget()
        self.settings_area.setFixedWidth(220)
        settings_layout = QVBoxLayout(self.settings_area)
        settings_layout.addWidget(QLabel("Sag Viewer Settings"))

        settings_form = QFormLayout()
        self.surface_selector = SpinBox()
        self.surface_selector.setRange(0, 100)
        settings_form.addRow("Surface Index:", self.surface_selector)

        self.x_cross_section = DoubleSpinBox()
        self.x_cross_section.setRange(-1000, 1000)
        self.x_cross_section.setValue(0.0)
        settings_form.addRow("X Cross-section (for Y-plot):", self.x_cross_section)

        self.y_cross_section = DoubleSpinBox()
        self.y_cross_section.setRange(-1000, 1000)
        self.y_cross_section.setValue(0.0)
        settings_form.addRow("Y Cross-section (for X-plot):", self.y_cross_section)

        settings_layout.addLayout(settings_form)
        settings_layout.addStretch()

        self.maxExtentSpinBox = DoubleSpinBox()
        self.maxExtentSpinBox.setRange(0.01, 1000.0)
        self.maxExtentSpinBox.setValue(20.0)  # Default value
        self.maxExtentSpinBox.setSuffix(" mm")
        self.maxExtentSpinBox.setToolTip("Set the viewing area extent (±mm)")
        self.maxExtentSpinBox.valueChanged.connect(self.plot_sag)

        settings_form.addRow("View Extent:", self.maxExtentSpinBox)

        apply_button = QPushButton("Plot Sag")
        set_variant(apply_button, "secondary")
        apply_button.clicked.connect(self.plot_sag)
        settings_layout.addWidget(apply_button)
        main_layout.addWidget(self.settings_area)

        # Initial setup
        self.layout_job = LayoutJobView(
            self, "sag", plot_layout, self._layout_parameters, self._present_layout
        )
        self.connector.document_state.committed.connect(self._on_document_change)
        self.update_surface_range()
        self.layout_job.redraw()
        self.update_theme()

    def _layout_parameters(self):
        return {
            "surface_index": self.surface_selector.value(),
            "x_cross_section": self.x_cross_section.value(),
            "y_cross_section": self.y_cross_section.value(),
            "max_extent": self.maxExtentSpinBox.value(),
        }

    def _present_layout(self, data, context, restyle=False):
        present_sag(self, data, context, restyle)

    def _toggle_settings(self, checked):
        """Toggle the visibility of the settings panel."""
        self.settings_area.setVisible(checked)

    def on_mouse_move_on_plot(self, event):
        """Displays the cursor's coordinates on the plot."""
        if event.inaxes:
            # Determine which axis the cursor is over for a more informative label
            axis_label = "Pos"
            if event.inaxes.get_xlabel() == "X-coordinate":
                axis_label = "(X, Sag)"
            elif event.inaxes.get_ylabel() == "Y-coordinate (mm)":
                axis_label = "(X, Y)"
            elif event.inaxes.get_xlabel() == "Sag (z)":
                axis_label = "(Sag, Y)"

            x_coord = f"{event.xdata:.3f}" if event.xdata is not None else "---"
            y_coord = f"{event.ydata:.3f}" if event.ydata is not None else "---"
            self.cursor_coord_label.setText(f"{axis_label} = ({x_coord}, {y_coord})")
            self.cursor_coord_label.adjustSize()
            # Position at the bottom-left of the canvas
            self.cursor_coord_label.move(
                5, self.canvas.height() - self.cursor_coord_label.height() - 5
            )
            self.cursor_coord_label.setVisible(True)
            self.cursor_coord_label.raise_()
        else:
            self.cursor_coord_label.setVisible(False)

    def update_surface_range(self):
        """Updates the range of the surface selector spinbox."""
        count = self.connector.get_surface_count()
        self.surface_selector.setRange(0, max(0, count - 1))

    def _on_document_change(self, change):
        if change.structural:
            self.update_surface_range()

    def update_theme(self, theme="dark"):
        self.current_theme = theme
        self.toolbar.update_theme(theme)
        self.settings_toggle_btn.setIcon(icon("settings", mode=theme))
        self.layout_job.redraw()

    @Slot()
    def plot_sag(self):
        """Request a visible sag update without evaluating geometry on Qt."""
        self.layout_job.request()

    def reset_view(self):
        """Fit the retained sag data without rerunning surface calculations."""
        if self.layout_job.data is not None:
            self.layout_job.redraw()
        else:
            self.layout_job.request()


class ViewerPanel(QWidget):
    """
    A widget that contains multiple viewers for the optical system.

    This panel uses a QTabWidget to host different types of viewers, such as
    a 2D plot and a 3D rendering of the system.

    Attributes:
        connector (OptilandConnector): The connector to the main application logic.
        tabWidget (QTabWidget): The widget hosting the different viewer tabs.
        viewer2D (MatplotlibViewer): The 2D viewer widget.
        viewer3D (VTKViewer or QLabel): The 3D viewer widget, or a label if VTK
                                        is unavailable.
    """

    def __init__(self, connector: OptilandConnector, parent=None):
        """
        Initializes the ViewerPanel.

        Args:
            connector (OptilandConnector): The connector to the main application logic.
            parent (QWidget, optional): The parent widget. Defaults to None.
        """
        super().__init__(parent)
        self.connector = connector

        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        self.tabWidget = QTabWidget()
        self.tabWidget.setTabPosition(DEFAULT_TAB_POSITION)

        # Create 2D Viewer Tab
        self.viewer2D = MatplotlibViewer(self.connector)
        viewer2d_container = self._create_2d_viewer_tab()
        self.tabWidget.addTab(viewer2d_container, "2D Layout")

        # Create 3D Viewer Tab
        self.viewer3D = None
        if VTK_AVAILABLE:
            self.viewer3D = VTKViewer(self.connector)
            self.tabWidget.addTab(self.viewer3D, "3D Layout")

        # Create Sag Viewer Tab
        self.sagViewer = SagViewer(self.connector, self)
        self.tabWidget.addTab(self.sagViewer, "Sag")

        main_layout.addWidget(self.tabWidget)

        # Each LayoutJobView owns immediate optical invalidation and coalesced
        # visible requests. Public Loaded/Changed signals must not request a
        # synchronous duplicate while a classified transaction is still open.

    def _create_2d_viewer_tab(self):
        """Creates the container widget for the 2D viewer, including its toolbar."""
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(5, 5, 5, 5)

        layout.addWidget(self.viewer2D)
        return container

    @Slot()
    def update_viewers(self):
        """Updates all active viewers with the current optic data."""
        if self.viewer2D:
            self.viewer2D.plot_optic(preserve_zoom=self.viewer2D.preserve_zoom)
        if self.viewer3D:
            self.viewer3D.render_optic()

    def update_theme(self, theme_name: str):
        """Updates the theme for all viewers in this panel."""
        if self.viewer2D:
            self.viewer2D.update_theme(theme_name)
        if self.viewer3D:
            self.viewer3D.update_theme(theme_name)
        if self.sagViewer:
            self.sagViewer.update_theme(theme_name)


class MatplotlibViewer(TunePreviewMixin, QWidget):
    """
    A widget for displaying a 2D plot of the optical system using Matplotlib.

    This viewer includes a Matplotlib canvas, a custom toolbar, and a settings
    panel for controlling the plot, such as the number of rays to trace.

    Attributes:
        figure (Figure): The Matplotlib figure object.
        canvas (FigureCanvas): The canvas widget that displays the figure.
        ax (Axes): The Matplotlib axes object for plotting.
        toolbar (CustomMatplotlibToolbar): The toolbar for plot navigation.
        settings_area (QWidget): The panel for viewer-specific settings.
    """

    #: Emitted when a trial inspection ends, however it ends.
    inspectionEnded = Signal()

    def __init__(self, connector: OptilandConnector, parent=None):
        """
        Initializes the MatplotlibViewer.

        Args:
            connector (OptilandConnector): The connector to the main application logic.
            parent (QWidget, optional): The parent widget. Defaults to None.
        """
        super().__init__(parent)
        self.connector = connector
        self.current_theme = "dark"

        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(5)

        viewer_widget = QWidget()
        self.layout = QVBoxLayout(viewer_widget)
        self.layout.setContentsMargins(0, 0, 0, 0)
        self.layout.setSpacing(2)
        main_layout.addWidget(viewer_widget, 1)

        self.toolbar_container = QWidget()
        self.toolbar_container.setObjectName("ViewerToolbarContainer")
        toolbar_layout = QHBoxLayout(self.toolbar_container)
        toolbar_layout.setContentsMargins(5, 0, 5, 0)
        self.layout.addWidget(self.toolbar_container)

        plot_container = QWidget()
        plot_container.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        plot_layout = QVBoxLayout(plot_container)
        plot_layout.setContentsMargins(0, 0, 0, 0)
        self.layout.addWidget(plot_container, 1)

        self.figure = style_figure(Figure(figsize=(5, 4), dpi=100))
        self.canvas = FigureCanvas(self.figure)
        plot_layout.addWidget(self.canvas)
        self.ax = self.figure.add_subplot(111)
        self.interaction_state = None
        self.highlight_controller = None
        self._highlight_bindings = None

        self.scene = LayoutScene2D()
        self._init_fit_view_pill()

        self.toolbar = CustomMatplotlibToolbar(self.canvas, self.toolbar_container)
        toolbar_layout.addWidget(self.toolbar)
        toolbar_layout.addStretch()

        for action in self.toolbar.actions():
            if action.toolTip() == "Reset original view":
                # Disconnect the default trigger
                action.triggered.disconnect()
                # Connect our full plot refresh method
                action.triggered.connect(self.reset_view)
                break

        self.settings_area = QWidget()
        self.settings_area.setObjectName("ViewerSettingsArea")
        self.settings_area.setFixedWidth(200)
        self.settings_area.setVisible(False)
        settings_layout = QVBoxLayout(self.settings_area)
        self.settings_form_layout = QFormLayout()

        prefs = preferences()
        self.num_rays_spinbox = RayCountSpinBox()
        self.settings_form_layout.addRow("Num Rays:", self.num_rays_spinbox)

        self.dist_combo = QComboBox()
        self.dist_combo.addItems(["line_y", "line_x", "hexapolar", "random"])
        self.settings_form_layout.addRow("Distribution:", self.dist_combo)
        self.dist_combo.currentTextChanged.connect(
            self.num_rays_spinbox.set_distribution
        )
        self.dist_combo.setCurrentText(prefs.get(PREF_DISTRIBUTION.key))
        self.num_rays_spinbox.setValue(int(prefs.get(PREF_NUM_RAYS.key)))
        self.num_rays_spinbox.normalize()

        self.color_by_combo = QComboBox()
        self.color_by_combo.setObjectName("ray_color_mode")
        self.color_by_combo.addItem("Field", "field")
        self.color_by_combo.addItem("Wavelength", "wavelength")
        mode_index = self.color_by_combo.findData(prefs.get(PREF_RAY_COLOR_MODE.key))
        if mode_index >= 0:
            self.color_by_combo.setCurrentIndex(mode_index)
        self.color_by_combo.currentIndexChanged.connect(self.plot_optic)
        self.settings_form_layout.addRow("Color by:", self.color_by_combo)

        self.show_chief_checkbox = QCheckBox("Show chief ray")
        self.show_chief_checkbox.setObjectName("show_chief_ray")
        self.show_chief_checkbox.setChecked(bool(prefs.get(PREF_SHOW_CHIEF.key)))
        self.show_chief_checkbox.setToolTip(
            "Draw each field's pupil-center ray. It is part of Num Rays, so one "
            "ray fewer is drawn without it. A single ray is always drawn."
        )
        self.settings_form_layout.addRow(self.show_chief_checkbox)
        self.chief_ray_checkbox = QCheckBox("Highlight chief ray")
        self.chief_ray_checkbox.setEnabled(self.show_chief_checkbox.isChecked())
        self.show_chief_checkbox.toggled.connect(self.chief_ray_checkbox.setEnabled)
        self.show_chief_checkbox.toggled.connect(lambda: style_chief_rays(self))
        self.chief_ray_checkbox.setObjectName("highlight_chief_ray")
        self.chief_ray_checkbox.setChecked(bool(prefs.get(PREF_HIGHLIGHT_CHIEF.key)))
        self.chief_ray_checkbox.setToolTip(
            "Draw each field's pupil-center ray in blue above the other 2D rays. "
            "The chief is included in Num Rays; unchecking restores its normal style."
        )
        self.chief_ray_checkbox.toggled.connect(lambda: style_chief_rays(self))
        self.settings_form_layout.addRow(self.chief_ray_checkbox)
        prefs.changed.connect(self._on_pref_changed)

        apply_button = QPushButton("Apply")
        set_variant(apply_button, "secondary")
        apply_button.clicked.connect(self.plot_optic)

        settings_layout.addLayout(self.settings_form_layout)
        settings_layout.addStretch()
        settings_layout.addWidget(apply_button)
        main_layout.addWidget(self.settings_area)

        self.settings_toggle_btn = QToolButton()
        self.settings_toggle_btn.setToolTip("Toggle Viewer Settings")
        self.settings_toggle_btn.setCheckable(True)
        self.settings_toggle_btn.toggled.connect(self.settings_area.setVisible)
        self.toolbar.addWidget(self.settings_toggle_btn)

        self.cursor_coord_label = QLabel("", self.canvas)
        self.cursor_coord_label.setObjectName("CursorCoordLabel")
        self.cursor_coord_label.setVisible(False)
        self.cursor_coord_label.setAttribute(
            Qt.WidgetAttribute.WA_TransparentForMouseEvents
        )

        self.canvas.mpl_connect("motion_notify_event", self.on_mouse_move_on_plot)
        self.connect_limit_callbacks()

        self.preserve_zoom = False
        self.decorate = None  # called with the data of every layout drawn
        self._init_live_preview()
        self.layout_job = LayoutJobView(
            self, "2d", self.layout, self._layout_parameters, self._present_layout
        )
        self.plot_optic()
        self.update_theme()

    @property
    def _user_initiated_view_change(self) -> bool:
        """Whether the user zoomed or panned away from the fitted view."""
        return self.scene.user_changed_view

    @_user_initiated_view_change.setter
    def _user_initiated_view_change(self, value: bool) -> None:
        self.scene.user_changed_view = bool(value)
        self._sync_fit_pill()

    def _init_fit_view_pill(self) -> None:
        """Create the "Fit view" pill shown after a manual zoom or pan."""
        self.fit_view_pill = QToolButton(self.canvas)
        self.fit_view_pill.setObjectName("FitViewPill")
        self.fit_view_pill.setText("Fit view")
        self.fit_view_pill.setToolTip("Fit the whole layout in view (double-click)")
        self.fit_view_pill.setToolButtonStyle(
            Qt.ToolButtonStyle.ToolButtonTextBesideIcon
        )
        self.fit_view_pill.setCursor(Qt.CursorShape.PointingHandCursor)
        self.fit_view_pill.setIcon(icon("fit-view", mode="dark"))
        self.fit_view_pill.clicked.connect(lambda _checked=False: self.reset_view())
        self.fit_view_pill.hide()
        self.canvas.mpl_connect("button_press_event", self._on_canvas_press)
        self.canvas.mpl_connect("resize_event", lambda _e: self._place_fit_pill())

    def _on_canvas_press(self, event) -> None:
        """Double-click on the plain canvas fits the view."""
        if event.dblclick and event.button == 1 and not self.toolbar.mode:
            self.reset_view()

    def _sync_fit_pill(self) -> None:
        pill = getattr(self, "fit_view_pill", None)
        if pill is None:
            return
        if self.scene.user_changed_view:
            self._place_fit_pill()
            pill.show()
            pill.raise_()
        else:
            pill.hide()
        if getattr(self, "preview_badge", None) is not None:
            self._place_badge()

    def _place_fit_pill(self) -> None:
        pill = self.fit_view_pill
        pill.adjustSize()
        pill.move(max(self.canvas.width() - pill.width() - 8, 4), 8)

    def connect_limit_callbacks(self):
        """Watch the axes limits; ``Axes.clear`` drops the callbacks, so redo it."""
        self.ax.callbacks.connect("xlim_changed", self.on_ax_limit_changed)
        self.ax.callbacks.connect("ylim_changed", self.on_ax_limit_changed)

    def on_ax_limit_changed(self, ax):
        """Callback for when axis limits change, to detect user interaction."""
        if not self.scene.drawing:
            self._user_initiated_view_change = True

    def reset_view(self):
        """Fit retained geometry without launching another optical calculation."""
        self._user_initiated_view_change = False
        self.scene.preserve_next = False
        if self.layout_job.data is not None:
            self._present_layout(
                self.layout_job.data, self.layout_job.context, reset=True
            )
        else:
            self.layout_job.request()

    def on_mouse_move_on_plot(self, event):
        """
        Displays the cursor's coordinates when no navigation gesture is active.

        Args:
            event: The Matplotlib motion notify event.
        """
        has_coordinates = (
            event.inaxes is self.ax
            and event.xdata is not None
            and event.ydata is not None
        )
        if has_coordinates and not self.toolbar.is_dragging:
            x_coord = f"{event.xdata:.3f}"
            y_coord = f"{event.ydata:.3f}"
            self.cursor_coord_label.setText(f"(Z, Y) = ({x_coord}, {y_coord})")
            self.cursor_coord_label.adjustSize()
            self.cursor_coord_label.move(5, 5)
            self.cursor_coord_label.setVisible(True)
            self.cursor_coord_label.raise_()
        else:
            self.cursor_coord_label.setVisible(False)

    def update_theme(self, theme="dark"):
        """
        Updates the theme of the Matplotlib plot.

        Args:
            theme (str, optional): The theme name ('dark' or 'light').
                                   Defaults to "dark".
        """
        if self.current_theme != theme:
            self.current_theme = theme
            gui_plot_utils.apply_gui_matplotlib_styles(theme=self.current_theme)
            self.layout_job.redraw()
        self.toolbar.update_theme(theme)
        self.settings_toggle_btn.setIcon(icon("settings", mode=theme))
        self.fit_view_pill.setIcon(icon("fit-view", "text-primary", mode=theme))

    def set_interaction_state(self, state):
        """Attach shared editor state without recomputing the existing scene."""
        if self.highlight_controller is not None:
            self.interaction_state.changed.disconnect(self.highlight_controller.apply)
            self.highlight_controller.clear()
            self.highlight_controller.deleteLater()
        self.interaction_state = state
        self.highlight_controller = LayoutHighlightController(
            self.ax, self.canvas, state, lambda: self.current_theme
        )
        if self._highlight_bindings is not None:
            self.install_2d_highlight_bindings(*self._highlight_bindings)

    def clear_2d_highlights(self):
        """Forget artist references before replacing the axes contents."""
        self._highlight_bindings = None
        if self.highlight_controller is not None:
            self.highlight_controller.clear()

    def install_2d_highlight_bindings(
        self, body_artists, surface_artists, boundary_coordinates, reference_coordinates
    ):
        """Install GUI-local ownership of an accepted worker-prepared scene."""
        self._highlight_bindings = (
            body_artists,
            surface_artists,
            boundary_coordinates,
            reference_coordinates,
        )
        if self.highlight_controller is not None:
            self.interaction_state.sync_document(self.connector.get_optic())
            self.highlight_controller.install_bindings(*self._highlight_bindings)

    def _layout_parameters(self):
        self.num_rays_spinbox.normalize()
        return {
            "num_rays": self.num_rays_spinbox.value(),
            "distribution": self.dist_combo.currentText(),
            "color_mode": self.color_by_combo.currentData() or "field",
        }

    @Slot(str)
    def _on_pref_changed(self, key: str) -> None:
        """Synchronize viewer controls when a Viewer preference changes."""
        prefs = preferences()
        if key == PREF_RAY_COLOR_MODE.key:
            idx = self.color_by_combo.findData(prefs.get(key))
            if idx >= 0 and idx != self.color_by_combo.currentIndex():
                self.color_by_combo.setCurrentIndex(idx)
        elif key == PREF_NUM_RAYS.key:
            val = int(prefs.get(key))
            if val != self.num_rays_spinbox.value():
                self.num_rays_spinbox.setValue(val)
                self.plot_optic()
        elif key == PREF_DISTRIBUTION.key:
            if prefs.get(key) != self.dist_combo.currentText():
                self.dist_combo.setCurrentText(prefs.get(key))
                self.plot_optic()
        elif key == PREF_SHOW_CHIEF.key:
            self.show_chief_checkbox.setChecked(bool(prefs.get(key)))
        elif key == PREF_HIGHLIGHT_CHIEF.key:
            self.chief_ray_checkbox.setChecked(bool(prefs.get(key)))

    def _present_layout(self, data, context, restyle=False, *, reset=False):
        if self._tuning == "released" and not restyle and not reset:
            self.end_preview()  # the tuned lens is now the open one, traced here
        if self._preview_active and not self._preview_paused:
            # An optimization preview owns the canvas; document-driven refreshes
            # are kept by the job view and shown when the preview ends.
            if (restyle or reset) and self._preview_scene is not None:
                reset_preview_state(self)
                self._draw_preview(self._preview_scene)
            return
        present_2d(self, data, context, restyle, reset=reset)
        style_chief_rays(self)
        if self.decorate is not None:
            self.decorate(data)

    # ------------------------------------------------------------------
    # Live optimization preview
    # ------------------------------------------------------------------

    def _init_live_preview(self):
        """Follow the optimization service's candidate frames, read-only."""
        self._preview_active = False
        self._preview_paused = False
        self._tuning = ""  # "live" while a slider moves, then "released"
        self._inspect_banner = None
        self._inspect_token = None
        self._inspect_job = None
        self._preview_scene = None
        self._preview_ghost = None
        self._preview_context = None
        self._preview_edit_token = None
        self.preview_badge = QLabel("", self.canvas)
        self.preview_badge.setObjectName("LivePreviewBadge")
        self.preview_badge.setProperty("state", "live")
        self.preview_badge.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.preview_badge.hide()
        self.canvas.mpl_connect("resize_event", lambda _e: self._place_badge())
        service = getattr(self.connector, "optimization_service", None)
        if service is not None:
            service.progressChanged.connect(self._on_optimization_progress)
            # The preview must show the very ray set the layout shows.
            service.layout_options_provider = self._layout_parameters
            service.completed.connect(self.end_preview)
            service.failed.connect(self.end_preview)
        self.connector.document_state.committed.connect(self._on_document_committed)
        jobs = getattr(self.connector, "calculation_jobs", None)
        if jobs is not None:
            jobs.finished.connect(self._on_inspection_layout)

    def _place_badge(self):
        badge = self.preview_badge
        # A long trial banner wraps instead of running off a narrow canvas.
        width = max(self.canvas.width() - 16, 80)
        badge.setWordWrap(False)
        badge.setMaximumWidth(width)
        if badge.sizeHint().width() > width:
            badge.setWordWrap(True)
            badge.setFixedWidth(width)
        else:
            badge.setMinimumWidth(0)
        self.preview_badge.adjustSize()
        x = max(self.canvas.width() - self.preview_badge.width() - 8, 4)
        pill = getattr(self, "fit_view_pill", None)
        top = 8 + pill.height() + 6 if pill is not None and pill.isVisible() else 8
        self.preview_badge.move(x, top)

    def _set_badge(self, text, state):
        self.preview_badge.setText(text)
        self.preview_badge.setProperty("state", state)
        style = self.preview_badge.style()
        style.unpolish(self.preview_badge)
        style.polish(self.preview_badge)
        self._place_badge()
        self.preview_badge.show()
        self.preview_badge.raise_()

    def _on_optimization_progress(self, details):
        scene = details.get("preview")
        if scene is None or self._preview_paused:
            return
        if self.inspecting:
            self.end_inspection()
        if not self._preview_active:
            optic = self.connector.get_optic()
            request = getattr(self.connector.optimization_service, "_request", None)
            started_at = (request.context or {}).get("edit_token") if request else None
            if optic is None or (
                started_at is not None
                and started_at != self.connector.document_state.edit_token
            ):
                return  # No document, or it was edited since the run started.
            self._start_preview(scene, "Live optimization preview · document unchanged")
        self._preview_scene = scene
        self._draw_preview(scene)

    def _draw_preview(self, scene):
        present_2d_preview(
            self,
            scene,
            self._preview_context,
            self._preview_ghost,
            animate=not self._tuning,
        )
        style_chief_rays(self)

    def _on_document_committed(self, _change):
        # Deferred: a converged run commits its own result just before it ends.
        QTimer.singleShot(0, self._check_preview_edit)

    def _check_preview_edit(self):
        if self.inspecting:
            # GUI-only edits keep the optical token, so they do not end it.
            if self.connector.document_state.token != self._inspect_token:
                self.end_inspection()
            return
        if (
            self._preview_active
            and not self._tuning
            and not self._preview_paused
            and self.connector.document_state.edit_token != self._preview_edit_token
        ):
            self._preview_paused = True
            self._set_badge("Preview paused · document edited", "paused")
            self.layout_job.redraw()

    def end_preview(self, *_args):
        """Leave preview mode and show the document again."""
        if not self._preview_active or self.inspecting:
            return
        self._preview_active = False
        self._preview_paused = False
        self._tuning = ""
        self._preview_scene = self._preview_ghost = None
        reset_preview_state(self)
        self.preview_badge.hide()
        self.layout_job.redraw()

    # ------------------------------------------------------------------
    # Trial inspection
    # ------------------------------------------------------------------

    @property
    def inspecting(self) -> bool:
        """Whether a tolerancing trial is shown instead of the design."""
        return self._inspect_banner is not None

    def show_inspection(self, optic: Any, banner: str) -> None:
        """Draw a detached system over a ghost of the design. Read only.

        The layout is traced in the calculation worker with the viewer's own
        ray settings. The document is not touched.

        Args:
            optic: The perturbed and compensated system.
            banner: Text of the badge on the canvas.
        """
        self.end_preview()
        self._inspect_banner = banner
        self._inspect_token = self.connector.document_state.token
        self._set_badge(f"{banner} \u00b7 preparing\u2026", "inspect")
        # Drop an unfinished trial first, so it cannot arrive under this banner.
        self._inspect_job = None
        self.connector.calculation_jobs.cancel_target(_INSPECT_TARGET)
        try:
            request = self.connector.calculation_jobs.submit(
                _INSPECT_TARGET,
                "optiland_gui.services.layout_tasks:prepare_2d",
                OpticSnapshot.capture(optic),
                self._layout_parameters(),
                context={"surfaces": len(list(optic.surfaces))},
            )
        except Exception as exc:  # reported on the canvas
            logger.debug("Could not draw the trial.", exc_info=True)
            if self._preview_active:  # the previous trial: show the design
                self._preview_active = False
                reset_preview_state(self)
                self.layout_job.redraw()
            self._set_badge(f"Unable to draw the trial: {exc}", "paused")
            return
        self._inspect_job = request.job_id

    def end_inspection(self) -> None:
        """Return to the design."""
        if not self.inspecting:
            return
        self._inspect_banner = None
        self._inspect_job = None
        self.connector.calculation_jobs.cancel_target(_INSPECT_TARGET)
        if self._preview_active:
            self.end_preview()
        else:
            self.preview_badge.hide()
        self.inspectionEnded.emit()

    def _on_inspection_layout(self, result: Any) -> None:
        request = result.request
        if (
            request.target != _INSPECT_TARGET
            or request.job_id != self._inspect_job
            or not self.inspecting
        ):
            return
        if result.status != "succeeded" or not result.current:
            self._set_badge("Unable to draw the trial \u00b7 Esc to exit", "paused")
            return
        identities = list(self.connector.get_optic().surfaces)
        # A trial of an earlier design can have another surface count.
        identities += [object() for _ in range(request.context["surfaces"])]
        self._preview_context = {
            "document_id": self.connector.document_state.token.document_id,
            "surface_identities": tuple(identities),
        }
        design = self.layout_job.data
        single = design is not None and "layouts" not in design  # not a stack
        self._preview_ghost = design if single else result.data
        self._preview_scene = result.data
        self._preview_active = True
        self._preview_paused = False
        reset_preview_state(self)
        self._draw_preview(result.data)
        self._set_badge(self._inspect_banner, "inspect")

    def plot_optic(self, preserve_zoom=False):
        """Request the latest visible layout; calculation belongs to its worker."""
        self.toolbar.finish_navigation()
        self.scene.preserve_next = bool(preserve_zoom)
        self.layout_job.request()


class VTKViewer(QWidget):
    """
    A widget for displaying a 3D rendering of the optical system using VTK.

    This viewer embeds a QVTKRenderWindowInteractor to provide an interactive
    3D view of the optical system and traced rays.

    Attributes:
        vtkWidget (QVTKRenderWindowInteractor): The VTK render window interactor widget.
        renderer (vtkRenderer): The VTK renderer for the scene.
        iren (vtkRenderWindowInteractor): The interactor for camera manipulation.
    """

    def __init__(self, connector: OptilandConnector, parent=None):
        """
        Initializes the VTKViewer.

        Args:
            connector (OptilandConnector): The connector to the main application logic.
            parent (QWidget, optional): The parent widget. Defaults to None.
        """
        super().__init__(parent)

        self.connector = connector
        self.current_theme = "dark"
        self.scene = LayoutScene3D()
        self.interaction_state = None
        self.highlight_controller = None
        self._highlight_context = None
        self._gl_ok = False
        if not VTK_AVAILABLE:
            self.layout = QVBoxLayout(self)
            self.layout.addWidget(QLabel("VTK is not available."))
            return
        if not opengl_usable():
            # VTK would report errors in a pop-up and then hang on the first
            # render, so never create its window on a machine without OpenGL.
            self.layout = QVBoxLayout(self)
            notice = QLabel(
                "3D layout is unavailable: no working OpenGL driver was found.\n"
                "Update or reinstall your graphics driver, then restart Optiland."
            )
            notice.setAlignment(Qt.AlignmentFlag.AlignCenter)
            notice.setWordWrap(True)
            self.layout.addWidget(notice)
            return

        self._gl_ok = True
        _route_vtk_messages_to_stderr()
        self.layout = QVBoxLayout(self)
        self.vtkWidget = QVTKRenderWindowInteractor(self, rw=_create_render_window())
        self.layout.addWidget(self.vtkWidget)

        self.renderer = vtk.vtkRenderer()
        self.vtkWidget.GetRenderWindow().AddRenderer(self.renderer)
        self.iren = self.vtkWidget.GetRenderWindow().GetInteractor()
        self.iren.SetInteractorStyle(vtk.vtkInteractorStyleTrackballCamera())
        self.setup_default_camera()
        self._initialized = False
        self.layout_job = LayoutJobView(
            self, "3d", self.layout, self._layout_parameters, self._present_layout
        )
        preferences().changed.connect(self._on_pref_changed)

    def _layout_parameters(self):
        prefs = preferences()
        return {
            "color_mode": prefs.get(PREF_RAY_COLOR_MODE.key),
            "quality_3d": prefs.get(PREF_QUALITY_3D.key),
        }

    @Slot(str)
    def _on_pref_changed(self, key: str) -> None:
        if key in {PREF_RAY_COLOR_MODE.key, PREF_QUALITY_3D.key}:
            self.render_optic()

    def set_interaction_state(self, state):
        if not self._gl_ok:
            return
        if self.highlight_controller is not None:
            self.interaction_state.changed.disconnect(
                self.highlight_controller.schedule
            )
            self.highlight_controller.clear()
            self.highlight_controller.deleteLater()
        self.interaction_state = state
        self.highlight_controller = LayoutHighlightController3D(self, state)
        if self._highlight_context is not None:
            self.install_3d_highlights(self.scene.actor_specs, self._highlight_context)

    def clear_3d_highlights(self):
        if self.highlight_controller is not None:
            self.highlight_controller.clear()

    def install_3d_highlights(self, actors, context):
        self._highlight_context = context
        if self.highlight_controller is not None:
            self.interaction_state.sync_document(self.connector.get_optic())
            self.highlight_controller.install(actors, context["surface_identities"])

    def showEvent(self, event):
        super().showEvent(event)
        # Context initialization can incur a native driver startup cost. Keep it
        # separate from result installation and never initialize a hidden tab.
        if self._gl_ok and not self._initialized:
            QTimer.singleShot(0, self._initialize_interactor)

    @Slot()
    def _initialize_interactor(self):
        if self.isVisible():
            self.ensure_interactor()

    def ensure_interactor(self) -> None:
        """Initialize the VTK interactor unless that has happened already."""
        if not self._initialized:
            self.iren.Initialize()
            self._initialized = True

    def _present_layout(self, data, context, restyle=False):
        present_3d(self, data, context, restyle)

    def setup_default_camera(self):
        """Sets up the default camera position and orientation for the 3D view."""
        self.renderer.SetBackground(0.1, 0.2, 0.4)
        camera = self.renderer.GetActiveCamera()
        if camera:
            camera.SetPosition(0.2, 0, 0)
            camera.SetFocalPoint(0, 0, 0)
            camera.SetViewUp(0, 1, 0)
            self.renderer.ResetCamera()
            camera.Elevation(0)
            camera.Azimuth(150)

    def update_theme(self, theme="dark"):
        """Restyle retained scene data and defer native rendering for hidden tabs."""
        self.current_theme = theme
        if self._gl_ok:
            self.layout_job.redraw()

    def render_optic(self):
        """Request 3D geometry only when this viewer is visible."""
        if self._gl_ok:
            self.layout_job.request()
