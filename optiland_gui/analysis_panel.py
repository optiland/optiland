"""Defines the main analysis panel for the Optiland GUI.

This module contains the `AnalysisPanel` widget, which is the primary interface
for performing and visualizing optical analyses such as spot diagrams, ray fans,
and MTF plots. It handles dynamic settings generation, plot display, and user
interactions for all supported analysis types.

Author: Manuel Fragata Mendes, 2025
"""

from __future__ import annotations

import ast
import contextlib
import copy
import inspect
import json
import time
import uuid
from enum import Enum
from functools import partial
from typing import TYPE_CHECKING, Literal, get_args, get_origin, get_type_hints

import matplotlib.pyplot as plt
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from PySide6.QtCore import (
    QEasingCurve,
    QEvent,
    QPropertyAnimation,
    QRegularExpression,
    Qt,
    Slot,
)
from PySide6.QtGui import (
    QColor,
    QIcon,
    QPainter,
    QPalette,
    QPixmap,
    QRegularExpressionValidator,
)
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGraphicsOpacityEffect,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpacerItem,
    QSpinBox,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)
from shiboken6 import isValid

from optiland.analysis import (
    Distortion,
    EncircledEnergy,
    FieldCurvature,
    FieldIncidentAngleVsHeight,
    GridDistortion,
    PupilAberration,
    PupilIncidentAngleVsHeight,
    RayFan,
    RmsSpotSizeVsField,
    RmsWavefrontErrorVsField,
    SpotDiagram,
    ThroughFocusSpotDiagram,
    YYbar,
)
from optiland.mtf import FFTMTF, GeometricMTF
from optiland_gui.theme import tokens as _tokens
from optiland_gui.theme.engine import parse_color
from optiland_gui.theme.icons import icon
from optiland_gui.widgets.plot_navigation import PlotNavigationToolbar

from . import gui_plot_utils
from ._analysis_params import apply_param_overrides, resolve_annotation
from .services.analysis_plots import draw_analysis_plot
from .services.job_records import BackendConfig
from .services.preferences import Pref, preferences, register_pref
from .utils.plot_theme import style_figure
from .utils.variants import set_variant
from .widgets.analysis_canvas_viewport import AnalysisCanvasViewport
from .widgets.retained_analysis_canvas import RetainedAnalysisCanvas
from .widgets.ring_spinner import RingSpinner
from .widgets.spinbox_hit_areas import DoubleSpinBox, SpinBox

if TYPE_CHECKING:
    from .optiland_connector import OptilandConnector


#: Navigation actions that use a themed glyph; pan and zoom keep their masks.
_NAV_GLYPHS = {
    "home": "home",
    "back": "undo-2",
    "forward": "redo-2",
    "subplots": "settings",
    "save": "save",
}

register_pref(
    Pref(
        key="compute/auto_refresh_analyses",
        type=bool,
        default=True,
        label="Auto-refresh analyses",
        help_key="settings.auto_refresh_analyses",
        section="Compute",
        description="Automatically rerun fast analyses when the design changes.",
    )
)
register_pref(
    Pref(
        key="compute/auto_refresh_threshold_s",
        type=float,
        default=1.0,
        label="Auto-refresh threshold",
        help_key="settings.auto_refresh_threshold_s",
        section="Compute",
        minimum=0.1,
        maximum=30.0,
        suffix=" s",
        enabled_by="compute/auto_refresh_analyses",
        description="Analyses faster than this threshold rerun automatically.",
    )
)


class CustomMatplotlibToolbar(PlotNavigationToolbar):
    """A custom Matplotlib toolbar with styleable buttons.

    This toolbar assigns unique object names to its buttons, allowing them to be
    styled individually using Qt Style Sheets (QSS). This is useful for creating
    a consistent look and feel that matches the application's theme.

    Args:
        canvas: The Matplotlib canvas to which this toolbar is attached.
        parent: The parent widget.
    """

    def __init__(self, canvas, parent=None):
        super().__init__(canvas, parent, coordinates=False)
        self.setObjectName("MPLNavToolbar")

        # Keep the original alpha masks; repeated theme changes must never
        # recolor an already dimmed disabled icon or replace navigation actions.
        self._navigation_icons = {
            action: action.icon().pixmap(64)
            for action in self.actions()
            if not action.icon().isNull()
        }

        # Assign unique object names to each tool button
        for action in self.actions():
            tooltip = action.toolTip()
            if tooltip:
                action_id = tooltip.split(" ")[0].replace("(", "").replace(")", "")
                button_widget = self.widgetForAction(action)
                if button_widget:
                    button_widget.setObjectName(f"MPL{action_id}Button")
                    button_widget.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.update_theme("dark")

    def update_theme(self, theme="dark"):
        """Theme navigation affordances without changing actions or view mode.

        Colours come from the design tokens; the button chrome itself is styled
        by the ``QToolBar#MPLNavToolbar`` rules of the application stylesheet.
        """
        mode = "dark" if "dark" in theme.lower() else "light"
        toks = _tokens.resolve_tokens(mode, _tokens.DEFAULT_PALETTE)
        foreground = parse_color(toks["text-primary"])
        disabled = parse_color(toks["text-disabled"])
        accent = parse_color(toks["accent"])
        palette = self.palette()
        for role in (QPalette.ColorRole.Window, QPalette.ColorRole.Button):
            palette.setColor(role, parse_color(toks["surface-1"]))
        for role in (QPalette.ColorRole.WindowText, QPalette.ColorRole.ButtonText):
            palette.setColor(role, foreground)
            palette.setColor(QPalette.ColorGroup.Disabled, role, disabled)
        self.setPalette(palette)
        for key, action in self._actions.items():
            glyph = _NAV_GLYPHS.get(key)
            if glyph is not None:
                action.setIcon(icon(glyph, "text-primary", mode=mode))
            elif action in self._navigation_icons:
                action.setIcon(
                    _tinted_icon(
                        self._navigation_icons[action], foreground, accent, disabled
                    )
                )


def _tinted_icon(source: QPixmap, normal: QColor, active: QColor, off: QColor):
    """Recolour the alpha mask *source* for every icon mode."""
    result = QIcon()
    for mode in (
        QIcon.Mode.Normal,
        QIcon.Mode.Active,
        QIcon.Mode.Selected,
        QIcon.Mode.Disabled,
    ):
        color = {
            QIcon.Mode.Normal: normal,
            QIcon.Mode.Disabled: off,
        }.get(mode, active)
        pixmap = source.copy()
        painter = QPainter(pixmap)
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceIn)
        painter.fillRect(pixmap.rect(), color)
        painter.end()
        for state in (QIcon.State.Off, QIcon.State.On):
            result.addPixmap(pixmap, mode, state)
    return result


#: Widget types and the signal that reports a user edit of each.
_EDIT_SIGNALS = (
    ((QSpinBox, QDoubleSpinBox), "valueChanged"),
    ((QCheckBox,), "toggled"),
    ((QComboBox,), "currentIndexChanged"),
    ((QLineEdit,), "textEdited"),
)


def _edit_signal(widget):
    """Return the signal reporting edits of a settings widget, if it has one."""
    for types, name in _EDIT_SIGNALS:
        if isinstance(widget, types):
            return getattr(widget, name)
    return None


class AnalysisPanel(QWidget):
    """A comprehensive panel for running and displaying various optical analyses.

    This widget serves as the main user interface for all optical analysis tasks.
    It features a dropdown to select the analysis type, a central area for
    displaying plots and results, and a collapsible side panel for configuring
    analysis-specific settings. It also includes controls for running, stopping,
    and managing analysis results.

    Attributes:
        ANALYSIS_MAP (dict): A mapping from analysis names to their corresponding
                             classes in the `optiland.analysis` module.
        connector (OptilandConnector): An object that handles communication with
                                       the main Optiland backend.
        current_theme (str): The name of the current UI theme (e.g., "dark").
        analysis_results_pages (list): A cache for storing generated plot pages.
        current_plot_page_index (int): The index of the currently displayed plot page.
    """

    GEOMETRIC_MTF = "Geometric MTF"
    FFT_MTF = "FFT MTF"
    ANALYSIS_ERROR_TITLE = "Analysis Error"
    JSON_FILE_FILTER = "JSON Files (*.json);;All Files (*)"

    ANALYSIS_MAP = {
        "Spot Diagram": SpotDiagram,
        "Ray Fan": RayFan,
        "Angle vs Height (Scan Pupil)": PupilIncidentAngleVsHeight,
        "Angle vs Height (Scan Field)": FieldIncidentAngleVsHeight,
        "Distortion Plot": Distortion,
        "Grid Distortion": GridDistortion,
        "Field Curvature": FieldCurvature,
        "Encircled Energy": EncircledEnergy,
        "RMS Spot Size vs Field": RmsSpotSizeVsField,
        "RMS Wavefront Error vs Field": RmsWavefrontErrorVsField,
        "Through-Focus Spot Diagram": ThroughFocusSpotDiagram,
        # "Incoherent Irradiance": IncoherentIrradiance,
        "Pupil Aberration": PupilAberration,
        GEOMETRIC_MTF: GeometricMTF,
        FFT_MTF: FFTMTF,
        "YYbar": YYbar,
    }

    def __init__(self, connector: OptilandConnector, parent=None):
        """Initializes the AnalysisPanel."""
        super().__init__(parent)
        self._init_attributes(connector)
        self._setup_main_layout()

        self._setup_top_bar()
        self._setup_main_content_area()
        self._setup_log_area()

        self._connect_signals()
        self._set_initial_state()

    def _init_attributes(self, connector):
        """Initializes instance attributes."""
        self.current_theme = "dark"
        self.connector = connector
        self.setWindowTitle("Analysis")
        self.setObjectName("AnalysisPanel")
        gui_plot_utils.apply_gui_matplotlib_styles()

        self.analysis_results_pages = []
        self.current_plot_page_index = -1
        self.active_mpl_canvas_widget = None
        self.active_mpl_toolbar_widget = None
        self.motion_notify_cid = None
        self.current_settings_widgets = {}
        # Mapping of display name → class, built from the registry at init.
        self._analysis_class_map: dict[str, type] = {}
        self.runner = connector._analysis_runner
        self._page_limit = 16
        self._result_budget = 128 * 1024 * 1024
        self._last_durations: dict[str, float] = {}
        self._run_start_times: dict[str, float] = {}
        self._in_flight_auto_runs: set[str] = set()
        self._plot_content_widget: QWidget | None = None
        self.running_spinner: RingSpinner | None = None
        self.running_state_label: QLabel | None = None

    def _setup_main_layout(self):
        """Sets up the main QVBoxLayout for the panel."""
        self.main_layout = QVBoxLayout(self)
        self.main_layout.setContentsMargins(12, 12, 12, 12)
        self.main_layout.setSpacing(8)

    def _setup_top_bar(self):
        """Creates the top bar with analysis selection and control buttons."""
        top_bar_layout = QHBoxLayout()
        top_bar_layout.addWidget(QLabel("Analysis Type:"))
        self.analysisTypeCombo = QComboBox()
        self.analysisTypeCombo.setObjectName("AnalysisTypeCombo")
        self._build_analysis_class_map()
        self._populate_analysis_combo()
        top_bar_layout.addWidget(self.analysisTypeCombo)
        top_bar_layout.addSpacerItem(
            QSpacerItem(
                20, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum
            )
        )

        self.btnRun = QPushButton()
        self.btnRun.setObjectName("RunAnalysisButton")
        self.btnRun.setToolTip("Run Selected Analysis")
        self.btnRun.setFixedSize(25, 25)
        self.btnRunAll = QPushButton()
        self.btnRunAll.setObjectName("RunAllAnalysisButton")
        self.btnRunAll.setFixedSize(25, 25)
        self.btnStop = QPushButton()
        self.btnStop.setObjectName("StopAnalysisButton")
        self.btnStop.setToolTip("Stop Analysis")
        self.btnStop.setFixedSize(25, 25)

        # The workspace's one primary is the context bar's Run; these stay ghost.
        for button in (self.btnRun, self.btnRunAll, self.btnStop):
            set_variant(button, "ghost")
        top_bar_layout.addWidget(self.btnRun)
        top_bar_layout.addWidget(self.btnRunAll)
        top_bar_layout.addWidget(self.btnStop)
        self.main_layout.addLayout(top_bar_layout)

    def _build_analysis_class_map(self) -> None:
        """Build ``_analysis_class_map`` from the analysis registry.

        Calls ``AnalysisRunner.get_analysis_registry`` via the connector and
        populates ``self._analysis_class_map`` with
        ``{display_name: cls}`` entries.  Falls back to ``ANALYSIS_MAP`` if
        the registry returns nothing (e.g. during unit tests with a stub
        connector).
        """
        registry = self.connector._analysis_runner.get_analysis_registry()
        if registry:
            self._analysis_class_map = {name: cls for _, name, cls in registry}
        else:
            self._analysis_class_map = dict(self.ANALYSIS_MAP)

    def _populate_analysis_combo(self) -> None:
        """Populate ``analysisTypeCombo`` with grouped entries from the registry.

        Category names are inserted as bold, disabled header items.
        Selectable analysis entries follow each category header.  If no
        registry entries are available the combo falls back to a flat list
        from ``ANALYSIS_MAP``.
        """
        self.analysisTypeCombo.clear()
        registry = self.connector._analysis_runner.get_analysis_registry()
        if not registry:
            self.analysisTypeCombo.addItems(list(self.ANALYSIS_MAP.keys()))
            return

        model = self.analysisTypeCombo.model()
        current_category: str | None = None
        for category, name, _cls in registry:
            if category != current_category:
                self.analysisTypeCombo.addItem(category)
                header_idx = self.analysisTypeCombo.count() - 1
                header_item = model.item(header_idx)
                header_item.setEnabled(False)
                font = header_item.font()
                font.setBold(True)
                header_item.setFont(font)
                current_category = category
            self.analysisTypeCombo.addItem(name)

        # Select the first selectable item
        for i in range(self.analysisTypeCombo.count()):
            if self.analysisTypeCombo.model().item(i).isEnabled():
                self.analysisTypeCombo.setCurrentIndex(i)
                break

    def _setup_main_content_area(self):
        """Sets up the central area containing the plot and settings panels."""
        main_separator_line = QFrame()
        main_separator_line.setObjectName("MainSeparatorLine")
        main_separator_line.setFrameShape(QFrame.Shape.HLine)
        main_separator_line.setFrameShadow(QFrame.Shadow.Sunken)
        self.main_layout.addWidget(main_separator_line)

        main_content_layout = QHBoxLayout()
        main_content_layout.setSpacing(10)

        self._setup_plot_display_frame(main_content_layout)
        self._setup_settings_panel(main_content_layout)

        self.main_layout.addLayout(main_content_layout, 1)

    def _setup_plot_display_frame(self, parent_layout):
        """Creates the plot display frame, including its title bar and content area."""
        self.plot_display_frame = QFrame()
        self.plot_display_frame.setObjectName("PlotDisplayFrame")
        plot_display_frame_layout = QVBoxLayout(self.plot_display_frame)
        plot_display_frame_layout.setContentsMargins(5, 5, 5, 5)

        # Plot area title bar
        self._setup_plot_title_bar(plot_display_frame_layout)

        # Separator line
        title_plot_separator_line = QFrame()
        title_plot_separator_line.setFrameShape(QFrame.Shape.HLine)
        plot_display_frame_layout.addWidget(title_plot_separator_line)

        # Plot content and pagination
        self._setup_plot_content_area(plot_display_frame_layout)

        parent_layout.addWidget(self.plot_display_frame, 3)

    def _setup_plot_title_bar(self, parent_layout):
        """Creates the title bar for the plot area."""
        self.plot_area_title_bar_layout = QHBoxLayout()
        self.plotTitleLabel = QLabel("Analysis")
        self.plotTitleLabel.setObjectName("PlotTitleLabel")
        self.plot_area_title_bar_layout.addWidget(self.plotTitleLabel)

        self.mpl_toolbar_in_titlebar_container = QWidget()
        self.mpl_toolbar_in_titlebar_container.setObjectName(
            "MPLToolbarInTitlebarContainer"
        )
        self.mpl_toolbar_in_titlebar_layout = QHBoxLayout(
            self.mpl_toolbar_in_titlebar_container
        )
        self.mpl_toolbar_in_titlebar_layout.setContentsMargins(0, 0, 0, 0)
        self.plot_area_title_bar_layout.addWidget(
            self.mpl_toolbar_in_titlebar_container
        )
        self.mpl_toolbar_in_titlebar_container.setVisible(False)
        self.plot_area_title_bar_layout.addStretch()
        self.analysisProgress = QProgressBar()
        self.analysisProgress.setRange(0, 0)
        self.analysisProgress.setMaximumWidth(90)
        self.analysisProgress.setTextVisible(False)
        self.analysisProgress.hide()
        self.plot_area_title_bar_layout.addWidget(self.analysisProgress)

        self.btnRefreshPlot = QPushButton()
        self.btnRefreshPlot.setObjectName("RefreshPlotButton")
        self.btnRefreshPlot.setFixedSize(25, 25)
        self.plot_area_title_bar_layout.addWidget(self.btnRefreshPlot)

        self.toggleSettingsButton = QPushButton()
        self.toggleSettingsButton.setObjectName("ToggleSettingsButton")
        self.toggleSettingsButton.setFixedSize(25, 25)
        set_variant(self.btnRefreshPlot, "ghost")
        set_variant(self.toggleSettingsButton, "ghost")
        self.plot_area_title_bar_layout.addWidget(self.toggleSettingsButton)

        parent_layout.addLayout(self.plot_area_title_bar_layout)

    def _setup_plot_content_area(self, parent_layout):
        """Creates the main plot content area, info labels, and page buttons."""
        plot_content_and_pages_layout = QHBoxLayout()
        plot_content_and_pages_layout.setContentsMargins(0, 0, 0, 0)

        plot_and_info_widget = QWidget()
        plot_and_info_layout = QVBoxLayout(plot_and_info_widget)
        plot_and_info_layout.setContentsMargins(0, 0, 0, 0)

        self.plot_container_widget = QWidget()
        self.plot_container_widget.setObjectName("PlotContainerWidget")
        self.plot_container_widget.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        plot_and_info_layout.addWidget(self.plot_container_widget, 1)

        self.cursor_coord_label = QLabel("", self.plot_container_widget)
        self.cursor_coord_label.setObjectName("CursorCoordLabel")
        self.cursor_coord_label.setVisible(False)
        self.cursor_coord_label.setAttribute(
            Qt.WidgetAttribute.WA_TransparentForMouseEvents
        )

        self.stale_rerun_chip = QPushButton(
            "Out of date \u00b7 Rerun", self.plot_container_widget
        )
        self.stale_rerun_chip.setObjectName("StaleRerunChip")
        self.stale_rerun_chip.setCursor(Qt.CursorShape.PointingHandCursor)
        self.stale_rerun_chip.setVisible(False)
        self.plot_container_widget.installEventFilter(self)

        self.dataInfoLabel = QLabel("Data Analysis info will appear here.")
        self.dataInfoLabel.setObjectName("DataInfoLabel")
        plot_and_info_layout.addWidget(self.dataInfoLabel)

        plot_content_and_pages_layout.addWidget(plot_and_info_widget, 1)

        self._setup_pagination_controls(plot_content_and_pages_layout)

        parent_layout.addLayout(plot_content_and_pages_layout, 1)

    def _setup_pagination_controls(self, parent_layout):
        """Creates the vertical pagination buttons on the right of the plot."""
        self.page_buttons_scroll_area = QScrollArea()
        self.page_buttons_scroll_area.setObjectName("PageButtonsScrollArea")
        self.page_buttons_scroll_area.setWidgetResizable(True)
        self.page_buttons_scroll_area.setFixedWidth(30)
        self.page_buttons_scroll_area.setHorizontalScrollBarPolicy(
            Qt.ScrollBarAlwaysOff
        )

        page_buttons_container_widget = QWidget()
        self.vertical_page_buttons_layout = QVBoxLayout(page_buttons_container_widget)
        self.vertical_page_buttons_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.vertical_page_buttons_layout.setContentsMargins(2, 2, 2, 2)
        self.page_buttons_scroll_area.setWidget(page_buttons_container_widget)

        parent_layout.addWidget(self.page_buttons_scroll_area)

    def _setup_settings_panel(self, parent_layout):
        """Creates the collapsible settings panel on the right."""
        self.settings_area_widget = QWidget()
        self.settings_area_widget.setObjectName("SettingsArea")
        self.settings_area_widget.setFixedWidth(250)
        settings_layout = QVBoxLayout(self.settings_area_widget)
        settings_layout.setContentsMargins(5, 5, 5, 5)
        settings_layout.addWidget(QLabel("Analysis Settings"))

        self.settings_scroll_area = QScrollArea()
        self.settings_scroll_area.setWidgetResizable(True)
        self.settingsContentWidget = QWidget()
        self.settings_form_layout = QFormLayout(self.settingsContentWidget)
        self.settings_scroll_area.setWidget(self.settingsContentWidget)
        settings_layout.addWidget(self.settings_scroll_area, 1)

        settings_button_layout = QHBoxLayout()
        self.btnApplySettings = QPushButton()
        self.btnApplySettings.setObjectName("ApplySettingsButton")
        self.btnApplySettings.setToolTip("Apply current settings and rerun analysis")
        settings_button_layout.addWidget(self.btnApplySettings)

        self.btnSaveSettings = QPushButton()
        self.btnSaveSettings.setObjectName("SaveSettingsButton")
        self.btnSaveSettings.setToolTip("Save current analysis settings to a file")
        settings_button_layout.addWidget(self.btnSaveSettings)

        self.btnLoadSettings = QPushButton()
        self.btnLoadSettings.setObjectName("LoadSettingsButton")
        self.btnLoadSettings.setToolTip("Load analysis settings from a file")
        settings_button_layout.addWidget(self.btnLoadSettings)

        settings_layout.addLayout(settings_button_layout)
        parent_layout.addWidget(self.settings_area_widget, 1)

    def _setup_log_area(self):
        """Creates the log text area at the bottom."""
        self.logArea = QTextEdit()
        self.logArea.setObjectName("LogArea")
        self.logArea.setReadOnly(True)
        self.logArea.setFixedHeight(60)
        self.main_layout.addWidget(self.logArea)

    def _connect_signals(self):
        """Connects all widget signals to their corresponding slots."""
        self.runner.state_changed.connect(self._analysis_state_changed)
        self.runner.finished.connect(self._analysis_finished)
        self.runner.progress.connect(self._analysis_progress)
        self.runner.busy_changed.connect(self._update_analysis_controls)
        self.connector.document_state.changed.connect(self.mark_results_stale)
        self.btnRun.clicked.connect(self.run_analysis_slot)
        self.btnRunAll.clicked.connect(self.run_all_analysis_slot)
        self.btnStop.clicked.connect(self.stop_analysis_slot)
        self.analysisTypeCombo.currentTextChanged.connect(self.on_analysis_type_changed)
        self.toggleSettingsButton.clicked.connect(self.toggle_settings_panel_slot)
        self.btnRefreshPlot.clicked.connect(self._refresh_current_plot_page_slot)
        self.stale_rerun_chip.clicked.connect(self._on_stale_rerun_clicked)
        self.btnApplySettings.clicked.connect(
            self._apply_settings_and_rerun_analysis_slot
        )
        self.btnSaveSettings.clicked.connect(self._save_analysis_settings_slot)
        self.btnLoadSettings.clicked.connect(self._load_analysis_settings_slot)

    def _set_initial_state(self):
        """Sets the initial visibility and state of widgets."""
        self.update_theme()
        self.on_analysis_type_changed(
            self.analysisTypeCombo.currentText(), auto_run=False
        )
        self.update_pagination_ui()
        self.display_plot_page(self.current_plot_page_index)
        self.settings_area_widget.setVisible(False)

    # --- Layout and Widget Management ---
    def _cleanup_figure_canvas(self, canvas_widget: FigureCanvas):
        """Safely disconnects signals and closes a Matplotlib FigureCanvas."""
        if hasattr(canvas_widget, "_event_cids"):
            for cid in canvas_widget._event_cids:
                with contextlib.suppress(TypeError, RuntimeError):
                    canvas_widget.mpl_disconnect(cid)
            canvas_widget._event_cids = []
        plt.close(canvas_widget.figure)

    def _clear_layout(self, layout_to_clear):
        """Iteratively clears all widgets and sub-layouts from a given layout."""
        if layout_to_clear is None:
            return

        while (item := layout_to_clear.takeAt(0)) is not None:
            if (widget := item.widget()) is not None:
                if isinstance(widget, FigureCanvas):
                    self._cleanup_figure_canvas(widget)
                elif isinstance(widget, AnalysisCanvasViewport):
                    self._cleanup_figure_canvas(widget.canvas)
                    widget.close()
                widget.setParent(None)
                widget.deleteLater()
            elif (sub_layout := item.layout()) is not None:
                self._clear_layout(sub_layout)

    # --- Settings Widget Creation ---
    def _create_combobox_for_parameter(self, param_name, default_value):
        """Creates and configures a QComboBox for a given parameter."""
        widget = QComboBox()
        if param_name == "fields":
            options = self.connector.get_field_options()
            for display_name, value_str in options:
                widget.addItem(display_name, userData=value_str)
            all_index = widget.findText("all")
            if all_index != -1:
                widget.setCurrentIndex(all_index)
        elif param_name in ["wavelengths", "wavelength"]:
            options = self.connector.get_wavelength_options()
            for display_name, value_str in options:
                widget.addItem(display_name, userData=value_str)
            default_index = widget.findText(str(default_value))
            if default_index != -1:
                widget.setCurrentIndex(default_index)
        elif param_name == "axis":
            widget.addItems(["Y-Axis (1)", "X-Axis (0)"])
            if default_value is not None:
                widget.setCurrentIndex(0 if default_value == 1 else 1)
        return widget

    def _create_spinbox_for_parameter(self, param_name, default_value, annotation):
        """Creates and configures a QSpinBox or QDoubleSpinBox."""
        if annotation is int:
            widget = SpinBox()
            ranges = {
                "num_rays": (1, 10000000),
                "num_points": (1, 10000000),
                "num_rings": (1, 1024),
                "num_fields": (1, 1024),
                "num_steps": (1, 51),
                "surface_idx": (-100, 1000),
                "detector_surface": (-100, 1000),
                "grid_size": (32, 8192),
            }
            min_v, max_v = ranges.get(param_name, (-1000000, 1000000))
            step_v = 32 if param_name == "grid_size" else 1
            widget.setRange(min_v, max_v)
            widget.setSingleStep(step_v)
            widget.setValue(int(default_value) if default_value is not None else 0)
        else:  # float
            widget = DoubleSpinBox()
            widget.setDecimals(4)

            # Normalized coordinate ranges
            norm_params = [
                "hx",
                "hy",
                "px",
                "py",
                "field_x",
                "field_y",
                "pupil_x",
                "pupil_y",
            ]
            if param_name.lower() in norm_params:
                widget.setRange(-1.0, 1.0)
            else:
                widget.setRange(-1e9, 1e11)

            widget.setSingleStep(0.01 if "delta_focus" in param_name else 0.1)
            widget.setValue(float(default_value) if default_value is not None else 0.0)
        return widget

    def _create_widget_for_string_parameter(self, param_name, default_value):
        """Creates a QComboBox or QLineEdit for a string parameter."""
        combo_options = {
            "distribution": [
                "hexapolar",
                "grid",
                "random",
                "ring",
                "line_x",
                "line_y",
                "gaussian",
                "uniform",
            ],
            "coordinates": ["local", "global"],
            "distortion_type": ["f-tan", "f-theta"],
            "cmap": ["inferno", "viridis", "plasma", "magma", "gray", "jet"],
            "strategy": ["chief_ray", "centroid", "best_fit"],
            "reference": ["chief_ray", "centroid"],
            "zernike_type": ["fringe", "standard", "noll"],
        }
        if param_name in combo_options:
            widget = QComboBox()
            widget.addItems(combo_options[param_name])

            # If default_value is an Enum, use its value or name for matching
            if isinstance(default_value, Enum):
                match_val = str(default_value.value)
            else:
                match_val = str(default_value)

            widget.setCurrentText(match_val if default_value else widget.itemText(0))
        else:
            if isinstance(default_value, Enum):
                text = str(default_value.value)
            else:
                text = str(default_value) if default_value is not None else ""
            widget = QLineEdit(text)
        return widget

    def _prepare_param_details(self, param_name, param_info, default_override=None):
        """Prepares the label, default value, and annotation for a parameter."""
        label_text = param_name.replace("_", " ").title() + ":"
        default_value = (
            default_override
            if default_override is not None
            else param_info.get("default")
        )

        annotation = resolve_annotation(param_info.get("annotation"), default_value)
        annotation, default_value = apply_param_overrides(
            param_name, annotation, default_value
        )
        return label_text, default_value, annotation

    def _create_widget_for_param(self, param_name, annotation, default_value):
        """Factory function to create the appropriate widget for a parameter."""
        widget = None
        if get_origin(annotation) is Literal:
            widget = self._create_literal_combobox(annotation, default_value)
        elif param_name in ["fields", "wavelengths", "wavelength", "axis"]:
            widget = self._create_combobox_for_parameter(param_name, default_value)
        elif annotation in [int, float]:
            widget = self._create_spinbox_for_parameter(
                param_name, default_value, annotation
            )
        elif annotation is bool:
            return self._create_checkbox(param_name, default_value)
        elif annotation is str:
            widget = self._create_widget_for_string_parameter(param_name, default_value)
        elif annotation is tuple or get_origin(annotation) is tuple:
            widget = self._create_tuple_line_edit(default_value)
        return widget

    def _create_literal_combobox(self, annotation, default_value):
        """Creates a QComboBox from a Literal type annotation."""
        widget = QComboBox()
        options = get_args(annotation)
        widget.addItems([str(opt) for opt in options])
        if str(default_value) in [str(o) for o in options]:
            widget.setCurrentText(str(default_value))
        return widget

    def _create_checkbox(self, param_name, default_value):
        """Creates a QCheckBox for a boolean parameter."""
        widget = QCheckBox(param_name.replace("_", " ").title())
        widget.setChecked(bool(default_value) if default_value is not None else False)
        return widget

    def _create_tuple_line_edit(self, default_value):
        """Creates a QLineEdit for a tuple parameter with validation."""
        widget = QLineEdit(", ".join(map(str, default_value)) if default_value else "")
        widget.setPlaceholderText("e.g., 0, 0.5 or 128, 128")

        # Regex for one or more numbers separated by commas/spaces
        regex = QRegularExpression(r"^[-+]?[\d\.]+\s*(,\s*[-+]?[\d\.]+\s*)*$")
        validator = QRegularExpressionValidator(regex, widget)
        widget.setValidator(validator)
        return widget

    def _add_setting_widget(
        self, param_name: str, param_info: dict, default_value_override=None
    ):
        """Adds a settings widget to the form layout for a given parameter."""
        if param_name == "kwargs":
            return

        label_text, default_value, annotation = self._prepare_param_details(
            param_name, param_info, default_value_override
        )
        widget = self._create_widget_for_param(param_name, annotation, default_value)

        if not widget:
            print(
                f"Warning: No widget created for '{param_name}' "
                f"(annotation: {annotation})"
            )
            return
        self._configure_setting_widget(widget, param_name, param_info)
        if isinstance(widget, QCheckBox):
            self.settings_form_layout.addRow(widget)
        else:
            self.settings_form_layout.addRow(QLabel(label_text), widget)
        self.current_settings_widgets[param_name] = widget
        signal = _edit_signal(widget)
        if signal is not None:
            signal.connect(self._settings_edited)

    def _configure_setting_widget(self, widget, param_name, param_info):
        """Apply tooltip, optional-value and precision tweaks to a new widget."""
        if param_name == "num_rays":
            family = self.analysisTypeCombo.currentText()
            per_axis = "PSF" in family or family == "FFT MTF"
            widget.setToolTip(
                "Pupil samples per axis; work grows with the square of this value."
                if per_axis
                else "Sampling count; available memory is checked before Run."
            )
        if (
            isinstance(widget, (QSpinBox, QDoubleSpinBox))
            and param_info.get("default") is None
        ):
            widget.setProperty("allowNone", True)
            widget.setMinimum(0)
            widget.setSpecialValueText("Auto")
            widget.setValue(0)
        if isinstance(widget, QDoubleSpinBox) and param_name == "pixel_pitch":
            widget.setDecimals(9)

    def _get_analysis_params(self, analysis_class):
        """Gets constructor and view parameters for a given analysis class."""
        try:
            module = inspect.getmodule(analysis_class)
            resolved_hints = get_type_hints(
                analysis_class.__init__, globalns=getattr(module, "__dict__", None)
            )
        except (TypeError, NameError):
            resolved_hints = {}

        init_params = gui_plot_utils.get_analysis_parameters(analysis_class)
        for name, info in init_params.items():
            # Only overwrite with the resolved hint when it was actually resolved;
            # otherwise keep the raw annotation (may be a forward-ref string).
            resolved = resolved_hints.get(name)
            if resolved is not None:
                info["annotation"] = resolved

        if analysis_class.__name__ in [self.GEOMETRIC_MTF, self.FFT_MTF]:
            if "grid_size" not in init_params:
                init_params["grid_size"] = {"default": 128, "annotation": int}
            if (
                analysis_class.__name__ == self.FFT_MTF
                and "max_freq" not in init_params
            ):
                init_params["max_freq"] = {"default": "cutoff", "annotation": str}

        view_params = {}
        if hasattr(analysis_class, "view") and callable(analysis_class.view):
            view_sig = inspect.signature(analysis_class.view)
            view_arg_defaults = {
                "add_airy_disk": (bool, False),
                "cmap": (str, "inferno"),
                "normalize": (bool, True),
                "cross_section": (str, ""),
            }
            for arg, (arg_type, default) in view_arg_defaults.items():
                if arg in view_sig.parameters and arg not in init_params:
                    view_params[arg] = {"default": default, "annotation": arg_type}

        return init_params, view_params

    def _update_settings_ui(self, analysis_name: str):
        """Updates the settings panel with widgets for the selected analysis."""
        while self.settings_form_layout.rowCount() > 0:
            self.settings_form_layout.removeRow(0)
        self.current_settings_widgets.clear()

        analysis_class = self._analysis_class_map.get(analysis_name)
        if not analysis_class:
            self.settings_form_layout.addRow(QLabel("No settings available."))
            return

        init_params, view_params = self._get_analysis_params(analysis_class)

        for param_name, param_info in init_params.items():
            self._add_setting_widget(param_name, param_info)

        for param_name, param_info in view_params.items():
            self._add_setting_widget(param_name, param_info)

        self.settings_form_layout.addItem(
            QSpacerItem(20, 0, QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Expanding)
        )

    def _set_line_edit_value(self, widget, value):
        """Sets the text of a QLineEdit, handling tuples."""
        text = (
            ", ".join(map(str, value))
            if isinstance(value, (tuple, list))
            else str(value)
        )
        widget.setText(text)

    def _set_combobox_value(self, widget, value, param_name):
        """Sets the value of a QComboBox, dispatching to a special handler if needed."""
        if param_name in ["fields", "wavelengths", "wavelength"]:
            self._set_special_combobox_value(widget, value, param_name)
        elif param_name == "axis":
            widget.setCurrentIndex(0 if value == 1 else 1)
        else:
            index = widget.findText(str(value))
            if index != -1:
                widget.setCurrentIndex(index)

    def _set_special_combobox_value(self, widget, value, param_name):
        """Sets the value for a QComboBox that uses itemData."""
        if (
            param_name == "fields"
            and isinstance(value, list)
            and all(isinstance(field, (list, tuple)) for field in value)
        ):
            # JSON arrays preserve the selected field coordinates but not tuple types.
            value = [tuple(field) for field in value]
        for i in range(widget.count()):
            try:
                item_data = ast.literal_eval(widget.itemData(i) or "None")
            except (ValueError, SyntaxError):
                item_data = widget.itemData(i)
            if (
                param_name == "wavelength"
                and isinstance(item_data, list)
                and len(item_data) == 1
            ):
                item_data = item_data[0]
            if item_data == value:
                widget.setCurrentIndex(i)
                return

    def _set_widget_value(self, widget, value, param_name: str):
        """
        Sets the value of a widget by dispatching to the correct handler
        based on its type.
        """
        if value is None:
            if isinstance(widget, (QSpinBox, QDoubleSpinBox)) and widget.property(
                "allowNone"
            ):
                widget.setValue(widget.minimum())
            return
        # A dictionary mapping widget types to their value-setting functions
        handler_map = {
            QSpinBox: lambda w, v, p: w.setValue(v),
            QDoubleSpinBox: lambda w, v, p: w.setValue(v),
            QCheckBox: lambda w, v, p: w.setChecked(bool(v)),
            QLineEdit: lambda w, v, p: self._set_line_edit_value(w, v),
            QComboBox: self._set_combobox_value,
        }

        # Get the correct handler function for the widget's type
        handler = next(
            (
                handler
                for kind, handler in handler_map.items()
                if isinstance(widget, kind)
            ),
            None,
        )

        # If a handler is found, call it with the required arguments
        if handler:
            handler(widget, value, param_name)

    @Slot(str)
    def on_analysis_type_changed(self, analysis_name: str, *, auto_run: bool = True):
        """Handles the change of the selected analysis type.

        This slot is connected to the ``currentTextChanged`` signal of the
        analysis type combo box.  Category header items are non-selectable,
        but if one is somehow reached this slot returns early without
        updating the UI.

        Args:
            analysis_name: The new analysis name selected in the combo box.
            auto_run: When ``True`` and the optical system is valid, immediately
                run the picked analysis in the cancellable lane.
        """
        if analysis_name not in self._analysis_class_map:
            return  # category header or unrecognised item — skip
        self._update_settings_ui(analysis_name)
        if 0 <= self.current_plot_page_index < len(self.analysis_results_pages):
            page = self.analysis_results_pages[self.current_plot_page_index]
            if page["name"] == analysis_name:
                self._populate_settings_from_page_data(page)
        if self.current_plot_page_index == -1 or not self.analysis_results_pages:
            self._set_empty_state_text(analysis_name)
        if auto_run and self._is_optic_valid_for_analysis(self.connector.get_optic()):
            self._cancel_in_flight_auto_runs()
            page = self._execute_analysis(
                self._analysis_class_map[analysis_name],
                analysis_name,
                cancel_on_document_change=True,
            )
            if page is not None:
                self._in_flight_auto_runs.add(page["page_id"])
                self.switch_plot_page(len(self.analysis_results_pages) - 1)

    def update_theme(self, theme="dark"):
        """Updates themes for icons AND all plots in the analysis panel."""

        theme_name = "dark" if "dark" in theme.lower() else "light"

        self.current_theme = theme_name
        self.btnRefreshPlot.setIcon(icon("refresh", mode=self.current_theme))
        self.toggleSettingsButton.setIcon(icon("settings", mode=self.current_theme))
        self.btnRun.setIcon(icon("run", mode=theme_name))
        self.btnStop.setIcon(icon("stop", mode=theme_name))
        self.btnRunAll.setIcon(icon("run_all", mode=theme_name))
        self.btnApplySettings.setIcon(icon("check_apply", mode=theme_name))
        self.btnSaveSettings.setIcon(icon("save_settings", mode=theme_name))
        self.btnLoadSettings.setIcon(icon("load_settings", mode=theme_name))
        self._style_stale_rerun_chip(theme_name)

        # Reinstall detached results only; changing theme never runs optics.
        self.display_plot_page(self.current_plot_page_index, update_settings=False)

    def _style_stale_rerun_chip(self, mode: str) -> None:
        """Apply theme-token styling to the 'Out of date · Rerun' overlay chip."""
        toks = _tokens.resolve_tokens(mode, _tokens.DEFAULT_PALETTE)
        self.stale_rerun_chip.setStyleSheet(
            f"QPushButton#StaleRerunChip {{"
            f" background-color: {toks['warning-bg']};"
            f" color: {toks['warning-text']};"
            f" border: 1px solid {toks['warning']};"
            f" border-radius: 12px;"
            f" padding: 4px 10px;"
            f" font-weight: 600;"
            f"}}"
            f"QPushButton#StaleRerunChip:hover {{"
            f" background-color: {toks['warning-solid']};"
            f" color: {toks['on-warning']};"
            f"}}"
        )

    def update_pagination_ui(self):
        self._clear_layout(self.vertical_page_buttons_layout)
        for i, _page_data in enumerate(self.analysis_results_pages):
            btn_page = QPushButton(str(i + 1))
            btn_page.setObjectName(f"PageButton_{i + 1}")
            btn_page.setCheckable(True)
            btn_page.setChecked(i == self.current_plot_page_index)
            btn_page.clicked.connect(
                lambda checked=False, index=i: self.switch_plot_page(index)
            )
            btn_page.setContextMenuPolicy(Qt.CustomContextMenu)
            btn_page.customContextMenuRequested.connect(
                lambda pos, index=i, btn=btn_page: self._show_page_button_context_menu(
                    pos, btn, index
                )
            )
            self.vertical_page_buttons_layout.addWidget(btn_page)
        self.vertical_page_buttons_layout.addStretch()
        self._update_analysis_controls()

    def _show_page_button_context_menu(self, position, button, page_index):
        """Creates and shows the right-click menu for a page button."""
        menu = QMenu()
        clone_action = menu.addAction("Clone Analysis")
        remove_action = menu.addAction("Remove Analysis")
        undock_action = menu.addAction("Undock (WIP)")
        undock_action.setEnabled(False)

        action = menu.exec(button.mapToGlobal(position))

        if action == clone_action:
            self._clone_analysis_page(page_index)
        elif action == remove_action:
            self._remove_analysis_page(page_index)

    def _clone_analysis_page(self, page_index):
        """Clone configuration and share immutable completed data, never an optic."""
        if not 0 <= page_index < len(self.analysis_results_pages):
            return
        if len(self.analysis_results_pages) >= self._page_limit:
            self._notify_analysis_error(
                "Close a page before adding another (limit 16)."
            )
            return
        original = self.analysis_results_pages[page_index]
        cloned = {
            **original,
            "page_id": uuid.uuid4().hex,
            "constructor_args_used": copy.deepcopy(original["constructor_args_used"]),
            "view_args": copy.deepcopy(original["view_args"]),
            "draft_settings": copy.deepcopy(original.get("draft_settings")),
            "state": "succeeded" if original.get("prepared") else "idle",
            "error": "",
        }
        self.analysis_results_pages.append(cloned)
        self.switch_plot_page(len(self.analysis_results_pages) - 1)

    def _remove_analysis_page(self, page_index):
        """Removes an analysis page from the analysis results."""
        if 0 <= page_index < len(self.analysis_results_pages):
            removed = self.analysis_results_pages.pop(page_index)
            self.runner.cancel(removed["page_id"])

            # If the current page was removed, switch to the nearest available page
            if self.current_plot_page_index == page_index:
                if not self.analysis_results_pages:
                    self.current_plot_page_index = -1
                elif self.current_plot_page_index >= len(self.analysis_results_pages):
                    self.current_plot_page_index = len(self.analysis_results_pages) - 1
            # If a later page was removed, current_plot_page_index stays the same
            # If an earlier page was removed, shift current_plot_page_index back 1
            elif self.current_plot_page_index > page_index:
                self.current_plot_page_index -= 1

            self.update_pagination_ui()
            self.display_plot_page(self.current_plot_page_index)
            self.logArea.append("Analysis removed.")

    def handle_resize_finished(self):
        """Request an explicit retained-plot repaint without recalculation.

        Geometry changes already repaint through Matplotlib's canvas resize
        handler. Scheduling a second panel-level redraw duplicates that work,
        especially when a populated plot takes longer than a debounce interval.
        """
        if self.active_mpl_canvas_widget:
            self.active_mpl_canvas_widget.draw_idle()

    def switch_plot_page(self, page_index):
        if 0 <= page_index < len(self.analysis_results_pages):
            self.current_plot_page_index = page_index
            self.update_pagination_ui()
            self.display_plot_page(page_index)
            page_data = self.analysis_results_pages[page_index]
            self.logArea.append(
                f"Switched to page {page_index + 1}: "
                f"{page_data.get('name', 'Analysis')}"
            )
        else:
            self.current_plot_page_index = -1
            self.update_pagination_ui()
            self.display_plot_page(-1)
            self._update_settings_ui(self.analysisTypeCombo.currentText())

    def on_mouse_move_on_plot(self, event):
        if event.inaxes and self.active_mpl_canvas_widget:
            x_coord = f"{event.xdata:.6f}" if event.xdata is not None else "---"
            y_coord = f"{event.ydata:.6f}" if event.ydata is not None else "---"
            self.cursor_coord_label.setText(f"(x, y) = ({x_coord}, {y_coord})")
            self.cursor_coord_label.adjustSize()
            self.cursor_coord_label.move(5, 5)
            self.cursor_coord_label.setVisible(True)
            self.cursor_coord_label.raise_()
        elif self.active_mpl_canvas_widget:
            self.cursor_coord_label.setVisible(False)

    def _cleanup_plot_area(self):
        """Disconnects events, removes old widgets, and clears the plot layout."""
        # Disconnect any previously connected event handlers
        if self.active_mpl_canvas_widget and hasattr(
            self.active_mpl_canvas_widget, "_event_cids"
        ):
            for cid in self.active_mpl_canvas_widget._event_cids:
                with contextlib.suppress(TypeError, RuntimeError):
                    self.active_mpl_canvas_widget.mpl_disconnect(cid)
            self.active_mpl_canvas_widget._event_cids = []

        # Clean up old UI widgets
        if self.active_mpl_toolbar_widget:
            self.mpl_toolbar_in_titlebar_layout.removeWidget(
                self.active_mpl_toolbar_widget
            )
            self.active_mpl_toolbar_widget.deleteLater()
            self.active_mpl_toolbar_widget = None

        self.mpl_toolbar_in_titlebar_container.setVisible(False)
        self.cursor_coord_label.setVisible(False)
        self.stale_rerun_chip.setVisible(False)
        self._plot_content_widget = None
        self.running_spinner = None
        self.running_state_label = None

        # Clear the main plot container layout
        plot_content_area_layout = self.plot_container_widget.layout()
        if plot_content_area_layout:
            self._clear_layout(plot_content_area_layout)
        else:
            plot_content_area_layout = QVBoxLayout(self.plot_container_widget)
            self.plot_container_widget.setLayout(plot_content_area_layout)

        self.active_mpl_canvas_widget = None
        return plot_content_area_layout

    def _populate_settings_from_page_data(self, page_data):
        """Updates the settings UI widgets with values from a saved analysis page."""
        page_args = {
            **page_data.get("constructor_args_used", {}),
            **page_data.get("view_args", {}),
        }
        for param_name, widget in self.current_settings_widgets.items():
            if param_name in page_args:
                widget.blockSignals(True)
                self._set_widget_value(widget, page_args[param_name], param_name)
                widget.blockSignals(False)
        self._restore_settings_draft(page_data.get("draft_settings") or {})

    def _capture_settings_draft(self):
        """Keep raw editor values, including incomplete text, without validation."""
        draft = {}
        for name, widget in self.current_settings_widgets.items():
            if isinstance(widget, QLineEdit):
                draft[name] = widget.text()
            elif isinstance(widget, QComboBox):
                draft[name] = (
                    widget.currentText(),
                    copy.deepcopy(widget.currentData()),
                )
            elif isinstance(widget, QCheckBox):
                draft[name] = widget.isChecked()
            elif isinstance(widget, (QSpinBox, QDoubleSpinBox)):
                draft[name] = widget.value()
        return draft

    def _restore_settings_draft(self, draft):
        """Restore pending inputs without changing submitted/result settings."""
        for name, value in draft.items():
            widget = self.current_settings_widgets.get(name)
            if widget is None:
                continue
            blocked = widget.blockSignals(True)
            try:
                if isinstance(widget, QLineEdit):
                    widget.setText(value)
                elif isinstance(widget, QComboBox):
                    text, data = value
                    index = widget.findData(data) if data is not None else -1
                    widget.setCurrentIndex(
                        index if index != -1 else widget.findText(text)
                    )
                elif isinstance(widget, QCheckBox):
                    widget.setChecked(value)
                elif isinstance(widget, (QSpinBox, QDoubleSpinBox)):
                    widget.setValue(value)
            finally:
                widget.blockSignals(blocked)

    # --- Load/Save Settings ---
    def _apply_loaded_settings_to_ui(self, loaded_settings):
        """Applies settings loaded from a file to the current UI widgets."""
        analysis_name = loaded_settings.get("analysis_name")
        if analysis_name not in self._analysis_class_map:
            raise ValueError("Settings file must name a supported analysis.")

        blocked = self.analysisTypeCombo.blockSignals(True)
        try:
            self.analysisTypeCombo.setCurrentText(analysis_name)
        finally:
            self.analysisTypeCombo.blockSignals(blocked)
        self.on_analysis_type_changed(
            analysis_name, auto_run=False
        )  # Rebuilds the UI for this analysis

        all_args = {
            **loaded_settings.get("constructor_args", {}),
            **loaded_settings.get("view_args", {}),
        }

        for param_name, value in all_args.items():
            if param_name in self.current_settings_widgets:
                widget = self.current_settings_widgets[param_name]
                self._set_widget_value(widget, value, param_name)
        self._settings_edited()

    def _initial_figsize(self, page_data):
        """Return the first figure size in inches, matching the plot area.

        The canvas refits to its widget on every resize; starting from the
        container's real size avoids a first draw at the analysis' own
        (arbitrary) figure size. Falls back to that size before the panel has
        been laid out.
        """
        dpi = 100
        size = self.plot_container_widget.size()
        if size.width() >= 100 and size.height() >= 100:
            return (size.width() / dpi, size.height() / dpi)
        return page_data.get("figsize", (7, 5))

    def _create_new_plot_canvas(self, page_data):
        """Creates a new FigureCanvas and connects mouse interaction events."""
        fig = style_figure(Figure(figsize=self._initial_figsize(page_data), dpi=100))
        canvas = RetainedAnalysisCanvas(fig)
        canvas.setFocusPolicy(Qt.FocusPolicy.ClickFocus | Qt.FocusPolicy.StrongFocus)

        # Connect events and store their IDs for later disconnection
        cids = [
            canvas.mpl_connect("motion_notify_event", self.on_mouse_move_on_plot),
            canvas.mpl_connect("button_press_event", self.on_plot_double_click),
        ]
        canvas._event_cids = cids
        return canvas

    def _draw_plot_on_canvas(self, prepared, canvas, view_args):
        """Draw completed plain data. No analysis or optical object reaches here."""
        draw_analysis_plot(canvas.figure, prepared, self.current_theme)
        canvas.draw_idle()

    def _setup_plot_toolbar(self, canvas):
        """Creates and attaches a new custom Matplotlib toolbar."""
        self.active_mpl_toolbar_widget = CustomMatplotlibToolbar(
            canvas, self.mpl_toolbar_in_titlebar_container
        )
        self.active_mpl_toolbar_widget.update_theme(self.current_theme)
        self.mpl_toolbar_in_titlebar_layout.addWidget(self.active_mpl_toolbar_widget)
        self.mpl_toolbar_in_titlebar_container.setVisible(True)

    def _display_placeholder(self, layout):
        """Show the empty state of the selected analysis, with its Run action."""
        name = self.analysisTypeCombo.currentText()
        empty = QWidget()
        empty.setObjectName("AnalysisEmptyState")
        box = QVBoxLayout(empty)
        box.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.emptyStateLabel = QLabel()
        self.emptyStateLabel.setObjectName("AnalysisEmptyLabel")
        self.emptyStateLabel.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.emptyRunButton = QPushButton()
        self.emptyRunButton.setObjectName("AnalysisEmptyRunButton")
        self.emptyRunButton.setIcon(icon("run", mode=self.current_theme))
        self.emptyRunButton.clicked.connect(self.btnRun.click)
        box.addWidget(self.emptyStateLabel)
        box.addWidget(self.emptyRunButton, 0, Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(empty)
        self._set_empty_state_text(name)
        self._update_settings_ui(name)

    def _set_empty_state_text(self, name: str) -> None:
        """Title the panel with *name* and point the empty state at its Run."""
        text = f"Run {name} to see results" if name else "Select an analysis to run"
        self.plotTitleLabel.setText(name or "Analysis")
        # The empty state already shows this text; do not repeat it below.
        self.dataInfoLabel.setText("")
        label = getattr(self, "emptyStateLabel", None)
        if label is not None and isValid(label):
            label.setText(text)
            self.emptyRunButton.setText(f"Run {name}" if name else "Run")
            self.emptyRunButton.setEnabled(bool(name))

    def display_plot_page(self, page_index, *, update_settings=True):
        """Display a pending or completed stable page without rerunning analysis."""
        plot_layout = self._cleanup_plot_area()
        if not 0 <= page_index < len(self.analysis_results_pages):
            self._display_placeholder(plot_layout)
            self._update_analysis_controls()
            return
        page = self.analysis_results_pages[page_index]
        self.plotTitleLabel.setText(page["name"])
        self._update_page_status(page)
        if update_settings:
            self.analysisTypeCombo.blockSignals(True)
            self.analysisTypeCombo.setCurrentText(page["name"])
            self.analysisTypeCombo.blockSignals(False)
            self._update_settings_ui(page["name"])
            self._populate_settings_from_page_data(page)
        if page.get("prepared"):
            self.active_mpl_canvas_widget = self._create_new_plot_canvas(page)
            self._draw_plot_on_canvas(
                page["prepared"], self.active_mpl_canvas_widget, {}
            )
            self._setup_plot_toolbar(self.active_mpl_canvas_widget)
            canvas = self.active_mpl_canvas_widget
            grid = page["prepared"]["subplot_grid"]
            content_widget = (
                AnalysisCanvasViewport(canvas, grid["rows"], grid["columns"])
                if grid
                else canvas
            )
            self._plot_content_widget = content_widget
            plot_layout.addWidget(content_widget)
            # The toolbar exports this completed revision even while a rerun is pending.
            self.active_mpl_toolbar_widget.setToolTip(self.dataInfoLabel.text())
        elif page.get("state") in ("queued", "running", "cancelling"):
            self._display_running_state(plot_layout, page["name"])
        else:
            self._display_empty_page_state(plot_layout, page)
        self._sync_stale_overlay(page)
        self._update_analysis_controls()

    def _display_running_state(self, plot_layout, analysis_name: str) -> None:
        """Show the ring-motif spinner while an analysis runs with no prior plot."""
        container = QWidget()
        container.setObjectName("AnalysisRunningState")
        box = QVBoxLayout(container)
        box.setAlignment(Qt.AlignmentFlag.AlignCenter)
        box.setSpacing(10)
        self.running_spinner = RingSpinner(size=28, parent=container)
        self.running_state_label = QLabel(f"Running {analysis_name}\u2026")
        self.running_state_label.setObjectName("AnalysisRunningLabel")
        self.running_state_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        box.addWidget(self.running_spinner, 0, Qt.AlignmentFlag.AlignCenter)
        box.addWidget(self.running_state_label, 0, Qt.AlignmentFlag.AlignCenter)
        plot_layout.addWidget(container)

    def _display_empty_page_state(self, plot_layout, page: dict) -> None:
        """Show a non-spinning message when a page has no plot and is not running."""
        container = QWidget()
        container.setObjectName("AnalysisEmptyPageState")
        box = QVBoxLayout(container)
        box.setAlignment(Qt.AlignmentFlag.AlignCenter)
        box.setSpacing(8)
        msg = (
            page.get("error").splitlines()[-1]
            if page.get("error")
            else f"Run {page['name']} to see results"
        )
        label = QLabel(msg)
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        label.setWordWrap(True)
        rerun_btn = QPushButton(f"Rerun {page['name']}")
        rerun_btn.setObjectName("AnalysisPageRerunButton")
        rerun_btn.setIcon(icon("run", mode=self.current_theme))
        rerun_btn.clicked.connect(self._refresh_current_plot_page_slot)
        box.addWidget(label)
        box.addWidget(rerun_btn, 0, Qt.AlignmentFlag.AlignCenter)
        plot_layout.addWidget(container)

    def _update_page_status(self, page):
        state = page.get("state", "idle")
        token = page.get("result_token")
        parts = [state.capitalize()]
        if state == "running" and page.get("stage"):
            parts.append(page["stage"])
        if token:
            stale = (
                token != self.connector.document_state.token
                or page.get("result_backend") != BackendConfig.capture()
            )
            parts.append(
                f"{'Out of date — ' if stale else ''}result revision {token.revision}"
            )
        if state in ("queued", "running", "cancelling") and page.get("prepared"):
            parts.append("Showing previous completed result")
        if page.get("error"):
            parts.append(page["error"].splitlines()[-1])
        if page.get("result_summary"):
            parts.append(page["result_summary"])
        if page.get("warnings"):
            parts.append("Warning: " + " ".join(page["warnings"]))
        if page.get("settings_dirty"):
            parts.append("Settings changed — Apply to recalculate")
        elif page.get("result_settings") and (
            page["result_settings"]["constructor_args"] != page["constructor_args_used"]
            or page["result_settings"]["view_args"] != page["view_args"]
        ):
            parts.append("Result uses previous settings")
        self.dataInfoLabel.setText(" · ".join(parts))
        self.dataInfoLabel.setWordWrap(True)
        self.analysisProgress.setVisible(state in ("queued", "running", "cancelling"))

    @Slot()
    def _update_analysis_controls(self, *args):
        busy = self.runner.busy
        self.btnStop.setEnabled(busy)
        set_variant(self.btnStop, "danger" if busy else "ghost")
        self.btnRunAll.setEnabled(bool(self.analysis_results_pages) and not busy)
        self.btnRunAll.setToolTip(
            "Run all configured pages against one design revision"
            if self.analysis_results_pages
            else "Create analysis pages before Run All"
        )
        self.btnRun.setEnabled(len(self.analysis_results_pages) < self._page_limit)
        selected = 0 <= self.current_plot_page_index < len(self.analysis_results_pages)
        self.btnRefreshPlot.setEnabled(selected)
        self.btnApplySettings.setEnabled(selected)

    @Slot(str, str)
    def _analysis_state_changed(self, page_id, state):
        if state == "running" and page_id in self._run_start_times:
            self._run_start_times[page_id] = time.monotonic()
        for index, page in enumerate(self.analysis_results_pages):
            if page["page_id"] == page_id:
                page["state"] = state
                if index == self.current_plot_page_index:
                    self._update_page_status(page)
                    if state == "cancelled" and not page.get("prepared"):
                        self.display_plot_page(index, update_settings=False)
                break
        self._update_analysis_controls()

    @Slot(str, str)
    def _analysis_progress(self, page_id, stage):
        for index, page in enumerate(self.analysis_results_pages):
            if page["page_id"] == page_id:
                page["stage"] = stage
                if index == self.current_plot_page_index:
                    self._update_page_status(page)
                break

    @Slot(str, object)
    def _analysis_finished(self, page_id, result):
        was_auto = page_id in self._in_flight_auto_runs
        self._in_flight_auto_runs.discard(page_id)
        start_time = self._run_start_times.pop(page_id, None)
        page = next(
            (p for p in self.analysis_results_pages if p["page_id"] == page_id), None
        )
        if page is None:
            return
        # Ignore late auto-run completions whose document token is already superseded.
        is_auto_request = was_auto or getattr(
            result.request, "cancel_on_document_change", False
        )
        if (
            is_auto_request
            and result.status == "succeeded"
            and result.request.document != self.connector.document_state.token
        ):
            page["state"] = "cancelled"
            if self.analysis_results_pages.index(page) == self.current_plot_page_index:
                self.display_plot_page(
                    self.current_plot_page_index, update_settings=False
                )
            self._update_analysis_controls()
            return
        page["state"] = result.status
        page["error"] = result.error if result.status == "failed" else ""
        if result.status == "succeeded":
            if start_time is not None:
                self._last_durations[page["name"]] = max(
                    0.0, time.monotonic() - start_time
                )
            retained = {
                id(p.get("prepared")): p.get("size_bytes", 0)
                for p in self.analysis_results_pages
                if p is not page
            }
            size = result.data["size_bytes"]
            if sum(retained.values()) + size > self._result_budget:
                page["state"] = "failed"
                page["error"] = (
                    "Analysis result budget exceeded (128 MiB); "
                    "close completed pages and retry."
                )
            else:
                page.update(
                    prepared=result.data["plot"],
                    size_bytes=size,
                    result_token=result.request.document,
                    result_backend=result.request.snapshot.backend,
                    result_summary=result.data["summary"],
                    warnings=result.data.get("warnings", []),
                    result_settings=copy.deepcopy(result.request.parameters),
                    figsize=result.data["plot"]["figsize"],
                )
        if page["error"]:
            self._notify_analysis_error(page["error"].splitlines()[-1])
        # Completion must never switch the user's current page or overwrite edits.
        if self.analysis_results_pages.index(page) == self.current_plot_page_index:
            self.display_plot_page(self.current_plot_page_index, update_settings=False)
        self._update_analysis_controls()

    def get_last_duration(self, analysis_name: str) -> float | None:
        """Return the last recorded wall-clock duration in seconds, if any."""
        return self._last_durations.get(analysis_name)

    def _is_page_stale(self, page: dict) -> bool:
        """Return ``True`` if *page* has a result or request that is out of date."""
        token = page.get("result_token") or page.get("requested_token")
        if not token:
            return False
        if page.get("result_token") is None and page.get("state") not in (
            "cancelled",
            "cancelling",
        ):
            return False
        return token != self.connector.document_state.token or (
            page.get("result_backend") is not None
            and page.get("result_backend") != BackendConfig.capture()
        )

    def _position_stale_rerun_chip(self) -> None:
        """Keep the 'Out of date · Rerun' chip pinned to top-right of plot area."""
        if not self.stale_rerun_chip.isVisible():
            return
        self.stale_rerun_chip.adjustSize()
        margin = 12
        x = max(
            margin,
            self.plot_container_widget.width() - self.stale_rerun_chip.width() - margin,
        )
        self.stale_rerun_chip.move(x, margin)

    def eventFilter(self, watched, event):  # noqa: N802
        """Reposition overlay chip when the plot container resizes."""
        if watched is self.plot_container_widget and event.type() == QEvent.Type.Resize:
            self._position_stale_rerun_chip()
        return super().eventFilter(watched, event)

    def _sync_stale_overlay(self, page: dict | None) -> None:
        """Show or hide the 'Out of date · Rerun' chip and 60% plot dimming."""
        is_stale = (
            page is not None
            and bool(page.get("prepared"))
            and self._is_page_stale(page)
            and page.get("state") not in ("queued", "running", "cancelling")
        )
        content = self._plot_content_widget
        if content is not None and isValid(content):
            effect = content.graphicsEffect()
            if is_stale:
                if not isinstance(effect, QGraphicsOpacityEffect):
                    effect = QGraphicsOpacityEffect(content)
                    content.setGraphicsEffect(effect)
                effect.setOpacity(0.6)
            elif isinstance(effect, QGraphicsOpacityEffect):
                effect.setOpacity(1.0)
                content.setGraphicsEffect(None)
        if is_stale:
            self.stale_rerun_chip.setVisible(True)
            self._position_stale_rerun_chip()
            self.stale_rerun_chip.raise_()
        else:
            self.stale_rerun_chip.setVisible(False)

    @Slot()
    def _on_stale_rerun_clicked(self) -> None:
        """Rerun the current analysis page and let overlay sync clear dimming."""
        self._refresh_current_plot_page_slot()
        if 0 <= self.current_plot_page_index < len(self.analysis_results_pages):
            self._sync_stale_overlay(
                self.analysis_results_pages[self.current_plot_page_index]
            )

    def _cancel_in_flight_auto_runs(self) -> None:
        """Cancel any in-flight auto-runs so stale results cannot land."""
        for page_id in list(self._in_flight_auto_runs):
            self.runner.cancel(page_id)
        self._in_flight_auto_runs.clear()

    def _should_auto_refresh(self, page: dict) -> bool:
        """Return ``True`` when *page* should rerun automatically after an edit."""
        prefs = preferences()
        if not bool(prefs.get("compute/auto_refresh_analyses")):
            return False
        if not self._is_page_stale(page):
            return False
        threshold = float(prefs.get("compute/auto_refresh_threshold_s"))
        last_duration = self._last_durations.get(page["name"])
        # If an initial auto-pick was interrupted before completing, rerun it.
        if page.get("result_token") is None:
            return self._is_optic_valid_for_analysis(self.connector.get_optic())
        if last_duration is None or last_duration >= threshold:
            return False
        return self._is_optic_valid_for_analysis(self.connector.get_optic())

    def _auto_refresh_page(self, page: dict) -> bool:
        """Submit an auto-refresh run for *page*, keeping its retained plot."""
        executed = self._execute_analysis(
            self._analysis_class_map.get(page["name"]),
            page["name"],
            copy.deepcopy(page.get("constructor_args_used", {})),
            copy.deepcopy(page.get("view_args", {})),
            page=page,
            cancel_on_document_change=True,
            preserve_draft=True,
        )
        if executed is None:
            return False
        self._in_flight_auto_runs.add(page["page_id"])
        self._update_page_status(page)
        self._sync_stale_overlay(page)
        return True

    @Slot(object)
    def mark_results_stale(self, token):
        """Auto-refresh fast analyses on document change, or mark stale."""
        self._cancel_in_flight_auto_runs()
        if not (0 <= self.current_plot_page_index < len(self.analysis_results_pages)):
            return
        page = self.analysis_results_pages[self.current_plot_page_index]
        if self._should_auto_refresh(page) and self._auto_refresh_page(page):
            return
        self._update_page_status(page)
        self._sync_stale_overlay(page)

    def _notify_analysis_error(self, message):
        self.logArea.append(message)
        manager = getattr(self.connector, "toast_manager", None)
        if manager:
            manager.notify(message, "error")

    @Slot()
    def _settings_edited(self, *args):
        if 0 <= self.current_plot_page_index < len(self.analysis_results_pages):
            page = self.analysis_results_pages[self.current_plot_page_index]
            if page["name"] == self.analysisTypeCombo.currentText():
                page["settings_dirty"] = True
                page["draft_settings"] = self._capture_settings_draft()
                self._update_page_status(page)

    def closeEvent(self, event):
        self.runner.stop()
        super().closeEvent(event)

    def _fade_in_canvas(self, canvas, duration_ms: int = 250) -> None:
        """Fade a newly-rendered canvas from transparent to fully opaque.

        Args:
            canvas: The :class:`FigureCanvas` widget to animate.
            duration_ms: Animation duration in milliseconds.
        """
        effect = QGraphicsOpacityEffect(canvas)
        canvas.setGraphicsEffect(effect)
        anim = QPropertyAnimation(effect, b"opacity", canvas)
        anim.setStartValue(0.0)
        anim.setEndValue(1.0)
        anim.setDuration(duration_ms)
        anim.setEasingCurve(QEasingCurve.OutCubic)
        anim.start(QPropertyAnimation.DeleteWhenStopped)

    def on_plot_double_click(self, event):
        """Handler for mouse events on the plot canvas."""
        if event.dblclick:
            print("Plot double-clicked, refreshing.")
            self._refresh_current_plot_page_slot()

    @Slot()
    def toggle_settings_panel_slot(self):
        is_visible = self.settings_area_widget.isVisible()
        self.settings_area_widget.setVisible(not is_visible)

    def _parse_tuple_str(self, s, expected_type=float, expected_len=2):
        if not s or not isinstance(s, str):
            return None
        try:
            parts = tuple(map(expected_type, s.split(",")))
            return parts if len(parts) == expected_len else None
        except (ValueError, TypeError):
            return None

    def _get_value_from_spinbox(self, widget):
        """Extracts the value from a QSpinBox or QDoubleSpinBox."""
        if widget.property("allowNone") and widget.value() == widget.minimum():
            return None
        return widget.value()

    def _get_value_from_checkbox(self, widget):
        """Extracts the value from a QCheckBox."""
        return widget.isChecked()

    def _get_value_from_combobox(self, widget, param_name):
        """Extracts the value from a QComboBox, handling special cases."""
        if param_name in ["fields", "wavelengths", "wavelength"]:
            return self._get_data_value_from_combobox(widget, param_name)
        if param_name == "axis":
            return 1 if "Y-Axis" in widget.currentText() else 0
        return widget.currentText()

    @staticmethod
    def _get_data_value_from_combobox(widget, param_name):
        """Parses the stored data string of a field/wavelength combo box."""
        value_str = widget.currentData()
        if not value_str:
            return None
        try:
            value = ast.literal_eval(value_str)
        except (ValueError, SyntaxError):
            return value_str
        is_single = isinstance(value, list) and len(value) == 1
        return value[0] if param_name == "wavelength" and is_single else value

    def _get_value_from_lineedit(self, widget, param_name):
        """Extracts and parses the value from a QLineEdit."""
        text = widget.text().strip()
        if not text:
            return None
        parsers = {
            "max_freq": self._parse_max_freq,
            "field": partial(
                self._parse_tuple_str, expected_type=float, expected_len=2
            ),
            "pupil": partial(
                self._parse_tuple_str, expected_type=float, expected_len=2
            ),
            "res": partial(self._parse_tuple_str, expected_type=int, expected_len=2),
            "px_size": partial(
                self._parse_tuple_str, expected_type=int, expected_len=2
            ),
            "cross_section": self._parse_cross_section,
        }
        parser = parsers.get(param_name)
        return text if parser is None else parser(text)

    @staticmethod
    def _parse_max_freq(text):
        """Parses an integer frequency, keeping the text when it is not one."""
        try:
            return int(text)
        except (ValueError, TypeError):
            return text  # Return text on failure

    def _validate_all_inputs(self):
        """Validates all input widgets in the current settings panel.

        Returns:
            Tuple[bool, str]: (Is valid, Error message)
        """
        for param_name, widget in self.current_settings_widgets.items():
            if not (
                isinstance(widget, QLineEdit)
                and param_name in ["field", "pupil", "res", "px_size"]
            ):
                continue
            error = self._tuple_input_error(param_name, widget)
            if error:
                return False, error
        return True, ""

    def _tuple_input_error(self, param_name, widget):
        """Returns the error message for a tuple input, or None when valid."""
        # Check tuple logic (field, pupil, res, etc.)
        val = self._get_value_from_lineedit(widget, param_name)
        if val is None:
            return f"Invalid '{param_name}'. Expected 'x, y' format."

        # Range check for normalized coords
        if param_name in ["field", "pupil"]:
            for v in val:
                if not (-1.0001 <= v <= 1.0001):
                    return f"'{param_name}' coord {v} outside [-1, 1]."
        return None

    def _parse_cross_section(self, text):
        """Parses a cross-section string (e.g., 'cross-x, 128')."""
        parts = [p.strip() for p in text.split(",")]
        if len(parts) == 2 and parts[0].lower() in ["cross-x", "cross-y"]:
            try:
                return (parts[0].lower(), int(parts[1]))
            except ValueError:
                pass  # Fall through to return the original text
        return text

    @staticmethod
    def _is_optic_valid_for_analysis(optic) -> bool:
        """Return ``True`` if *optic* has enough surfaces and wavelengths to run."""
        return bool(
            optic
            and optic.surfaces.num_surfaces >= 2
            and optic.wavelengths.num_wavelengths > 0
        )

    def _validate_system_for_analysis(self, optic):
        """
        Checks if the optical system is valid for running an analysis.

        Args:
            optic: The Optic object to validate.

        Returns:
            True if the system is valid, False otherwise.
        """
        tm = getattr(self.connector, "toast_manager", None)
        if not optic or optic.surfaces.num_surfaces < 2:
            if tm:
                tm.notify(
                    "A minimal optical system (at least 2 surfaces) is required.",
                    "warning",
                )
            else:
                QMessageBox.warning(
                    self,
                    self.ANALYSIS_ERROR_TITLE,
                    "A minimal optical system (at least 2 surfaces) is required.",
                )
            return False
        if optic.wavelengths.num_wavelengths == 0:
            if tm:
                tm.notify("The optical system has no defined wavelengths.", "warning")
            else:
                QMessageBox.warning(
                    self,
                    self.ANALYSIS_ERROR_TITLE,
                    "The optical system has no defined wavelengths.",
                )
            return False
        return True

    def _collect_current_settings(self):
        """
        Collects all analysis parameters from the current settings UI widgets.

        This method iterates through the UI widgets, extracts their values using
        type-specific helpers, and sorts them into constructor or view arguments.

        Returns:
            A tuple containing two dictionaries: (constructor_args, view_args).
        """
        constructor_args, view_args = {}, {}
        known_view_args = ["add_airy_disk", "cmap", "normalize", "cross_section"]

        for param_name, widget in self.current_settings_widgets.items():
            value = None
            if isinstance(widget, (QSpinBox | QDoubleSpinBox)):
                value = self._get_value_from_spinbox(widget)
            elif isinstance(widget, QCheckBox):
                value = self._get_value_from_checkbox(widget)
            elif isinstance(widget, QComboBox):
                value = self._get_value_from_combobox(widget, param_name)
            elif isinstance(widget, QLineEdit):
                value = self._get_value_from_lineedit(widget, param_name)

            if value is not None:
                if param_name in known_view_args:
                    view_args[param_name] = value
                else:
                    constructor_args[param_name] = value

        return constructor_args, view_args

    def _execute_analysis(
        self,
        analysis_class,
        analysis_name,
        constructor_args=None,
        view_args=None,
        *,
        page=None,
        cancel_on_document_change=False,
        preserve_draft=False,
    ):
        """Validate settings and submit detached work without blocking the GUI."""
        optic = self.connector.get_optic()
        if not self._validate_system_for_analysis(optic):
            return None
        if constructor_args is None:
            valid, message = self._validate_all_inputs()
            if not valid:
                self._notify_analysis_error(message)
                return None
            constructor_args, view_args = self._collect_current_settings()
        new_page = page is None
        if new_page:
            if len(self.analysis_results_pages) >= self._page_limit:
                self._notify_analysis_error(
                    "Close a page before adding another (limit 16)."
                )
                return None
            page = {
                "page_id": uuid.uuid4().hex,
                "name": analysis_name,
                "prepared": None,
                "state": "idle",
                "error": "",
                "constructor_args_used": {},
                "view_args": {},
            }
        try:
            request = self.runner.run(
                analysis_name,
                constructor_args,
                optic,
                target=page["page_id"],
                view_args=view_args or {},
                theme=self.current_theme,
                cancel_on_document_change=cancel_on_document_change,
            )
        except Exception as exc:
            self._notify_analysis_error(str(exc))
            return None
        updates = {
            "constructor_args_used": copy.deepcopy(
                request.parameters["constructor_args"]
            ),
            "view_args": copy.deepcopy(view_args or {}),
            "state": "queued",
            "error": "",
            "requested_token": request.document,
        }
        if not preserve_draft:
            updates["settings_dirty"] = False
            updates["draft_settings"] = None
        page.update(updates)
        if new_page:
            self.analysis_results_pages.append(page)
        self._run_start_times[page["page_id"]] = time.monotonic()
        self._update_analysis_controls()
        return page

    @Slot()
    def _apply_settings_and_rerun_analysis_slot(self):
        if not 0 <= self.current_plot_page_index < len(self.analysis_results_pages):
            return
        page = self.analysis_results_pages[self.current_plot_page_index]
        self._execute_analysis(
            self._analysis_class_map.get(page["name"]), page["name"], page=page
        )
        self._update_page_status(page)

    @Slot()
    def _refresh_current_plot_page_slot(self):
        """Refreshes the currently displayed analysis plot."""
        if not (0 <= self.current_plot_page_index < len(self.analysis_results_pages)):
            self.logArea.append("No analysis page selected to refresh.")
            return

        self.logArea.setText("Refreshing current analysis...")
        self._apply_settings_and_rerun_analysis_slot()

    @Slot()
    def run_analysis_slot(self):
        name = self.analysisTypeCombo.currentText()
        if name not in self._analysis_class_map:
            return
        page = self._execute_analysis(self._analysis_class_map[name], name)
        if page is not None:
            self.switch_plot_page(len(self.analysis_results_pages) - 1)

    @Slot()
    def run_all_analysis_slot(self):
        entries = [
            {
                "target": p["page_id"],
                "name": p["name"],
                "constructor_args": p["constructor_args_used"],
                "view_args": p["view_args"],
                "theme": self.current_theme,
            }
            for p in self.analysis_results_pages
        ]
        try:
            self.runner.run_batch(entries, self.connector.get_optic())
        except Exception as exc:
            self._notify_analysis_error(str(exc))

    @Slot()
    def stop_analysis_slot(self):
        self.runner.stop()

    @Slot()
    def _save_analysis_settings_slot(self):
        """Saves the current settings for the active analysis to a JSON file."""
        current_analysis_name = self.analysisTypeCombo.currentText()
        if not current_analysis_name:
            return

        constructor_args, view_args = self._collect_current_settings()
        settings_to_save = {
            "analysis_name": current_analysis_name,
            "constructor_args": constructor_args,
            "view_args": view_args,
        }

        filepath, _ = QFileDialog.getSaveFileName(
            self,
            f"Save {current_analysis_name} Settings",
            f"{current_analysis_name}_settings.json",
            "JSON Files (*.json);;All Files (*)",
        )

        if filepath:
            try:
                with open(filepath, "w", encoding="utf-8") as f:
                    json.dump(settings_to_save, f, indent=4)
                self.logArea.append(
                    f"Settings for {current_analysis_name} saved to {filepath}"
                )
            except Exception as e:
                msg = f"Could not save settings:\n{e}"
                tm = getattr(self.connector, "toast_manager", None)
                if tm:
                    tm.notify(msg, "error")
                else:
                    QMessageBox.critical(self, "Save Error", msg)

    @Slot()
    def _load_analysis_settings_slot(self):
        """Loads and applies settings for an analysis from a JSON file."""
        filepath, _ = QFileDialog.getOpenFileName(
            self, "Load Analysis Settings", "", "JSON Files (*.json);;All Files (*)"
        )

        if filepath:
            try:
                with open(filepath, encoding="utf-8") as f:
                    loaded_settings = json.load(f)

                self._apply_loaded_settings_to_ui(loaded_settings)

                self.logArea.append(
                    f"Settings loaded from {filepath}. "
                    "Click 'Apply' or 'Run' to see results."
                )

            except Exception as e:
                msg = f"Could not load or apply settings:\n{e}"
                tm = getattr(self.connector, "toast_manager", None)
                if tm:
                    tm.notify(msg, "error")
                else:
                    QMessageBox.critical(self, "Load Error", msg)
