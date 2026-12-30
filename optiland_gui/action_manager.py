"""Manages the creation and handling of QActions for the Optiland GUI.

This module provides :class:`ActionManager`, which is responsible for
instantiating and configuring all the :class:`~PySide6.QtGui.QAction` objects
used in the application's menus and toolbars.  Separating action definitions
from the main window keeps :class:`~optiland_gui.main_window.MainWindow` lean
and focused on layout / orchestration."""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtGui import QAction, QActionGroup, QKeySequence
from PySide6.QtWidgets import QComboBox, QProgressBar, QPushButton, QWidgetAction

from .config import THEME_DARK_PATH, THEME_LIGHT_PATH
from .configurations_dock import configuration_actions
from .theme.icons import icon
from .widgets.context_bar import ButtonMirror, proxy_action

if TYPE_CHECKING:
    from PySide6.QtWidgets import QMainWindow

    from .optiland_connector import OptilandConnector


class ActionManager:
    """Creates and manages all :class:`QAction` objects for the application.

    Args:
        main_window: The application's main window.
        connector: Central :class:`~optiland_gui.optiland_connector.OptilandConnector`
            instance, used to wire undo/redo signal connections.
    """

    def __init__(self, main_window: QMainWindow, connector: OptilandConnector) -> None:
        self.main_window = main_window
        self.connector = connector
        self.actions: dict[str, QAction | QActionGroup] = {}
        # Registry key -> glyph name, so icons can follow the theme.
        self._glyphs: dict[str, str] = {}

    def create_all_actions(self) -> None:
        """Create all actions and store them in the :attr:`actions` dictionary."""
        self._create_file_actions()
        self._create_edit_actions()
        self._create_view_actions()
        self._create_layout_actions()
        self._create_theme_actions()
        self._create_help_actions()
        self._create_run_actions()
        self._create_workspace_actions()
        self.refresh_icons()

    def _create_action(
        self,
        name: str,
        text: str,
        shortcut: QKeySequence | str | None = None,
        triggered: object | None = None,
        tooltip: str | None = None,
        checkable: bool = False,
        glyph: str | None = None,
    ) -> QAction:
        """Factory method for creating and registering a single :class:`QAction`.

        Args:
            name: Registry key used to retrieve the action later.
            text: Display text (used in menus and tooltips).
            shortcut: Optional keyboard shortcut.
            triggered: Optional callable to connect to the ``triggered`` signal.
            tooltip: Optional tooltip text.
            checkable: Whether the action should be checkable.
            glyph: Optional icon name (see :func:`optiland_gui.theme.icons.icon`).

        Returns:
            The newly created :class:`QAction`.
        """
        action = QAction(text, self.main_window, checkable=checkable)
        if shortcut:
            action.setShortcut(QKeySequence(shortcut))
        if triggered:
            action.triggered.connect(triggered)
        if tooltip:
            action.setToolTip(tooltip)
        self.actions[name] = action
        if glyph:
            self._glyphs[name] = glyph
        return action

    def _register(
        self, name: str, action: QAction, glyph: str | None = None
    ) -> QAction:
        """Register an action created elsewhere (by a panel or a proxy)."""
        self.actions[name] = action
        if glyph:
            self._glyphs[name] = glyph
        return action

    def refresh_icons(self) -> None:
        """Re-tint every registered action icon for the current theme."""
        for name, glyph in self._glyphs.items():
            action = self.actions.get(name)
            if action is not None:
                action.setIcon(icon(glyph))

    def _create_file_actions(self) -> None:
        """Create all File-menu actions."""
        self._create_action(
            "new", "&New System", QKeySequence.New, self.main_window.new_system_action
        )
        self._create_action(
            "open",
            "&Open System...",
            QKeySequence.Open,
            self.main_window.open_system_action,
        )
        self._create_action(
            "save",
            "&Save System",
            QKeySequence.Save,
            self.main_window.save_system_action,
        )
        self._create_action(
            "save_as",
            "Save System &As...",
            QKeySequence.SaveAs,
            self.main_window.save_system_as_action,
        )
        self._create_action(
            "import_zemax",
            "From &Zemax (.zmx)...",
            triggered=self.main_window.import_zemax_action,
        )
        self._create_action(
            "import_codev",
            "From &CODE V (.seq)...",
            triggered=self.main_window.import_codev_action,
        )
        self._create_action(
            "export_zemax",
            "To &Zemax (.zmx)...",
            triggered=self.main_window.export_zemax_action,
        )
        self._create_action(
            "export_codev",
            "To &CODE V (.seq)...",
            triggered=self.main_window.export_codev_action,
        )
        self._create_action("exit", "E&xit", "Ctrl+Q", self.main_window.close)

    def _create_edit_actions(self) -> None:
        """Create Undo and Redo actions and wire their enabled
        state to the connector."""
        undo = self._create_action(
            "undo", "&Undo", QKeySequence.Undo, self.connector.request_undo
        )
        redo = self._create_action(
            "redo", "&Redo", QKeySequence.Redo, self.connector.request_redo
        )
        undo.setEnabled(False)
        redo.setEnabled(False)
        self.connector.undoStackAvailabilityChanged.connect(
            self._refresh_history_actions
        )
        self.connector.redoStackAvailabilityChanged.connect(
            self._refresh_history_actions
        )
        self.connector.history.state_changed.connect(self._history_state_changed)
        status = self.main_window.statusBar()
        self.history_progress = QProgressBar(status)
        self.history_progress.setRange(0, 0)
        self.history_progress.setFixedWidth(100)
        self.history_progress.setAccessibleName("History preparation progress")
        self.history_cancel = QPushButton("Cancel history", status)
        self.history_cancel.clicked.connect(self.connector.history.cancel)
        status.addPermanentWidget(self.history_progress)
        status.addPermanentWidget(self.history_cancel)
        self.history_progress.hide()
        self.history_cancel.hide()
        self._refresh_history_actions()

    def _refresh_history_actions(self, *args):
        manager = self.connector.document.undo_stack
        available = not self.connector.history.busy
        self.actions["undo"].setEnabled(available and manager.can_undo())
        self.actions["redo"].setEnabled(available and manager.can_redo())

    def _history_state_changed(self, busy, message):
        self._refresh_history_actions()
        self.history_progress.setVisible(busy)
        self.history_cancel.setVisible(busy)
        self.main_window.statusBar().showMessage(message, 0 if busy else 10000)

    def _create_view_actions(self) -> None:
        """Create View-menu actions for docking and layout reset."""
        self._create_action(
            "dock_all",
            "Dock All Windows",
            triggered=self.main_window.reset_windows_action,
        )
        self._create_action(
            "reset_layout",
            "Reset Window Layout",
            triggered=self.main_window.reset_windows_action,
        )
        self._create_action(
            "arrange_two_panes",
            "Arrange &Two Panes",
            triggered=self.main_window.arrange_two_panes,
            tooltip="Design and viewer tabs beside analysis and scripting tabs",
        )
        self._create_action(
            "arrange_four_panes",
            "Arrange &Four Panes",
            triggered=self.main_window.arrange_four_panes,
            tooltip="Design, viewer, analysis and scripts in a two-by-two layout",
        )
        self._create_action(
            "equalize_panes",
            "&Equalize Split Panes",
            triggered=self.main_window.equalize_panes,
            tooltip="Balance visible splits within each panel's size limits",
        )

    def _create_layout_actions(self) -> None:
        """Create named controls for the two supported saved workspace slots."""
        self._create_action(
            "load_layout_1",
            "Restore Workspace 1",
            triggered=self.main_window.load_layout_1_slot,
        )
        self._create_action(
            "load_layout_2",
            "Restore Workspace 2",
            triggered=self.main_window.load_layout_2_slot,
        )
        for slot in (1, 2):
            self._create_action(
                f"save_layout_{slot}",
                f"Save to Workspace {slot}",
                triggered=lambda checked=False, number=slot: (
                    self.main_window.save_named_layout_slot(number)
                ),
            )
            self._create_action(
                f"rename_layout_{slot}",
                f"Rename Workspace {slot}...",
                triggered=lambda checked=False, number=slot: (
                    self.main_window.rename_layout_slot(number)
                ),
            )
        self._create_action(
            "save_layout",
            "Save to Next Workspace",
            triggered=self.main_window.save_layout_slot,
        )
        self.update_layout_actions()

    def update_layout_actions(self) -> None:
        """Keep workspace names, availability and the next-save destination current."""
        for slot in (1, 2):
            name = self.main_window.layouts.slot_name(slot)
            menu_name = name.replace("&", "&&")
            load = self.get_action(f"load_layout_{slot}")
            load.setText(f"Restore {menu_name}")
            load.setToolTip(f"Restore workspace {slot}: {name}")
            load.setEnabled(self.main_window.layout_store.exists(name))
            self.get_action(f"save_layout_{slot}").setText(f"Save to {menu_name}")
            self.get_action(f"rename_layout_{slot}").setText(f"Rename {menu_name}...")
        target = self.main_window.next_save_slot_index
        self.get_action("save_layout").setText(f"Save to Next Workspace ({target})")
        self.get_action("save_layout").setToolTip(
            f"Save the current layout to workspace {target}: "
            f"{self.main_window.layouts.slot_name(target)}"
        )

    def _create_theme_actions(self) -> None:
        """Create mutually exclusive Dark / Light theme actions."""
        group = QActionGroup(self.main_window)
        group.setExclusive(True)
        dark_action = self._create_action(
            "dark_theme",
            "Dark Theme",
            checkable=True,
            triggered=lambda: self.main_window.switch_theme(THEME_DARK_PATH),
        )
        light_action = self._create_action(
            "light_theme",
            "Light Theme",
            checkable=True,
            triggered=lambda: self.main_window.switch_theme(THEME_LIGHT_PATH),
        )
        group.addAction(dark_action)
        group.addAction(light_action)
        self.actions["theme_group"] = group

    def _create_help_actions(self) -> None:
        """Create Help-menu actions."""
        mw = self.main_window
        self._create_action(
            "about", "&About Optiland", triggered=mw.about_action, glyph="info"
        )
        self._create_action(
            "docs",
            "&Documentation",
            triggered=lambda: mw.open_url_action(mw.DOCS_URL),
            glyph="book-open",
        )
        shortcuts = self._create_action(
            "shortcuts",
            "&Keyboard shortcuts",
            tooltip="Available in an upcoming release",
            glyph="keyboard",
        )
        shortcuts.setEnabled(False)
        self._create_action(
            "report_issue",
            "&Report an issue",
            triggered=lambda: mw.open_url_action(mw.ISSUES_URL),
            glyph="bug",
        )
        self._create_action(
            "github",
            "&GitHub repository",
            triggered=lambda: mw.open_url_action(mw.GITHUB_URL),
            glyph="github",
        )

    def _create_run_actions(self) -> None:
        """Create the Run menu actions and the stop-all command."""
        mw = self.main_window
        panels = mw.panel_manager
        analysis = panels.analysis_panel
        run = self._create_action(
            "run_analysis",
            "Run &analysis",
            "F5",
            mw.run_analysis_action,
            tooltip="Run the selected analysis (F5)",
            glyph="run",
        )
        ButtonMirror(analysis.btnRun, run, click=False)
        optimize = self._create_action(
            "run_optimize",
            "&Optimize",
            "F6",
            mw.run_optimize_action,
            tooltip="Run the optimizer (F6)",
            glyph="run",
        )
        optimization = panels.optimization_panel
        optimize.setEnabled(optimization.run_action.isEnabled())
        optimization.run_action.changed.connect(
            lambda: optimize.setEnabled(optimization.run_action.isEnabled())
        )
        tolerance = self._create_action(
            "run_tolerancing",
            "Run &tolerancing",
            "F7",
            mw.run_tolerancing_action,
            tooltip="Run the tolerance sensitivity analysis (F7)",
            glyph="run",
        )
        tolerancing = getattr(panels, "tolerancing_panel", None)
        if tolerancing is not None:
            ButtonMirror(tolerancing.btnSensitivity, tolerance, click=False)
        else:
            tolerance.setEnabled(False)
        self._create_action(
            "stop_all",
            "&Stop all",
            "Shift+F5",
            mw.stop_all_action,
            tooltip="Stop every running calculation (Shift+F5)",
            glyph="stop",
        )

    def _create_workspace_actions(self) -> None:
        """Create the per-workspace actions shown in the context bar."""
        mw = self.main_window
        panels = mw.panel_manager
        dash = panels.dash_panel
        self._create_action(
            "dash_refresh",
            "Refresh",
            triggered=lambda: dash.refresh(True),
            tooltip="Recompute the dashboard",
            glyph="refresh",
        )
        self._create_action(
            "dash_reset_baseline",
            "Reset baseline",
            triggered=dash.reset_baseline,
            tooltip="Use the current design as the comparison baseline",
            glyph="rotate-ccw",
        )

        editor = panels.lens_editor
        self._register("surface_add", editor.add_surface_action, "plus")
        self._register(
            "surface_insert_before",
            editor.insert_surface_action,
            "between-horizontal-start",
        )
        self._register("surface_remove", editor.remove_surface_action, "minus")
        self.actions["undo"].setToolTip("Undo")
        self.actions["redo"].setToolTip("Redo")
        self._glyphs["undo"] = "undo-2"
        self._glyphs["redo"] = "redo-2"

        analysis = panels.analysis_panel
        picker = QComboBox()
        picker.setObjectName("ContextAnalysisPicker")
        picker.setModel(analysis.analysisTypeCombo.model())
        picker.setCurrentIndex(analysis.analysisTypeCombo.currentIndex())
        picker.setMinimumContentsLength(18)
        picker.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        picker.setToolTip("Choose the analysis to run")
        analysis.analysisTypeCombo.currentIndexChanged.connect(
            lambda index: picker.setCurrentIndex(index)
        )
        picker.activated.connect(analysis.analysisTypeCombo.setCurrentIndex)
        picker_action = QWidgetAction(mw)
        picker_action.setDefaultWidget(picker)
        self.actions["analysis_picker"] = picker_action
        self.analysis_picker = picker
        self._register(
            "analysis_run",
            proxy_action(self.actions["run_analysis"], "Run", mw),
            "run",
        )
        run_all = self._create_action(
            "analysis_run_all",
            "Run all",
            tooltip="Run every analysis page against one design revision",
            glyph="run_all",
        )
        ButtonMirror(analysis.btnRunAll, run_all)
        stop = self._create_action(
            "analysis_stop", "Stop", tooltip="Stop the analysis", glyph="stop"
        )
        ButtonMirror(analysis.btnStop, stop)

        optimization = panels.optimization_panel
        self._register(
            "optimization_run",
            proxy_action(self.actions["run_optimize"], "Run", mw),
            "run",
        )
        self._register("optimization_stop", optimization.stop_action, "stop")
        self._register("optimization_reset", optimization.reset_action, "undo-2")

        for name, action, glyph in configuration_actions(panels):
            self._register(name, action, glyph)
        self._create_materials_actions()
        self._create_tolerancing_actions()
        self._create_script_actions()

    def _create_materials_actions(self) -> None:
        """Create the Materials workspace actions (absent without the panel)."""
        mw = self.main_window
        materials = getattr(mw.panel_manager, "materials_panel", None)
        host = getattr(materials, "map_host", None)
        library = self._create_action(
            "materials_library",
            "Library\u2026",
            tooltip="Glass catalogs and user libraries",
            glyph="library",
        )
        imp = self._create_action(
            "materials_import",
            "Import\u2026",
            tooltip="Import glasses from a catalog file",
            glyph="file-up",
        )
        keep = self._create_action(
            "materials_keep_power",
            "Keep power",
            tooltip="Substitutions keep element power and refocus",
            checkable=True,
            glyph="zap",
        )
        if materials is None or host is None:
            for action in (library, imp, keep):
                action.setEnabled(False)
            return
        library.setMenu(host.library_menu)
        imp.triggered.connect(materials.open_import_dialog)
        button = host.comp_button
        ButtonMirror(button, keep, click=False)
        keep.setChecked(button.isChecked())
        keep.toggled.connect(
            lambda checked: (
                button.setChecked(checked) if button.isChecked() != checked else None
            )
        )
        button.toggled.connect(
            lambda checked: (
                keep.setChecked(checked) if keep.isChecked() != checked else None
            )
        )

    def _create_tolerancing_actions(self) -> None:
        """Create the Tolerancing workspace actions (absent without the panel)."""
        mw = self.main_window
        panels = mw.panel_manager
        panel = getattr(panels, "tolerancing_panel", None)
        specs = (
            ("tolerancing_monte_carlo", "Run Monte Carlo", "btnMonteCarlo", "run_all"),
            ("tolerancing_stop", "Stop", "btnStop", "stop"),
        )
        self._register(
            "tolerancing_sensitivity",
            proxy_action(self.actions["run_tolerancing"], "Run sensitivity", mw),
            "run",
        )
        for key, text, attribute, glyph in specs:
            action = self._create_action(key, text, glyph=glyph)
            if panel is not None:
                ButtonMirror(getattr(panel, attribute), action)
            else:
                action.setEnabled(False)
        extras = getattr(mw, "tolerancing_extras", None)
        if extras is not None:
            self._register("tolerancing_export", extras.report_action, "file-down")
        else:
            export = self._create_action(
                "tolerancing_export", "Export report", glyph="file-down"
            )
            export.setEnabled(False)

    def _create_script_actions(self) -> None:
        """Create the Scripts workspace actions."""
        terminal = self.main_window.panel_manager.python_terminal
        self._create_action(
            "script_new",
            "New",
            triggered=lambda: terminal._create_new_tab(),
            tooltip="New script",
            glyph="file-plus",
        )
        self._create_action(
            "script_open",
            "Open",
            triggered=terminal._load_script,
            tooltip="Open a script",
            glyph="folder-open",
        )
        self._create_action(
            "script_save",
            "Save",
            triggered=lambda: terminal._save_script(),
            tooltip="Save the script",
            glyph="save",
        )
        self._create_action(
            "script_run",
            "Run",
            triggered=terminal._run_script_from_editor,
            tooltip="Run the script",
            glyph="run",
        )

    def get_action(self, name: str) -> QAction | None:
        """Return the registered action for *name*, or ``None``.

        Args:
            name: The registry key used when the action was created.

        Returns:
            The :class:`QAction` if found, or ``None``.
        """
        return self.actions.get(name)

    def get_actions(self, *names: str) -> list[QAction | None]:
        """Return multiple actions by their registry keys.

        Args:
            *names: Registry keys to look up.

        Returns:
            A list of :class:`QAction` objects (``None`` for unknown keys).
        """
        return [self.actions.get(name) for name in names]
