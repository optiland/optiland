.. _developers_guide_gui:

Optiland GUI
============

This document provides an overview of the Optiland Graphical User Interface (GUI), its components, architecture, and guidelines for developers looking to contribute to its development.

Overview
--------

The Optiland GUI, built with PySide6, is a front end for the Optiland library: it edits, analyzes and optimizes the same `Optic` object you would use in a script. It is made of dockable panels, so new features are usually added as a new panel.

Key Technologies
----------------

*   **PySide6**: The official Python bindings for Qt, used for creating the user interface.
*   **Matplotlib**: Used for 2D plotting in various panels (e.g., 2D system view, analysis plots).
*   **VTK (Visualization Toolkit)**: Used for 3D rendering of optical systems in the ViewerPanel. (Optional, GUI can run without it).

Python 3.11 Binding Constraint
------------------------------

Install the GUI through the ``optiland[gui]`` extra. On Python 3.11 it selects
PySide6 below 6.12: the 6.12.0 wheels can corrupt references to Python's
``None`` and ``True`` singletons, causing an abort during use or interpreter
shutdown even with a plain Qt widget. This is a binding defect, not a dock
cleanup error (see `PYSIDE-3474 <https://qt-project.atlassian.net/browse/PYSIDE-3474>`_).
Python 3.12 and newer retain the unrestricted binding requirement.

Existing Python 3.11 environments can reinstall the GUI extra to resolve a
compatible binding. Reassess the upper bound when corrected wheels are
available, using ``tests/gui/test_qt_shutdown.py`` on Python 3.11; that regression
checks a child interpreter's exit status as well as normal Qt calls.

Core Architecture
-----------------

The GUI's architecture revolves around a main window that hosts several dockable panels, each dedicated to a specific aspect of optical design or analysis. The `OptilandConnector` class links these GUI components to the underlying `Optic` object from the Optiland backend.

Command Palette Activation
--------------------------

The palette consumes Return and keypad Enter in event filters installed only
on its search field and result list. This prevents a search field's
``returnPressed`` signal and a propagated key event from executing the same
command twice. Escape and Up/Down share that local routing; other keys remain
with the focused Qt widget. Held Enter keys do not dispatch commands, and stale
activation notifications are ignored once the palette starts closing.

Key Components
--------------

Main Window (`main_window.py`)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The `MainWindow` class is the entry point and central hub of the GUI. It uses an `ActionManager` to create and manage `QAction` instances, and a `PanelManager` to handle the creation and layout of all dockable panels. Its responsibilities include:

*   **Menu Bar and Toolbars**: Provides standard application menus (File, Edit, View, Help) and quick-action toolbars.
*   **Theme Handling**: Supports light and dark themes, rendering the token-based stylesheet and propagating theme changes to child widgets and plots.
*   **Window Control**: Implements a custom title bar for a modern look and feel, handling minimize, maximize, and close operations.
*   **Settings Persistence**: Uses `QSettings` to save and load window geometry and layout configurations.
*   **Dialogs**: Manages application-level dialogs like "About".

The window delegates three jobs. Its public methods and slots stay the entry points:

*   ``window.files`` (``FileController`` in ``file_controller.py``) asks for paths and
    confirmations for new, open, save, import, export and samples.
*   ``window.layouts`` (``LayoutController`` in ``layout_controller.py``) saves, restores,
    renames and deletes named layouts, and puts the current layout back if a restore fails.
*   ``palette_commands.py`` lists what the command palette offers.

The ``iface`` object of the Python console is ``OptilandInterface`` in
``scripting_interface.py``.

Optiland Connector (`optiland_connector.py`)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The `OptilandConnector` is a vital QObject that acts as a bridge between the GUI and the Optiland backend.

*   **`Optic` Object Management**: `connector.document` is the `Document` (`services/document.py`). It holds the `Optic` that represents the current optical system, the undo history and the "unsaved changes" flag. The connector forwards to it and to the services.
*   **Signal Emission**: Emits Qt signals when the optical system is loaded (`opticLoaded`), modified (`opticChanged`), or when specific parts like surface data or count change. GUI panels connect to these signals to refresh their views.
*   **Data Access and Modification**: Provides methods for GUI components to safely access data from the `Optic` object (e.g., `get_surface_data`, `get_column_headers`) and to modify it (e.g., `set_surface_data`, `add_surface`).
*   **Undo/Redo**: Delegates undo and redo to the `Document`, which keeps the steps in an `UndoRedoManager`.
*   **File Operations**: Handles loading and saving of optical systems in Optiland's JSON format.

Core Panels
~~~~~~~~~~~~~~

Numeric controls use ``SpinBox`` and ``DoubleSpinBox`` from
``widgets/spinbox_hit_areas.py``. These Qt subclasses keep their embedded text
editor outside the native arrow rectangles, including the inclusive-edge
overlap in Qt 6.12 stylesheet geometry. Use them when creating controls
dynamically as well as during panel construction. Each guard observes only its
editor and is destroyed with it; replacing the editor installs a new guard.
For native numeric editors returned by a Qt item delegate, call
``protect_spinbox_editor`` in the delegate's ``createEditor`` hook, as the lens
table does. This requires no application-wide event filter or widget-tree scan.
Use ``isinstance`` when dispatching on Qt widget types so these subclasses keep
the same settings and signal behavior as native controls.

These are the primary QDockWidget or QWidget instances that provide specific functionalities:

*   **Lens Editor (`lens_editor.py`)**:

    *   Displays optical system data in a table format (similar to a lens data editor in commercial software).
    *   Allows users to view and edit surface parameters like radius, thickness, material, conic constant, and semi-diameter.
    *   Interacts with `OptilandConnector` to fetch data and commit changes, triggering updates in other relevant panels.
    *   Supports adding and removing surfaces.
    *   Links (core pickups and solves) are split in layers. ``services/surface_links.py``
        describes and checks them, and its ``SOLVE_KINDS`` registry lists the solves the table
        can create. ``services/link_solver.py`` applies them until no value changes any more,
        ``services/link_remap.py`` renumbers them after structural edits, and
        ``services/link_service.py`` (``connector.link_service``) makes undoable edits that
        are tried on a detached copy first. ``Document.commit`` updates linked values after
        every optical edit and takes the edit back if that fails.
        ``surface_links.is_linked(optic, surface, parameter)`` tells whether a value is set by
        a link. A thickness solve of core surface ``k`` belongs to the cell of row ``k - 1``.
    *   ``lens_links.py`` connects links with table cells, and ``widgets/link_popover.py`` is
        their editor.

*   **Viewer Panel (`viewer_panel.py`)**:

    *   Provides visual representations of the optical system.
    *   **2D View**: Uses Matplotlib to render a 2D cross-section of the system, including lens elements and ray paths. Includes basic navigation (pan/zoom) and a settings area to control ray display.
    *   **3D View**: Uses VTK (if available) to render a 3D model of the system, allowing for interactive rotation, panning, and zooming.
    *   Both views update in response to changes in the `Optic` object via signals from `OptilandConnector`.

    GUI ray sampling lives in ``services/layout_rays.py``. ``layout_pupil``
    returns pupil coordinates and an explicit chief index; the chief is sampled
    at normalized pupil coordinates ``Px = Py = 0`` for each field, using the
    configured aiming and polarization at the primary wavelength. GUI totals
    include the chief. ``RayCountSpinBox`` in ``widgets/ray_count.py`` steps
    through supported totals and normalizes typed values. In particular,
    hexapolar GUI totals count rays, while the helper translates them to the
    ring count expected by the existing Python distribution API. The
    :ref:`GUI quickstart <gui_quickstart>` describes the user-facing counts.

    ``trace_layout_rays`` retains chief identity alongside each physical path,
    including paths terminated by blocking. When only the chief is displayed,
    four additional, undisplayed rim probes size automatic lens outlines.
    Physical apertures and the schematic image marker retain their existing
    precedence; these probes do not alter the prescription or displayed count.

    The 2D presenter retains chief artists so ``style_chief_rays`` can change
    their color, stroke width and drawing order without submitting a calculation
    or changing the view limits. This styling belongs to the System Viewer;
    other consumers of the shared presenter need no chief-ray checkbox. The
    3D preparation includes the chief alongside 24 rim rays per field and creates
    ordinary depth-tested ray actors, with no chief-specific foreground overlay.

*   **Analysis Panel (`analysis_panel.py`)**:

    *   Runs the optical analyses.
    *   Users can select an analysis type (e.g., Spot Diagram, Ray Fan, MTF).
    *   Dynamically generates a settings UI based on the selected analysis's parameters.
    *   Executes the analysis using the `OptilandConnector` to get the current `Optic` object.
    *   Displays results, typically as Matplotlib plots, in an embedded canvas.
    *   Supports multiple analysis "pages" (tabs or similar) and cloning of analyses.
    *   Includes features like saving/loading analysis settings.
    *   The panel is split in three, and is the pattern for other panels:

        *   ``panel.settings_form`` (``AnalysisSettingsForm`` in
            ``widgets/analysis_settings_form.py``) turns parameters into input widgets and
            back into values. It reports user edits with one signal, ``edited``. Which
            parameters an analysis has, and how their text is parsed, is in
            ``_analysis_params.py``, which uses no widgets.
        *   ``panel.pages`` (``AnalysisPages`` in ``services/analysis_pages.py``) holds the
            pages as typed dicts and the rules about them: which page is current, when a
            result is out of date, when an analysis reruns by itself, the status text and
            the memory limit. It uses no widgets, so its tests need no window.
        *   ``AnalysisPanel`` is the view: layout, canvas, dialogs and signals. It asks the
            other two and draws the answer.

*   **Optimization Panel (`optimization_panel.py`)**:

    *   Provides Variables, Operands, and Optimizer tabs for building an `OptimizationProblem`
        against the current `Optic` instance.
    *   Lets users add/edit variables and operands (with dialogs for adding and auto-generating
        operands), choose an optimizer and its settings, and run/stop the optimization.
    *   ``panel.tblOperands`` (``OperandTable`` in ``widgets/operand_table.py``) knows which
        operand each row shows and fills in preview values a bounded number of rows at a time.
        ``panel.optimizer_form`` (``OptimizerSettingsForm`` in
        ``widgets/optimizer_settings_form.py``) turns optimizer settings into widgets and back.
        The panel is the view that connects them to ``OptimizationService``.
    *   The operand categories, required keys and descriptions are tables in
        ``services/_optimization_catalog.py``.
    *   ``widgets/optimization_monitor.py`` provides ``OptimizationMonitor`` (merit history and
        a variables table with sparklines, updated in place from
        ``OptimizationService.progressChanged``) and ``OptimizationResultBar``.
    *   The worker sends a 2D layout preview of the starting design and of accepted
        iterates only (never line-search or finite-difference trial points), on a time-based
        cadence. It traces the viewer's own ray settings, which ``MatplotlibViewer`` supplies
        through ``OptimizationService.layout_options_provider``. The viewer draws each frame
        with ``present_2d_preview`` over a ghost of the starting design, keeping its artists
        and tweening geometry and axis limits between frames with a ``QVariantAnimation``.
        The document is never modified by a preview; the viewer returns to the document when
        the run ends or the document is edited.
    *   Retained candidates are handled through ``OptimizationService.apply_candidate()`` and
        ``discard_candidate()``. Apply uses the same undoable commit path as a converged run.
        The GUI opens no top-level windows during optimization.

*   **Surface Inspector (`surface_inspector.py`)**:

    *   A dock that follows the lens editor selection and edits every parameter of a surface.
    *   Parameters come from ``services/surface_parameters.py``: ``describe_surface`` returns
        ``ParameterDescriptor`` objects (label, getter/setter, scalar or coefficient kind, and
        the optimizer variable type and keyword arguments). This module has no Qt dependency
        and is unit-tested on both backends. To expose a new geometry, add its descriptors
        there.
    *   Free/fixed state lives in the connector's optimization variable list
        (``add_optimization_variable``, ``remove_optimization_variable``), which is the single
        source of truth for the Optimization panel's Variables table.
    *   ``services/surface_types.py`` builds the geometry for a surface type change, seeding
        zero-valued terms for polynomial types and keeping compatible values. A change that
        cannot be made is refused with an error toast and the previous state is restored.
    *   ``widgets/free_gauge.py`` paints the free-variable marker (a violet pill, plus a
        bounds meter when bounded) used by both the Inspector and the lens editor delegate,
        and ``LiveValueTracker`` shows live candidate values during a run.

*   **Dash Panel (`dash_panel.py`)**:

    *   Summary cards computed in one background job (``services/dash_tasks.py``) on the shared
        calculation worker, debounced after document changes. A hidden Dash submits no work.

*   **Requirements Panel (`requirements_panel.py`)**:

    *   Shows the ``LensSpec`` of the document with the value and margin of each limit.
        ``services/requirements_service.py`` owns the spec as the ``requirements`` section of the
        GUI state and evaluates it on the calculation worker. A hidden panel submits no work.

*   **System Properties Panel (`system_properties_panel.py`)**:

    *   Manages system-wide settings that are not tied to individual surfaces.
    *   Uses a navigation tree to switch between different property editors (Aperture, Fields, Wavelengths, etc.).
    *   **Aperture Editor**: Configures the system aperture (e.g., Entrance Pupil Diameter, F-number).
    *   **Fields Editor**: Defines field points (e.g., angle or object height) and their vignetting factors.
    *   **Wavelengths Editor**: Manages the wavelengths used for analysis and their weights, including setting the primary wavelength.
    *   Changes made here are applied to the `Optic` object through the `OptilandConnector`.

*   **Tolerancing Panel (`tolerancing_panel.py`)**:

    *   Edits the criteria, tolerances and compensators of a ``TolerancingService``.
    *   ``panel.run_tab`` (``TolerancingRunTab`` in ``widgets/tolerancing_run_tab.py``) holds
        the Monte Carlo settings, the run buttons and the reason why a run is not possible.

Error Handling
~~~~~~~~~~~~~~

Name the exceptions you expect. A handler that must catch everything, because user code or
an optical model may raise anything, logs the traceback with
``logger.debug("What failed.", exc_info=True)``. Use the debug level: the log handler shows
every warning and error as a toast, and the user has usually been told already.

Workspaces
~~~~~~~~~~

Sidebar buttons activate *workspaces*: declarative dock arrangements defined in
``panel_manager.py`` with ``WorkspaceSpec``, ``Split`` (weighted rows and
columns) and ``Tabs``. ``DEFAULT_WORKSPACES`` holds the built-in ones, and
``PanelManager.activate_workspace(name)`` applies one. Docks a workspace does
not use are tabbed behind its focus dock and hidden, so saved layouts and the
View menu still manage them.

To add a workspace, create its dock and register both:

.. code-block:: python

   panel_manager.register_dock("my_dock", dock)
   panel_manager.register_workspace(
       "my_workspace", WorkspaceSpec("My workspace", layout, focus="my_dock")
   )

Name the workspace after the sidebar button that opens it, then remove that
name from ``SidebarWidget._wip_buttons`` and call ``refresh_wip_state()``.

Configurations
~~~~~~~~~~~~~~

The document is one ``Optic``, the open configuration, plus a table of the values
that differ (``optiland_gui/configurations/``). Every change goes through
``connector.configurations``, which makes it one undo step and announces it with
``changed``. Panels do not write the table themselves.

*   ``configurations_panel.py`` and ``widgets/configuration_table.py`` are the
    table, ``configurations/zoom.py`` is **Set up zoom**.
*   ``configuration_marks.py`` marks the values that differ in the Lens Editor,
    the Surface Inspector and Live Tune, and adds their menu entries.
*   ``configuration_stack.py`` draws **All** in the 2D viewer. It only swaps the
    handler of the viewer's layout job for
    ``services.configuration_tasks:prepare_stack``, so the layouts are traced in
    the worker and drawn by the same presenter as a single layout.

Key Widgets
~~~~~~~~~~~~~~

*   **Sidebar Widget (`widgets/sidebar.py`)**:

    *   Provides main navigation between different functional areas of the GUI (e.g., Design, Analysis, Scripts).
    *   Can be collapsed to save space, showing only icons.
    *   Emits a `menuSelected` signal when a button is clicked, which the `MainWindow` uses to raise or show relevant panels.

*   **Python Terminal (`widgets/python_terminal.py`)**:

    *   An embedded IPython terminal.
    *   Provides direct access to the `OptilandConnector` instance (via the `connector` variable), allowing advanced users to interact with the optical system programmatically.
    *   Commands executed in the terminal can trigger GUI updates if they modify the `Optic` object.

*   **Command Palette (`widgets/command_palette.py`)**:

    *   A floating panel that allows users to quickly search for and execute GUI commands.
    *   Similar to the command palette found in VS Code, it provides a centralized interface for discovering and running various tools, analyses, and layout operations.
    *   Triggered from the `MainWindow` via the `Ctrl+K` shortcut.

*   **Toast Notifications (``widgets/toast.py``)**:

    *   ``MainWindow`` owns a ``ToastManager``, also exposed as
        ``connector.toast_manager``. Call ``notify(message, severity)`` for
        information, success, warning, or error feedback.
    *   Cards can be dismissed by clicking them or their accessible close button.
        Non-error cards expire after seven seconds; errors persist until dismissed
        or evicted from the three-card stack.
    *   Keep these child widgets free of ``WA_TranslucentBackground``. Alongside
        native console/VTK widgets on Windows, this flag creates a layered native
        child window whose mouse hit testing can select the underlying console.

Dock Activation and Frame Grips
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Activate a dock with its normal ``show()`` and ``raise_()`` methods. Qt owns
selection within tabified dock groups; do not identify tabs by translated titles
or manipulate internal tab indices. ``FramelessWindow`` observes direct-child
stacking locally, but defers grip restacking until after ``ZOrderChange`` reaches
the dock. Raising grips inside that event filter would prevent Qt from recognizing
the requested dock as the topmost child. A window-owned single-shot timer coalesces
restacking requests and is destroyed with the frame; no permanent application
filter or polling loop is needed.

Styling and Resources
~~~~~~~~~~~~~~~~~~~~~~~~

*   **Theme and stylesheet (``optiland_gui/theme/``)**: There are no separate dark and light ``.qss`` files. A single template, ``optiland_gui/resources/styles/app.qss.tmpl``, is rendered by ``ThemeEngine`` from design tokens defined in ``theme/tokens.py`` (the only place raw colour literals may appear). Rules that differ per mode sit between ``/*@if dark*/`` and ``/*@if light*/`` markers. Widgets read colours with ``current_theme().color("token-name")`` (and re-read them on ``themeChanged`` when they cache a value) or through ``qproperty-*`` rules in the template. ``config.THEME_DARK_PATH`` and ``THEME_LIGHT_PATH`` remain only as opaque theme identifiers.
*   **Resource Files (`resources.qrc`, `resources_rc.py`)**: Icons and other assets are managed using Qt's resource system. `resources.qrc` is an XML file defining resources, which is compiled into `resources_rc.py` using `pyside6-rcc`. This allows resources to be bundled with the application.
*   **Plot Styling (`gui_plot_utils.py`)**: Contains utility functions to apply consistent Matplotlib styles that match the selected GUI theme.
*   **Tab Placement (``config.DEFAULT_TAB_POSITION``)**: The shared default is
    ``QTabWidget.North``. Main-window and nested terminal dock groups apply it
    to every dock area; viewer, script, optimization, and surface-property tabs
    use the same default. Future settings should configure this shared policy.
    Review orientation-dependent theme borders and the surface-properties
    close-button corner before offering other tab positions.

Design System and Services
--------------------------

Design Tokens
~~~~~~~~~~~~~

All colours, typography, spacing, and motion durations are defined as pure-Python
design tokens in ``optiland_gui/theme/tokens.py`` (the only module where raw
colour literals are allowed). ``ThemeEngine`` resolves tokens for the active
mode (``"dark"`` or ``"light"``), density, and reduce-motion setting, and renders
``optiland_gui/resources/styles/app.qss.tmpl`` by substituting ``${token}``
placeholders (with ``/*@if dark*/`` / ``/*@if light*/`` blocks for mode-specific
rules). Python widgets read token values at runtime via
``current_theme().color("token-name")`` and refresh cached values on
``themeChanged``.

Icons
~~~~~

Themed SVG icons live in ``optiland_gui/resources/icons/{optics,ui,lucide}`` and
are loaded through ``icon(name, role="text-secondary")`` in
``optiland_gui/theme/icons.py``. ``icon()`` recolours ``currentColor`` using
the requested semantic colour token for the normal state (``accent`` for active
and selected states, ``text-disabled`` for disabled) and caches rendered pixmaps
per theme state, clearing automatically on ``themeChanged``.

Button Variants
~~~~~~~~~~~~~~~

Button hierarchy is driven by the ``variant`` dynamic property via
``set_variant(widget, variant)`` in ``optiland_gui/utils/variants.py``, which
accepts ``"primary"``, ``"secondary"`` (default), ``"ghost"``, or ``"danger"``
and repolishes the widget. Each panel should expose at most one ``"primary"``
button (a workspace context bar's primary action counts toward that limit),
keeping secondary and destructive actions visually distinct.

Help Keys and Rich Tooltips
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Controls opt into rich help popovers by setting the ``helpKey`` dynamic
property (or ``helpPrefix`` / ``HELP_ROLE`` on headers and table models) to a
stable dotted key registered in ``optiland_gui/help/registry.py`` (for example
``"lde.radius"`` or ``"sysprops.aperture.epd"``). Each ``HelpEntry`` provides a
title, concise body, optional units, optional formula, and documentation link,
rendered in a styled popover without modifying ``setToolTip()`` strings.

Preferences
~~~~~~~~~~~

User preferences are declared as typed ``Pref`` dataclasses and registered via
``register_pref(pref)`` in ``optiland_gui/services/preferences.py``. Values are
persisted under ``preferences/<key>`` in ``QSettings``, and ``SettingsDialog``
builds its section pages directly from the registry. Changes apply live via the
preferences service's ``changed`` signal, with ``restart=True`` rows raising a
restart banner automatically.

Size Classes
~~~~~~~~~~~~

Viewport size-class classification lives in ``optiland_gui/services/size_class.py``.
``classify(available_geometry)`` maps logical window dimensions to
``"compact"`` (width < 1440 or height < 860), ``"regular"``, or ``"wide"``
(width >= 2400), resolved against the ``layout/size_class`` preference.
``PanelManager`` uses ``DEFAULT_WORKSPACE_VARIANTS`` to pick the matching
declarative ``WorkspaceSpec`` for each workspace and size class.

Running the GUI
---------------

Once Optiland is installed, you can launch the GUI by simply typing the following command in your terminal or console:

.. code-block:: bash

   optiland

This command is a convenient shortcut to the main GUI script. Alternatively, you can run the GUI module directly using Python's `-m` flag, which can be useful for development:

.. code-block:: bash

   python -m optiland_gui.run_gui

Testing Notification Dismissal
------------------------------

Run ``python -m pytest tests/gui/test_toast.py`` for card and close-button clicks,
keyboard activation, timeouts, and stack cleanup. On Windows, run with the native
Qt platform (leave ``QT_QPA_PLATFORM`` unset) to include the native hit-testing
regressions. These cases are skipped on other platforms and with ``offscreen``.

The Windows regressions use ``WindowFromPoint`` to select the actual native
mouse recipient over a notification above a native text editor, then send input
to that window. Sending a test click directly to a label, or selecting it with
``QApplication.widgetAt``, bypasses layered-window hit testing and does not
reproduce clicks passing through to the console.

Shared 2D plot navigation
-------------------------

``widgets.plot_navigation.PlotNavigationToolbar`` owns the shared 2D mouse
gestures for lens layout, sag, analysis and optimization preview canvases.
Right/middle drag uses Matplotlib's frozen press-time pan transform; wheel zoom
uses each axis's scale transform so logarithmic and inverted axes behave
consistently. Ordinary left-click remains available to plot selection handlers.
Explicit toolbar tools use left-drag. A gesture holds the canvas widget lock
and records a completed view in navigation history; focus loss, Escape, scene
replacement and tool changes end active gestures.

Call ``finish_navigation()`` before replacing an existing scene, or ``update()``
when the replacement also requires clearing view history. Do not attach an
additional scroll or default-pan handler to a canvas using this toolbar.
``test_plot_navigation.py`` exercises the shared contract, while
``test_viewer_navigation.py`` checks real lens-worker integration.

The rectangle-zoom glyph combines a dotted selection box and magnifier, with
an explicit accessible name and tooltip. It follows the local foreground
palette and provides native-size pixmaps for standard and HiDPI displays.
Qt owns the finished icon; no Python icon-engine lifetime is exposed to Qt.

Contributing to the GUI
-----------------------

Developing for the Optiland GUI generally involves the following:

1.  **Understanding PySide6**: Familiarity with Qt concepts like signals and slots, layouts, widgets, and the event loop is essential.
2.  **Interacting with `OptilandConnector`**:

    *   When creating a new panel that needs to display or modify optical data, it should take an `OptilandConnector` instance in its constructor.
    *   Connect to relevant signals from the `OptilandConnector` (e.g., `opticChanged`, `surfaceDataChanged`) to update the panel's display when the underlying data changes.
    *   Use the connector's methods to fetch data (e.g., `get_optic()`, `get_surface_data()`) and to apply changes (e.g., `set_surface_data()`, or by directly modifying the `Optic` object obtained from `get_optic()` and then calling `connector.opticChanged.emit()` if the connector doesn't automatically detect the change for undo/redo purposes or specific signal emission).
3.  **Designing UI**:

    *   Use Qt Designer (optional) or create UI elements programmatically.
    *   Employ layouts (QVBoxLayout, QHBoxLayout, QGridLayout, QFormLayout) for responsive and well-organized UIs.
    *   Follow existing patterns for styling and theming. New widgets should respect the application's theme.
4.  **Undo/Redo**: For actions that modify the optical system, ensure they are compatible with the `UndoRedoManager`. Capture the state before the change, change the lens, then commit. This records one undo step, sets the modified flag and emits the change signals:

    .. code-block:: python

        document = connector.document
        before = document.capture()
        try:
            document.optic.updater.set_radius(50.0, 1)
            document.optic.updater.update()
            document.commit(before, surface_indices=(1,))
        except Exception:
            document.restore(before)
            raise

5.  **Modularity**: Aim to keep panels self-contained and focused on specific functionalities.

**Example Workflow for Adding a New Panel:**

1.  Create a new Python file for your panel (e.g., `my_new_panel.py`).
2.  Define a QWidget or QDockWidget subclass.
3.  In its `__init__`, accept an `OptilandConnector` instance.
4.  Build the UI for your panel.
5.  Connect to signals from `OptilandConnector` to populate/update your panel.
6.  Implement logic to handle user interactions and, if necessary, modify the `Optic` object via the connector.
7.  In `main_window.py`:

    *   Instantiate your new panel.
    *   Add it as a QDockWidget or integrate it into the UI as appropriate.
    *   Optionally, add menu actions or sidebar buttons to control its visibility or interaction.

The existing panels are the best examples to copy from.
