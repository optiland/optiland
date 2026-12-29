.. _gui_quickstart:

Optiland GUI Quickstart
=======================

Welcome to the Optiland Graphical User Interface (GUI)! This guide will help you get started with the basic features for interactive optical design and analysis.

What can the GUI do?
--------------------

The Optiland GUI provides a user-friendly way to:

*   Create new optical systems from scratch.
*   Save and load optical systems in Optiland's native JSON format.
*   Visually inspect optical systems in 2D and 3D.
*   Edit system parameters, including surface data (radius, thickness, material, etc.), aperture, field points, and wavelengths.
*   Run various optical analyses (e.g., ray fans, spot diagrams, MTF).
*   Inspect every parameter of a surface, including asphere and polynomial coefficients, and mark values as free for optimization.
*   Optimize a design while watching the merit function and the lens evolve live.
*   View analysis results graphically.
*   Access an embedded Python terminal for advanced scripting and automation.

Note that not all features available in the Optiland Python API are exposed in the GUI, but many common tasks are easily accessible. New features are continuously being added,
so keep an eye on future updates for more functionality.

Launching the GUI
-----------------

You can launch the Optiland GUI in a couple of ways:

1.  **From the command line (recommended for most users):**
    Open your terminal or console and type:

    .. code-block:: bash

       optiland

    This command will start the main application window.

2.  **From Python (useful for development or troubleshooting):**
    Open your terminal or console and type:

    .. code-block:: bash

       python -m optiland_gui.run_gui

Main Interface Components
-------------------------

Home Page
~~~~~~~~~

When you launch the GUI without an open file, it opens on the **Home** page:

.. image:: _static/gui_home.png
   :alt: Optiland GUI Home Page
   :align: center

*   **Start & Templates**: Click **New design** to start from a template
    (**Blank**, **Singlet**, **Achromatic doublet**, or **Cooke triplet**), or
    click **Open...** to load an existing ``.json`` system.
*   **Recent**: Displays recently opened or saved designs with preview
    thumbnails so you can reopen them in one click.
*   **Gallery**: Browse built-in sample optical systems by category and filter
    them using the **Filter samples** search box.

Navigation Rail, Context Bar, and Layout Popover
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Along the left edge, the **navigation rail** switches between workspaces
(**Home**, **Dash**, **Design**, **Analysis**, **Optimize**, **Materials**,
**Tolerancing**, and **Scripts**). At the bottom of the rail:

*   **Layout** opens the **Layout popover**, where you can switch between
    arranged presets, save or restore custom window layouts, and reset the
    workspace layout.
*   **Settings** opens the **Settings** dialog.

Directly below the title bar sits a slim **per-workspace context bar** whose
actions swap automatically to match the active workspace (for example, surface
add/insert/remove and undo/redo in **Design**, or run controls in **Analysis**
and **Optimize**).

In the bottom-right corner of the status bar, a **health indicator** ring
summarizes optical system checks (such as failed rays, vignetting, or thin
edges). Click the ring to open a popover listing any active warnings or errors.

Design Workspace Overview
~~~~~~~~~~~~~~~~~~~~~~~~~

Opening a system or switching to **Design** displays the main editing workspace:

.. image:: _static/gui_overview.png
   :alt: Optiland GUI Overview
   :align: center

*   **Main Window**: Contains the menu bar (**File**, **Edit**, **View**,
    **Run**, **Help**), the per-workspace context bar, the navigation rail,
    dockable panels, and the status-bar health indicator.
*   **Lens Data Editor**: This is where you view and modify the surface-by-surface data of your optical system, such as radius, thickness, material, conic constants, and semi-diameters. Changes made here are reflected in other panels.

    .. image:: _static/gui_lens_data_editor.png
       :alt: Lens Data Editor
       :align: center
       :width: 600px

*   **Viewer Panel**: This panel provides visual representations of your optical system.

    *   **2D View**: Shows a 2D cross-section of the lens, with options to display rays.
    *   **3D View**: Renders a 3D model of the system (if VTK is installed and working).

    All 2D plots share the same direct controls: **right-drag** or
    **middle-drag** pans, and the **mouse wheel** zooms around the pointer.
    Ordinary left-click is available for selection where the plot supports it
    and does not pan. These defaults also apply to sag plots, analysis plots
    and the live optimization preview. There is currently no mouse-binding
    settings window.

    Select **Zoom to rectangle** (a magnifier over a dotted rectangle) and
    left-drag around the area to inspect. The drawing stays fixed until you
    release the mouse. The **Pan** tool enables left-drag panning. Right/middle
    panning and wheel zoom remain available with either tool selected; wheel
    zoom waits until any drag is finished. ``Escape`` exits the selected tool.
    **Back** and **Forward** navigate completed views. The 3D view has its own
    rotation and navigation controls.

    .. image:: _static/gui_viewer_panel.png
       :alt: Viewer Panel (2D/3D)
       :align: center
       :width: 600px

*   **Analysis Panel**: Allows you to select, configure, and run various optical analyses. Results are displayed as plots within this panel, and you can keep multiple analysis pages open using the numbered tabs on the right.

    Selecting an analysis type automatically runs it when the optical system is
    valid. When you edit the lens, fast analyses refresh automatically while
    heavier ones dim their plot and display an **Out of date · Rerun** chip in
    the top-right corner so you can refresh on demand.

    Plot navigation controls follow the light or dark theme. Selected tools
    have an outlined border; keyboard focus uses a dashed border.

    In a narrow dock, regular subplot grids such as Ray Fan and Spot Diagram
    can extend beyond the visible area. Use the scrollbars to reach other
    fields and the wavelength legend, or focus the viewport and use the
    arrow and page keys. The mouse wheel over a plot still zooms around the
    pointer. Saving the figure exports the full grid.

    .. image:: _static/gui_analysis_panel.png
       :alt: Analysis Panel
       :align: center
       :width: 600px

*   **System Properties Panel**: Manage system-wide settings that are not tied to individual surfaces. Edits in **System Properties** (and in the **Surface Inspector**) apply **live** as you type or step values. There is no separate Apply button:

    *   **Aperture**: Define the system aperture (e.g., Entrance Pupil Diameter, F-number) with live derived metrics (EPD, F/#, NA, EFL).
    *   **Fields**: Set up field points and presets for analysis.
    *   **Wavelengths**: Define wavelengths, weights, and the primary wavelength.
    *   **Polarization**: Configure the polarization state.

    .. image:: _static/gui_system_properties.png
       :alt: System Properties Panel
       :align: center
       :width: 600px

*   **Sidebar and workspaces**: Each sidebar button opens a *workspace*, a
    panel arrangement tuned for one task:

    *   **Dash**: a read-only system summary. A row of key metrics (EFL, F/#,
        field, total track, back focus, on-axis and edge RMS spot, MTF at
        30 lp/mm) shows each value's change since the design was opened and a
        short history; **Reset baseline** starts the comparison again. Health
        checks flag vignetting, failed rays, negative thicknesses, thin edges
        and wavelengths outside a glass's data range. Cards show first-order
        data, a small layout, a spot diagram, an FFT MTF, the
        aperture/field/wavelength setup and, when operands exist, the merit
        function; **Open** on a card jumps to the full view. Values are
        computed in the background and refresh shortly after each edit.
    *   **Requirements** (a tab next to Dash): the limits the lens must meet, such as focal
        length, spot size or MTF. Choose **Start from this lens**, then **Add requirement**.
        Each row shows the value and how far it is from its limit. The list is saved with the
        lens, and can also be saved to and opened from a JSON file.
    *   **Design**: Lens Data Editor above the Surface Inspector, beside the
        System Viewer above System Properties.
    *   **Analysis**, **Optimization** and **Scripts**: the System Viewer and
        Lens Data Editor beside the Analysis panel, Optimization panel or
        Scripts Terminal.
    *   **Materials**: an interactive glass map with the dispersion plot below
        it, between the list of glasses in your design and a data card for the
        selected glass.
    *   **Tolerancing**: set tolerances, criteria and compensators, then run
        sensitivity, inverse sensitivity or Monte Carlo analyses and inspect
        single trials. The :doc:`tolerancing_guide` explains the terms.

    Panels a workspace does not use are hidden, not closed; reopen any of them
    from the **View** menu. **View > Workspace** lists the same workspaces.

*   **Surface Inspector**: Click the tool button in a lens editor row's Type
    cell, right-click the row and choose **Open in Surface Inspector**, or use
    **View > Toggle Surface Inspector**. The
    Inspector follows the selected surface and lists all of its parameters in
    sections (Shape, Position, Material, Aperture), including radius, conic,
    each aspheric/polynomial/Zernike coefficient and normalization radii. Use
    the **+ Term** and **− Term** buttons to add or remove coefficient terms.
    Changing a surface to a polynomial type (even or odd asphere, XY
    polynomial, Chebyshev, Zernike, Forbes) starts it with zero-valued terms
    ready to edit or free. Edits can be undone like any other lens edit.
    The Position section also holds **Decenter X/Y** (lens units) and
    **Tilt X/Y/Z** (degrees) of every surface but the object, the image surface
    included. They are measured along the axes named beside the section title,
    usually the global axes. A surface is tilted about its vertex, X first,
    then Y, then Z, and only the selected surface moves.

*   **Free parameters**: A value is either *fixed* or *free* for optimization.
    Toggle it with the small button beside an Inspector row, or right-click a
    lens editor cell and choose **Free for optimization** / **Fix**. Free values
    are added to the Optimization panel's variables and carry a violet marker
    on the left edge of the cell, which stays visible on a selected row:

    *   With bounds, a small meter at the right edge shows where the value sits
        between *min* and *max*. It turns amber within 2 % of a bound, which
        usually means the optimizer is pushing against that limit.
    *   Without bounds, only the marker is shown.

    Set bounds in the Inspector's **Min** and **Max** columns. Free/fixed
    toggles change the optimization variables, not the lens itself, so they are
    not part of the undo history.

*   **Linked values**: A radius, thickness or conic can follow the lens instead of
    holding a typed number. Right-click the cell in the lens editor and choose:

    *   **Follow another surface…** takes the value of another surface, with a
        scale and an offset. **Opposite sign** makes a symmetric pair of radii.
    *   **Solve for** computes a radius from the angle of the marginal or chief
        ray behind the surface, or a thickness from the height of that ray at the
        next surface. A marginal ray height of 0 behind the last lens surface
        keeps the image in focus.

    The popover shows the resulting value, or why the link does not work, before
    anything changes. A linked cell has a small teal mark (chain links for a
    followed value, a target for a solve), and its source row is tinted while you
    point at it or select it. Double-click the cell to edit the link; **Remove
    link** keeps the present value. A value is either linked or free for
    optimization, and the menu offers to replace one by the other. Links follow
    their surfaces when you add or remove rows, and they are saved with the lens.
    Ray solves and thickness links need a lens with a straight optical axis.

*   **Live Tune** (a tab next to System Properties in **Design**): drag up to
    six parameters and watch the lens respond. Choose **Add parameter** and pick
    a radius, thickness, conic or coefficient, or **Use free variables** to take
    those that are free for optimization.

    *   While you drag, the **2D View** shows the moving lens over a dashed
        outline of the starting lens. The panel shows the focal length,
        F-number, total track and largest RMS spot with their change, and the
        spots over those of the starting lens. Merit and requirements follow
        when the slider rests.
    *   The lens changes when you release the slider, as one undo step.
        ``Escape`` gives up the movement.
    *   Hold ``Shift`` to move ten times finer, use the arrow keys for small
        steps, or type a value.
    *   **Hold focus** moves the image surface with the paraxial focus.
        **Hold focal length** changes the radius of a surface you choose. The
        panel names every value that a hold changes.
    *   **Back to start** returns to the starting lens in one step.
        **Set as start** compares with the lens as it is now.

    Values that a pickup or solve controls are not offered.

*   **Optimization Panel**: Define variables, operands and the optimizer, then
    click **Run**. The Operands tab shows the merit value, the largest
    contributors and each operand's share of the merit; **Sort by %** orders
    the table by contribution, and Target and Weight can be edited in place.
    The monitor below the setup tables shows the current merit
    and the change from the start, a log-scale merit history, and each
    variable's start value, current value, change and trend. While a run is in
    progress, the System Viewer's **2D Layout** shows the live candidate over a
    dashed outline of the starting design, labelled *Live optimization preview
    · document unchanged*. It uses the viewer's own ray settings, shows only
    the optimizer's accepted steps, and moves smoothly from one step to the
    next. Clear **Live layout** to turn this off, and set how often it
    refreshes with **Refresh**. Editing the lens during a run pauses the
    preview.

    When a run converges, its result is applied and the result bar offers
    **Undo**. When it stops without converging, or the lens changed while it
    ran, the candidate is kept and the bar offers **Apply** or **Discard**.
    Nothing opens in a separate window.

*   **Python Terminal** (View > Python Terminal): An embedded IPython terminal for advanced users who want to interact with the optical system programmatically using Optiland's Python API.

Command Palette (Ctrl+K)
~~~~~~~~~~~~~~~~~~~~~~~~

Optiland features a VS Code-style **Command Palette** that provides quick access to various tools, analyses, and layout actions.

*   **Keyboard Shortcut**: Press ``Ctrl+K`` to open the palette.
*   **Functionality**: Type to search for specific commands (e.g., "Open", "Spot Diagram", "Theme"). Use the arrow keys to navigate and ``Enter`` to execute the selected command.

.. note::

   Panels can be rearranged to suit your workflow. Use **View > Workspace** to
   choose **Arrange Two Panes** (two columns with tabs), **Arrange Four Panes**
   (a two-by-two arrangement), or **Equalize Split Panes**. Equalization balances
   visible splits within their size limits and keeps the current arrangement.
   The presets and **Reset Window Layout** also recover the script editor and
   console, preserving their contents and existing analysis results.

   The Workspace menu lets you save to either of two workspaces, rename them,
   and restore them later. A workspace includes floating/hidden panels, tab
   groups and the script editor/console arrangement. The toolbar's numbered
   buttons restore these same workspaces. Its save button alternates between
   them; hover over it to see which workspace it will replace. Workspace
   arrangement, save and restore commands are also available through ``Ctrl+K``.

   Drag a panel's title to detach or reposition it. A small movement remains a
   click; continue dragging to a window side or another panel to preview a
   docked split or tab group, then release to place it. Double-click the title,
   or use its Float panel / Dock panel button, to change floating state.
   The Close panel button hides the panel; reopen it from the View menu.
   When a floating panel is docked with its Dock panel button, its tab is selected.
   The Script Editor and Console use the same controls inside Scripts Terminal.
   Drag the separator between docked panels to resize them, or an edge or
   corner of a floating panel. Content minimum sizes limit how far a panel
   can shrink. Docking uses sides, splits and tabs; it does not align panels
   to a pixel grid.

   Drag the main window's title background to move it. Drag an outer edge or
   corner to resize it, including where panel content reaches the window edge.
   Window controls and menu items retain their usual behavior. Supported
   platforms use the system's window moving, resizing and snapping behavior.
   The fallback snaps to a screen's left/right half or maximizes at its top
   edge on release; ``Escape`` cancels an active fallback move or resize.

   The main window also retains its keyboard commands: ``Ctrl+Left`` and
   ``Ctrl+Right`` place it on the corresponding half of its current screen,
   subject to size constraints. ``Ctrl+Up`` maximizes it. ``Ctrl+Down`` restores
   a maximized window and otherwise minimizes it. Focused widgets receive these
   keys first; an unhandled key can reach the main window. These commands move
   the main window rather than rearranging its docked panels. Screen placement
   depends on support from the platform's window manager.

Resizing analysis plots
-----------------------

Complex analysis plots can show a temporary scaled view while resizing,
then redraw sharply at the new size. Plot navigation and image saving use
the current figure. Resizing preserves results and zoom without running
the analysis again.


Notifications
-------------

Notifications appear at the bottom-right of the main window. Click the
notification card or its close button to dismiss it. You can also use ``Tab``
to focus the close button, labeled "Dismiss notification", and press ``Space``.

Error notifications stay visible until dismissed or replaced by newer
notifications when the three-card stack is full. Information, success, and
warning notifications disappear automatically after seven seconds.

Settings, Light Theme, and Dark Theme
-------------------------------------

Open **Settings** from the bottom of the navigation rail to configure
**Appearance** (Theme, Density, Interface zoom, Reduce motion), **Layout**,
**Viewer**, **Compute**, and **Feedback** preferences. Most changes take
effect immediately; options that require a restart show an **Applies after
restart** note.

.. image:: _static/gui_settings.png
   :alt: Optiland Settings Dialog
   :align: center
   :width: 600px

The examples above show the default dark theme. You can switch between dark,
light, or system-following themes in **Settings > Appearance** or under the
**View > Theme** menu:

.. image:: _static/gui_switch_theme.png
   :alt: Optiland GUI in Light Theme
   :align: center
   :width: 600px

Getting Started: Basic Actions
------------------------------

Let's try a few basic operations.

1. Opening an Existing Lens File
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Optiland supports loading and saving its native JSON format (`.json`). Several samples files are included with the installation and can be found in the optiland/docs/samples directory. For this quickstart, we will load the Cooke Triplet lens system:

*   Go to the menu: **File > Open > Cooke_triplet.json**.
*   The Cooke Triplet lens system will load, and you should see its data in the Lens Editor and a 2D/3D representation in the Viewer Panel.

.. note::

   You can also load Optiland files that were saved using the Optiland Python API.

2. Viewing a Raytrace
~~~~~~~~~~~~~~~~~~~~~

With the Cooke Triplet loaded:

*   In the **Viewer Panel**, ensure the **2D View** tab is selected.
*   Experiment with the Matplotlib toolbar controls, such as zooming and panning.
*   Switch to the **3D View** tab in the Viewer Panel to see the lens and rays in 3D. You can rotate, pan, and zoom this view.

Open **Viewer Settings** with the gear button in **2D Layout** to choose the
ray count, distribution, and **Color by** mode (**Field** or **Wavelength**).
**Num Rays is the total number of rays per field, including the chief ray**, at
the primary wavelength. A count of **1** displays only the chief for each field.

The **chief ray** follows the center of the beam through the entrance pupil,
using the design's configured ray aiming. It can leave the source at an angle
in an off-axis or decentered system; it is not necessarily a zero-angle ray.

The available distributions use these counts:

*   **line_x / line_y**: odd totals, **1, 3, 5, ...**, with equal pairs around
    the chief. An even value rounds up to the next supported total.
*   **hexapolar**: complete bundles of **1, 7, 19, 37, 61 or 91 rays**. This GUI
    count means **rays, not rings**: for example, **7 rays = the chief plus six
    surrounding rays**. The arrows step between complete bundles; an intermediate
    value rounds up to the next bundle, so entering 8 gives 19.
*   **random**: the chief plus the remaining randomly sampled rays, all included
    in the displayed total.

The control shows the normalized count when you finish editing, within its
displayed limits. Click **Apply** to use count or distribution changes. Each
field receives its own bundle, and blocked rays can stop before reaching the
image.

The chief is always drawn. **Highlight chief ray**, off by default, draws each chief in the text color with a slightly
thicker stroke above the other 2D rays, distinct from surface selection and hover
in both themes. Unchecking it restores ordinary ray styling. It takes
effect immediately, without recalculating the layout, changing the count or moving
the view. Highlighting does not extend a blocked ray.

**Settings > Viewer** holds the starting values of the ray count, distribution,
color mode and the chief ray highlight. A change there updates the layout at once.

In **3D Layout**, the chief uses ordinary ray styling and normal depth/occlusion.
The 2D highlight does not place it in front of 3D geometry. These GUI
count conventions do not change scientific analyses or the public Python
pupil-distribution APIs.

3. Changing a Surface Parameter
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Let's modify a surface and see the update:

*   In the **Lens Editor Panel**, find the row for **Surface 1** (first surface after object).
*   Double-click on the cell containing its **Radius** value.
*   Change the value (e.g., from 22.0136 to 30.0) and press **Enter**.
*   Observe how the 2D and 3D views in the **Viewer Panel** update to reflect this change. The lens is now defocused.

4. Running an Analysis
~~~~~~~~~~~~~~~~~~~~~~

*   Switch to the **Analysis** workspace in the navigation rail and select **RMS Spot Size vs Field** from the **Analysis Type** dropdown.
*   The analysis runs automatically for valid systems, or you can click the **Run** button in the toolbar to re-execute it.
*   The results will be displayed in the Analysis Panel, showing a plot of RMS spot size against field coordinate. If you edit the lens afterward, click the **Out of date · Rerun** chip to refresh.

Lens Configurations
-------------------

A configuration is one state of the same lens: a zoom position, a scan angle or a
conjugate. Open the **Configurations** workspace from the navigation rail. The
editor, the views and the analyses always show one configuration, the open one.
Its name stands in the strip above the viewer and in the headers of the panels
that show results.

Making configurations
~~~~~~~~~~~~~~~~~~~~~

*   **Add configuration** copies the open configuration. Then use **Add
    parameter** to choose the values that may differ, such as one thickness.
*   **Set up zoom…** asks for the number of positions and the gaps that move. It
    makes those gaps differ and free in every position, and adds one focal length
    operand if the lens has none, listed as **Back focal length** (the operand
    ``f2``). Set its target in each position. The whole setup is one undo step.

Editing the table
~~~~~~~~~~~~~~~~~

The table has one column per configuration and three groups of rows: parameters,
operand targets and results.

*   Click a column header to open that configuration, or press **Ctrl+PgDown**
    and **Ctrl+PgUp**. Double-click a header to rename it.
*   Right-click a header for its weight, whether optimization includes it, its
    position, **Duplicate** and **Delete**.
*   Click the marker of a value to free or fix it. Right-click a cell for its
    bounds, and a row label to copy one value to all configurations or to make
    the value the same everywhere again.
*   The operand targets are the operands of the **Optimization** workspace, with
    a target per configuration. Type a target in a cell, or add an operand with
    **Add operand…** in the title of that group. Right-click a cell to change its
    weight or switch it off there.
*   Copy and paste work on tab-separated cells. A paste that has one value the
    table cannot take changes nothing.

In the Lens Editor, the Surface Inspector and Live Tune, a small violet mark shows
a value that differs per configuration. An edit there changes the open
configuration only. Their context menus have **Vary per configuration** and
**Same in all configurations**.

Seeing all configurations
~~~~~~~~~~~~~~~~~~~~~~~~~

**All**, the last entry of the strip above the viewer, draws the 2D layouts
stacked with one z scale. It does not change the open configuration.

*   Choose **Align at** in the viewer settings to line up the first surface or
    the image.
*   Click a layout to open that configuration.
*   Dotted lines join neighbouring layouts at the gaps that differ.
*   With more than six configurations, the open one and its nearest neighbours
    are shown.

There is no stacked 3D view.

Optimizing and saving
~~~~~~~~~~~~~~~~~~~~~

An optimization run covers all configurations that are included. In the
**Optimization** workspace, **Optimize** can limit it to the open one, and
**Move** can keep shared values as they are. Configurations are saved in the lens
file. Exports to other formats contain the open configuration only.

Not supported: a temperature or pressure per configuration, operands that compare
configurations, tolerancing over configurations, import or export of
configurations from other programs, and glass variables while the lens has more
than one configuration. A value set by a pickup or a solve cannot differ.

Explore Further
---------------

This quickstart covered only the very basics. The Optiland GUI has many more features for detailed optical design and analysis. We encourage you to explore the menus, right-click options in different panels, and consult the other sections of the Optiland documentation for more in-depth information on specific functionalities.

.. note::

   For the latest and greatest features, the Optiland Python API generally must be used. The GUI does not currently expose all features available in Optiland.
