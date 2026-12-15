"""Workspaces, compact navigation and canvas-fitting plots keep the GUI tidy."""

from __future__ import annotations

import pytest
from matplotlib.figure import Figure
from PySide6.QtCore import Qt

from optiland_gui.panel_manager import (
    DEFAULT_WORKSPACES,
    Split,
    Tabs,
    WorkspaceSpec,
    default_window_size,
)
from optiland_gui.services.analysis_plots import (
    capture_analysis_plot,
    draw_analysis_plot,
)
from optiland_gui.system_properties_panel import (
    FIELD_MAX_WIDTH,
    NAV_WIDTH,
    SystemPropertiesPanel,
)
from optiland_gui.widgets.sidebar import SidebarWidget
from tests.gui import test_workspace_layouts

# Reuse the layout tests' window fixture.
workspace = test_workspace_layouts.workspace


def visible_docks(window):
    return {
        dock.objectName()
        for dock in window.panel_manager.all_docks
        if not dock.isHidden()
    }


@pytest.mark.parametrize("name", sorted(DEFAULT_WORKSPACES))
def test_workspace_shows_its_docks_and_parks_the_rest(qapp, workspace, name):
    manager = workspace.panel_manager
    manager.activate_workspace(name)
    qapp.processEvents()
    spec = manager.workspaces[name]
    docks = manager.dock_registry()
    # The test host provides only some docks; the layout ignores the others.
    layout = manager._layout_of(spec, docks)
    wanted = {docks[key].objectName() for key in manager._keys(layout)}
    assert visible_docks(workspace) == wanted | {manager.sidebar.objectName()}
    assert not any(dock.isFloating() for dock in manager.all_docks)
    assert manager.current_workspace == name
    assert docks[spec.focus].visibleRegion() is not None


def test_workspace_proportions_follow_window_size(qapp, workspace):
    manager = workspace.panel_manager
    manager.activate_workspace("analysis")
    workspace.resize(1700, 950)
    qapp.processEvents()
    manager.apply_workspace_sizes()
    qapp.processEvents()
    analysis, viewer = manager.analysis_dock, manager.viewer_dock
    assert analysis.width() > viewer.width() * 1.5
    assert viewer.width() > 250


def test_unknown_workspace_is_rejected_and_custom_one_registers(qapp, workspace):
    manager = workspace.panel_manager
    with pytest.raises(ValueError, match="Unknown workspace"):
        manager.activate_workspace("nope")
    manager.register_dock("dash", manager.viewer_dock)
    manager.register_workspace(
        "dash",
        WorkspaceSpec("Dash", Split("h", ((1, "dash"), (1, Tabs(("lens",))))), "dash"),
    )
    manager.on_sidebar_menu_selected("dash")
    assert manager.current_workspace == "dash"
    assert manager.all_docks.count(manager.viewer_dock) == 1


def test_sidebar_workspace_buttons_select_without_signalling(qapp):
    sidebar = SidebarWidget()
    seen = []
    sidebar.menuSelected.connect(seen.append)
    sidebar.select("analysis")
    assert seen == []
    assert sidebar._button_group.checkedButton().objectName() == "sidebar-btn-analysis"
    sidebar._wip_buttons.append("materials")  # no workspace is WIP today
    sidebar.select("materials")  # coming soon: never becomes current
    assert sidebar._button_group.checkedButton().objectName() == "sidebar-btn-analysis"


def test_coming_soon_buttons_are_subdued_with_a_tooltip(qapp):
    sidebar = SidebarWidget()
    for item in sidebar._buttons_list:
        wip = item["name"] in sidebar._wip_buttons
        assert bool(item["widget"].property("wip")) == wip
        assert (item["widget"].toolTip() == "Coming soon") == wip
    assert "dash" not in sidebar._wip_buttons  # the Dash workspace is live
    assert "tolerancing" not in sidebar._wip_buttons
    assert "materials" not in sidebar._wip_buttons  # the Materials workspace is live
    materials = sidebar.findChild(
        type(sidebar._buttons_list[0]["widget"]), "sidebar-btn-materials"
    )
    assert not materials.property("wip") and materials.toolTip() == ""
    sidebar._wip_buttons.append("materials")
    sidebar.refresh_wip_state()
    assert materials.property("wip") and materials.toolTip() == "Coming soon"


def test_default_window_size_scales_with_screen():
    assert default_window_size(1920, 1080) == (1689, 950)
    assert default_window_size(800, 600) == (1100, 700)


def test_system_properties_navigation_is_compact(qapp, highlighting_connector):
    panel = SystemPropertiesPanel(highlighting_connector)
    for size in ((500, 300), (1100, 700)):
        panel.resize(*size)
        panel.show()
        qapp.processEvents()
        assert panel.navTree.width() == NAV_WIDTH
        assert panel.stackedWidget.width() > size[0] - NAV_WIDTH - 40
    assert panel.apertureEditor.cmbApertureType.maximumWidth() == FIELD_MAX_WIDTH
    form = panel.apertureEditor.layout()
    assert form.labelAlignment() & Qt.AlignmentFlag.AlignRight
    panel.close()


def single_axes_payload():
    figure = Figure(figsize=(7, 5.5))
    ax = figure.add_axes((0.12, 0.14, 0.5, 0.8))
    ax.plot([0, 1], [0, 1], label="a")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    return capture_analysis_plot(figure)


def test_lone_axes_keeps_margins_in_inches_while_filling_the_canvas():
    payload = single_axes_payload()
    restored = Figure(figsize=(7, 5.5))
    draw_analysis_plot(restored, payload)
    x0, y0, w, h = payload["axes"][0]["position"]
    assert restored.axes[0].get_position().bounds == pytest.approx((x0, y0, w, h))
    restored.set_size_inches(14, 11)
    restored._optiland_fit()
    big = restored.axes[0].get_position()
    # Margins stay the same size in inches, so the plot area grows.
    assert big.x0 * 14 == pytest.approx(x0 * 7)
    assert (1 - big.x1) * 14 == pytest.approx((1 - x0 - w) * 7)
    assert big.width * 14 > w * 7 * 1.5
    restored.set_size_inches(2, 1.5)
    restored._optiland_fit()
    small = restored.axes[0].get_position()
    assert small.width > 0 and small.height > 0


def test_gridded_and_multi_axes_plots_have_no_margin_hook():
    figure = Figure()
    grid = figure.add_gridspec(1, 2)
    for i in range(2):
        figure.add_subplot(grid[i])
    restored = Figure()
    draw_analysis_plot(restored, capture_analysis_plot(figure))
    assert not hasattr(restored, "_optiland_fit")


def test_new_plot_canvas_starts_at_the_plot_area_size(qapp, highlighting_connector):
    from optiland_gui.analysis_panel import AnalysisPanel

    panel = AnalysisPanel(highlighting_connector)
    panel.resize(900, 700)
    panel.show()
    qapp.processEvents()
    size = panel.plot_container_widget.size()
    fig_w, fig_h = panel._initial_figsize({"figsize": (7, 5)})
    assert (fig_w * 100, fig_h * 100) == pytest.approx((size.width(), size.height()))
    panel.plot_container_widget.setFixedSize(10, 10)
    assert panel._initial_figsize({"figsize": (7, 5)}) == (7, 5)
    panel.close()


def test_strip_rewraps_only_when_it_removes_scrolling(qapp):
    from optiland_gui.widgets.analysis_canvas_viewport import AnalysisCanvasViewport
    from optiland_gui.widgets.retained_analysis_canvas import RetainedAnalysisCanvas

    figure = Figure(dpi=100)
    grid = figure.add_gridspec(1, 4)
    for i in range(4):
        ax = figure.add_subplot(grid[i])
        ax.set_title("t")
        ax.set_aspect("equal")
    canvas = RetainedAnalysisCanvas(figure)
    view = AnalysisCanvasViewport(canvas, 1, 4)
    cell_w, cell_h = view._cell
    # Wide enough: keep one row.  Tall and narrow: wrap.  Too small: keep as is.
    assert view.best_shape(4 * cell_w + 1, cell_h + 200) == (1, 4)
    assert view.best_shape(2 * cell_w + 1, 2 * cell_h + 200) == (2, 2)
    assert view.best_shape(10, 10) == (1, 4)
    view.deleteLater()


@pytest.mark.parametrize("theme", ["dark", "light"])
def test_theme_stylesheets_have_balanced_braces(theme):
    """An unclosed rule makes Qt discard the whole style sheet."""
    from pathlib import Path

    import optiland_gui

    path = Path(optiland_gui.__file__).parent / "resources" / "styles"
    text = (path / f"{theme}_theme.qss").read_text(encoding="utf-8")
    assert text.count("{") == text.count("}")
