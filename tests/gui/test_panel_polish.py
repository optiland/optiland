"""Panel polish: button hierarchy, Fit view pill, analysis empty state, themed lists."""

from __future__ import annotations

import pytest
from matplotlib.backend_bases import MouseButton, MouseEvent
from PySide6.QtCore import QCoreApplication, QEvent, QSettings
from PySide6.QtWidgets import QAbstractButton, QWidget

from optiland.samples.objectives import CookeTriplet
from optiland_gui.analysis_panel import AnalysisPanel
from optiland_gui.optiland_connector import OptilandConnector
from optiland_gui.services.materials_service import MaterialsService
from optiland_gui.theme import render_mode_qss
from optiland_gui.theme import tokens as design_tokens
from optiland_gui.theme.engine import parse_color
from optiland_gui.utils.variants import VARIANTS, set_variant
from optiland_gui.widgets.finder_section import FinderSection, MakeRealBox
from optiland_gui.widgets.glass_card import GlassCard
from tests.gui.analysis_job_fakes import connector_for
from tests.gui.test_calculation_jobs import wait_for

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


def primaries(widget: QWidget) -> list[QAbstractButton]:
    """Return the buttons of *widget* (and itself) styled as primary."""
    found = widget.findChildren(QAbstractButton)
    if isinstance(widget, QAbstractButton):
        found.append(widget)
    return [b for b in found if b.property("variant") == "primary"]


# --------------------------------------------------------------------------
# variant helper
# --------------------------------------------------------------------------


def test_set_variant_validates_and_repolishes(qapp):
    from PySide6.QtWidgets import QPushButton

    button = QPushButton("x")
    set_variant(button, "primary")
    assert button.property("variant") == "primary"
    with pytest.raises(ValueError):
        set_variant(button, "loud")
    assert set(VARIANTS) == {"primary", "secondary", "ghost", "danger"}


# --------------------------------------------------------------------------
# one primary per panel
# --------------------------------------------------------------------------


@pytest.fixture
def materials_service(qapp):
    connector = OptilandConnector()
    connector.load_optic_from_object(CookeTriplet())
    service = MaterialsService(connector)
    yield service
    service.shutdown()
    connector.calculation_jobs.shutdown()
    connector.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def test_materials_hierarchy(qapp, materials_service):
    card = GlassCard(materials_service)
    finder = FinderSection(materials_service)
    make_real = MakeRealBox(materials_service)
    assert card.apply_button.property("variant") == "primary"
    assert card.partners_button.property("variant") == "secondary"
    assert finder.run_button.property("variant") == "secondary"
    assert finder.apply_button.property("variant") == "primary"
    assert len(primaries(card)) == 1
    assert len(primaries(finder)) == 1
    assert primaries(make_real) == []


def test_analysis_panel_leaves_the_primary_to_the_context_bar(qapp, minimal_optic):
    connector = connector_for(minimal_optic)
    panel = AnalysisPanel(connector)
    try:
        assert primaries(panel) == []
        assert panel.btnStop.property("variant") == "ghost"
        panel.runner.busy_changed.emit(True)
    finally:
        panel.close()
        panel.deleteLater()


def test_analysis_stop_is_danger_only_while_busy(qapp, minimal_optic, monkeypatch):
    connector = connector_for(minimal_optic)
    panel = AnalysisPanel(connector)
    try:
        monkeypatch.setattr(type(panel.runner), "busy", True, raising=False)
        panel._update_analysis_controls()
        assert panel.btnStop.property("variant") == "danger"
        monkeypatch.setattr(type(panel.runner), "busy", False, raising=False)
        panel._update_analysis_controls()
        assert panel.btnStop.property("variant") == "ghost"
    finally:
        panel.close()
        panel.deleteLater()


def test_tolerancing_hierarchy(qapp, tmp_path):
    from PySide6.QtCore import QObject, Signal

    import optiland_gui.tolerancing_panel as module
    from tests.gui.tolerancing_service_stub import TolerancingService

    class Connector(QObject):
        opticChanged = Signal()
        opticLoaded = Signal()
        surfaceCountChanged = Signal()

        def __init__(self):
            super().__init__()
            self.optic = CookeTriplet()

        def get_optic(self):
            return self.optic

    connector = Connector()
    settings = QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat)
    panel = module.TolerancingPanel(
        connector, TolerancingService(connector), settings=settings
    )
    try:
        assert primaries(panel) == []
        assert panel.btnTable.property("variant") == "secondary"
        assert panel.btnDrawing.property("variant") == "secondary"
        assert panel.btnStop.property("variant") == "secondary"
        panel.run_tab._refresh_buttons(0, [])
        panel.service.state = "running"
        panel.run_tab._refresh_buttons(0, [])
        assert panel.btnStop.property("variant") == "danger"
    finally:
        panel.deleteLater()


def test_optimization_panel_has_no_primary_of_its_own(qapp, minimal_optic):
    from optiland_gui.optimization_panel import OptimizationPanel

    connector = OptilandConnector()
    connector._optic = minimal_optic
    connector.opticLoaded.emit()
    panel = OptimizationPanel(connector)
    try:
        assert primaries(panel) == []
        assert panel.btnStopOperandRefresh.property("variant") == "danger"
    finally:
        panel.close()
        connector.calculation_jobs.shutdown()


def test_design_pages_have_at_most_one_primary_each(qapp, minimal_optic):
    from optiland_gui.system_properties_panel import (
        PropertyEditorBase,
        SystemPropertiesPanel,
    )

    connector = OptilandConnector()
    connector.load_optic_from_object(minimal_optic)
    panel = SystemPropertiesPanel(connector)
    try:
        editors = panel.findChildren(PropertyEditorBase)
        assert len(editors) >= 4
        for editor in editors:
            assert len(primaries(editor)) <= 1, type(editor).__name__
    finally:
        panel.deleteLater()
        connector.calculation_jobs.shutdown()


def test_dash_and_viewer_have_no_primary(qapp, monkeypatch):
    import optiland_gui.viewer_panel as viewer_module
    from optiland_gui.dash_panel import DashPanel

    monkeypatch.setattr(viewer_module, "VTK_AVAILABLE", False)
    connector = OptilandConnector()
    connector.load_optic_from_object(CookeTriplet())
    dash = DashPanel(connector)
    viewer = viewer_module.ViewerPanel(connector)
    try:
        assert primaries(dash) == []
        assert primaries(viewer) == []
    finally:
        viewer.deleteLater()
        dash.deleteLater()
        connector.calculation_jobs.shutdown()
        wait_for(qapp, lambda: connector.calculation_jobs._process is None)


# --------------------------------------------------------------------------
# Fit view pill
# --------------------------------------------------------------------------


@pytest.fixture
def viewer(qapp):
    from optiland_gui.viewer_panel import MatplotlibViewer

    connector = OptilandConnector()
    widget = MatplotlibViewer(connector)
    widget.resize(700, 500)
    widget.show()
    qapp.processEvents()
    yield widget
    widget.close()
    widget.deleteLater()
    connector.calculation_jobs.shutdown()
    wait_for(qapp, lambda: connector.calculation_jobs._process is None)
    connector.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def zoom_by_hand(viewer):
    viewer.ax.set_xlim(0, 5)
    viewer.ax.set_ylim(-1, 1)


def test_no_preserve_zoom_checkbox_but_attribute_and_keyword_remain(qapp, viewer):
    from PySide6.QtWidgets import QCheckBox

    assert not [c for c in viewer.findChildren(QCheckBox) if "zoom" in c.text().lower()]
    assert viewer.preserve_zoom is False
    viewer.plot_optic(preserve_zoom=True)
    assert viewer.scene.preserve_next is True


def test_fit_view_pill_follows_manual_view_changes(qapp, viewer):
    pill = viewer.fit_view_pill
    assert pill.isHidden()
    zoom_by_hand(viewer)
    assert viewer._user_initiated_view_change
    assert not pill.isHidden()
    assert pill.text() == "Fit view"
    assert not pill.icon().isNull()
    # Top-right of the canvas.
    assert pill.x() + pill.width() <= viewer.canvas.width()
    assert pill.x() > viewer.canvas.width() // 2
    assert pill.y() < 20
    pill.click()
    assert not viewer._user_initiated_view_change
    assert pill.isHidden()


def test_toolbar_home_fits_and_hides_the_pill(qapp, viewer):
    zoom_by_hand(viewer)
    assert not viewer.fit_view_pill.isHidden()
    home = viewer.toolbar._actions["home"]
    home.trigger()
    assert viewer.fit_view_pill.isHidden()
    assert not viewer._user_initiated_view_change


def test_double_click_on_canvas_fits_and_hides_the_pill(qapp, viewer):
    zoom_by_hand(viewer)
    assert not viewer.fit_view_pill.isHidden()
    event = MouseEvent(
        "button_press_event",
        viewer.canvas,
        100,
        100,
        button=MouseButton.LEFT,
        dblclick=True,
    )
    viewer.canvas.callbacks.process("button_press_event", event)
    assert viewer.fit_view_pill.isHidden()
    assert not viewer._user_initiated_view_change


def test_single_click_does_not_fit(qapp, viewer):
    zoom_by_hand(viewer)
    event = MouseEvent("button_press_event", viewer.canvas, 100, 100, button=1)
    viewer.canvas.callbacks.process("button_press_event", event)
    assert not viewer.fit_view_pill.isHidden()


# --------------------------------------------------------------------------
# Analysis empty state (F9)
# --------------------------------------------------------------------------


def test_analysis_empty_state_names_the_selected_analysis(qapp, minimal_optic):
    connector = connector_for(minimal_optic)
    panel = AnalysisPanel(connector)
    try:
        name = "Spot Diagram"
        panel.analysisTypeCombo.setCurrentText(name)
        qapp.processEvents()
        assert panel.plotTitleLabel.text() == name
        assert panel.emptyStateLabel.text() == f"Run {name} to see results"
        assert panel.emptyRunButton.text() == f"Run {name}"
        assert "No Analysis Selected" not in panel.plotTitleLabel.text()
        assert "Selected" not in panel.dataInfoLabel.text()
        other = "Ray Fan"
        panel.analysisTypeCombo.setCurrentText(other)
        assert panel.plotTitleLabel.text() == other
        assert panel.emptyStateLabel.text() == f"Run {other} to see results"
    finally:
        panel.close()
        panel.deleteLater()


def test_analysis_empty_state_run_button_runs(qapp, minimal_optic):
    connector = connector_for(minimal_optic)
    panel = AnalysisPanel(connector)
    try:
        clicks = []
        panel.btnRun.clicked.connect(lambda: clicks.append(1))
        panel.emptyRunButton.click()
        assert clicks == [1]
        assert primaries(panel) == []
    finally:
        panel.close()
        panel.deleteLater()


# --------------------------------------------------------------------------
# Finder list follows the theme (F10)
# --------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["dark", "light"])
def test_finder_lists_are_not_white_in_dark(qapp, materials_service, mode):
    previous = qapp.styleSheet()
    qapp.setStyleSheet(render_mode_qss(mode))
    section = FinderSection(materials_service)
    make_real = MakeRealBox(materials_service)
    try:
        for host, listing in ((section, section.elements), (make_real, make_real.list)):
            host.resize(320, 500)
            host.show()
            qapp.processEvents()
            image = listing.viewport().grab().toImage()
            corner = image.pixelColor(image.width() - 2, image.height() - 2)
            expected = parse_color(design_tokens.resolve_tokens(mode, "A")["surface-2"])
            assert corner.name() == expected.name()
            if mode == "dark":
                assert corner.lightness() < 100
    finally:
        section.close()
        make_real.close()
        qapp.setStyleSheet(previous)


# --------------------------------------------------------------------------
# matplotlib canvases never paint white in dark (F12)
# --------------------------------------------------------------------------


def test_every_gui_canvas_starts_with_the_dark_figure_background(
    qapp, monkeypatch, minimal_optic
):
    import optiland_gui.viewer_panel as viewer_module
    from optiland_gui.utils import plot_theme
    from optiland_gui.widgets.glass_map_fallback import GlassMapFallback

    monkeypatch.setattr(viewer_module, "VTK_AVAILABLE", False)
    plot_theme.apply_plot_theme(True)
    expected = parse_color(
        design_tokens.resolve_tokens("dark", "A")["plot-fig-bg"]
    ).name()
    connector = OptilandConnector()
    connector.load_optic_from_object(minimal_optic)
    viewer = viewer_module.ViewerPanel(connector)
    analysis = AnalysisPanel(connector_for(minimal_optic))
    try:
        figures = [
            viewer.viewer2D.figure,
            viewer.sagViewer.figure,
        ]
        analysis._execute_analysis(
            analysis._analysis_class_map["Ray Fan"], "Ray Fan", {"num_points": 8}, {}
        )
        analysis.switch_plot_page(0)
        if analysis.active_mpl_canvas_widget is not None:
            figures.append(analysis.active_mpl_canvas_widget.figure)
        try:
            figures.append(GlassMapFallback().figure)
        except TypeError:
            pass
        assert len(figures) >= 3
        for figure in figures:
            assert (
                parse_color(
                    "#%02x%02x%02x"
                    % tuple(round(c * 255) for c in figure.get_facecolor()[:3])
                ).name()
                == expected
            )
    finally:
        analysis.close()
        analysis.deleteLater()
        viewer.deleteLater()
        connector.calculation_jobs.shutdown()
