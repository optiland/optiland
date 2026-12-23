"""Dash workspace: values, off-thread calculation, debounce and workspace wiring."""

from __future__ import annotations

import threading
import time

import pytest
from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtWidgets import QMenu

import optiland.backend as be
from optiland.analysis import SpotDiagram
from optiland.samples.objectives import CookeTriplet
from optiland_gui import dash_panel
from optiland_gui.dash_panel import DashPanel, nice_extent
from optiland_gui.optiland_connector import OptilandConnector
from optiland_gui.panel_manager import DEFAULT_WORKSPACES
from optiland_gui.services import dash_tasks
from optiland_gui.services.job_records import OpticSnapshot
from optiland_gui.services.optimization_service import OptimizationService
from tests.gui.test_calculation_jobs import wait_for
from tests.utils import assert_allclose

OPERAND = {
    "type": "rms_spot_size",
    "category": "Ray",
    "target": 0.0,
    "weight": 1.0,
    "input_data": {
        "Hx": 0,
        "Hy": 0,
        "num_rays": 3,
        "wavelength": "primary",
        "distribution": "hexapolar",
        "surface_number": 7,
    },
}


def run_dash(optic, operands=()):
    return dash_tasks.prepare_dash(
        OpticSnapshot.capture(optic),
        {
            "operands": list(operands),
            "operand_metadata": OptimizationService.OPERAND_METADATA,
        },
        lambda *args, **kwargs: None,
        threading.Event(),
    )


def test_first_order_matches_paraxial(set_test_backend):
    optic = CookeTriplet()
    result = run_dash(optic)
    assert result["errors"] == {}
    first = result["first_order"]
    paraxial = optic.paraxial
    assert_allclose(first["efl"], paraxial.f2())
    assert_allclose(first["fno"], paraxial.FNO())
    assert_allclose(first["epd"], paraxial.EPD())
    assert_allclose(first["epl"], paraxial.EPL())
    assert_allclose(first["xpd"], paraxial.XPD())
    assert_allclose(first["xpl"], paraxial.XPL())
    assert_allclose(first["ttl"], optic.total_track)
    assert_allclose(first["max_field"], optic.fields.max_field)
    chief_height, _ = paraxial.chief_ray()
    assert_allclose(first["image_height"], abs(chief_height[-1][0]))
    positions = be.to_numpy(optic.surfaces.positions).ravel()
    assert_allclose(first["bfl"], positions[-1] - positions[-2])
    # F/# = 1 / (2 NA) for an object at infinity in air.
    assert_allclose(first["na"], 1 / (2 * first["fno"]), rtol=1e-3)
    assert result["system"]["num_surfaces"] == optic.surfaces.num_surfaces
    assert len(result["system"]["wavelengths"]) == 3


def test_spot_mtf_and_merit_sections(set_test_backend):
    optic = CookeTriplet()
    result = run_dash(optic, [OPERAND])
    assert result["errors"] == {}
    spot = SpotDiagram(optic, wavelengths="primary", num_rings=5)
    expected = [float(row[0]) * 1000 for row in spot.rms_spot_radius()]
    assert_allclose([f["rms"] for f in result["spot"]["fields"]], expected)
    curves = result["mtf"]["curves"]
    assert len(curves) == optic.fields.num_fields
    assert curves[0]["tangential"].shape == curves[0]["freq"].shape
    assert curves[0]["tangential"][0] == pytest.approx(1.0, abs=1e-6)
    assert result["layout"]["primitives"]
    merit = result["merit"]
    assert merit["count"] == 1 and merit["top"][0]["share"] == pytest.approx(100.0)


def test_sections_fail_independently(monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(dash_tasks, "spot_summary", broken)
    result = run_dash(CookeTriplet())
    assert "RuntimeError: boom" in result["errors"]["spot"]
    assert result["spot"] is None
    assert result["first_order"]["efl"] > 0 and result["mtf"] is not None
    assert result["merit"] is None  # no operands, no merit card


def test_nice_extent():
    assert nice_extent(0.8) == 1
    assert nice_extent(3.2) == 5
    assert nice_extent(120) == 200
    assert nice_extent(0) == 1.0


@pytest.fixture
def dash(qapp):
    connector = OptilandConnector()
    connector.load_optic_from_object(CookeTriplet())
    panel = DashPanel(connector)
    panel.resize(1000, 700)
    yield panel
    panel.hide()
    panel.deleteLater()
    connector.calculation_jobs.shutdown()
    wait_for(qapp, lambda: connector.calculation_jobs._process is None)
    connector.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def test_computes_off_the_main_thread(qapp, dash, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("calculated on the Qt main thread")

    for name in ("first_order_summary", "spot_summary", "mtf_summary"):
        monkeypatch.setattr(dash_tasks, name, forbidden)
    dash.show()
    dash.refresh(immediate=True)
    # Submitting returns at once with a loading state; the worker does the rest.
    assert dash.state == "loading"
    wait_for(qapp, lambda: dash.state == "ready", timeout=60)
    assert dash.last_result["errors"] == {}
    optic = dash.connector.get_optic()
    assert dash.metrics.values["efl"].text() == f"{float(optic.paraxial.f2()):.3f} mm"
    assert dash.metrics.values["fno"].text() == f"{float(optic.paraxial.FNO()):.3f}"
    assert dash.layout_plot.data is not None
    assert not dash.cards["merit"].isVisible()


def test_calls_are_debounced_into_one_job(qapp, dash):
    dash.show()
    serial = dash.jobs._serial
    for _ in range(5):
        dash.refresh()
    assert dash.jobs._serial == serial
    wait_for(qapp, lambda: dash.state == "ready", timeout=60)
    assert dash.jobs._serial == serial + 1


def test_hidden_dash_submits_nothing(qapp, dash):
    serial = dash.jobs._serial
    dash.refresh()
    dash._submit()
    assert dash.jobs._serial == serial
    dash.show()
    wait_for(qapp, lambda: dash.state == "ready", timeout=60)
    assert dash.jobs._serial == serial + 1


def test_edit_refreshes_values_and_operands_show_merit(qapp, dash):
    dash.connector.add_optimization_operand(OPERAND)
    dash.show()
    wait_for(qapp, lambda: dash.state == "ready", timeout=60)
    assert dash.cards["merit"].isVisible()
    assert dash.merit_metrics.values["count"].text() == "1"
    before = dash.metrics.values["efl"].text()
    dash.connector.get_optic().updater.set_radius(80.0, 1)
    dash.connector.notify_change("optical")
    assert dash.state == "loading"
    wait_for(
        qapp,
        lambda: dash.state == "ready" and dash.metrics.values["efl"].text() != before,
        timeout=60,
    )


def test_failure_is_shown_on_every_card(qapp, dash, monkeypatch):
    def refuse(optic):
        raise ValueError("snapshot refused")

    monkeypatch.setattr(OpticSnapshot, "capture", staticmethod(refuse))
    dash.show()
    dash.refresh(immediate=True)
    assert dash.state == "error"
    assert "snapshot refused" in dash.cards["layout"].note.text()
    assert dash.status.text() == "Update failed"


def test_cards_reflow_with_width(qapp, dash):
    dash.show()
    flow = dash.flow
    assert flow.columns_for(1500) == 3
    assert flow.columns_for(700) == 2
    assert flow.columns_for(300) == 1
    dash.resize(1500, 700)
    qapp.processEvents()
    wide = {flow._grid.getItemPosition(i)[1] for i in range(flow._grid.count())}
    dash.resize(320, 700)
    qapp.processEvents()
    narrow = {flow._grid.getItemPosition(i)[1] for i in range(flow._grid.count())}
    assert len(wide) > 1 and narrow == {0}


def test_dash_workspace_is_registered_and_enabled():
    assert "dash" not in DEFAULT_WORKSPACES  # added by the panel manager
    from optiland_gui.widgets.sidebar import SidebarWidget

    assert "dash" not in SidebarWidget()._wip_buttons


def test_workspace_activation_shows_dash_alone(qapp):
    from optiland_gui.main_window import MainWindow

    window = MainWindow()
    try:
        window.show()
        manager = window.panel_manager
        assert "dash" in manager.workspaces
        manager.on_sidebar_menu_selected("dash")
        qapp.processEvents()
        assert manager.current_workspace == "dash"
        assert manager.dash_dock.isVisible()
        assert not manager.lens_editor_dock.isVisible()
        menus = {
            menu.title().replace("&", ""): menu for menu in window.findChildren(QMenu)
        }
        view, workspace = menus["View"], menus["Workspace"]
        assert "Dash" in [action.text() for action in workspace.actions()]
        assert "Toggle Surface Inspector" in [a.text() for a in view.actions()]
        manager.on_sidebar_menu_selected("design")
        qapp.processEvents()
        assert not manager.dash_dock.isVisible()
        assert dash_panel.TARGET == "dash"
    finally:
        window.panel_manager.python_terminal.shutdown_kernel()
        window.connector.calculation_jobs.shutdown()
        deadline = time.monotonic() + 10
        while (
            time.monotonic() < deadline and window.connector.calculation_jobs._process
        ):
            qapp.processEvents()
        window._calculation_shutdown_complete = True
        window.close()
        window.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
