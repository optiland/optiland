"""Heat, trial inspection, inverse limits and report, with the real worker."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QObject, QSettings, Signal
from PySide6.QtWidgets import QDialog, QDockWidget, QMainWindow

from optiland_gui import viewer_panel as viewer_module
from optiland_gui.lens_editor import LensEditor
from optiland_gui.optiland_connector import OptilandConnector
from optiland_gui.panel_manager import PanelManager
from optiland_gui.services import tolerancing_report as report
from optiland_gui.services.tolerancing_heat import (
    ToleranceHeat,
    column_attribute,
    target_surfaces,
)
from optiland_gui.services.tolerancing_model import ToleranceRow, ToleranceSetup
from optiland_gui.services.tolerancing_service import TolerancingService
from optiland_gui.surface_inspector import SurfaceInspector
from optiland_gui.surface_interaction import SurfaceInteractionState
from optiland_gui.tolerancing_extras import (
    TolerancingExtras,
    report_path,
    trial_banner,
)
from optiland_gui.tolerancing_panel import TolerancingPanel
from optiland_gui.tolerancing_results_panel import TolerancingResultsPanel
from optiland_gui.widgets import tolerance_table as table_view
from optiland_gui.widgets.python_terminal import PythonTerminalWidget
from optiland_gui.widgets.tolerance_dialogs import MergeDialog
from optiland_gui.widgets.tornado_chart import TornadoChart, TornadoItem
from tests.gui.test_calculation_jobs import wait_for
from tests.gui.tolerancing_fixtures import setup, singlet

#: The worker process takes about 15 s to start on a slow Windows machine.
SLOW = 120


def test_target_surfaces_and_columns():
    assert target_surfaces({"first": 1, "last": 3}) == [1, 2, 3]
    assert target_surfaces({"surface_number": 2, "axis": "x"}) == [2]
    assert column_attribute("fringes") == "COL_RADIUS"
    assert column_attribute("surface_tilt") == "COL_COMMENT"


def test_banner_names_the_trial_and_criterion():
    data = {"index": 137, "criteria": {"spot": 0.0231}, "stale": False}
    text = trial_banner(data, setup(), "spot")
    assert text.startswith("Inspecting trial #137 · RMS spot 23.1 µm")
    assert text.endswith("Esc to exit")
    side = {"index": None, "row_uid": "r1", "side": "plus", "criteria": {}}
    assert "radius at its plus limit" in trial_banner(side, setup(), None)


@pytest.fixture
def studio(qapp, tmp_path, monkeypatch):
    """Lens views, tolerancing docks and extras around a real connector."""
    monkeypatch.setattr(viewer_module, "VTK_AVAILABLE", False)
    connector = OptilandConnector()
    connector.load_optic_from_object(singlet())
    service = TolerancingService(connector)
    window = QMainWindow()
    window.connector = connector
    state = SurfaceInteractionState(window)
    settings = QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat)
    panels = SimpleNamespace(
        tolerancing_service=service,
        lens_editor=LensEditor(connector, interaction_state=state),
        surface_inspector=SurfaceInspector(connector),
        viewer_panel=viewer_module.ViewerPanel(connector),
        tolerancing_panel=TolerancingPanel(connector, service, settings=settings),
        tolerancing_results_panel=TolerancingResultsPanel(service),
    )
    for name, widget in (
        ("viewer_dock", panels.viewer_panel),
        ("tolerancing_dock", panels.tolerancing_panel),
        ("tolerancing_results_dock", panels.tolerancing_results_panel),
    ):
        dock = QDockWidget(name, window)
        dock.setWidget(widget)
        window.addDockWidget(dock.allowedAreas().LeftDockWidgetArea, dock)
        setattr(panels, name, dock)
    window.setCentralWidget(panels.lens_editor)
    window.resize(1400, 900)
    window.show()
    extras = TolerancingExtras(window, panels)

    def prepare(target) -> None:
        fixture = setup(trials=12)
        for name in ("rows", "criteria", "compensators", "mc"):
            setattr(target, name, getattr(fixture, name))

    service.edit_setup(prepare, "setup")
    yield SimpleNamespace(
        connector=connector,
        service=service,
        window=window,
        panels=panels,
        extras=extras,
    )
    window.close()
    for lane in (connector.tolerancing_lane, connector.calculation_jobs):
        lane.shutdown()
        wait_for(
            qapp, lambda lane=lane: getattr(lane, "jobs", lane)._process is None, SLOW
        )
    window.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def test_workflow_heat_inspect_inverse_and_report(qapp, studio, tmp_path, monkeypatch):
    service, panels, extras = studio.service, studio.panels, studio.extras
    editor, panel = panels.lens_editor, panels.tolerancing_panel
    viewer = extras.viewer
    failures = []
    service.failed.connect(failures.append)

    # Before a run: toleranced cells are marked, nothing is colored.
    heat = extras.heat.surface(1)
    assert heat.level is None and len(heat.entries) == 3
    row = editor.map_surface_index_to_ui_row(1)
    assert editor.cell_is_toleranced(heat, studio.connector.COL_RADIUS)
    assert editor.cell_is_toleranced(heat, studio.connector.COL_THICKNESS)
    assert editor.row_heat(editor.map_surface_index_to_ui_row(2)) is None

    service.run_sensitivity()
    wait_for(qapp, lambda: service.last_sensitivity is not None, SLOW)
    heat = editor.row_heat(row)
    assert heat.level == 1.0 and heat.percent == pytest.approx(100)
    assert not heat.stale and "Tolerances" in heat.tooltip()
    panels.surface_inspector.set_surface(1)
    assert "100% of RSS" in panels.surface_inspector.heat_label.text()
    assert not editor.grab().isNull()
    extras.heat_action.setChecked(False)
    assert editor.row_heat(row) is None
    assert not panels.tolerancing_results_panel.heat_button.isChecked()
    panels.tolerancing_results_panel.heat_button.setChecked(True)
    assert extras.heat_action.isChecked() and editor.row_heat(row) is not None

    service.run_monte_carlo()
    wait_for(
        qapp,
        lambda: service.state == "idle" and service.last_monte_carlo is not None,
        SLOW,
    )

    # Inspect a trial: the viewer shows it, the document stays as it was.
    before = studio.connector.get_optic().to_dict()
    service.reproduce(index=3)
    wait_for(qapp, lambda: viewer._preview_active, SLOW)
    assert viewer.inspecting and extras.escape.isEnabled()
    assert "trial #3" in viewer.preview_badge.text()
    assert studio.connector.get_optic().to_dict() == before
    # A GUI-only edit keeps the view; Esc leaves it.
    service.edit_setup(lambda s: s.display_units.update(length="um"), "unit")
    qapp.processEvents()
    assert viewer.inspecting
    extras.escape.activated.emit()
    assert not viewer.inspecting and not viewer._preview_active
    assert viewer.preview_badge.isHidden()

    # A tornado bar inspects the worse side of its tolerance.
    results = panels.tolerancing_results_panel
    results._bar_clicked("r1")
    results.inspect_tolerance()
    wait_for(qapp, lambda: viewer._preview_active, SLOW)
    assert "radius at its" in viewer.preview_badge.text()
    panels.tolerancing_dock.hide()
    panels.tolerancing_results_dock.hide()
    wait_for(qapp, lambda: not viewer.inspecting, 10)

    # Inverse limits arrive as a reviewed diff.
    dialogs = []

    def accept(dialog):
        dialogs.append(dialog)
        dialog.chkTakeAll.setChecked(True)
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(MergeDialog, "exec", accept)
    service.run_inverse()
    wait_for(qapp, lambda: bool(dialogs), SLOW)
    qapp.processEvents()
    limits = service.last_inverse.limits
    assert dialogs[0].source == "inverse"
    for item in service.setup.rows:
        if item.source != "inverse":
            continue
        assert item.minus == limits[item.uid]["minus"] < 0
        assert item.plus == limits[item.uid]["plus"] > 0
    assert any(item.source == "inverse" for item in service.setup.rows)

    # The setup changed, so earlier results and their colors are out of date.
    stale = editor.row_heat(row)
    assert stale.stale
    panel.refresh()
    index = panel.model.index(panel.model.row_of("r1"), table_view.COL_SENS)
    assert index.data(table_view.StaleRole) is True
    assert not panel.table.grab().isNull()

    html_path, pdf_path = tmp_path / "r.html", tmp_path / "r.pdf"
    for path in (html_path, pdf_path):
        extras.export_report(str(path))
        extras.report_thread.join(SLOW)
        qapp.processEvents()
    text = html_path.read_text(encoding="utf-8")
    seed = service.last_monte_carlo.seed
    for part in ("data:image/png;base64,", "Wilson", f"Seed {seed}", "out of date"):
        assert part in text
    assert pdf_path.read_bytes().startswith(b"%PDF")
    assert pdf_path.stat().st_size > 20_000  # the images made it in
    assert not failures


def test_report_of_an_empty_setup(qapp):
    class Service:
        setup = setup(trials=12)
        last_sensitivity = last_monte_carlo = None

    text = report.render_html(report.collect_report(Service(), "A <lens>"))
    assert "A &lt;lens&gt;" in text and "Sensitivity" not in text


def test_heat_of_a_failed_trial_is_the_hottest(qapp):
    class Data:
        def worst_changes(self, uid):
            return {"a": math.nan, "b": 1.0}

    class Service:
        setup = SimpleNamespace(
            rows=[
                ToleranceRow("a", "radius", {"surface_number": 1}, -1, 1),
                ToleranceRow("b", "tilt", {"surface_number": 2}, -1, 1),
            ]
        )
        last_sensitivity = Data()
        selected_criterion = "c"

        def is_result_stale(self, data):
            return False

    heat = ToleranceHeat(Service())
    assert heat.surface(1).level == 1.0 and heat.surface(1).percent is None
    assert heat.surface(2).percent == pytest.approx(100)


def test_drawing_filter_offers_yaml(qapp, studio, monkeypatch):
    from optiland_gui import tolerancing_panel as module

    seen = []
    monkeypatch.setattr(
        module.QFileDialog,
        "getOpenFileNames",
        lambda *args: (seen.append(args[3]), ([], ""))[1],
    )
    studio.panels.tolerancing_panel.import_drawings()
    assert "*.yaml" in seen[0] and "*.yml" in seen[0] and "*.json" in seen[0]


def test_terminal_reports_only_user_commands(qapp):
    terminal = PythonTerminalWidget()
    seen = []
    terminal.commandExecuted.connect(lambda: seen.append(True))
    shell = terminal.kernel_manager.kernel.shell
    shell.run_cell("x = 1", silent=True)
    assert not seen
    shell.run_cell("x = 2")
    assert seen
    terminal.shutdown_kernel()


def test_terminal_command_announces_only_a_changed_lens(qapp):
    class Connector(QObject):
        opticChanged = Signal()
        optic = singlet()

        def get_optic(self):
            return self.optic

    host = PanelManager.__new__(PanelManager)
    host.connector = Connector()
    changes = []
    host.connector.opticChanged.connect(lambda: changes.append(True))
    host._remember_optic()
    host._refresh_if_optic_changed()
    assert not changes
    host._remember_optic()
    host.connector.optic.updater.set_thickness(6.0, 1)
    host._refresh_if_optic_changed()
    assert len(changes) == 1


def test_budgets_only_matter_to_inverse_results():
    problem = setup()
    plain, full = problem.fingerprint(budgets=False), problem.fingerprint()
    problem.criteria[0].budget = 9.0
    assert problem.fingerprint(budgets=False) == plain
    assert problem.fingerprint() != full


def test_wrongly_typed_settings_keep_their_defaults():
    loaded = ToleranceSetup.from_dict(
        {"quick_focus": "false", "mc": {"trials": "9", "seed": 1.5, "workers": True}}
    )
    assert loaded.quick_focus is True
    assert (loaded.mc.trials, loaded.mc.seed, loaded.mc.workers) == (200, None, 1)
    assert len(loaded.load_warnings) == 4


def test_report_path_follows_the_chosen_format():
    assert report_path("a.html", "PDF (*.pdf)").endswith("a.pdf")
    assert report_path("a", "PDF (*.pdf)").endswith("a.pdf")
    assert report_path("a", "HTML report (*.html)").endswith("a.html")
    assert report_path("a.pdf", "HTML report (*.html)").endswith("a.pdf")


def test_element_share_is_split_over_its_surfaces(qapp):
    class Data:
        def worst_changes(self, uid):
            return {"e": 1.0, "r": 1.0}

    class Service:
        setup = SimpleNamespace(
            rows=[
                ToleranceRow("e", "element_tilt", {"first": 1, "last": 2}, -1, 1),
                ToleranceRow("r", "radius", {"surface_number": 3}, -1, 1),
            ]
        )
        last_sensitivity = Data()
        selected_criterion = "c"

        def is_result_stale(self, data):
            return False

    heat = ToleranceHeat(Service())
    assert sum(heat.surface(i).percent for i in (1, 2, 3)) == pytest.approx(100)


def test_tornado_scale_sits_above_the_rows(qapp):
    chart = TornadoChart()
    chart.set_items([TornadoItem("a", "A", -1.0, 1.0)])
    assert chart.row_at(5) == -1 and chart.row_at(25) == 0


def test_run_switches_tabs_and_edits_show_the_banner(qapp, studio, monkeypatch):
    service, panels = studio.service, studio.panels
    panel, results = panels.tolerancing_panel, panels.tolerancing_results_panel
    results.tabs.setCurrentIndex(2)
    service.run_sensitivity()
    assert results.tabs.currentIndex() == 0
    assert not panel.btnTable.isEnabled() and not panel.btnDrawing.isEnabled()
    panel.apply_table(None)  # refused before the table is read
    wait_for(qapp, lambda: service.state == "idle", SLOW)
    qapp.processEvents()
    assert panel.btnTable.isEnabled()
    assert results.stale_banner.isHidden()

    # A budget does not change sensitivity numbers.
    service.edit_setup(lambda s: setattr(s.criteria[0], "budget", 2.0), "budget")
    assert not service.is_result_stale(service.last_sensitivity)
    # The banner follows a lens edit even if another result was stale already.
    service._stale = True
    studio.connector.set_surface_data(1, studio.connector.COL_THICKNESS, "6")
    assert not results.stale_banner.isHidden()

    service.run_monte_carlo()
    assert results.tabs.currentIndex() == 1
    wait_for(qapp, lambda: service.state == "idle", SLOW)

    # Every way out of an inspection releases Esc; a failed one says why.
    extras, viewer = studio.extras, studio.extras.viewer
    extras.inspect({"optic": singlet().to_dict(), "index": 0, "criteria": {}})
    wait_for(qapp, lambda: viewer._preview_active, SLOW)
    viewer.end_inspection()
    assert not extras.escape.isEnabled()

    def refuse(optic):
        raise ValueError("nope")

    monkeypatch.setattr(viewer_module.OpticSnapshot, "capture", refuse)
    viewer.show_inspection(singlet(), "Trial")
    assert viewer._inspect_job is None and "nope" in viewer.preview_badge.text()
    viewer.end_inspection()
    monkeypatch.undo()
