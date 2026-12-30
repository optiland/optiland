"""Setup dock of the Tolerancing workspace, driven against a service stub."""

from __future__ import annotations

import sys

import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QObject, QSettings, Qt, Signal
from PySide6.QtWidgets import QDialog

from optiland.samples.objectives import CookeTriplet
from optiland_gui import tolerancing_panel as module
from optiland_gui.services.tolerancing_model import (
    Criterion,
    ToleranceRow,
    build_tolerancing,
)
from optiland_gui.widgets import tolerance_table as view
from optiland_gui.widgets.tolerance_dialogs import MergeDialog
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


@pytest.fixture
def panel(qapp, tmp_path):
    connector = Connector()
    service = TolerancingService(connector)
    settings = QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat)
    widget = module.TolerancingPanel(connector, service, settings=settings)
    widget.resize(900, 600)
    yield widget
    widget.deleteLater()


def add_rows(panel, qapp, *rows):
    panel.service.edit_setup(lambda s: s.rows.extend(rows), "add")
    qapp.processEvents()


def thickness(uid, number=1, limit=0.1, **kwargs):
    return ToleranceRow(
        uid, "thickness", {"surface_number": number}, -limit, limit, **kwargs
    )


def cell(panel, uid, column):
    return panel.model.index(panel.model.row_of(uid), column)


def test_rows_are_grouped_and_collapsible(qapp, panel):
    add_rows(panel, qapp, thickness("b", 2), thickness("a", 1))
    model = panel.model
    assert model.rowCount() == 4  # two headers, two rows
    assert model.is_group(0)
    assert "S1 · " in model.index(0, 0).data()
    assert "1 tolerance" in model.index(0, 0).data()
    model.toggle_group(0)
    assert model.rowCount() == 3
    panel.select_row("a")
    assert panel.table.selected_uids() == ["a"]
    panel.chkGrouped.setChecked(False)
    assert model.rowCount() == 2


def test_typing_a_limit_mirrors_until_unlocked(qapp, panel):
    add_rows(panel, qapp, thickness("a", source="table", source_name="T"))
    assert panel.model.setData(cell(panel, "a", view.COL_PLUS), "0.25")
    qapp.processEvents()
    row = panel.setup.rows[0]
    assert (row.minus, row.plus, row.edited) == (-0.25, 0.25, True)
    assert cell(panel, "a", view.COL_SOURCE).data() == "Table *"
    panel.toggle_link("a")
    qapp.processEvents()
    assert panel.model.setData(cell(panel, "a", view.COL_MINUS), "0")
    qapp.processEvents()
    assert (row.minus, row.plus) == (0, 0.25)
    panel.toggle_link("a")  # relock mirrors the upper limit
    assert (row.minus, row.plus) == (-0.25, 0.25)
    assert not panel.model.setData(cell(panel, "a", view.COL_PLUS), "abc")


def test_display_units_convert_both_ways(qapp, panel):
    add_rows(panel, qapp, thickness("a"))
    panel.set_display_unit("thickness", "um")
    qapp.processEvents()
    assert cell(panel, "a", view.COL_PLUS).data() == "+100"
    assert cell(panel, "a", view.COL_UNIT).data() == "µm"
    panel.model.setData(cell(panel, "a", view.COL_PLUS), "20")
    assert panel.setup.rows[0].plus == pytest.approx(0.02)
    assert panel.table.unit_menu().actions()


def test_invalid_rows_are_marked_and_excluded(qapp, panel):
    air = ToleranceRow("x", "index", {"surface_number": 2}, -1e-3, 1e-3)
    add_rows(panel, qapp, thickness("a"), air)
    index = cell(panel, "x", view.COL_TARGET)
    assert "air" in index.data(Qt.ItemDataRole.ToolTipRole)
    assert index.data(Qt.ItemDataRole.BackgroundRole) is not None
    assert "1 tolerance (1 invalid excluded)" in panel.lblSummary.text()


def test_bulk_edit_and_delete_are_single_steps(qapp, panel):
    add_rows(panel, qapp, thickness("a", 1), thickness("b", 3))
    panel.service.labels.clear()
    panel.apply_bulk(["a", "b"], {"plus": 0.5, "distribution": "uniform"})
    qapp.processEvents()
    assert [(r.minus, r.distribution) for r in panel.setup.rows] == [
        (-0.5, "uniform")
    ] * 2
    panel.table.select_uid("a")
    panel.delete_selected()
    assert [r.uid for r in panel.setup.rows] == ["b"]
    assert panel.service.labels == ["Edit tolerances", "Delete tolerances"]


def test_sensitivity_bar_paints_after_a_run(qapp, panel):
    add_rows(panel, qapp, thickness("a"))
    index = cell(panel, "a", view.COL_SENS)
    assert index.data(view.ShareRole) is None
    panel.service.shares = {"a": 1.0}
    panel.service.sensitivityReady.emit({})
    qapp.processEvents()
    panel.table.select_uid("a")
    assert cell(panel, "a", view.COL_SENS).data(view.ShareRole) == 1.0
    panel.table.grab()
    panel.service.rowSelectionRequested.emit("a")
    assert panel.table.selected_uids() == ["a"]


def test_presets_and_run_buttons(qapp, panel):
    assert not panel.btnSensitivity.isEnabled()
    assert "criterion" in panel.run_tab.lblReason.text()
    add_rows(panel, qapp, thickness("a"))
    panel.add_preset("spot")
    panel.add_preset("spot")  # no duplicates
    panel.add_preset("wavefront")
    panel.add_preset("efl")
    qapp.processEvents()
    fields = len(panel.connector.optic.fields.get_field_coords())
    assert len(panel.setup.criteria) == 2 * fields + 1
    assert panel.btnSensitivity.isEnabled() and panel.btnMonteCarlo.isEnabled()
    assert not panel.btnInverse.isEnabled()
    panel.edit_criterion(panel.setup.criteria[0].uid, "budget", 0.01)
    qapp.processEvents()
    assert panel.btnInverse.isEnabled()
    for button in (panel.btnSensitivity, panel.btnMonteCarlo, panel.btnInverse):
        button.click()
    assert panel.service.calls == [
        ("sensitivity",),
        ("monte_carlo",),
        ("inverse",),
    ]
    panel.service.state = "running"
    panel.service.stateChanged.emit("running")
    assert not panel.btnSensitivity.isEnabled() and panel.btnStop.isEnabled()


def test_preset_criteria_build_and_evaluate(qapp, panel):
    add_rows(panel, qapp, thickness("a"))
    for preset in ("spot", "wavefront", "efl"):
        panel.add_preset(preset)
    result = build_tolerancing(panel.connector.optic, panel.setup)
    for operand in result.tolerancing.operands:
        assert operand.value is not None


def test_criteria_table_edits(qapp, panel):
    panel.service.edit_setup(
        lambda s: s.criteria.append(Criterion("c", "f2", {}, "EFL")), "add"
    )
    panel.service.last_sensitivity = {"nominal": {"c": 50.0}}
    panel.refresh()
    table = panel.criteria
    assert table.item(0, 3).text() == "50"
    table.item(0, 5).setText("51")
    assert panel.setup.criteria[0].limit == 51
    combo = table.cellWidget(0, 4)
    combo.setCurrentIndex(combo.findData("<="))
    combo.activated.emit(combo.currentIndex())
    assert panel.setup.criteria[0].limit_op == "<="


def test_compensators_and_monte_carlo_settings(qapp, panel):
    compensator = panel.compensator_from(
        {
            "type": "index",
            "surface_number": 1,
            "wavelength": "primary",
            "min_val": None,
            "max_val": 2.0,
        }
    )
    assert isinstance(compensator.kwargs["wavelength"], float)
    panel.service.edit_setup(lambda s: s.compensators.append(compensator), "add")
    qapp.processEvents()
    assert panel.compensators.table.rowCount() == 1
    assert "quick focus + 1 compensator" in panel.lblSummary.text()
    panel.compensators.chkQuickFocus.click()
    assert panel.setup.quick_focus is False
    panel.run_tab.spnTrials.setValue(500)
    assert panel.setup.mc.trials == 500
    assert "Run sensitivity" in panel.run_tab.runtime_estimate()
    panel.service.sensitivity_seconds_per_trial = 1.2
    assert panel.run_tab.runtime_estimate().startswith("≈ 10 min for 500 trials")
    panel.service.last_seed = 7
    panel.refresh()
    panel.run_tab.btnPin.click()
    assert panel.setup.mc.seed == 7
    panel.run_tab.txtSeed.setText("")
    panel.run_tab.txtSeed.editingFinished.emit()
    assert panel.setup.mc.seed is None


def test_grade_table_applies_as_one_step(qapp, panel, monkeypatch):
    table = module.tables.load_example_tables()[0]
    panel.apply_table(table)
    _, core, name = panel.service.calls[-1]
    assert name == table.name and core["abbe"] == {"limit": 1.0}
    seen = []

    def accept(dialog):
        seen.append([e.bucket for e in dialog.entries])
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(MergeDialog, "exec", accept)
    rows = [
        thickness("t", 1, 0.15),
        ToleranceRow("v", "abbe", {"surface_number": 1}, -1, 1),
    ]
    panel.service.labels.clear()
    panel.service.tableExpanded.emit(rows, name)
    qapp.processEvents()
    assert seen == [["add", "add"]]
    assert panel.service.labels == [f"Apply {name}"]
    applied = {r.type: r for r in panel.setup.rows}
    assert applied["thickness"].source == "table"
    assert applied["thickness"].source_name == name
    nominal = module.tables.nominal_value(
        panel.connector.optic, "abbe", {"surface_number": 1}
    )
    assert applied["abbe"].plus == pytest.approx(0.008 * nominal)
    assert panel.setup.display_units["abbe"] == "pct"


def test_merge_dialog_keeps_mine_by_default(qapp):
    mine = thickness("a", limit=0.1)
    new = thickness("b", limit=0.2, source="table", source_name="T")
    dialog = MergeDialog([mine], [new], "table", "T", skipped=["something"])
    assert not dialog.has_changes
    dialog.grid.cellWidget(0, 5).setChecked(True)
    assert dialog.has_changes and dialog.entries[0].take_incoming


def test_dialogs_build(qapp, panel):
    from optiland_gui.widgets import tolerance_dialogs as dialogs

    add = dialogs.AddToleranceDialog(panel.connector.optic, "surface_tilt", {})
    add.txtLimit.setText("2")
    rows = add.rows()
    assert len(rows) == 12
    assert rows[0].plus == pytest.approx(2 / 60)
    apply = dialogs.ApplyTableDialog(panel.settings)
    assert "Optimax" in apply.lblBanner.text()
    editor = dialogs.TableEditorDialog(apply.selected_table(), set())
    edited = editor.table()
    assert edited.values["thickness"]["limit"] == pytest.approx(0.15)
    assert edited.values["abbe"]["limit"] == pytest.approx(0.8)
    bulk = dialogs.BulkEditDialog(2, "mm")
    bulk.txtPlus.setText("0.3")
    assert bulk.changes() == {"plus": 0.3}


@pytest.mark.parametrize("available", [True, False])
def test_workspace_registration(qapp, monkeypatch, available):
    from optiland_gui.main_window import MainWindow
    from optiland_gui.widgets.command_palette import CommandRegistry

    # The registry is a process-wide singleton.
    monkeypatch.setattr(CommandRegistry.instance(), "_commands", [])
    stub = sys.modules["tests.gui.tolerancing_service_stub"]
    monkeypatch.setitem(
        sys.modules,
        "optiland_gui.services.tolerancing_service",
        stub if available else None,
    )
    window = MainWindow()
    try:
        manager = window.panel_manager
        manager.activate_workspace("tolerancing")
        assert manager.current_workspace == "tolerancing"
        assert (manager.tolerancing_panel is not None) == available
        names = {c.name for c in window.command_registry._commands}
        assert ("Tolerancing: Run Monte Carlo" in names) == available
    finally:
        window.panel_manager.python_terminal.shutdown_kernel()
        window.connector.calculation_jobs.shutdown()
        window._calculation_shutdown_complete = True
        window.close()
        window.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
