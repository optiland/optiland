"""Merit-function table: contribution maths, sorting, summary and operand search."""

from __future__ import annotations

import math

import pytest

from optiland_gui.optiland_connector import OptilandConnector
from optiland_gui.optimization_panel import AddOperandDialog, OptimizationPanel
from optiland_gui.widgets.merit_table import (
    MeritSummary,
    filter_operand_types,
    fraction_in_range,
    operand_display_name,
    order_by_share,
    summarize_operands,
)

CATEGORIES = {
    "Paraxial": ["f2", "EPD", "total_track"],
    "Ray": ["rms_spot_size", "real_y_intercept", "OPD_difference"],
    "Lens": ["edge_thickness"],
}


def _rows(shares, state="current"):
    return [
        {"value": 1.0, "error": "", "state": state, "share": share} for share in shares
    ]


def _definitions(count, target=0.0, weight=1.0):
    return [
        {"type": "rms_spot_size", "target": target, "weight": weight}
        for _ in range(count)
    ]


def test_display_names_are_readable():
    assert operand_display_name("rms_spot_size") == "RMS spot size"
    assert operand_display_name("TSC_sum") == "Transverse spherical (sum)"
    assert operand_display_name("some_new_operand") == "Some new operand"


def test_summary_total_count_and_top_contributors():
    definitions = _definitions(4, target=0.0, weight=2.0)
    rows = _rows([10.0, 55.0, 5.0, 30.0])
    rows[0]["value"] = 0.0
    summary = summarize_operands(definitions, rows)
    assert summary["count"] == 4
    assert summary["total"] == pytest.approx(3 * (2.0 * 1.0) ** 2)
    assert [pct for _label, pct in summary["top"]] == [55.0, 30.0, 10.0]
    assert "met" not in summary and summary["errors"] == 0


def test_summary_ignores_stale_shares_and_unknown_total():
    rows = _rows([60.0, 40.0], state="stale")
    rows[1]["value"] = None
    summary = summarize_operands(_definitions(2), rows)
    assert summary["top"] == []
    assert summary["total"] is None


def test_order_by_share_sorts_descending_and_keeps_unknown_last():
    rows = _rows([5.0, 50.0, 20.0, 1.0])
    rows[3]["state"] = "stale"
    assert order_by_share(rows, 4) == [1, 2, 0, 3]
    assert order_by_share([], 3) == [0, 1, 2]


def test_fraction_in_range():
    assert fraction_in_range(5.0, 0.0, 10.0) == 0.5
    assert fraction_in_range(-3.0, 0.0, 10.0) == 0.0
    assert fraction_in_range(5.0, None, 10.0) is None
    assert fraction_in_range(5.0, 3.0, 3.0) is None


def test_operand_search_filters_by_name_code_and_category():
    keys = lambda q: [k for _c, k in filter_operand_types(q, CATEGORIES)]  # noqa: E731
    assert keys("") == [k for ks in CATEGORIES.values() for k in ks]
    assert keys("spot")[0] == "rms_spot_size"
    assert keys("pupil") == ["EPD"]
    assert keys("lens") == ["edge_thickness"]
    assert keys("ray intercept") == ["real_y_intercept"]
    assert keys("zzz") == []
    assert keys("EPD") == ["EPD"]


def test_summary_widget_shows_chips(qapp):
    widget = MeritSummary()
    widget.set_summary(summarize_operands(_definitions(3), _rows([60.0, 30.0, 10.0])))
    assert widget.lblCaption.text() == "Merit  ·  3 operands"
    assert len(widget.chip_texts) == 3
    assert "60.0%" in widget.chip_texts[0]
    widget.set_summary(summarize_operands([], []))
    assert widget.chip_texts == [] and widget.lblTotal.text() == "—"
    widget.close()


@pytest.fixture
def panel(qapp, minimal_optic):
    connector = OptilandConnector()
    connector._optic = minimal_optic
    connector.opticLoaded.emit()
    service = connector._optimization_service
    for target in (1.0, 2.0, 3.0):
        service.add_operand(
            {"type": "total_track", "category": "Paraxial", "target": target}
        )
    panel = OptimizationPanel(connector)
    yield panel
    panel.close()
    connector.calculation_jobs.shutdown()


def _install(panel, shares):
    preview = panel._operand_previews
    for row, share in zip(preview.rows, shares, strict=True):
        row.update(value=50.0, error="", state="current", share=share)
    panel.tblOperands.queue_rows(list(range(len(shares))))
    panel.tblOperands._install_timer.stop()
    panel.tblOperands.install_rows()


def test_panel_share_bar_and_summary(panel):
    _install(panel, [10.0, 70.0, 20.0])
    assert panel.tblOperands.item(1, 6).text() == "70.00"
    assert panel.tblOperands.item(1, 6).data(0x0100) == pytest.approx(0.7)
    assert panel.tblOperands.columnCount() == 7  # no met/unmet column
    assert panel.meritSummary.lblErrors.text() == ""
    assert panel.meritSummary.chip_texts[0].startswith("70.0%")
    assert "3 operands" in panel.meritSummary.lblCaption.text()


def test_panel_sort_by_contribution_keeps_actions_on_the_right_operand(panel):
    _install(panel, [10.0, 70.0, 20.0])
    panel.btnSortOperands.setChecked(True)
    assert panel.tblOperands.order == [1, 2, 0]
    panel.tblOperands.selectRow(0)
    assert panel.selected_operand_index() == 1
    panel.btnRemoveOperand.click()
    targets = [od["target"] for od in panel.connector.get_optimization_operands()]
    assert targets == [1.0, 3.0]
    panel.btnSortOperands.setChecked(False)
    assert panel.tblOperands.order == [0, 1]


def test_duplicate_and_inline_edit(panel):
    panel.tblOperands.selectRow(2)
    panel.btnDuplicateOperand.click()
    operands = panel.connector.get_optimization_operands()
    assert len(operands) == 4 and operands[3]["target"] == 3.0
    assert operands[3] is not operands[2]
    panel._on_operand_cell_edited(0, 3, 9.5)
    panel._on_operand_cell_edited(0, 4, 4.0)
    first = panel.connector.get_optimization_operands()[0]
    assert first["target"] == 9.5 and first["weight"] == 4.0
    assert panel.tblOperands.item(0, 3).text() == "9.500000"


def test_operand_picker_filters_and_selects(qapp, minimal_optic):
    connector = OptilandConnector()
    connector._optic = minimal_optic
    dialog = AddOperandDialog(connector)
    try:
        dialog.txtSearch.setText("spot")
        assert dialog.lstSearch.count() >= 1
        assert "rms_spot_size" in dialog.lstSearch.item(0).text()
        dialog._on_search_enter()
        assert dialog.cmbType.currentText() == "rms_spot_size"
        assert dialog.cmbCategory.currentText() == "Ray"
        assert dialog.txtSearch.text() == ""
        dialog.txtSearch.setText("qqqq")
        assert dialog.lstSearch.item(0).text() == "No matching operand"
        dialog._on_search_enter()
        assert dialog.cmbType.currentText() == "rms_spot_size"
    finally:
        dialog.close()
        connector.calculation_jobs.shutdown()


def test_log_ticks_are_clean_decades_or_1_2_5():
    from optiland_gui.widgets.merit_chart import format_log_tick, log_ticks

    assert log_ticks(0.5, 80.0) == [0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0]
    wide = log_ticks(1e-6, 1e3)
    assert 2 <= len(wide) <= 7
    assert all(abs(math.log10(t) - round(math.log10(t))) < 1e-9 for t in wide)
    assert format_log_tick(0.01) == "0.01"
    assert format_log_tick(1e-6) == "10⁻⁶"
    assert format_log_tick(5e-7) == "5×10⁻⁷"


def test_merit_chart_paints_and_handles_zero_merit(qapp):
    from optiland_gui.widgets.merit_chart import MeritChart

    chart = MeritChart()
    chart.resize(300, 180)
    chart.set_data([1, 2, 3], [4.0, 0.0, 1.0], 4.0, (2, 0.0))
    for theme in ("dark", "light"):
        chart.set_theme(theme)
        image = chart.grab().toImage()
        assert not image.isNull()
    chart.clear()
    chart.grab()
    chart.close()
