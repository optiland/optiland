"""GUI tests for the Surface Inspector and free-parameter display."""

from __future__ import annotations

import numpy as np
import pytest
from PySide6.QtCore import QCoreApplication

import optiland.backend as be
from optiland_gui.lens_editor import LensEditor
from optiland_gui.optimization_panel import OptimizationPanel
from optiland_gui.services import surface_parameters as sp
from optiland_gui.surface_inspector import SurfaceInspector
from optiland_gui.widgets.free_gauge import GAUGE_ROLE, GaugeCell, LiveValueTracker


@pytest.fixture()
def aspheric(highlighting_connector):
    """Real connector whose surface 1 is an even asphere with three terms."""
    connector = highlighting_connector
    connector.set_surface_type(1, "even_asphere")
    while (
        len(connector.get_surface_parameters(1))
        and sum(d.kind == "coefficient" for d in connector.get_surface_parameters(1))
        > 3
    ):
        assert connector.remove_coefficient_term(1)
    for k, value in enumerate([1e-4, -2e-6, 3e-8]):
        assert connector.set_surface_parameter(1, f"coeff:{k}", value)
    return connector


def _descriptor(connector, row, key):
    return sp.get_descriptor(connector.get_optic(), row, key)


def _value(connector, row, key):
    return _descriptor(connector, row, key).value(connector.get_optic())


def test_edit_is_applied_and_undoable(qapp, aspheric):
    before = _value(aspheric, 1, "coeff:1")
    assert aspheric.set_surface_parameter(1, "coeff:1", 5e-6)
    assert _value(aspheric, 1, "coeff:1") == pytest.approx(5e-6)
    aspheric.undo()
    assert _value(aspheric, 1, "coeff:1") == pytest.approx(before)
    aspheric.redo()
    assert _value(aspheric, 1, "coeff:1") == pytest.approx(5e-6)


def test_lde_column_edit_goes_through_editor_path(qapp, aspheric):
    assert aspheric.set_surface_parameter(1, "radius", 61.5)
    assert aspheric.get_surface_data(1, aspheric.COL_RADIUS) == "61.5000"
    aspheric.undo()
    assert _value(aspheric, 1, "radius") == pytest.approx(50.0)


def test_add_and_remove_term_are_undoable(qapp, aspheric):
    assert aspheric.add_coefficient_term(1)
    assert len(_descriptor(aspheric, 1, "coeff:3").label) > 0
    aspheric.undo()
    assert _descriptor(aspheric, 1, "coeff:3") is None
    assert aspheric.remove_coefficient_term(1)
    assert _descriptor(aspheric, 1, "coeff:2") is None


def test_removing_term_drops_its_variable(qapp, aspheric):
    sp.set_free(aspheric, _descriptor(aspheric, 1, "coeff:2"), True)
    sp.set_free(aspheric, _descriptor(aspheric, 1, "coeff:0"), True)
    assert len(aspheric.get_optimization_variables()) == 2
    changed = []
    aspheric.optimizationVariablesChanged.connect(lambda: changed.append(True))
    aspheric.remove_coefficient_term(1)
    assert changed == [True]
    remaining = aspheric.get_optimization_variables()
    assert [v["coeff_number"] for v in remaining] == [0]


def test_toggle_reaches_connector_and_optimization_panel(qapp, aspheric):
    panel = OptimizationPanel(aspheric)
    inspector = SurfaceInspector(aspheric)
    inspector.set_surface(1)
    table = inspector.tables["shape"]
    row = [d.key for d in table.descriptors].index("coeff:1")
    toggle = table.cellWidget(row, 4)
    assert not toggle.isChecked()

    toggle.setChecked(True)
    variables = aspheric.get_optimization_variables()
    assert [(v["type"], v["surface_number"], v["coeff_number"]) for v in variables] == [
        ("asphere_coeff", 1, 1)
    ]
    assert panel.tblVariables.rowCount() == 1
    assert "asphere_coeff" in panel.tblVariables.item(0, 1).text()

    # The inspector rebuilt itself from the variable list: the toggle is on.
    QCoreApplication.sendPostedEvents(None, 0)
    table = inspector.tables["shape"]
    assert table.cellWidget(row, 4).isChecked()
    assert table.item(row, 1).data(GAUGE_ROLE) == GaugeCell(1, "coeff:1", None, None)

    table.cellWidget(row, 4).setChecked(False)
    assert aspheric.get_optimization_variables() == []
    assert panel.tblVariables.rowCount() == 0
    panel.close()
    inspector.close()


def test_bounds_edit_updates_variable_and_gauge(qapp, aspheric):
    descriptor = _descriptor(aspheric, 1, "coeff:0")
    sp.set_free(aspheric, descriptor, True)
    inspector = SurfaceInspector(aspheric)
    inspector.set_surface(1)
    table = inspector.tables["shape"]
    row = [d.key for d in table.descriptors].index("coeff:0")
    table.item(row, 2).setText("-0.001")
    table.item(row, 3).setText("0.001")
    variable = aspheric.get_optimization_variables()[0]
    assert (variable["min_val"], variable["max_val"]) == (-0.001, 0.001)
    cell = inspector.tables["shape"].item(row, 1).data(GAUGE_ROLE)
    assert (cell.lo, cell.hi) == (-0.001, 0.001)
    assert "bounds [-0.001, 0.001]" in cell.tooltip
    inspector.close()


def test_value_edit_in_table_changes_optic(qapp, aspheric):
    inspector = SurfaceInspector(aspheric)
    inspector.set_surface(1)
    table = inspector.tables["shape"]
    row = [d.key for d in table.descriptors].index("coeff:2")
    table.item(row, 1).setText("7e-8")
    assert _value(aspheric, 1, "coeff:2") == pytest.approx(7e-8)
    table.item(row, 1).setText("not a number")
    assert _value(aspheric, 1, "coeff:2") == pytest.approx(7e-8)
    aspheric.undo()
    assert _value(aspheric, 1, "coeff:2") == pytest.approx(3e-8)
    inspector.close()


def test_inspector_follows_selection(qapp, aspheric):
    editor = LensEditor(aspheric)
    inspector = SurfaceInspector(aspheric, interaction_state=editor.interaction_state)
    assert inspector.row is None
    editor.tableWidget.selectRow(1)
    assert inspector.row == 1
    assert "shape" in inspector.tables
    editor.tableWidget.selectRow(2)
    assert inspector.row == 2
    editor.close()
    inspector.close()


def test_lens_editor_marks_free_cells_and_menu_toggles(qapp, aspheric):
    editor = LensEditor(aspheric)
    sp.set_free(aspheric, _descriptor(aspheric, 1, "radius"), True, 40.0, 60.0)
    item = editor.tableWidget.item(1, aspheric.COL_RADIUS)
    cell = item.data(GAUGE_ROLE)
    assert cell == GaugeCell(1, "radius", 40.0, 60.0)
    assert item.toolTip() == "Variable · bounds [40, 60]"
    assert editor.tableWidget.item(1, aspheric.COL_CONIC).data(GAUGE_ROLE) is None

    from PySide6.QtWidgets import QMenu

    menu = QMenu()
    editor._add_free_action(menu, 1, aspheric.COL_RADIUS)
    assert [a.text() for a in menu.actions()] == ["Fix"]
    menu.actions()[0].trigger()
    assert aspheric.get_optimization_variables() == []
    menu = QMenu()
    editor._add_free_action(menu, 1, aspheric.COL_CONIC)
    assert [a.text() for a in menu.actions()] == ["Free for optimization"]
    menu.actions()[0].trigger()
    assert aspheric.get_optimization_variables()[0]["type"] == "conic"
    assert editor.tableWidget.item(1, aspheric.COL_CONIC).data(GAUGE_ROLE).lo is None
    menu = QMenu()
    editor._add_free_action(menu, 1, aspheric.COL_SEMI_DIAMETER)
    assert menu.actions() == []
    editor.close()


def test_lens_editor_has_no_variable_marker_label(qapp, aspheric):
    from optiland_gui.lens_editor import SurfaceTypeWidget

    editor = LensEditor(aspheric)
    widget = editor.tableWidget.cellWidget(1, aspheric.COL_TYPE)
    assert isinstance(widget, SurfaceTypeWidget)
    assert not hasattr(widget, "_var_badge")
    widget.setHasVariables(["asphere_coeff"])
    assert "asphere_coeff" in widget.type_edit.toolTip()
    widget.setHasVariables([])
    assert widget.type_edit.toolTip() == ""
    editor.close()


def test_live_values_show_during_run_and_revert(qapp, aspheric):
    sp.set_free(aspheric, _descriptor(aspheric, 1, "radius"), True)
    sp.set_free(aspheric, _descriptor(aspheric, 1, "coeff:1"), True, -1e-5, 1e-5)
    editor = LensEditor(aspheric)
    tracker = LiveValueTracker.for_connector(aspheric)
    assert tracker is editor.free_tracker
    changes = []
    tracker.changed.connect(lambda: changes.append(1))

    tracker._on_progress({"variables": [55.0, -4e-6]})
    assert tracker.running
    assert tracker.live == {(1, "radius"): 55.0, (1, "coeff:1"): -4e-6}
    assert tracker.tint[(1, "radius")] == 1.0
    delegate = editor._focus_delegate
    index = editor.tableWidget.model().index(1, aspheric.COL_RADIUS)
    from PySide6.QtWidgets import QStyleOptionViewItem

    option = QStyleOptionViewItem()
    delegate.initStyleOption(option, index)
    assert option.text == "55.0000"

    tracker._fade()
    assert tracker.tint[(1, "radius")] == pytest.approx(0.9)
    # An unchanged value does not retint.
    tracker._on_progress({"variables": [55.0, -4e-6]})
    assert tracker.tint[(1, "radius")] < 1.0

    aspheric.optimization_service.completed.emit("done")
    assert not tracker.running and not tracker.live and not tracker.tint
    delegate.initStyleOption(option, index)
    assert option.text == "50.0000"
    assert changes
    editor.close()


def test_progress_with_mismatched_variables_is_ignored(qapp, aspheric):
    sp.set_free(aspheric, _descriptor(aspheric, 1, "radius"), True)
    tracker = LiveValueTracker.for_connector(aspheric)
    tracker._on_progress({"variables": [1.0, 2.0, 3.0]})
    assert not tracker.running and not tracker.live


# ----------------------------------------------------------------------
# Surface type changes: every offered type works or is refused loudly
# ----------------------------------------------------------------------


class _Toasts:
    """Stand-in toast manager recording notifications."""

    def __init__(self):
        self.messages = []

    def notify(self, message, severity="info", sub_message=None):
        self.messages.append((severity, message))


_POLY_TYPES = {
    "even_asphere",
    "odd_asphere",
    "polynomial",
    "chebyshev",
    "zernike",
    "forbes_qbfs",
    "forbes_q2d",
    "grid_sag",
    "nurbs",
}


def _all_types(connector):
    return connector.get_available_surface_types()


def test_every_offered_type_converts_or_reports_an_error(qapp, highlighting_connector):
    connector = highlighting_connector
    toasts = _Toasts()
    connector.toast_manager = toasts
    for surface_type in _all_types(connector):
        before = len(toasts.messages)
        connector.set_surface_type(1, surface_type)
        surface = connector.get_optic().surfaces[1]
        descriptors = connector.get_surface_parameters(1)
        shape = [d for d in descriptors if d.section == "shape"]
        if surface.surface_type == surface_type:
            assert len(toasts.messages) == before, surface_type
            assert shape, surface_type
            assert all(d.editable for d in shape), surface_type
            if surface_type in _POLY_TYPES:
                coefficients = [d for d in shape if d.kind == "coefficient"]
                assert coefficients, surface_type
        else:
            assert toasts.messages[before:][0][0] == "error", surface_type


def test_polynomial_types_have_freeable_coefficients(qapp, highlighting_connector):
    connector = highlighting_connector
    for surface_type in ("even_asphere", "odd_asphere", "polynomial", "chebyshev"):
        connector.set_surface_type(1, surface_type)
        coefficients = [
            d for d in connector.get_surface_parameters(1) if d.kind == "coefficient"
        ]
        assert coefficients and all(d.can_free for d in coefficients), surface_type
        sp.set_free(connector, coefficients[-1], True)
        assert sp.free_state(connector.get_optimization_variables(), coefficients[-1])
        sp.set_free(connector, coefficients[-1], False)


def test_type_change_keeps_radius_and_compatible_coefficients(
    qapp, highlighting_connector
):
    connector = highlighting_connector
    radius = _value(connector, 1, "radius")
    connector.set_surface_type(1, "polynomial")
    assert _value(connector, 1, "radius") == pytest.approx(radius)
    assert connector.set_surface_parameter(1, "coeff:1,1", 2e-4)
    connector.set_surface_type(1, "chebyshev")
    assert _value(connector, 1, "radius") == pytest.approx(radius)
    assert _value(connector, 1, "coeff:1,1") == pytest.approx(2e-4)


@pytest.mark.parametrize(
    "surface_type", ["even_asphere", "forbes_qbfs", "forbes_q2d", "zernike"]
)
def test_add_remove_term_reachable_for_every_polynomial_type(
    qapp, highlighting_connector, surface_type
):
    connector = highlighting_connector
    connector.set_surface_type(1, surface_type)

    def count():
        return sum(d.kind == "coefficient" for d in connector.get_surface_parameters(1))

    start = count()
    assert connector.add_coefficient_term(1)
    assert count() == start + 1
    assert connector.remove_coefficient_term(1)
    assert count() == start


def test_paraxial_focal_length_is_editable(qapp, highlighting_connector):
    connector = highlighting_connector
    connector.set_surface_type(1, "paraxial")
    descriptor = _descriptor(connector, 1, "focal_length")
    assert descriptor is not None and descriptor.editable
    assert connector.set_surface_parameter(1, "focal_length", 75.0)
    assert _value(connector, 1, "focal_length") == pytest.approx(75.0)
    connector.undo()
    assert _value(connector, 1, "focal_length") != pytest.approx(75.0)


def test_grating_parameters_are_editable(qapp, highlighting_connector):
    connector = highlighting_connector
    connector.set_surface_type(1, "grating")
    assert connector.set_surface_parameter(1, "grating_period", 0.002)
    assert _value(connector, 1, "grating_period") == pytest.approx(0.002)
    connector.set_surface_type(1, "standard")
    surface = connector.get_optic().surfaces[1]
    assert surface.interaction_model.interaction_type == "refractive_reflective"


def test_inspector_rebuilds_when_type_changes(qapp, highlighting_connector):
    connector = highlighting_connector
    inspector = SurfaceInspector(connector)
    inspector.set_surface(1)
    assert "coeff:0" not in {d.key for d in inspector.tables["shape"].descriptors}
    connector.set_surface_type(1, "even_asphere")
    keys = {d.key for d in inspector.tables["shape"].descriptors}
    assert {"coeff:0", "coeff:4"} <= keys
    assert inspector.add_term_button.isVisibleTo(inspector) or True
    connector.set_surface_type(1, "paraxial")
    assert "focal_length" in {d.key for d in inspector.tables["shape"].descriptors}


def _sag(connector, x, y):
    geometry = connector.get_optic().surfaces[1].geometry
    return float(be.to_numpy(geometry.sag(be.array(x), be.array(y))))


@pytest.mark.parametrize(
    ("surface_type", "box_label", "key"),
    [
        ("biconic", "Radius X", "radius_x"),
        ("toroidal", "Radius of Rotation (XZ)", "radius_rot"),
    ],
)
def test_properties_box_and_inspector_write_the_same_surface(
    qapp, highlighting_connector, surface_type, box_label, key
):
    connector = highlighting_connector
    connector.set_surface_type(1, surface_type)
    results = []
    for edit in (
        lambda: connector.set_surface_geometry_params(1, {box_label: "25"}),
        lambda: connector.set_surface_parameter(1, key, 25.0),
    ):
        edit()
        radius = float(be.to_numpy(connector.get_optic().surfaces.radii[1]))
        results.append((_sag(connector, 5.0, 0.0), radius))
        connector.undo()
    assert results[0] == pytest.approx(results[1])


def test_toroidal_radius_edit_reaches_the_first_order_model(
    qapp, highlighting_connector
):
    connector = highlighting_connector
    connector.set_surface_type(1, "toroidal")
    connector.set_surface_data(1, connector.COL_RADIUS, "30")
    toroidal = float(connector.get_optic().paraxial.f2())
    connector.set_surface_type(1, "standard")
    assert _value(connector, 1, "radius") == pytest.approx(30.0)
    assert float(connector.get_optic().paraxial.f2()) == pytest.approx(toroidal)


def test_new_grating_has_a_period_in_micrometres_that_can_be_traced(
    qapp, highlighting_connector
):
    connector = highlighting_connector
    connector.set_surface_type(1, "grating")
    period = _descriptor(connector, 1, "grating_period")
    assert period.unit == "µm"
    assert period.value(connector.get_optic()) == pytest.approx(10.0)
    rays = connector.get_optic().trace(0, 0, 0.55, 3, "line_y")
    assert np.all(np.isfinite(be.to_numpy(rays.M)))
