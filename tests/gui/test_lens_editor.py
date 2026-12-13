"""Tests for LensEditor variable highlighting and SurfaceTypeWidget badge."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest


@pytest.fixture()
def mock_connector(minimal_optic, qapp):
    conn = MagicMock()
    conn._optic = minimal_optic
    conn.get_optic.return_value = minimal_optic
    conn.toast_manager = MagicMock()
    conn.COL_TYPE = 0
    conn.COL_COMMENT = 1
    conn.COL_RADIUS = 2
    conn.COL_THICKNESS = 3
    conn.COL_MATERIAL = 4
    conn.COL_CONIC = 5
    conn.COL_SEMI_DIAMETER = 6
    conn.get_column_headers.return_value = [
        "Type",
        "Comment",
        "Radius",
        "Thickness",
        "Material",
        "Conic",
        "Semi-Diameter",
    ]
    conn.get_surface_count.return_value = 4
    conn.get_optimization_variables.return_value = []
    conn.get_surface_type_info.return_value = {
        "display_text": "Standard",
        "is_changeable": True,
        "has_extra_params": False,
    }
    conn.get_surface_geometry_params.return_value = {}
    conn.get_surface_data.return_value = ""
    conn.get_surface_display_rows.return_value = {
        row: dict.fromkeys(range(7), "") for row in range(4)
    }
    conn.get_available_surface_types.return_value = ["standard", "aspheric"]
    return conn


class TestSurfaceTypeWidgetFreeTooltip:
    """The type cell has no "V" marker; free values show a range gauge instead."""

    def _make_widget(self, mock_connector):
        from optiland_gui.lens_editor import SurfaceTypeWidget

        type_info = {
            "display_text": "Standard",
            "is_changeable": True,
            "has_extra_params": False,
        }
        return SurfaceTypeWidget(1, type_info, mock_connector)

    def test_no_marker_label(self, qapp, mock_connector):
        w = self._make_widget(mock_connector)
        assert not hasattr(w, "_var_badge")
        assert w.type_edit.toolTip() == ""

    def test_tooltip_lists_free_types(self, qapp, mock_connector):
        w = self._make_widget(mock_connector)
        w.setHasVariables(["asphere_coeff"])
        assert "asphere_coeff" in w.type_edit.toolTip()

    def test_tooltip_cleared_again(self, qapp, mock_connector):
        w = self._make_widget(mock_connector)
        w.setHasVariables(["asphere_coeff"])
        w.setHasVariables([])
        assert w.type_edit.toolTip() == ""


class TestLensEditorVariableHighlighting:
    def test_no_gauge_when_no_variables(self, qapp, mock_connector):
        from optiland_gui.lens_editor import LensEditor
        from optiland_gui.widgets.free_gauge import GAUGE_ROLE

        mock_connector.get_optimization_variables.return_value = []
        editor = LensEditor(mock_connector)
        editor.load_data()

        item = editor.tableWidget.item(1, mock_connector.COL_RADIUS)
        assert item is not None
        assert item.data(GAUGE_ROLE) is None

    def test_radius_variable_gets_range_gauge(self, qapp, mock_connector):
        from optiland_gui.lens_editor import LensEditor
        from optiland_gui.widgets.free_gauge import GAUGE_ROLE, GaugeCell

        mock_connector.get_optimization_variables.return_value = [
            {"surface_number": 1, "type": "radius", "min_val": 10.0, "max_val": 90.0}
        ]
        editor = LensEditor(mock_connector)
        editor.load_data()

        item = editor.tableWidget.item(1, mock_connector.COL_RADIUS)
        assert item is not None
        assert item.data(GAUGE_ROLE) == GaugeCell(1, "radius", 10.0, 90.0)
        assert item.toolTip() == "Variable · bounds [10, 90]"

    def test_unbounded_variable_tooltip(self, qapp, mock_connector):
        from optiland_gui.lens_editor import LensEditor

        mock_connector.get_optimization_variables.return_value = [
            {"surface_number": 1, "type": "thickness", "min_val": None}
        ]
        editor = LensEditor(mock_connector)
        editor.load_data()

        item = editor.tableWidget.item(1, mock_connector.COL_THICKNESS)
        assert item.toolTip() == "Variable · unbounded"
