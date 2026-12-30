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


class TestObjectRowEditability:
    def _flags(self, editor, row, col):
        from PySide6.QtCore import Qt

        item = editor.tableWidget.item(row, col)
        return bool(item.flags() & Qt.ItemFlag.ItemIsEditable)

    def test_object_row_cells_are_editable(self, qapp, mock_connector):
        from optiland_gui.lens_editor import LensEditor

        editor = LensEditor(mock_connector)
        editor.load_data()

        c = mock_connector
        for col in (c.COL_RADIUS, c.COL_THICKNESS, c.COL_MATERIAL, c.COL_CONIC):
            assert self._flags(editor, 0, col)
        # ObjectSurface does not serialize an aperture, so this stays locked.
        assert not self._flags(editor, 0, c.COL_SEMI_DIAMETER)

    def test_image_row_only_shape_cells_are_editable(self, qapp, mock_connector):
        from optiland_gui.lens_editor import LensEditor

        editor = LensEditor(mock_connector)
        editor.load_data()

        c = mock_connector
        for col in (c.COL_RADIUS, c.COL_CONIC):
            assert self._flags(editor, 3, col)
        for col in (c.COL_THICKNESS, c.COL_MATERIAL, c.COL_SEMI_DIAMETER):
            assert not self._flags(editor, 3, col)


def test_object_distance_edit_round_trips_through_connector(highlighting_connector):
    import math

    c = highlighting_connector
    optic = c.get_optic()

    c.set_surface_data(0, c.COL_THICKNESS, "120")
    assert float(optic.surfaces[0].thickness) == pytest.approx(120.0)
    assert float(optic.surfaces.get_thickness(0)[0]) == pytest.approx(120.0)

    c.set_surface_data(0, c.COL_THICKNESS, "inf")
    assert math.isinf(float(optic.surfaces[0].thickness))


@pytest.mark.parametrize("text", ["-inf", "-Infinity", " -INF ", "-1e400"])
def test_negative_infinite_object_distance_is_stored_as_infinity(
    highlighting_connector, text
):
    c = highlighting_connector
    optic = c.get_optic()
    focal_length = float(optic.paraxial.f2())
    assert focal_length > 0

    c.set_surface_data(0, c.COL_THICKNESS, text)

    assert float(optic.surfaces[0].thickness) == float("inf")
    assert c.get_surface_data(0, c.COL_THICKNESS) == "inf"
    assert float(optic.paraxial.f2()) == pytest.approx(focal_length)


def test_object_space_medium_edit_feeds_object_na(highlighting_connector):
    c = highlighting_connector
    optic = c.get_optic()
    c.set_surface_data(0, c.COL_THICKNESS, "40")
    optic.set_aperture("objectNA", 0.1)
    epd_air = float(optic.paraxial.EPD())

    c.set_surface_data(0, c.COL_MATERIAL, "1.33")

    wavelength = optic.primary_wavelength
    assert float(optic.surfaces[1].material_pre.n(wavelength)) == pytest.approx(1.33)
    # NA = n sin(theta): a denser object medium means a smaller marginal angle.
    assert float(optic.paraxial.EPD()) < epd_air


def test_object_surface_shape_edits_reach_the_optic(highlighting_connector):
    c = highlighting_connector
    optic = c.get_optic()
    c.set_surface_data(0, c.COL_THICKNESS, "200")

    c.set_surface_data(0, c.COL_RADIUS, "-100")
    c.set_surface_data(0, c.COL_CONIC, "-0.5")

    geometry = optic.surfaces[0].geometry
    assert float(geometry.radius) == pytest.approx(-100.0)
    assert float(geometry.k) == pytest.approx(-0.5)


def test_edited_object_row_survives_layout_snapshot(highlighting_connector):
    import threading

    from optiland_gui.services.job_records import OpticSnapshot
    from optiland_gui.services.layout_tasks import prepare_2d

    c = highlighting_connector
    c.set_surface_data(0, c.COL_THICKNESS, "200")
    c.set_surface_data(0, c.COL_MATERIAL, "1.33")
    c.set_surface_data(0, c.COL_RADIUS, "-100")
    c.set_surface_data(0, c.COL_CONIC, "-0.5")

    snapshot = OpticSnapshot.capture(c.get_optic())
    restored = snapshot.restore()
    obj = restored.surfaces[0]
    assert float(obj.thickness) == pytest.approx(200.0)
    assert float(obj.geometry.radius) == pytest.approx(-100.0)
    assert float(obj.geometry.k) == pytest.approx(-0.5)
    wavelength = restored.primary_wavelength
    assert float(restored.surfaces[1].material_pre.n(wavelength)) == pytest.approx(1.33)

    data = prepare_2d(
        snapshot,
        {"num_rays": 3, "distribution": "line_y"},
        lambda *args: None,
        threading.Event(),
    )
    rays = [p for p in data["primitives"] if p["role"] == "ray"]
    assert rays
    # Layout rays start on the object, 200 mm in front of the first lens surface.
    for ray in rays:
        assert float(ray["xy"][0, 0]) == pytest.approx(-200.0)


def test_image_shape_edits_curve_the_traced_image_surface(highlighting_connector):
    import optiland.backend as be
    from optiland_gui.services.job_records import OpticSnapshot
    from tests.utils import assert_allclose

    c = highlighting_connector
    image = c.get_surface_count() - 1
    c.set_surface_data(image, c.COL_RADIUS, "-50")
    c.set_surface_data(image, c.COL_CONIC, "-1")

    assert c.get_surface_data(image, c.COL_RADIUS) == "-50.0000"
    assert c.get_surface_data(image, c.COL_CONIC) == "-1.0000"
    restored = OpticSnapshot.capture(c.get_optic()).restore()
    assert float(restored.surfaces[image].geometry.radius) == pytest.approx(-50.0)
    assert float(restored.surfaces[image].geometry.k) == pytest.approx(-1.0)

    optic = c.get_optic()
    optic.trace(0.0, 0.0, 0.55, 5, "line_y")
    surface = optic.surfaces[image]
    vertex_z = float(optic.surfaces.positions[image][0])
    landed_z = be.to_numpy(surface.z)
    sphere_z = vertex_z + be.to_numpy(surface.geometry.sag(surface.x, surface.y))
    # Rays land on the sphere, which bends back towards the lens off axis.
    assert_allclose(landed_z, sphere_z)
    assert landed_z.min() < vertex_z


def _table_item(editor, surface_index, col):
    return editor.tableWidget.item(editor.map_surface_index_to_ui_row(surface_index), col)


def _is_editable(editor, surface_index, col):
    from PySide6.QtCore import Qt

    flags = _table_item(editor, surface_index, col).flags()
    return bool(flags & Qt.ItemFlag.ItemIsEditable)


def test_typing_an_image_radius_into_the_table_reaches_the_optic(
    qapp, highlighting_connector
):
    from optiland_gui.lens_editor import LensEditor

    c = highlighting_connector
    image = c.get_surface_count() - 1
    editor = LensEditor(c)
    editor.load_data()
    # setText() ignores the flags, so check first that a user could type here.
    assert _is_editable(editor, image, c.COL_RADIUS)
    assert _is_editable(editor, image, c.COL_CONIC)

    _table_item(editor, image, c.COL_RADIUS).setText("-60")
    _table_item(editor, image, c.COL_CONIC).setText("-1")

    geometry = c.get_optic().surfaces[image].geometry
    assert float(geometry.radius) == pytest.approx(-60.0)
    assert float(geometry.k) == pytest.approx(-1.0)
    editor.deleteLater()


def test_image_row_locks_follow_the_last_row_after_an_insert(
    qapp, highlighting_connector
):
    from optiland_gui.lens_editor import LensEditor

    c = highlighting_connector
    old_image = c.get_surface_count() - 1
    c.set_surface_data(old_image, c.COL_RADIUS, "-60")
    editor = LensEditor(c)

    c.add_surface(index=old_image)
    editor.load_data()

    image = c.get_surface_count() - 1
    assert image == old_image + 1
    # The curved image surface moves down a row and keeps its shape.
    assert c.get_surface_data(image, c.COL_RADIUS) == "-60.0000"
    for col in (c.COL_RADIUS, c.COL_CONIC):
        assert _is_editable(editor, image, col)
    for col in (c.COL_THICKNESS, c.COL_MATERIAL, c.COL_SEMI_DIAMETER):
        assert not _is_editable(editor, image, col)
    # The row the image used to occupy is an ordinary surface now.
    for col in (c.COL_THICKNESS, c.COL_MATERIAL, c.COL_SEMI_DIAMETER):
        assert _is_editable(editor, old_image, col)
    editor.deleteLater()


def test_image_radius_edit_undoes_and_redoes(highlighting_connector):
    c = highlighting_connector
    image = c.get_surface_count() - 1
    c.set_surface_data(image, c.COL_RADIUS, "-80")

    c.undo()
    assert c.get_surface_data(image, c.COL_RADIUS) == "inf"
    assert float(c.get_optic().surfaces[image].geometry.radius) == float("inf")

    c.redo()
    assert c.get_surface_data(image, c.COL_RADIUS) == "-80.0000"
    assert float(c.get_optic().surfaces[image].geometry.radius) == pytest.approx(-80.0)
