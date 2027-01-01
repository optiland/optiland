"""Tests for the decenter and tilt rows of the Surface Inspector.

The coordinate system stores tilts in radians; the Inspector shows and edits
them in degrees. Decenters are lens units in both places. The rows are
edit-only, and lens configurations reach the same values through their own
pose parameters, so they list each tilt and decenter once.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel

import optiland.backend as be
from optiland.coordinate_system import CoordinateSystem
from optiland.optic import Optic
from optiland_gui.configurations.model import ParameterKey
from optiland_gui.configurations.parameters import find_parameter, list_parameters
from optiland_gui.services import surface_parameters as sp
from optiland_gui.services.surface_links import value_link
from optiland_gui.services.surface_position import frame_name, position_descriptors
from optiland_gui.surface_inspector import SurfaceInspector
from tests.utils import assert_allclose

POSITION_KEYS = ["decenter_x", "decenter_y", "tilt_x", "tilt_y", "tilt_z"]
CS_ATTRIBUTE = {
    "decenter_x": "x",
    "decenter_y": "y",
    "tilt_x": "rx",
    "tilt_y": "ry",
    "tilt_z": "rz",
}
TILTS = ("tilt_x", "tilt_y", "tilt_z")
IMAGE = 3


def _optic() -> Optic:
    """Object, two lens surfaces and an image surface."""
    optic = Optic()
    optic.surfaces.add(index=0, radius=be.inf, thickness=be.inf)
    optic.surfaces.add(index=1, radius=50.0, thickness=5.0, material="N-BK7")
    optic.surfaces.add(index=2, radius=-50.0, thickness=45.0, is_stop=True)
    optic.surfaces.add(index=3)
    optic.set_aperture("EPD", 10.0)
    optic.fields.set_type("angle")
    optic.fields.add(y=0.0)
    optic.wavelengths.add(0.55, is_primary=True)
    return optic


def _cs(optic: Optic, row: int):
    return optic.surfaces.surfaces[row].geometry.cs


def _scalar(value) -> float:
    return float(be.to_numpy(value).reshape(-1)[0])


def _poses(optic: Optic, rows) -> list[tuple[float, ...]]:
    """Position and tilts of the coordinate systems of some surfaces."""
    attributes = ("x", "y", "z", "rx", "ry", "rz")
    return [tuple(_scalar(getattr(_cs(optic, r), a)) for a in attributes) for r in rows]


def _core_value(key: str, shown: float) -> float:
    """Value the coordinate system stores for a value shown in the Inspector."""
    return math.radians(shown) if key in TILTS else shown


def _pickup(optic: Optic, attribute: str, source: int, target: int) -> None:
    optic.pickups.add(
        source_surface_idx=source,
        attr_type=f"surfaces[i].geometry.cs.{attribute}",
        target_surface_idx=target,
        scale=1,
        offset=0,
    )


# ----------------------------------------------------------------------
# Descriptors (no Qt)
# ----------------------------------------------------------------------


def test_rows_follow_thickness_in_position_section(set_test_backend):
    optic = _optic()
    descriptors = sp.describe_surface(optic, 1)
    position = [d.key for d in descriptors if d.section == sp.SECTION_POSITION]
    assert position == ["thickness", *POSITION_KEYS]
    labels = [sp.get_descriptor(optic, 1, k).label for k in POSITION_KEYS]
    assert labels == ["Decenter X", "Decenter Y", "Tilt X", "Tilt Y", "Tilt Z"]
    units = [sp.get_descriptor(optic, 1, k).unit for k in POSITION_KEYS]
    assert units == ["mm", "mm", "deg", "deg", "deg"]
    assert all(sp.get_descriptor(optic, 1, k).editable for k in POSITION_KEYS)


def test_tooltips_name_the_frame_and_the_rotation_order(set_test_backend):
    optic = _optic()
    decenter = sp.get_descriptor(optic, 1, "decenter_x").tooltip
    tilt = sp.get_descriptor(optic, 1, "tilt_z").tooltip
    assert "surface's frame" in decenter
    assert "local" not in decenter
    assert "vertex" in tilt
    assert "X, Y, Z" in tilt


@pytest.mark.parametrize("key", POSITION_KEYS)
def test_rows_cannot_be_freed(set_test_backend, key):
    descriptor = sp.get_descriptor(_optic(), 1, key)
    assert not descriptor.can_free
    with pytest.raises(ValueError, match="cannot be a free parameter"):
        descriptor.variable_definition()


@pytest.mark.parametrize("key", POSITION_KEYS)
def test_write_read_round_trip(set_test_backend, key):
    optic = _optic()
    cs = _cs(optic, 1)
    before = {a: _scalar(getattr(cs, a)) for a in ("x", "y", "z", "rx", "ry", "rz")}
    descriptor = sp.get_descriptor(optic, 1, key)
    descriptor.setter(optic, 2.5)
    assert_allclose(descriptor.value(optic), 2.5)
    attribute = CS_ATTRIBUTE[key]
    assert_allclose(_scalar(getattr(cs, attribute)), _core_value(key, 2.5))
    for other, value in before.items():
        if other != attribute:
            assert _scalar(getattr(cs, other)) == value


@pytest.mark.parametrize("key", TILTS)
def test_core_radians_show_as_degrees(set_test_backend, key):
    optic = _optic()
    setattr(_cs(optic, 2), CS_ATTRIBUTE[key], be.array(math.pi / 6))
    assert_allclose(sp.get_descriptor(optic, 2, key).value(optic), 30.0)


def test_values_are_backend_arrays(set_test_backend):
    optic = _optic()
    sp.get_descriptor(optic, 1, "tilt_y").setter(optic, 1.0)
    assert be.is_array_like(_cs(optic, 1).ry)


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("key", POSITION_KEYS)
def test_non_finite_values_are_refused(set_test_backend, key, value):
    optic = _optic()
    descriptor = sp.get_descriptor(optic, 1, key)
    descriptor.setter(optic, 1.0)
    with pytest.raises(ValueError, match="must be finite"):
        descriptor.setter(optic, value)
    assert_allclose(descriptor.value(optic), 1.0)


def test_object_surface_has_no_rows(set_test_backend):
    optic = _optic()
    assert [d.key for d in sp.describe_surface(optic, 0)] == ["thickness"]
    assert position_descriptors(optic, 0) == []
    assert position_descriptors(optic, 9) == []


def test_image_surface_has_the_rows(set_test_backend):
    optic = _optic()
    assert [d.key for d in sp.describe_surface(optic, IMAGE)] == POSITION_KEYS
    sp.get_descriptor(optic, IMAGE, "tilt_x").setter(optic, 4.0)
    assert_allclose(_scalar(_cs(optic, IMAGE).rx), math.radians(4.0))


def test_surface_without_coordinate_system(set_test_backend):
    no_cs = SimpleNamespace(geometry=SimpleNamespace(cs=None))
    no_geometry = SimpleNamespace()
    optic = SimpleNamespace(
        surfaces=SimpleNamespace(surfaces=[no_cs, no_cs, no_geometry, no_cs])
    )
    assert position_descriptors(optic, 1) == []
    assert position_descriptors(optic, 2) == []
    assert frame_name(optic, 1) is None


def test_coordinate_system_removed_after_describing(set_test_backend):
    optic = _optic()
    descriptor = sp.get_descriptor(optic, 1, "tilt_x")
    optic.surfaces.surfaces[1].geometry.cs = None
    assert descriptor.value(optic) is None
    with pytest.raises(ValueError, match="no coordinate system"):
        descriptor.setter(optic, 1.0)


# ----------------------------------------------------------------------
# Frame
# ----------------------------------------------------------------------


def test_frame_is_global_without_a_reference(set_test_backend):
    optic = _optic()
    assert frame_name(optic, 1) == "Global axes"
    assert frame_name(optic, IMAGE) == "Global axes"
    assert frame_name(optic, 0) is None


def test_frame_of_another_surface(set_test_backend):
    optic = _optic()
    _cs(optic, 2).reference_cs = _cs(optic, 1)
    assert frame_name(optic, 2) == "Axes of surface 1"


def test_frame_of_a_separate_reference(set_test_backend):
    optic = _optic()
    _cs(optic, 2).reference_cs = CoordinateSystem(ry=0.1)
    assert frame_name(optic, 2) == "Axes of a reference frame"


# ----------------------------------------------------------------------
# Configurations and links
# ----------------------------------------------------------------------


def test_configurations_offer_each_tilt_and_decenter_once(set_test_backend):
    optic = _optic()
    pose = {
        (p.key.kind, p.key.name)
        for p in list_parameters(optic)
        if p.key.surface == 1 and p.key.name in POSITION_KEYS
    }
    assert pose == {
        ("pose", "tilt_x"),
        ("pose", "tilt_y"),
        ("pose", "decenter_x"),
        ("pose", "decenter_y"),
    }
    for key in POSITION_KEYS:
        assert find_parameter(optic, ParameterKey("surface", key, 1)) is None
    # Other Inspector values stay configurable.
    assert find_parameter(optic, ParameterKey("surface", "radius", 1)) is not None


@pytest.mark.parametrize("key", POSITION_KEYS)
def test_a_pickup_links_its_value(set_test_backend, key):
    optic = _optic()
    _pickup(optic, CS_ATTRIBUTE[key], source=1, target=2)
    assert value_link(optic, 2, key) is not None
    others = [k for k in POSITION_KEYS if k != key]
    assert all(value_link(optic, 2, k) is None for k in others)
    assert value_link(optic, 1, key) is None


def test_a_tilt_z_pickup_does_not_link_coefficients(set_test_backend):
    optic = _optic()
    _pickup(optic, "rz", source=1, target=2)
    assert value_link(optic, 2, "coeff:0") is None


# ----------------------------------------------------------------------
# Surface Inspector (real connector)
# ----------------------------------------------------------------------


def _notes(inspector: SurfaceInspector) -> list[str]:
    """Muted header texts: the surface type and the frame of the decenters."""
    return [
        label.text() for label in inspector.findChildren(QLabel, "InspectorSubtitle")
    ]


def _position_table(inspector: SurfaceInspector):
    table = inspector.tables[sp.SECTION_POSITION]
    return table, [d.key for d in table.descriptors]


@pytest.fixture
def inspector(highlighting_connector):
    inspector = SurfaceInspector(highlighting_connector)
    yield inspector
    inspector.close()


def test_inspector_shows_rows_in_position_section(set_test_backend, inspector):
    inspector.set_surface(1)
    table, keys = _position_table(inspector)
    assert keys == ["thickness", *POSITION_KEYS]
    assert table.item(keys.index("tilt_x"), 0).text() == "Tilt X"
    tilt_tip = table.item(keys.index("tilt_x"), 0).toolTip()
    assert tilt_tip.startswith("Tilt X (deg)\n")
    assert "X, Y, Z" in tilt_tip
    decenter_tip = table.item(keys.index("decenter_x"), 0).toolTip()
    assert decenter_tip.startswith("Decenter X (mm)\n")
    assert "surface's frame" in decenter_tip
    assert table.item(keys.index("tilt_y"), 1).text() == "0"
    for key in POSITION_KEYS:
        assert not table.cellWidget(keys.index(key), 4).isEnabled()
    assert "Global axes" in _notes(inspector)
    inspector.set_surface(0)
    _, object_keys = _position_table(inspector)
    assert object_keys == ["thickness"]
    assert not any("axes" in note.lower() for note in _notes(inspector))


def test_inspector_names_a_reference_frame(
    set_test_backend, highlighting_connector, inspector
):
    optic = highlighting_connector.get_optic()
    _cs(optic, 2).reference_cs = _cs(optic, 1)
    inspector.set_surface(2)
    assert "Axes of surface 1" in _notes(inspector)


def test_inspector_follows_a_new_reference_frame(
    set_test_backend, highlighting_connector, inspector
):
    optic = highlighting_connector.get_optic()
    inspector.set_surface(2)
    assert "Global axes" in _notes(inspector)
    _cs(optic, 2).reference_cs = _cs(optic, 1)
    inspector.refresh()
    assert "Axes of surface 1" in _notes(inspector)
    assert "Global axes" not in _notes(inspector)


@pytest.mark.parametrize("key", POSITION_KEYS)
def test_inspector_edit_is_undoable(
    set_test_backend, highlighting_connector, inspector, key
):
    connector = highlighting_connector
    inspector.set_surface(2)
    table, keys = _position_table(inspector)
    attribute = CS_ATTRIBUTE[key]
    z_before = _scalar(_cs(connector.get_optic(), 2).z)
    neighbours = _poses(connector.get_optic(), (1, IMAGE))
    cell = table.item(keys.index(key), 1)
    assert cell.flags() & Qt.ItemFlag.ItemIsEditable

    cell.setText("1.5")
    cs = _cs(connector.get_optic(), 2)
    assert_allclose(_scalar(getattr(cs, attribute)), _core_value(key, 1.5))
    assert_allclose(_scalar(cs.z), z_before)
    assert _poses(connector.get_optic(), (1, IMAGE)) == neighbours
    assert table.item(keys.index(key), 1).text() == "1.5"

    connector.undo()
    cs = _cs(connector.get_optic(), 2)
    assert_allclose(_scalar(getattr(cs, attribute)), 0.0)
    assert_allclose(_scalar(cs.z), z_before)
    connector.redo()
    cs = _cs(connector.get_optic(), 2)
    assert_allclose(_scalar(getattr(cs, attribute)), _core_value(key, 1.5))
    assert_allclose(_scalar(cs.z), z_before)


@pytest.mark.parametrize("text", ["tilted", "nan", "inf", "-inf"])
def test_invalid_text_leaves_tilt_alone(
    set_test_backend, highlighting_connector, inspector, text
):
    connector = highlighting_connector
    assert connector.set_surface_parameter(1, "tilt_y", 2.0)
    inspector.set_surface(1)
    table, keys = _position_table(inspector)
    table.item(keys.index("tilt_y"), 1).setText(text)
    assert_allclose(_scalar(_cs(connector.get_optic(), 1).ry), math.radians(2.0))


def test_connector_refuses_a_non_finite_tilt(set_test_backend, highlighting_connector):
    connector = highlighting_connector
    assert not connector.set_surface_parameter(1, "tilt_x", math.nan)
    assert _scalar(_cs(connector.get_optic(), 1).rx) == 0.0


@pytest.mark.parametrize("key", ["tilt_x", "tilt_z"])
def test_inspector_marks_a_tilt_that_a_pickup_sets(set_test_backend, qapp, key):
    from optiland_gui.optiland_connector import OptilandConnector

    optic = _optic()
    _pickup(optic, CS_ATTRIBUTE[key], source=1, target=2)
    connector = OptilandConnector()
    connector.load_optic_from_object(optic)
    inspector = SurfaceInspector(connector)
    try:
        inspector.set_surface(2)
        table, keys = _position_table(inspector)
        linked = table.item(keys.index(key), 1)
        assert "Follows surface 1" in linked.toolTip()
        assert not linked.flags() & Qt.ItemFlag.ItemIsEditable
        free = table.item(keys.index("tilt_y"), 1)
        assert free.flags() & Qt.ItemFlag.ItemIsEditable
    finally:
        inspector.close()
        connector.calculation_jobs.shutdown()


def test_inspector_edits_the_image_surface(
    set_test_backend, highlighting_connector, inspector
):
    connector = highlighting_connector
    inspector.set_surface(IMAGE)
    table, keys = _position_table(inspector)
    assert keys == POSITION_KEYS
    assert "Global axes" in _notes(inspector)
    table.item(keys.index("tilt_x"), 1).setText("3")
    assert_allclose(_scalar(_cs(connector.get_optic(), IMAGE).rx), math.radians(3.0))
    connector.undo()
    assert_allclose(_scalar(_cs(connector.get_optic(), IMAGE).rx), 0.0)


def _mirror_optic() -> Optic:
    """A lens, then a flat mirror that reflects back to the image surface."""
    optic = Optic()
    optic.surfaces.add(index=0, radius=be.inf, thickness=be.inf)
    optic.surfaces.add(index=1, radius=50.0, thickness=5.0, material="N-BK7")
    optic.surfaces.add(index=2, radius=-50.0, thickness=20.0, is_stop=True)
    optic.surfaces.add(index=3, material="mirror", thickness=-20.0)
    optic.surfaces.add(index=4)
    optic.set_aperture("EPD", 10.0)
    optic.fields.set_type("angle")
    optic.fields.add(y=0.0)
    optic.wavelengths.add(0.55, is_primary=True)
    return optic


@pytest.mark.parametrize("surface_type", ["zernike", "chebyshev"])
def test_inspector_folds_a_lens_with_a_normalized_surface(
    set_test_backend, qapp, surface_type
):
    # The paraxial pass that sizes normalized surfaces rejects a folded lens;
    # the edit must still apply.
    from optiland_gui.optiland_connector import OptilandConnector

    connector = OptilandConnector()
    connector.load_optic_from_object(_mirror_optic())
    connector.set_surface_type(1, surface_type)
    assert connector.get_optic().surfaces[1].surface_type == surface_type
    inspector = SurfaceInspector(connector)
    try:
        inspector.set_surface(3)
        table, keys = _position_table(inspector)
        table.item(keys.index("tilt_x"), 1).setText("45")
        assert_allclose(_scalar(_cs(connector.get_optic(), 3).rx), math.pi / 4)
        inspector.set_surface(4)
        table, keys = _position_table(inspector)
        table.item(keys.index("decenter_y"), 1).setText("2")
        assert_allclose(_scalar(_cs(connector.get_optic(), 4).y), 2.0)
        connector.undo()
        assert_allclose(_scalar(_cs(connector.get_optic(), 4).y), 0.0)
        assert_allclose(_scalar(_cs(connector.get_optic(), 3).rx), math.pi / 4)
    finally:
        inspector.close()
        connector.calculation_jobs.shutdown()


@pytest.mark.parametrize("surface_type", ["zernike", "chebyshev"])
def test_folded_lens_with_a_normalized_surface_opens_and_reaches_the_dash(
    set_test_backend, qapp, tmp_path, surface_type
):
    # A saved lens keeps its surface type, so the same paraxial pass runs again.
    from threading import Event

    from optiland.fileio import load_optiland_file, save_optiland_file
    from optiland_gui.optiland_connector import OptilandConnector
    from optiland_gui.services._dash_health import prepare_health
    from optiland_gui.services.job_records import OpticSnapshot
    from optiland_gui.services.model_initialization import initialize_loaded_optic

    connector = OptilandConnector()
    connector.load_optic_from_object(_mirror_optic())
    connector.set_surface_type(1, surface_type)
    try:
        assert connector.set_surface_parameter(3, "tilt_x", 45.0)
        path = tmp_path / "folded.json"
        save_optiland_file(connector.get_optic(), path)
    finally:
        connector.calculation_jobs.shutdown()

    loaded = initialize_loaded_optic(load_optiland_file(path))

    assert loaded.surfaces[1].surface_type == surface_type
    assert_allclose(_scalar(_cs(loaded, 3).rx), math.pi / 4)
    snapshot = OpticSnapshot.capture(loaded)
    assert prepare_health(snapshot, {}, lambda *_: None, Event())


def test_folding_is_refused_when_a_solve_needs_a_straight_axis(set_test_backend, qapp):
    from optiland_gui.optiland_connector import OptilandConnector

    optic = _mirror_optic()
    optic.solves.add("marginal_ray_height", 2, 0.0)
    connector = OptilandConnector()
    connector.load_optic_from_object(optic)
    connector.set_surface_type(1, "zernike")
    try:
        assert not connector.set_surface_parameter(3, "tilt_x", 45.0)
        assert _scalar(_cs(connector.get_optic(), 3).rx) == 0.0
    finally:
        connector.calculation_jobs.shutdown()
