"""WP2.4: live System Properties edits, validation and Inspector selection."""

from __future__ import annotations

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest

from optiland_gui.lens_editor import SURFACE_KINDS, surface_kind
from optiland_gui.optiland_connector import OptilandConnector
from optiland_gui.surface_inspector import SurfaceInspector
from optiland_gui.system_properties_panel import (
    BURST_MS,
    ApertureEditor,
    FieldsEditor,
    PolarizationEditor,
    WavelengthsEditor,
)


@pytest.fixture
def connector(qapp):
    return OptilandConnector()


def test_no_apply_buttons(connector):
    for editor in (
        ApertureEditor(connector),
        FieldsEditor(connector),
        WavelengthsEditor(connector),
        PolarizationEditor(connector),
    ):
        names = [n for n in vars(editor) if n.startswith("btnApply")]
        assert not names


def test_aperture_burst_is_one_undoable_commit(connector):
    editor = ApertureEditor(connector)
    editor.load_data()
    commits = []
    connector.document_state.committed.connect(commits.append)
    spin = editor.spnApertureValue
    assert editor._burst_timer.interval() == BURST_MS == 350
    for value in (11.0, 12.0, 13.0):  # a wheel burst
        spin.setValue(value)
    assert editor._burst_timer.isActive() and not commits
    assert connector.get_optic().aperture.value == 10.0
    editor._burst_timer.timeout.emit()  # the 350 ms timer, fired
    assert connector.get_optic().aperture.value == 13.0
    assert len(commits) == 1
    connector.undo()
    assert connector.get_optic().aperture.value == 10.0
    connector.redo()
    assert connector.get_optic().aperture.value == 13.0


def test_aperture_type_change_commits_at_once(connector):
    editor = ApertureEditor(connector)
    editor.load_data()
    editor.spnApertureValue.setValue(4.0)
    editor.cmbApertureType.setCurrentText("imageFNO")
    assert connector.get_optic().aperture.ap_type == "imageFNO"
    assert connector.get_optic().aperture.value == 4.0
    assert not editor._burst_timer.isActive()


@pytest.mark.parametrize("bad", [0.0, -3.0])
def test_invalid_aperture_is_never_applied_and_esc_restores(connector, bad):
    editor = ApertureEditor(connector)
    editor.load_data()
    commits = []
    connector.document_state.committed.connect(commits.append)
    editor.spnApertureValue.setValue(bad)
    editor.commit_pending()
    assert editor.spnApertureValue.property("invalid") is True
    assert editor.spnApertureValue.toolTip()
    assert connector.get_optic().aperture.value == 10.0 and not commits
    editor.restore_last_good()  # what Esc does
    assert editor.spnApertureValue.value() == 10.0
    assert editor.spnApertureValue.property("invalid") is False


def test_esc_shortcut_restores_the_last_good_value(connector, qapp):
    editor = ApertureEditor(connector)
    editor.show()
    try:
        editor.load_data()
        editor.spnApertureValue.setFocus()
        editor.spnApertureValue.setValue(-1.0)
        QTest.keyClick(editor.spnApertureValue, Qt.Key_Escape)
        assert editor.spnApertureValue.value() == 10.0
    finally:
        editor.close()
        editor.deleteLater()


def test_fields_cell_edit_commits_and_undoes(connector, qapp):
    editor = FieldsEditor(connector)
    editor.load_data()
    optic = connector.get_optic()
    before = [f.y for f in optic.fields]
    editor.add_field()  # add commits at once
    assert len(optic.fields.fields) == len(before) + 1
    editor.load_data()
    editor.tableFields.item(0, 1).setText("3")
    qapp.processEvents()
    assert connector.get_optic().fields.fields[0].y == 3.0
    connector.undo()
    assert connector.get_optic().fields.fields[0].y == before[0]
    connector.redo()
    assert connector.get_optic().fields.fields[0].y == 3.0
    connector.undo()
    connector.undo()
    assert len(connector.get_optic().fields.fields) == len(before)


def test_invalid_field_cell_is_flagged_not_applied(connector, qapp):
    editor = FieldsEditor(connector)
    editor.load_data()
    optic = connector.get_optic()
    original = optic.fields.fields[0].y
    editor.tableFields.item(0, 1).setText("abc")
    qapp.processEvents()
    assert optic.fields.fields[0].y == original
    assert editor.tableFields.item(0, 1).toolTip()
    editor.restore_last_good()
    assert not editor.tableFields.item(0, 1).toolTip()


def test_wavelength_edit_add_remove_undo(connector, qapp):
    editor = WavelengthsEditor(connector)
    editor.load_data()
    waves = lambda: [w.value for w in connector.get_optic().wavelengths]  # noqa: E731
    start = waves()
    editor.add_wavelength()
    assert len(waves()) == len(start) + 1
    editor.tableWavelengths.item(0, 0).setText("0.55")
    qapp.processEvents()
    assert waves()[0] == pytest.approx(0.55)
    connector.undo()
    assert waves()[0] == pytest.approx(start[0])
    connector.undo()
    assert waves() == start


def test_wavelength_rules_block_empty_and_primary_removal(connector):
    editor = WavelengthsEditor(connector)
    editor.load_data()
    editor.tableWavelengths.setCurrentCell(0, 0)
    editor.remove_wavelength()  # the only wavelength (and primary)
    assert len(connector.get_optic().wavelengths.wavelengths) == 1
    assert editor.btnRemoveWavelength.property("invalid") is True
    editor.add_wavelength()
    editor.tableWavelengths.setCurrentCell(0, 0)
    editor.remove_wavelength()  # primary of two
    assert len(connector.get_optic().wavelengths.wavelengths) == 2
    assert "primary" in editor.btnRemoveWavelength.toolTip()


def test_negative_wavelength_cell_is_never_applied(connector, qapp):
    editor = WavelengthsEditor(connector)
    editor.load_data()
    original = connector.get_optic().wavelengths[0].value
    editor.tableWavelengths.item(0, 0).setText("-1")
    qapp.processEvents()
    assert connector.get_optic().wavelengths[0].value == original
    assert editor.tableWavelengths.item(0, 0).toolTip()


def test_polarization_live_commit_undo_and_invalid(connector):
    editor = PolarizationEditor(connector)
    editor.load_data()
    optic = connector.get_optic()
    editor.cmbMode.setCurrentIndex(1)  # unpolarized: immediate
    assert getattr(optic.polarization, "is_polarized", None) is False
    connector.undo()
    assert connector.get_optic().polarization == "ignore"
    editor.load_data()
    editor.cmbMode.setCurrentIndex(2)  # polarized with Ex = Ey = 0
    assert editor.spnEx.property("invalid") is True
    assert connector.get_optic().polarization == "ignore"
    editor.spnEx.setValue(1.0)
    editor.commit_pending()
    assert connector.get_optic().polarization.is_polarized
    assert editor.spnEx.property("invalid") is False


def test_surface_kind_mapping():
    assert surface_kind("Object") == "object"
    assert surface_kind("Image") == "image"
    assert surface_kind("Stop (Standard)", True) == "stop"
    assert surface_kind("Standard") == "standard"
    assert surface_kind("Even_Asphere") == "asphere"
    assert surface_kind("Standard", is_reflective=True) == "mirror"
    assert surface_kind("Zernike") == "other"
    assert {
        surface_kind(t, m)
        for t, m in (
            ("Object", 0),
            ("Image", 0),
            ("Stop (X)", 0),
            ("Standard", 0),
            ("Asphere", 0),
            ("Standard", 1),
            ("Foo", 0),
        )
    } == set(SURFACE_KINDS)


def test_inspector_hint_strip_shrinks_and_restores(connector, qapp):
    inspector = SurfaceInspector(connector)
    inspector.show()
    try:
        inspector.set_surface(None)
        assert inspector.is_empty()
        assert inspector.maximumHeight() < 60
        seen = []
        inspector.emptyChanged.connect(seen.append)
        inspector.set_surface(1)
        assert not inspector.is_empty()
        assert inspector.maximumHeight() > 1000
        assert seen == [False]
    finally:
        inspector.close()
        inspector.deleteLater()


def test_surface_type_widget_properties_icon_clicked_alias(connector, qapp):
    from optiland_gui.lens_editor import SurfaceTypeWidget

    widget = SurfaceTypeWidget(
        1, {"display_text": "Standard", "is_changeable": True}, connector
    )
    seen = []
    widget.propertiesIconClicked.connect(lambda: seen.append("alias"))
    widget.inspectorRequested.emit()
    assert seen == ["alias"]
    widget.deleteLater()
