"""System Properties pages: summaries, presets, swatches and the field map."""

from __future__ import annotations

import pytest
from PySide6.QtCore import Qt

from optiland.samples.objectives import CookeTriplet
from optiland_gui.optiland_connector import OptilandConnector
from optiland_gui.property_summaries import (
    FIELD_PRESETS,
    WAVELENGTH_PRESETS,
    aperture_derived,
    aperture_summary,
    fields_summary,
    format_number,
    line_name,
    wavelengths_summary,
)
from optiland_gui.system_properties_panel import (
    SUMMARY_ROLE,
    SystemPropertiesPanel,
)
from optiland_gui.widgets.field_map import FieldMap, normalise_field_points
from optiland_gui.widgets.spectrum_strip import (
    SpectrumStrip,
    wavelength_badge,
    wavelength_swatch,
    wavelength_to_rgb,
)


@pytest.fixture
def panel(qapp):
    connector = OptilandConnector()
    connector.load_optic_from_object(CookeTriplet())
    widget = SystemPropertiesPanel(connector)
    widget.load_properties()
    commits = []
    connector.document_state.committed.connect(commits.append)
    yield widget, connector, commits
    widget.deleteLater()
    connector.calculation_jobs.shutdown()
    connector.deleteLater()


def nav_summaries(widget):
    tree = widget.navTree
    return [
        tree.topLevelItem(i).data(0, SUMMARY_ROLE)
        for i in range(tree.topLevelItemCount())
    ]


def test_swatch_colour_mapping_follows_the_visible_spectrum(qapp):
    blue, green, red = (wavelength_to_rgb(v) for v in (0.45, 0.53, 0.65))
    assert blue[2] > blue[0] and blue[2] > blue[1]
    assert green[1] > green[0] and green[1] > green[2]
    assert red[0] > red[1] and red[0] > red[2]
    assert wavelength_to_rgb(0.30) is None
    assert wavelength_to_rgb(1.55) is None
    assert wavelength_badge(0.30) == "UV"
    assert wavelength_badge(1.55) == "IR"
    assert wavelength_badge(0.55) == ""
    # Edge intensity roll-off keeps the deep red darker than pure red.
    assert max(wavelength_to_rgb(0.74)) < 255
    assert not wavelength_swatch(0.55).isNull()
    assert not wavelength_swatch(10.0).isNull()


def test_spectrum_strip_widens_for_infrared_and_tracks_primary(qapp):
    strip = SpectrumStrip()
    assert strip.axis_range() == (0.380, 0.750)
    strip.set_wavelengths([1.0, 1.3, 1.55], primary=1)
    lo, hi = strip.axis_range()
    assert lo <= 0.380 and hi > 1.55
    assert strip.primary_index == 1 and strip.wavelengths == [1.0, 1.3, 1.55]
    strip.set_wavelengths([-1.0, 0.55])
    assert strip.wavelengths == [0.55]
    strip.grab()
    strip.deleteLater()


def test_summaries_describe_each_page(panel):
    widget, connector, _ = panel
    optic = connector.get_optic()
    assert aperture_summary(optic) == "EPD 10 mm"
    assert fields_summary(optic) == "3 fields · 20°"
    assert wavelengths_summary(optic) == "3 λ · 0.55 µm"
    assert nav_summaries(widget) == [
        "EPD 10 mm",
        "3 fields · 20°",
        "3 λ · 0.55 µm",
        "Ignored",
    ]
    optic.set_aperture("imageFNO", 4)
    assert aperture_summary(optic) == "f/4"
    assert line_name(0.5876) == "d" and line_name(0.55) is None
    assert format_number(0.123456789, 4) == "0.1235"
    assert format_number(10.0) == "10"
    assert format_number(float("inf")) == "∞"


def test_derived_values_follow_the_aperture(panel):
    widget, connector, commits = panel
    editor = widget.apertureEditor
    optic = connector.get_optic()
    derived = aperture_derived(optic)
    assert derived["epd"] == "10"
    assert float(derived["na_image"]) == pytest.approx(0.0995, abs=2e-3)
    # The object is at infinity: an object NA does not apply, so it is hidden.
    assert derived["na_object"] == "—"
    assert editor._tile_frames["na_object"].isHidden()
    assert not editor._tile_frames["epd"].isHidden()
    assert editor._tiles["epd"].text() == "10"
    assert editor.lblDerivedNote.text().startswith("Paraxial values")

    editor.spnApertureValue.setValue(12.5)
    editor.commit_pending()  # the 350 ms burst timer, fired now
    assert len(commits) == 1
    assert editor._tiles["epd"].text() == "12.5"
    assert nav_summaries(widget)[0] == "EPD 12.5 mm"
    assert float(editor._tiles["na_image"].text()) > 0.0995
    assert editor.spnApertureValue.suffix() == " mm"
    editor.cmbApertureType.setCurrentText("imageFNO")
    assert editor.spnApertureValue.prefix() == "f/"
    assert editor.spnApertureValue.suffix() == ""


def test_wavelength_preset_commits_once_and_sets_primary(panel):
    widget, connector, commits = panel
    editor = widget.wavelengthsEditor
    editor.apply_preset("F, d, C")
    waves = connector.get_optic().wavelengths
    assert [w.value for w in waves] == [0.4861, 0.5876, 0.6563]
    assert waves.primary_index == 1
    assert len(commits) == 1 and commits[0].affects_optics
    assert nav_summaries(widget)[2] == "3 λ · F,d,C"
    assert editor.tableWavelengths.rowCount() == 3
    assert editor.spectrumStrip.primary_index == 1
    editor.apply_preset("d (single)")
    assert waves.num_wavelengths == 1 and waves.primary_index == 0
    editor.apply_preset("no such preset")
    assert len(commits) == 2
    for preset in WAVELENGTH_PRESETS:
        assert 0 <= preset.primary < len(preset.values)


def test_wavelength_rows_get_swatches_and_stars(panel):
    widget, _, _ = panel
    editor = widget.wavelengthsEditor
    editor.apply_preset("SWIR")
    table = editor.tableWavelengths
    assert all(not table.item(r, 0).icon().isNull() for r in range(3))
    assert table.item(1, 2).text() == "Yes"
    assert not table.item(1, 2).icon().isNull()
    table.item(0, 0).setText("0.5500")
    assert not table.item(0, 0).icon().isNull()
    assert editor.spectrumStrip.wavelengths[0] == pytest.approx(0.55)


def test_wavelength_weight_edit_commits_once(panel):
    widget, connector, commits = panel
    editor = widget.wavelengthsEditor
    editor.tableWavelengths.item(0, 3).setText("0.5")
    editor.apply_table_wavelength_changes()
    assert connector.get_optic().wavelengths[0].weight == 0.5
    assert len(commits) == 1
    editor.tableWavelengths.item(0, 3).setText("-1")
    editor.apply_table_wavelength_changes()
    assert connector.get_optic().wavelengths[0].weight == 0.5
    assert len(commits) == 1


def test_field_preset_scales_to_the_current_field(panel):
    widget, connector, commits = panel
    editor = widget.fieldsEditor
    editor.apply_preset("0, 0.7, 1.0")
    fields = connector.get_optic().fields
    assert [f.y for f in fields] == [0.0, 14.0, 20.0]
    assert len(commits) == 1 and commits[0].affects_optics
    assert nav_summaries(widget)[1] == "3 fields · 20°"
    editor.apply_preset("0 to 1.0 in 6 steps")
    assert fields.num_fields == 6 and fields.max_y_field == pytest.approx(20.0)
    assert set(FIELD_PRESETS) >= {"0, 0.7, 1.0"}


def test_field_map_normalises_and_follows_table_edits(panel):
    widget, connector, commits = panel
    points, extent = normalise_field_points([(0, 0), (3, 4)])
    assert extent == 5.0 and points[1] == pytest.approx((0.6, 0.8))
    assert normalise_field_points([(0, 0)]) == ([(0.0, 0.0)], 0.0)

    editor = widget.fieldsEditor
    assert isinstance(editor.fieldMap, FieldMap)
    assert editor.fieldMap.points == [(0.0, 0.0), (0.0, 14.0), (0.0, 20.0)]
    assert editor.fieldMap.extent == 20.0
    editor.tableFields.item(2, 1).setText("10")
    assert editor.fieldMap.extent == 14.0  # draft shown before Apply
    assert not commits
    editor.fieldMap.grab()


def test_unchanged_cells_keep_exact_model_values(panel):
    widget, connector, commits = panel
    editor = widget.fieldsEditor
    field = connector.get_optic().fields[1]
    field.y = 0.123456789123
    editor.load_data()
    editor.apply_table_field_changes()
    assert field.y == 0.123456789123  # not rounded to the displayed text
    assert not commits
    editor.tableFields.item(1, 4).setText("0")
    editor.apply_table_field_changes()
    assert field.weight == 0 and field.y == 0.123456789123
    assert len(commits) == 1


def test_navigation_selection_and_keyboard_follow_the_stack(qapp, panel):
    widget, _, _ = panel
    widget.show()
    widget.navTree.setCurrentItem(widget.navTree.topLevelItem(2))
    assert widget.stackedWidget.currentWidget() is widget.wavelengthsEditor
    widget.navTree.setFocus()
    qapp.processEvents()
    assert widget.navTree.currentItem().data(0, Qt.ItemDataRole.DisplayRole) == (
        "Wavelengths"
    )
    widget.close()


def test_derived_note_flags_non_symmetric_systems(panel):
    widget, connector, _commits = panel
    editor = widget.apertureEditor
    optic = connector.get_optic()
    optic.surfaces[1].geometry.cs.rx = 0.01
    editor.refresh_derived()
    assert "not rotationally symmetric" in editor.lblDerivedNote.text()
