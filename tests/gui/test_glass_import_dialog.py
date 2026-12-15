"""Tests for the glass import dialog (always on a temporary library)."""

from __future__ import annotations

import pytest

from optiland.materials.registry import MaterialRegistry
from optiland_gui.widgets.glass_import_dialog import GlassImportDialog

CSV = "wavelength_um,n\n0.4,1.60\n0.5,1.58\n0.6,1.57\n0.7,1.565\n"


@pytest.fixture()
def dialog(qapp, tmp_path):
    d = GlassImportDialog(root=tmp_path / "lib", registry=MaterialRegistry())
    yield d
    d.close()


def load(qapp, dialog, path):
    dialog.path_edit.setText(str(path))
    dialog.start_parse(str(path))
    dialog.wait()
    qapp.processEvents()


def test_csv_preview_plot_and_commit(qapp, dialog, tmp_path):
    f = tmp_path / "mine.csv"
    f.write_text(CSV)
    load(qapp, dialog, f)
    assert dialog.table.rowCount() == 1
    assert dialog.table.item(0, 0).text() == "mine"
    assert dialog.plot.has_curve
    assert dialog.catalog_edit.text() == "mine"
    assert dialog.import_button.isEnabled()
    changed = []
    dialog.catalogChanged.connect(changed.append)
    dialog.catalog_edit.setText("userset")
    dialog.commit()
    assert (tmp_path / "lib" / "userset" / "mine.yml").is_file()
    assert changed == ["userset"]


def test_bad_file_reports_error_and_disables_import(qapp, dialog, tmp_path):
    f = tmp_path / "bad.csv"
    f.write_text("nothing here\n")
    load(qapp, dialog, f)
    assert dialog.last_error
    assert dialog.table.rowCount() == 0
    assert not dialog.import_button.isEnabled()
    assert "Could not read" in dialog.status.text()


def test_import_needs_catalog_name(qapp, dialog, tmp_path):
    f = tmp_path / "g.csv"
    f.write_text(CSV)
    load(qapp, dialog, f)
    dialog.catalog_edit.setText("")
    assert not dialog.import_button.isEnabled()
    dialog.commit()
    assert not (tmp_path / "lib").exists()


def test_agf_import_lists_glasses(qapp, dialog, tmp_path):
    f = tmp_path / "cat.agf"
    f.write_text(
        "NM A 2 517642.251 1.5168 64.17 0 0 1 0 0 0\nLD 0.3 2.5\n"
        "CD 1.03961212 0.00600069867 0.231792344 0.0200179144 1.01046945 103.560653\n"
        "NM B 2 517642.251 1.5168 64.17 0 0 1 0 0 0\nLD 0.3 2.5\n"
        "CD 1.03961212 0.00600069867 0.231792344 0.0200179144 1.01046945 103.560653\n"
    )
    load(qapp, dialog, f)
    assert dialog.table.rowCount() == 2
    dialog.table.selectRow(1)
    dialog.commit()
    written = sorted(p.name for p in (tmp_path / "lib" / "cat").glob("*.yml"))
    assert written == ["B.yml"]
