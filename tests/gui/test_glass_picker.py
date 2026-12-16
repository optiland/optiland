"""Tests for the smart glass picker, its host and the surface glass apply."""

from __future__ import annotations

import math

import pandas as pd
import pytest
from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QLineEdit

from optiland.materials import Material
from optiland_gui.services.material_library import GlassIndex
from optiland_gui.services.materials_model import (
    GlassKind,
    GlassRef,
    Palette,
    PreviewResult,
)
from optiland_gui.widgets.glass_picker import (
    GlassPicker,
    attach_glass_picker,
    parse_query,
)

COLS = ["name", "catalog", "nd", "vd", "pgf", "dpgf", "lambda_min", "lambda_max"]
ROWS = [
    ("N-BK7", "schott", 1.5168, 64.17, 0.53, 0.0, 0.3, 2.5),
    ("N-SF11", "schott", 1.7847, 25.68, 0.62, 0.01, 0.3, 2.5),
    ("N-BK7", "mycat", 1.5168, 64.17, 0.53, 0.0, 0.3, 2.5),
    ("F2", "hoya", 1.62, 36.4, 0.58, 0.0, 0.4, 0.7),
    ("NOND", "schott", math.nan, math.nan, math.nan, math.nan, math.nan, math.nan),
]


@pytest.fixture()
def index():
    return GlassIndex(pd.DataFrame(ROWS, columns=COLS), user_catalogs=["mycat"])


@pytest.fixture()
def picker(qapp, index):
    p = GlassPicker(index, Palette(catalogs=("schott",)))
    yield p
    p.hide()
    p.deleteLater()


def names(picker):
    return [r.ref.name for r in picker.rows if r.ref]


def key(k, mod=Qt.NoModifier):
    return QKeyEvent(QEvent.KeyPress, k, mod)


def test_parse_query_kinds():
    assert parse_query("").kind == "empty"
    assert parse_query("Air").ref.kind is GlassKind.AIR
    assert parse_query("mirror").ref.kind is GlassKind.MIRROR
    ideal = parse_query("1.62")
    assert ideal.kind == "ideal" and ideal.ref.nd == 1.62
    assert parse_query("1").kind == "air"
    for text in ("1.62/36", "1.62,36", " 1.62 / 36.5 "):
        q = parse_query(text)
        assert q.kind == "model" and q.ref.nd == 1.62 and q.ref.vd in (36.0, 36.5)
    assert parse_query("N-BK7").kind == "name"
    assert parse_query("9/36").kind == "name"


def test_empty_query_sections(picker):
    cur = GlassRef(GlassKind.CATALOG, "N-BK7", "schott", 1.5168, 64.17)
    picker.set_recent([GlassRef(GlassKind.CATALOG, "F2", "hoya", 1.62, 36.4)])
    picker.open_for(2, cur)
    headers = [r.header for r in picker.rows if r.header]
    assert headers == ["Current", "Nearest in palette", "Recent"]
    assert picker.rows[1].ref.name == "N-BK7"
    nearest = [r.ref for r in picker.rows[3:-2] if r.ref]
    assert all(r.catalog == "schott" for r in nearest)
    assert ("N-BK7", "schott") not in [(r.name, r.catalog) for r in nearest]


def test_typed_special_rows(picker):
    picker.open_for(1, None)
    picker.set_query("1.62/36")
    assert (
        picker.rows[0].ref.kind is GlassKind.MODEL and "model" in picker.rows[0].badges
    )
    picker.set_query("air")
    assert picker.rows[0].ref.kind is GlassKind.AIR
    picker.set_query("mirror")
    assert picker.rows[0].ref.kind is GlassKind.MIRROR
    picker.set_query("1.7")
    assert picker.rows[0].ref.kind is GlassKind.IDEAL


def test_ranking_dim_and_badges(picker):
    picker.set_system_band((0.35, 0.65))
    picker.open_for(1, None, query="f2")
    row = picker.rows[0]
    assert row.ref.name == "F2" and row.dimmed  # hoya is outside the palette
    assert "out_of_range" in row.badges
    picker.set_query("n-bk7")
    kinds = [(r.ref.catalog, r.dimmed, r.badges) for r in picker.rows]
    assert kinds[0][0] == "schott" and not kinds[0][1]
    mycat = [k for k in kinds if k[0] == "mycat"][0]
    assert mycat[1] and "user" in mycat[2]
    picker.set_query("nond")
    assert "no_nd" in picker.rows[0].badges and picker.rows[0].ref.nd is None


def test_cap_at_50(qapp):
    rows = [(f"G{i}", "c", 1.5, 50.0, 0.5, 0.0, 0.3, 2.5) for i in range(200)]
    p = GlassPicker(GlassIndex(pd.DataFrame(rows, columns=COLS)))
    p.open_for(1, None, query="g")
    assert len(p.rows) == 50
    p.hide()


def test_keys_apply_cancel_and_tab(picker):
    applied, cancelled = [], []
    picker.glassApplied.connect(applied.append)
    picker.cancelled.connect(lambda: cancelled.append(1))
    picker.open_for(1, None, query="n-")
    first = picker.selected_ref()
    assert picker.handle_key(key(Qt.Key_Down))
    assert picker.selected_ref() != first
    assert picker.handle_key(key(Qt.Key_Tab))
    assert picker.catalog_filter is not None
    assert {r.ref.catalog for r in picker.rows} <= {picker.catalog_filter}
    assert picker.handle_key(key(Qt.Key_Return))
    assert len(applied) == 1 and not picker.isVisible()
    assert picker.recent and picker.recent[0].name == applied[0].name
    picker.open_for(1, None, query="n-")
    assert picker.handle_key(key(Qt.Key_Escape))
    assert cancelled and not picker.isVisible()
    assert not picker.handle_key(key(Qt.Key_A))


def test_enter_without_selection_falls_through(picker):
    picker.open_for(1, None, query="zzzzz")
    assert picker.selected_ref() is None
    assert picker.handle_key(key(Qt.Key_Return)) is False


def test_preview_callback_and_restore(qapp, picker):
    calls = []
    picker.set_preview_callback(lambda swaps, fid: calls.append((swaps, fid)))
    cur = GlassRef(GlassKind.CATALOG, "N-BK7", "schott", 1.5168, 64.17)
    picker.open_for(3, cur, query="sf11")
    picker._fire_preview()
    swaps, fidelity = calls[-1]
    assert fidelity == "coarse" and swaps[0][0] == 3 and swaps[0][1].name == "N-SF11"
    picker.receive_preview(PreviewResult(0, "Merit", 1.0, 0.75, coarse=True))
    assert "-0.25" in picker._headline.text()
    assert picker.selected_row().delta is not None
    picker.receive_preview(PreviewResult(0, "Merit", error="boom"))
    assert "—" in picker._headline.text()
    picker.hide()
    assert calls[-1] == ((), "coarse")


def test_ambiguous_badge_click_filters_name(picker):
    cur = GlassRef(GlassKind.CATALOG, "N-BK7", "schott", 1.5168, 64.17)
    picker.open_for(1, cur, ambiguous=True)
    row = next(
        i for i, r in enumerate(picker.rows) if r.ref and "ambiguous" in r.badges
    )
    assert picker.badge_rect(row, "ambiguous") is not None
    picker.filter_name("N-BK7")
    assert picker.name_filter == "N-BK7"
    assert sorted(r.ref.catalog for r in picker.rows) == ["mycat", "schott"]
    # A name that is not ambiguous in the index shows no badge.
    other = GlassRef(GlassKind.CATALOG, "F2", "hoya", 1.62, 36.4)
    picker.open_for(1, other, ambiguous=True)
    assert all("ambiguous" not in r.badges for r in picker.rows)


def test_open_in_materials_signal(picker):
    got = []
    picker.openInMaterials.connect(got.append)
    picker.open_for(1, None, query="f2")
    picker._open_button.click()
    assert got and got[0].name == "F2"


def test_host_keys_and_typing(qapp, picker):
    edit = QLineEdit()
    applied = []
    cur = GlassRef(GlassKind.CATALOG, "N-BK7", "schott", 1.5168, 64.17)
    attach_glass_picker(edit, picker, lambda: 1, lambda: (cur, False), applied.append)
    edit.show()
    qapp.sendEvent(edit, key(Qt.Key_F4))
    assert picker.isVisible()
    picker.hide()
    qapp.sendEvent(edit, key(Qt.Key_Space, Qt.ControlModifier))
    assert picker.isVisible()
    edit.setText("sf11")
    edit.textEdited.emit("sf11")
    assert picker.rows[0].ref.name == "N-SF11"
    qapp.sendEvent(edit, key(Qt.Key_Return))
    assert applied and applied[0].name == "N-SF11"
    edit.close()


def test_surface_glass_apply_stores_catalog_one_undo(highlighting_connector):
    c = highlighting_connector
    before_ref, bare = c.get_surface_glass(1)
    ref = GlassRef(GlassKind.CATALOG, "N-SF11", "schott")
    assert c.set_surface_glass(1, ref)
    mat = c.get_optic().surfaces.surfaces[1].material_post
    assert isinstance(mat, Material) and mat._catalog == "schott"
    assert mat.name == "N-SF11"
    c.undo()
    assert c.get_surface_glass(1)[0].name == before_ref.name
    c.redo()
    assert c.get_optic().surfaces.surfaces[1].material_post.name == "N-SF11"


def test_surface_glass_apply_air_mirror_model_and_legacy_typing(highlighting_connector):
    c = highlighting_connector
    assert c.set_surface_glass(1, GlassRef(GlassKind.MODEL, "Model", None, 1.62, 36.0))
    assert c.get_surface_glass(1)[0].kind is GlassKind.MODEL
    assert c.set_surface_glass(1, GlassRef(GlassKind.MIRROR, "Mirror", None))
    assert c.get_surface_glass(1)[0].kind is GlassKind.MIRROR
    assert c.set_surface_glass(1, GlassRef(GlassKind.AIR, "Air", None, 1.0))
    assert c.get_surface_glass(1)[0].kind is GlassKind.AIR
    # Legacy typed path is unchanged: bare name, no catalog.
    c.set_surface_data(1, c.COL_MATERIAL, "N-BK7")
    ref, bare = c.get_surface_glass(1)
    assert bare and ref.name == "N-BK7"
