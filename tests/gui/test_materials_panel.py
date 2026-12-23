"""Materials workspace: docks, fit at 1280x720, map host, palette and apply."""

from __future__ import annotations

import time

import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QSize
from PySide6.QtWidgets import QDockWidget

from optiland.samples.objectives import CookeTriplet
from optiland_gui.main_window import MainWindow
from optiland_gui.services.materials_model import Compensation, GlassKind, GlassRef
from optiland_gui.widgets.glass_map_fallback import GlassMapFallback


@pytest.fixture(scope="module")
def window(qapp):
    import os

    os.environ["OPTILAND_GUI_NO_WEBENGINE"] = "1"
    window = MainWindow()
    window.connector.load_optic_from_object(CookeTriplet())
    window.show()
    qapp.processEvents()
    yield window
    window.panel_manager.python_terminal.shutdown_kernel()
    window.connector.calculation_jobs.shutdown()
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and window.connector.calculation_jobs._process:
        qapp.processEvents()
    window._calculation_shutdown_complete = True
    window.close()
    window.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


@pytest.fixture
def panel(qapp, window):
    manager = window.panel_manager
    manager.activate_workspace("materials")
    qapp.processEvents()
    qapp.processEvents()
    yield manager.materials_panel
    manager.materials_service.restore(None)
    manager.materials_service.set_candidate(None)
    manager.materials_service.focus_surface(None)


def test_workspace_registered_and_sidebar_not_wip(window):
    manager = window.panel_manager
    assert "materials" in manager.workspaces
    assert "materials" not in manager.sidebar_content_widget._wip_buttons
    for key in ("design", "map", "card", "strip"):
        dock = getattr(manager, f"materials_{key}_dock")
        assert dock.widget().objectName() == "DockScrollArea"


def test_fits_1280_by_720(qapp, window, panel):
    window.resize(1280, 720)
    qapp.processEvents()
    hint = window.minimumSizeHint()
    assert hint.width() <= 1024 and hint.height() <= 640, hint
    assert window.size() == QSize(1280, 720)
    visible = [
        d
        for d in window.findChildren(QDockWidget)
        if d.isVisible() and d.objectName().startswith("Materials")
    ]
    assert {d.objectName() for d in visible} == {
        "MaterialsDesignDock",
        "MaterialsMapDock",
        "MaterialsCardDock",
    }  # the dispersion strip is collapsed below 800 px
    for dock in visible:
        assert window.rect().contains(dock.geometry()), dock.objectName()


def test_map_is_lazy_and_falls_back_headless(qapp, window):
    manager = window.panel_manager
    fresh = type(manager.materials_panel)(manager.connector, manager.materials_service)
    assert fresh.map_surface is None
    fresh.activate()
    fresh.activate()
    for _ in range(3):
        qapp.processEvents()
    assert isinstance(fresh.map_surface, GlassMapFallback)
    assert "OPTILAND_GUI_NO_WEBENGINE" in fresh.map_surface.notice_label.text()
    assert fresh.map_surface._scene["points"]


def test_scene_markers_follow_focus_and_projection(qapp, panel):
    service = panel.service
    assert [m["surface"] for m in panel._scene["markers"]] == [1, 3, 5]
    service.focus_surface(3)
    focused = {m["surface"]: m["focused"] for m in panel._scene["markers"]}
    assert focused == {1: False, 3: True, 5: False}
    panel.map_host.pgf_button.setChecked(True)
    assert panel.projection == "pgf_vd"
    assert panel._scene["normal_line"] is not None
    panel.map_host.nd_button.setChecked(True)
    assert panel._scene["normal_line"] is None


def test_design_table_syncs_focus(qapp, panel):
    table = panel.design_table
    assert table.table.rowCount() == 3  # glass rows only by default
    table.show_all.setChecked(True)
    assert table.table.rowCount() == 6
    table.show_all.setChecked(False)
    table.table.selectRow(1)
    assert panel.service.focused_surface() == 3
    panel.service.focus_surface(5)
    assert table.surface_at(table.table.currentRow()) == 5


def test_hud_and_card(qapp, panel):
    card = panel.card
    assert card.hud.text() == "Select a surface"
    panel.service.focus_surface(1)
    assert card.title.text() == "SK16"
    assert not card.apply_button.isEnabled()  # candidate equals current
    assert card.partners_button.isEnabled()  # finder enabled (W6)
    panel.service.set_candidate(GlassRef(GlassKind.CATALOG, "N-BK7", "schott"))
    assert card.apply_button.text() == "Apply to S1"
    assert card.apply_button.isEnabled()


def test_keep_power_is_available_with_live_preview(qapp, panel):
    button = panel.map_host.comp_button
    assert button.isEnabled() and button.isChecked()
    assert panel.service.effective_compensation() is Compensation.POWER_REFOCUS


def test_apply_works_with_default_settings(qapp, window, panel):
    service, card = panel.service, panel.card
    service.focus_surface(1)
    service.set_candidate(GlassRef(GlassKind.CATALOG, "N-BK7", "schott"))
    card.apply_button.click()
    assert card.message.text() == ""
    optic = window.connector.get_optic()
    assert optic.surfaces[1].material_post.name == "N-BK7"
    window.connector.undo()
    assert window.connector.get_optic().surfaces[1].material_post.name == "SK16"


def test_palette_popover_edit_is_undoable(qapp, window, panel):
    service = panel.service
    before = service.palette()
    panel.popover.populate({"schott": 171, "hoya": 190}, ("schott",))
    panel.popover.list.item(1).setCheckState(
        panel.popover.list.item(1).checkState().__class__.Checked
    )
    assert set(service.palette().catalogs) == {"schott", "hoya"}
    assert "2 catalogs" in panel.map_host.palette_button.text()
    window.connector.undo()
    assert service.palette() == before


def test_search_highlights_and_shortcut_focuses(qapp, panel):
    seen = []
    panel.map_surface.highlight = seen.append
    panel.map_host.search.setText("n-bk7")
    assert seen[-1] and all(
        k.endswith("N-BK7") or "N-BK7" in k.upper() for k in seen[-1]
    )
    panel.map_host.search.setText("")
    assert seen[-1] == []
    assert panel._shortcut.key().toString() == "/"


def test_open_picker_emits_signal(qapp, panel):
    seen = []
    panel.pickerRequested.connect(seen.append)
    panel.open_picker(3)
    assert seen == [3]
    assert panel._picker_surface == 3
    panel._picker.hide()


def test_state_round_trip_through_gui_registry(window, panel):
    service = panel.service
    service.set_compensation(Compensation.RAW)
    data = window.connector.gui_state.capture()
    assert data["materials"]["compensation"] == "raw"
    service.restore(None)
    assert service.compensation() is Compensation.POWER_REFOCUS
    window.connector.gui_state.restore(data)
    assert service.compensation() is Compensation.RAW


def test_state_survives_save_and_load(tmp_path, window, panel):
    service = panel.service
    service.set_compensation(Compensation.RAW)
    service._vary = {3: "model"}
    path = str(tmp_path / "lens.json")
    window.connector.save_optic_to_file(path)
    service.restore(None)
    window.connector.load_optic_from_file(path)
    assert service.compensation() is Compensation.RAW
    assert service._vary == {3: "model"}


def test_remap_on_surface_insert_and_delete(window, panel):
    service, connector = panel.service, window.connector
    service._vary = {3: "model"}
    try:
        connector.add_surface(2)
        assert service._vary == {4: "model"}
        connector.remove_surface(2)
        assert service._vary == {3: "model"}
        connector.remove_surface(3)
        assert service._vary == {}
    finally:
        connector.load_optic_from_object(CookeTriplet())


def test_fallback_requested_swaps_in_the_basic_map(qapp, window, panel):
    from optiland_gui.services.glass_map_surface import FakeMapSurface

    fake = FakeMapSurface()
    panel._install(fake)
    assert panel.map_surface is fake and fake.scene["points"]
    assert fake.drag_enabled is False
    fake.fallbackRequested.emit("no WebGL")
    assert isinstance(panel.map_surface, GlassMapFallback)
    assert "no WebGL" in panel.map_surface.notice_label.text()


def test_ambiguous_badge_in_table_and_badge_click_opens_picker(qapp, panel):
    table = panel.design_table
    row = next(i for i in range(table.table.rowCount()) if table.surface_at(i) == 3)
    badges = table.table.item(row, 6).data(
        __import__("optiland_gui.widgets.design_glass_table", fromlist=["x"]).BADGE_ROLE
    )
    assert badges[0][0] == "ambiguous" and badges[0][1] == "amber"
    table.table.cellClicked.emit(row, 6)
    assert panel._picker_surface == 3
    panel._picker.hide()


def test_dispersion_strip_curves(qapp, panel):
    service, strip = panel.service, panel.strip
    assert strip.curves() == []
    service.focus_surface(1)
    service.set_candidate(GlassRef(GlassKind.CATALOG, "N-BK7", "schott"))
    roles = [role for role, _ in strip.curves()]
    assert roles == ["current", "candidate"]
    n = strip.curves()[1][1]
    assert 1.50 < n.min() < n.max() < 1.55
    strip.mode_button.setChecked(True)
    assert (strip.curves()[1][1] < 0).all()  # normal dispersion: dn/dlambda < 0
    strip.mode_button.setChecked(False)


def test_strip_collapses_below_800_px_unless_user_chose(qapp, window):
    manager = window.panel_manager
    service = manager.materials_service
    window.resize(1280, 720)
    manager._materials_strip_remembered = None  # a first activation
    manager.activate_workspace("materials")
    qapp.processEvents()
    assert not manager.materials_strip_dock.isVisible()
    # A user toggle survives later activations.
    manager.materials_strip_dock.show()
    manager.activate_workspace("design")
    manager.activate_workspace("materials")
    qapp.processEvents()
    assert manager.materials_strip_dock.isVisible()
    manager.materials_strip_dock.hide()
    manager.activate_workspace("design")
    manager.activate_workspace("materials")
    qapp.processEvents()
    assert not manager.materials_strip_dock.isVisible()
    manager.activate_workspace("design")
    manager._materials_strip_remembered = None
    service.set_strip_visible(True)
    manager.activate_workspace("materials")
    qapp.processEvents()
    assert manager.materials_strip_dock.isVisible()
    service.restore(None)
    assert manager.materials_panel.strip_should_show(900)
    assert not manager.materials_panel.strip_should_show(720)


# -- live preview, hover and drag -------------------------------------------------


@pytest.fixture
def live(qapp, window, panel, monkeypatch):
    """A panel with a fake map and a capturing preview request."""
    from optiland_gui.services.glass_map_surface import FakeMapSurface

    service = panel.service
    requests = []

    def capture(swaps, *, fidelity="coarse", powers=None):
        requests.append((list(swaps), fidelity))

    monkeypatch.setattr(service, "request_preview", capture)
    fake = FakeMapSurface()
    panel._install(fake)
    yield panel, fake, requests
    panel._drag_pending = False
    if service._previews is not None:
        service._previews._heavy, service._previews._reason = False, ""
    panel._install(GlassMapFallback())


BK7 = GlassRef(GlassKind.CATALOG, "N-BK7", "schott")


def test_hud_shows_colour_chips_and_notes(qapp, panel):
    from optiland_gui.services.materials_model import PreviewResult

    service = panel.service
    service.focus_surface(1)
    good = PreviewResult(
        1,
        "RMS spot",
        0.02,
        0.01,
        0.1,
        -0.2,
        0.0,
        compensated=True,
        notes=("power not held: S2 constrained",),
    )
    service.previewReady.emit(good)
    text = panel.card.hud.text()
    assert _token("success-text") in text and "compensated (thin-lens)" in text
    assert "coarse" in text and "power not held" in text
    bad = PreviewResult(1, "RMS spot", 0.01, 0.02, coarse=False)
    service.previewReady.emit(bad)
    text = panel.card.hud.text()
    assert _token("danger-text") in text and "[raw]" in text and "coarse" not in text
    service.previewReady.emit(PreviewResult(1, error="boom"))
    assert "Preview failed: boom" in panel.card.hud.text()
    service.previewReady.emit(None)
    assert panel.card.hud.text() == "No preview yet"
    service.focus_surface(None)
    assert panel.card.hud.text() == "Select a surface"


def _token(name):
    from optiland_gui.theme.engine import current_theme

    return current_theme().token(name)


def test_drag_enabled_rules(qapp, live):
    panel, fake, _ = live
    service = panel.service
    assert fake.drag_enabled is False and "Select" in fake.drag_reason
    service.focus_surface(1)
    assert fake.drag_enabled is True
    service.focus_surface(2)  # air
    assert fake.drag_enabled is False
    service.focus_surface(1)
    panel.map_host.pgf_button.setChecked(True)
    assert fake.drag_enabled is False and "nd-Vd" in fake.drag_reason
    panel.map_host.nd_button.setChecked(True)
    assert fake.drag_enabled is True
    service._preview_client()._set_heavy(0.5)
    assert fake.drag_enabled is False and "500 ms" in fake.drag_reason


def test_hover_requests_coarse_preview_only_with_focus(qapp, live):
    panel, fake, requests = live
    key = "schott/N-BK7"
    fake.hovered.emit(key)
    assert requests == []
    panel.service.focus_surface(1)
    fake.hovered.emit(key)
    assert requests[-1][1] == "coarse" and requests[-1][0][0][1].name == "N-BK7"


def test_drag_previews_model_glass_then_snaps_without_applying(qapp, live):
    panel, fake, requests = live
    service = panel.service
    service.focus_surface(1)
    optic = panel.connector.get_optic()
    before = optic.surfaces[1].material_post.name
    fake.markerDragged.emit(1, 1.6, 55.0)
    swaps, fidelity = requests[-1]
    assert fidelity == "coarse"
    assert swaps[0][1].kind is GlassKind.MODEL and swaps[0][1].nd == 1.6
    fake.markerReleased.emit(1, 1.5168, 64.17)
    assert service.candidate().name == "N-BK7"
    assert requests[-1][1] == "full"
    assert panel.connector.get_optic().surfaces[1].material_post.name == before
    panel._apply_drag()  # Enter
    assert panel.connector.get_optic().surfaces[1].material_post.name == "N-BK7"
    panel.connector.undo()


def test_escape_reverts_drag_candidate(qapp, live):
    panel, fake, requests = live
    panel.service.focus_surface(1)
    fake.markerReleased.emit(1, 1.5168, 64.17)
    assert panel.service.candidate() is not None and panel._drag_pending
    panel._revert_drag()
    assert panel.service.candidate() is None and not panel._drag_pending
    panel._apply_drag()  # nothing to apply
    assert panel.connector.get_optic().surfaces[1].material_post.name == "SK16"


def test_picker_preview_callback_reaches_service(qapp, live):
    panel, _, requests = live
    panel.service.focus_surface(1)
    picker = panel._shared_picker()
    panel._on_picker_preview(((1, BK7),), "coarse")
    assert requests[-1] == ([(1, BK7)], "coarse")
    assert picker._preview_cb == panel._on_picker_preview


def test_card_refresh_keeps_one_row_per_property(qapp, panel):
    from optiland_gui.widgets.glass_card import FIELDS

    panel.service.focus_surface(3)
    card = panel.card
    for _ in range(3):
        card.refresh()
    qapp.processEvents()
    assert card.grid.count() == len(FIELDS) * 3
    labels = [
        w.text() for w in card.findChildren(type(card.title)) if w.parent() is card
    ]
    assert labels.count("nd") == 1 and labels.count("Vd") == 1
    panel.service.focus_surface(1)
    qapp.processEvents()
    assert card.grid.count() == len(FIELDS) * 3
    assert (
        len([w for w in card.findChildren(type(card.title)) if w.text() == "nd"]) == 1
    )


def test_empty_state_only_without_glass_rows(qapp, panel):
    table = panel.design_table
    assert table.table.isVisible() and not table.empty.isVisible()
    table.set_rows([])
    assert table.empty.isVisible() and not table.table.isVisible()
    table.set_rows(panel.service.rows())
    assert table.table.isVisible() and not table.empty.isVisible()


def test_design_table_shows_name_and_optics_without_scrolling(qapp, window, panel):
    window.resize(1280, 720)
    qapp.processEvents()
    view = panel.design_table.table
    header = view.horizontalHeader()
    visible = view.viewport().width()
    # The offscreen test font is wider than the real one: S, Glass and nd fit
    # entirely and Vd starts inside the viewport (screenshots show all four).
    for column in (0, 1, 2):
        assert header.sectionPosition(column) + header.sectionSize(column) <= visible
    assert header.sectionPosition(3) < visible
