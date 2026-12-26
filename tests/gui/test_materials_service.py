"""MaterialsService: rows, flags, selection sync, palette, apply, GUI state."""

from __future__ import annotations

import pytest
from PySide6.QtCore import QCoreApplication, QEvent

import optiland.backend as be
from optiland.samples.objectives import CookeTriplet
from optiland_gui.optiland_connector import OptilandConnector
from optiland_gui.services.glass_substitution import element_power
from optiland_gui.services.materials_model import (
    Compensation,
    GlassKind,
    GlassRef,
    Palette,
    RowFlag,
)
from optiland_gui.services.materials_service import MaterialsService
from optiland_gui.surface_interaction import SurfaceInteractionState
from tests.gui.test_calculation_jobs import wait_for
from tests.utils import assert_allclose


@pytest.fixture
def connector(qapp):
    c = OptilandConnector()
    c.load_optic_from_object(CookeTriplet())
    yield c
    c.calculation_jobs.shutdown()
    c.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


@pytest.fixture
def service(connector):
    svc = MaterialsService(connector)
    yield svc
    svc.shutdown()


def glass_rows(service):
    return [r for r in service.rows() if r.ref.kind is GlassKind.CATALOG]


def test_rows_pair_glass_surfaces_and_mute_air(service):
    rows = service.rows()
    assert [r.surface for r in rows] == [1, 2, 3, 4, 5, 6]
    glass = glass_rows(service)
    assert [r.surface for r in glass] == [1, 3, 5]
    assert glass[0].element == (1, 2)
    assert {r.ref.kind for r in rows} - {GlassKind.CATALOG} == {GlassKind.AIR}
    assert all(
        r.element is None and r.power is None for r in rows if not r.substitutable
    )


def test_element_power_matches_thin_lens(service):
    first = glass_rows(service)[0]
    optic = service._optic()
    n = be.to_numpy(optic.surfaces[1].material_post.n(0.55)).item()
    r1, r2 = optic.surfaces[1].geometry.radius, optic.surfaces[2].geometry.radius
    expected = (n - 1.0) * (1.0 / float(r1) - 1.0 / float(r2))
    assert first.power == pytest.approx(expected, rel=1e-6)
    assert first.power > 0 and glass_rows(service)[1].power < 0


def test_bare_name_in_two_catalogs_is_ambiguous(service):
    flags = {r.surface: r.flags for r in glass_rows(service)}
    assert flags[3] & RowFlag.AMBIGUOUS  # bare "F2": cdgm, hikari and schott
    assert not flags[1] & RowFlag.AMBIGUOUS  # "SK16" exists only in hikari
    assert not (flags[1] & RowFlag.CONFIG_VARIES)


def test_catalog_qualified_material_is_not_ambiguous(service, connector):
    service.set_compensation(Compensation.RAW)
    ref = GlassRef(GlassKind.CATALOG, "F2", "schott")
    service.apply([(3, ref)])
    row = glass_rows(service)[1]
    assert not (row.flags & RowFlag.AMBIGUOUS)
    assert row.ref.catalog == "schott"


def test_out_of_range_flag(service):
    optic = service._optic()
    optic.wavelengths.add(12.0)
    service._invalidate()
    assert all(r.flags & RowFlag.OUT_OF_RANGE for r in glass_rows(service))


def test_solve_locked_flag(service):
    optic = service._optic()
    optic.pickups.add(1, "radius", 2, scale=-1)
    service._invalidate()
    flags = {r.surface: r.flags for r in glass_rows(service)}
    assert flags[1] & RowFlag.SOLVE_LOCKED
    assert not flags[5] & RowFlag.SOLVE_LOCKED


def test_default_palette_follows_design_then_user_choice(service):
    assert set(service.palette().catalogs) == {"hikari", "schott"}
    chosen = Palette(catalogs=("ohara",))
    service.set_palette(chosen)
    assert service.palette() == chosen


def test_palette_edit_is_one_gui_undo_step(service, connector):
    before = service.palette()
    service.set_palette(Palette(catalogs=("hoya",)))
    assert connector._undo_redo_manager.can_undo()
    connector.undo()
    assert service.palette() == before
    connector.redo()
    assert service.palette().catalogs == ("hoya",)


def test_focus_syncs_selection_both_ways(service, connector):
    state = SurfaceInteractionState()
    state.sync_document(connector.get_optic())
    service.attach_surface_interaction(state)
    seen = []
    service.focusChanged.connect(seen.append)
    service.focus_surface(3)
    assert [s.__class__ for s in state.selected_surfaces] and (
        state.index_of(state.selected_surfaces[0]) == 3
    )
    state.set_selected_indices([5])
    assert service.focused_surface() == 5
    state.set_selected_indices([])
    assert service.focused_surface() is None
    assert seen == [3, 5, None]


def test_candidate_signal(service):
    ref = GlassRef(GlassKind.CATALOG, "N-BK7", "schott")
    seen = []
    service.candidateChanged.connect(seen.append)
    service.set_candidate(ref)
    service.set_candidate(ref)
    assert seen == [ref] and service.candidate() == ref


def test_default_settings_keep_power_and_refocus(service, connector):
    assert service.effective_compensation() is Compensation.POWER_REFOCUS
    assert service.power_refocus_available()
    optic = connector.get_optic()
    before = element_power(optic, 1)
    gap = optic.surfaces[-2].thickness
    service.apply([(1, GlassRef(GlassKind.CATALOG, "N-BK7", "schott"))])
    optic = connector.get_optic()
    assert service.last_apply_label.startswith("Glass: S1")
    assert_allclose(element_power(optic, 1), before, rtol=0, atol=1e-9)
    assert optic.surfaces[-2].thickness != gap
    connector.undo()
    assert connector.get_optic().surfaces[-2].thickness == gap
    assert not connector._undo_redo_manager.can_undo()


def test_apply_with_target_powers_is_one_undo_step(service, connector):
    target = 1.1 * element_power(connector.get_optic(), 3)
    service.apply([], powers=[(3, target)])
    assert_allclose(element_power(connector.get_optic(), 3), target, rtol=0, atol=1e-9)
    connector.undo()
    assert not connector._undo_redo_manager.can_undo()


@pytest.fixture
def captured(service, monkeypatch):
    """Capture client requests instead of tracing."""
    sent = []
    client = service._preview_client()
    monkeypatch.setattr(client, "request", sent.append)
    return sent


def test_request_preview_builds_request_for_worker(service, captured):
    ref = GlassRef(GlassKind.CATALOG, "N-BK7", "schott")
    request = service.request_preview([(1, ref)], fidelity="coarse")
    assert captured == [request]
    assert request.compensation is Compensation.POWER_REFOCUS
    assert request.fidelity == "coarse" and request.swaps == ((1, ref),)
    service.set_compensation(Compensation.RAW)
    assert service.request_preview([(1, ref)]).compensation is Compensation.RAW


def test_request_preview_refuses_air_and_empty(service, captured):
    seen = []
    service.previewReady.connect(seen.append)
    ref = GlassRef(GlassKind.CATALOG, "N-BK7", "schott")
    assert service.request_preview([(2, ref)]) is None
    assert service.request_preview([]) is None
    assert captured == [] and seen == [None, None]


def test_set_candidate_requests_full_preview_when_focused(service, captured):
    ref = GlassRef(GlassKind.CATALOG, "N-BK7", "schott")
    service.set_candidate(ref)  # nothing focused: no request
    assert captured == []
    service.set_candidate(None)
    service.focus_surface(3)
    service.set_candidate(ref)
    assert [(r.fidelity, r.swaps) for r in captured] == [("full", ((3, ref),))]


def test_warm_up_result_is_not_announced(service, captured):
    seen = []
    service.previewReady.connect(seen.append)
    service.warm_up()
    assert len(captured) == 1 and captured[0].compensation is Compensation.RAW
    service._on_preview_result(object())
    assert seen == []
    service._on_preview_result("real")
    assert seen == ["real"]


def test_heavy_forwarded(service):
    seen = []
    service.heavyChanged.connect(lambda h, r: seen.append(h))
    assert not service.heavy
    service._preview_client()._set_heavy(0.5)
    assert service.heavy and "500 ms" in service.heavy_reason and seen == [True]


def test_real_worker_preview_never_traces_on_main_thread(service, qapp, monkeypatch):
    import optiland.optic.optic as optic_module

    def forbidden(*_a, **_k):
        raise AssertionError("trace on the GUI process")

    monkeypatch.setattr(optic_module.Optic, "trace", forbidden)
    seen = []
    service.previewReady.connect(seen.append)
    ref = GlassRef(GlassKind.CATALOG, "N-BK7", "schott")
    service.request_preview([(1, ref)], fidelity="coarse")
    wait_for(qapp, lambda: bool(seen), timeout=90)
    assert seen[0].error is None and seen[0].compensated
    assert seen[0].headline_name == "RMS spot"


def test_raw_apply_is_one_undo_step(service, connector):
    service.set_compensation(Compensation.RAW)
    optic = connector.get_optic()
    old_name = optic.surfaces[3].material_post.name
    ref = GlassRef(GlassKind.CATALOG, "N-SK16", "schott")
    service.apply([(3, ref)])
    assert service.last_apply_label == f"Glass: S3 {old_name} → N-SK16"
    assert connector.get_optic().surfaces[3].material_post.name == "N-SK16"
    connector.undo()
    assert connector.get_optic().surfaces[3].material_post.name == old_name
    assert not connector._undo_redo_manager.can_undo()


def test_apply_rejects_air_surface(service):
    service.set_compensation(Compensation.RAW)
    with pytest.raises(ValueError):
        service.apply([(2, GlassRef(GlassKind.CATALOG, "N-BK7", "schott"))])


def test_rows_changed_after_apply(service):
    service.set_compensation(Compensation.RAW)
    seen = []
    service.rowsChanged.connect(seen.append)
    service.apply([(1, GlassRef(GlassKind.CATALOG, "N-BK7", "schott"))])
    assert seen and seen[-1][0].ref.name == "N-BK7"


def test_gui_state_round_trip(service, connector):
    service.set_palette(Palette(catalogs=("hoya", "ohara")))
    service.set_compensation(Compensation.RAW)
    service.set_strip_visible(False)
    service.set_finder_settings({"surfaces": [1, 3]})
    data = connector.gui_state.capture()["materials"]
    service.restore(None)
    assert service.compensation() is Compensation.POWER_REFOCUS
    assert service.strip_visible() is None
    service.restore(data)
    assert service.capture() == {k: v for k, v in data.items() if k != "schema"}


def test_remap_surfaces_moves_and_drops_state(service):
    service._vary = {1: "model", 3: "substitute"}
    service._finder = {"surfaces": [1, 3]}
    removed = service.remap_surfaces({1: None, 3: 4, 4: 5})
    assert service._vary == {4: "substitute"}
    assert service._finder["surfaces"] == [4]
    assert removed == ["1 glass variable"]


def test_remap_on_connector_surface_insert(service, connector):
    service._vary = {3: "model"}
    connector.remap_surfaces({3: 4, 4: 5, 5: 6, 6: 7, 7: 8})
    assert service._vary == {4: "model"}


def test_reflective_surface_row_is_mirror_and_not_substitutable(service):
    from optiland.interactions.refractive_reflective_model import (
        RefractiveReflectiveModel,
    )

    surface = service._optic().surfaces[3]
    model = surface.interaction_model
    assert isinstance(model, RefractiveReflectiveModel)
    model.is_reflective = True
    service._invalidate()
    row = next(r for r in service.rows() if r.surface == 3)
    assert row.ref.kind is GlassKind.MIRROR
    assert not row.substitutable and row.element is None and row.power is None


def test_cemented_doublet_power_uses_each_glass_thin_lens(service):
    from optiland.materials import Material

    optic = service._optic()
    optic.surfaces[4].material_post = Material("N-BK7", catalog="schott")
    service._invalidate()
    rows = {r.surface: r for r in service.rows()}
    s = optic.surfaces

    def thin(k):
        n = be.to_numpy(s[k].material_post.n(0.55)).item()
        c1 = 1.0 / float(s[k].geometry.radius)
        c2 = 1.0 / float(s[k + 1].geometry.radius)
        return (n - 1.0) * (c1 - c2)

    assert rows[3].power == pytest.approx(thin(3), rel=1e-6)
    assert rows[4].power == pytest.approx(thin(4), rel=1e-6)


def test_remap_moves_or_clears_focus_and_candidate(service):
    seen = []
    service.focusChanged.connect(seen.append)
    service._focus = 3
    service.remap_surfaces({3: 4})
    assert service.focused_surface() == 4 and seen == [4]
    service.set_candidate(GlassRef(GlassKind.CATALOG, "N-BK7", "schott"))
    service.remap_surfaces({4: None})
    assert service.focused_surface() is None and seen == [4, None]
    assert service.candidate() is None
