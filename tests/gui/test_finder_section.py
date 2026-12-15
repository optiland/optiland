"""Finder section and Make real box widgets."""

from __future__ import annotations

import pytest
from PySide6.QtCore import QCoreApplication, QEvent, Qt

from optiland.samples.objectives import CookeTriplet
from optiland_gui.optiland_connector import OptilandConnector
from optiland_gui.services.materials_model import (
    FinderCandidate,
    GlassKind,
    GlassRef,
    PreviewResult,
)
from optiland_gui.services.materials_service import MaterialsService
from optiland_gui.widgets.finder_section import (
    FinderSection,
    MakeRealBox,
    headline_delta,
    sort_candidates,
)
from optiland_gui.widgets.glass_card import GlassCard

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


@pytest.fixture
def service(qapp):
    c = OptilandConnector()
    c.load_optic_from_object(CookeTriplet())
    svc = MaterialsService(c)
    yield svc
    svc.shutdown()
    c.calculation_jobs.shutdown()
    c.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def _cand(a, b, res, ratio, delta=None):
    refs = (
        GlassRef(GlassKind.CATALOG, a, "schott"),
        GlassRef(GlassKind.CATALOG, b, "schott"),
    )
    preview = None
    if delta is not None:
        preview = PreviewResult(
            0, "RMS", 1.0, 1.0 + delta, 0, 0, 0, None, True, False, (), None
        )
    return FinderCandidate(refs, (0.03, -0.01), res, ratio, preview)


def test_sort_modes():
    cs = [
        _cand("A", "B", 3e-3, 1.0, 0.5),
        _cand("C", "D", 1e-3, 3.0, -0.2),
        _cand("E", "F", -2e-3, 2.0),
    ]
    names = lambda mode: [c.refs[0].name for c in sort_candidates(cs, mode)]  # noqa: E731
    assert names("Residual") == ["C", "E", "A"]
    assert names("Power ratio") == ["A", "E", "C"]
    assert names("Headline Δ") == ["C", "A", "E"]  # no preview sorts last
    assert headline_delta(None) is None


def test_defaults_are_focused_plus_neighbours(service):
    section = FinderSection(service)
    service.focus_surface(3)
    assert section.selected_surfaces() == (1, 3, 5)
    assert section.run_button.isEnabled()
    service.focus_surface(1)
    assert len(section.selected_surfaces()) == 3
    assert 1 in section.selected_surfaces()


def test_run_requires_two_or_three(service):
    section = FinderSection(service)
    service.focus_surface(3)
    section.elements.item(0).setCheckState(Qt.CheckState.Unchecked)
    section.elements.item(1).setCheckState(Qt.CheckState.Unchecked)
    assert len(section.selected_surfaces()) == 1
    assert not section.run_button.isEnabled()


def test_results_sort_toggle_and_apply(service, monkeypatch):
    section = FinderSection(service)
    service.focus_surface(3)
    section._surfaces = (1, 3)
    section.set_candidates([_cand("A", "B", 3e-3, 1.0), _cand("C", "D", 1e-3, 3.0)])
    assert section.table.rowCount() == 2
    assert section.table.item(0, 0).text() == "C + D"
    section.sort_combo.setCurrentText("Power ratio")
    assert section.table.item(0, 0).text() == "A + B"
    section.table.selectRow(0)
    calls = []
    monkeypatch.setattr(
        service, "apply", lambda swaps, powers=None: calls.append((swaps, powers))
    )
    section.apply_selected()
    swaps, powers = calls[0]
    assert [s for s, _ in swaps] == [1, 3] and powers == [(1, 0.03), (3, -0.01)]


def test_apply_reports_unavailable_engine(service):
    section = FinderSection(service)
    service.focus_surface(3)
    section._surfaces = (1, 3)
    section.set_candidates([_cand("N-BK7", "N-F2", 1e-3, 1.0)])
    section.table.selectRow(0)
    section.apply_selected()  # W5 engine absent: message, no crash
    assert section.status.text()


def test_optimize_link_and_partners_button(service, qapp):
    section = FinderSection(service)
    card = GlassCard(service)
    fired = []
    section.optimizeRequested.connect(lambda: fired.append(1))
    section.optimize_button.click()
    assert fired
    assert card.partners_button.isEnabled()
    card.partnersRequested.connect(section.find_partners)
    service.focus_surface(3)
    ran = []
    service.run_finder = lambda request: ran.append(request)
    card.partners_button.click()
    assert ran and ran[0].surfaces == (1, 3, 5)


def test_make_real_box_lists_for_model_rows(service):
    box = MakeRealBox(service)
    service.focus_surface(1)
    assert box.isHidden()
    service.set_vary(1, "model")
    assert not box.isHidden() and box.list.count() == 8
    service.focus_surface(3)
    assert box.isHidden()
    service.focus_surface(1)
    box.list.setCurrentRow(1)
    chosen = box._refs[1].name
    box.apply_selected()
    assert service.rows()[0].ref.name == chosen
