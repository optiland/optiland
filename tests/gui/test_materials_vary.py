"""Vary (off/model/substitute), Make real and the finder job of the service."""

from __future__ import annotations

import pytest
from PySide6.QtCore import QCoreApplication, QEvent

import optiland.backend as be
from optiland.materials import AbbeMaterial
from optiland.samples.objectives import CookeTriplet
from optiland_gui.optiland_connector import OptilandConnector
from optiland_gui.services.materials_model import (
    FinderRequest,
    GlassKind,
    GlassRef,
    Palette,
)
from optiland_gui.services.materials_service import MaterialsService
from tests.gui.test_calculation_jobs import wait_for

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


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


def _glass_vars(connector, surface):
    return [
        v
        for v in connector.get_optimization_variables()
        if v.get("surface_number") == surface
        and v["type"] in ("index", "abbe", "material")
    ]


def test_vary_model_replaces_glass_and_adds_variables(service, connector):
    nd = service.rows()[0].ref.nd
    service.set_vary(1, "model")
    material = connector.get_optic().surfaces[1].material_post
    assert isinstance(material, AbbeMaterial)
    assert be.to_numpy(material.n(0.5875618)).item() == pytest.approx(nd, abs=1e-4)
    assert sorted(v["type"] for v in _glass_vars(connector, 1)) == ["abbe", "index"]
    row = next(r for r in service.rows() if r.surface == 1)
    assert row.vary == "model" and row.ref.kind is GlassKind.MODEL
    connector.undo()  # glass, variables and vary mode go back together
    assert not _glass_vars(connector, 1)
    assert connector.get_optic().surfaces[1].material_post.name == "SK16"
    assert service.capture()["vary"] == {}


def test_vary_substitute_tracks_palette(service, connector):
    service.set_palette(Palette(catalogs=("schott",)))
    service.set_vary(3, "substitute")
    (var,) = _glass_vars(connector, 3)
    assert var["type"] == "material"
    assert "N-BK7" in var["glass_selection"]
    assert "S-BAH10" not in var["glass_selection"]  # ohara
    service.set_palette(Palette(catalogs=("schott", "ohara")))
    (var,) = _glass_vars(connector, 3)
    assert "S-BAH10" in var["glass_selection"]
    service.set_vary(3, "off")
    assert not _glass_vars(connector, 3)


def test_vary_validation(service):
    with pytest.raises(ValueError):
        service.set_vary(1, "bogus")
    with pytest.raises(ValueError):
        service.set_vary(99, "model")


def test_make_real_lists_eight_near_glasses(service):
    service.set_vary(1, "model")
    refs = service.make_real(1)
    assert len(refs) == 8
    nd, vd = service.rows()[0].ref.nd, service.rows()[0].ref.vd
    assert abs(refs[0].nd - nd) < 0.02 and abs(refs[0].vd - vd) < 4
    with pytest.raises(ValueError):
        service.make_real(3)  # catalog glass, not a model


def test_finder_runs_in_worker_and_signals(qapp, service):
    palette = Palette(catalogs=("schott",))
    got, busy = [], []
    service.finderReady.connect(got.append)
    service.busyChanged.connect(busy.append)
    service.run_finder(FinderRequest((1, 3), 0, palette, 5))
    wait_for(qapp, lambda: got, timeout=30)
    assert len(got[0]) == 5
    assert busy[0] is True and busy[-1] is False
    assert all(isinstance(r, GlassRef) for r in got[0][0].refs)
