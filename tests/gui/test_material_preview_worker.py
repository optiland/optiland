"""Materials preview worker and latest-wins client."""

from __future__ import annotations

import math
import threading
from types import SimpleNamespace

import pytest

import optiland.backend as be
from optiland.samples.objectives import CookeTriplet
from optiland.samples.simple import CementedAchromat
from optiland_gui.services.calculation_jobs import CalculationJobs, DocumentState
from optiland_gui.services.job_records import (
    BackendConfig,
    CalculationCancelled,
    JobResult,
    OpticSnapshot,
)
from optiland_gui.services.material_preview_worker import prepare_material_preview
from optiland_gui.services.material_previews import MaterialPreviews
from optiland_gui.services.materials_model import (
    Compensation,
    GlassKind,
    GlassRef,
    PreviewRequest,
    PreviewResult,
)
from tests.gui.test_calculation_jobs import wait_for
from tests.utils import assert_allclose

BK7 = GlassRef(GlassKind.CATALOG, "N-BK7", "schott")
SF2 = GlassRef(GlassKind.CATALOG, "SF2", "schott")


@pytest.fixture(autouse=True)
def _numpy_backend():
    be.set_backend("numpy")
    yield
    be.set_backend("numpy")


def run(optic, request, **extra):
    snapshot = OpticSnapshot.capture(optic)
    out = prepare_material_preview(
        snapshot,
        {"request": request, **extra},
        lambda *a, **k: None,
        threading.Event(),
    )
    return out["result"]


def req(swaps, **kw):
    return PreviewRequest(generation=7, config=0, swaps=tuple(swaps), **kw)


@pytest.mark.parametrize("fidelity", ["coarse", "full"])
def test_triplet_swap_returns_finite_numbers(fidelity):
    result = run(CookeTriplet(), req([(1, BK7)], fidelity=fidelity))
    assert result.error is None and result.generation == 7
    assert result.headline_name == "RMS spot"
    assert result.compensated and result.coarse == (fidelity == "coarse")
    for value in (
        result.headline_before,
        result.headline_after,
        result.d_axial,
        result.d_lateral,
        result.d_secondary,
    ):
        assert math.isfinite(value)
    assert (result.wfe_after is None) == (fidelity == "coarse")
    if fidelity == "full":
        assert result.wfe_after > 0


def test_identity_swap_gives_zero_deltas():
    optic = CookeTriplet()
    same = GlassRef(GlassKind.CATALOG, "SK16", "hikari")
    result = run(optic, req([(1, same)], compensation=Compensation.RAW))
    assert_allclose(result.d_axial, 0.0, atol=1e-6)
    assert_allclose(result.d_lateral, 0.0, atol=1e-6)
    assert_allclose(result.headline_delta, 0.0, atol=1e-6)


def test_doublet_and_raw_mode():
    optic = CementedAchromat()
    compensated = run(optic, req([(2, BK7)]))
    raw = run(optic, req([(2, BK7)], compensation=Compensation.RAW))
    assert compensated.error is None and raw.error is None
    assert not raw.compensated
    assert not math.isclose(compensated.headline_after, raw.headline_after)


def test_notes_travel_with_result():
    optic = CookeTriplet()
    optic.pickups.add(1, "radius", 2, scale=-1)
    result = run(optic, req([(1, BK7)]))
    assert "power not held: S2 constrained" in result.notes


def test_error_path_never_raises():
    result = run(CookeTriplet(), req([(2, BK7)]))  # S2 is air after the lens
    assert result.error and "ValueError" in result.error
    result = run(CookeTriplet(), req([(1, GlassRef(GlassKind.MIRROR, "Mirror", None))]))
    assert result.error


def test_cancellation_propagates():
    event = threading.Event()
    event.set()
    with pytest.raises(CalculationCancelled):
        prepare_material_preview(
            OpticSnapshot.capture(CookeTriplet()),
            {"request": req([(1, BK7)])},
            lambda *a, **k: None,
            event,
        )


def test_numpy_forced_on_torch_snapshot():
    torch = pytest.importorskip("torch")  # noqa: F841
    be.set_backend("torch")
    be.set_precision("float64")
    try:
        snapshot = OpticSnapshot.capture(CookeTriplet())
    finally:
        be.set_backend("numpy")
    assert snapshot.backend.name == "torch"
    out = prepare_material_preview(
        snapshot,
        {"request": req([(1, BK7)])},
        lambda *a, **k: None,
        threading.Event(),
    )["result"]
    assert out.error is None
    assert BackendConfig.capture().name == "numpy"
    assert math.isfinite(out.headline_after)


def test_merit_headline_when_operands_defined():
    operands = [
        {"type": "f2", "target": 50.0, "weight": 1.0, "input_data": {}},
    ]
    metadata = {"f2": {}}
    result = run(
        CookeTriplet(),
        req([(1, BK7)]),
        operands=operands,
        operand_metadata=metadata,
    )
    assert result.error is None
    assert result.headline_name == "Merit"
    assert result.headline_after > result.headline_before >= 0.0


# --- client -----------------------------------------------------------------


@pytest.fixture
def client(qapp):
    state = DocumentState()
    jobs = CalculationJobs(state, cancel_grace_ms=50)
    optic = CookeTriplet()
    connector = SimpleNamespace(
        document_state=state,
        calculation_jobs=jobs,
        get_optic=lambda: optic,
        get_optimization_operands=lambda: [],
        _optimization_service=SimpleNamespace(OPERAND_METADATA={}),
    )
    previews = MaterialPreviews(connector)
    yield state, jobs, previews
    previews.cancel()
    jobs.shutdown()
    wait_for(qapp, lambda: jobs._process is None)


def _finish(jobs, previews, generation, status="succeeded", result_gen=None):
    request = previews._request
    payload = PreviewResult(
        generation=generation if result_gen is None else result_gen, coarse=True
    )
    previews._on_finished(
        JobResult(
            request,
            status,
            {"result": payload},
            current=jobs.is_current(request),
        )
    )


def test_client_latest_wins_and_stamps_generation(client, qapp, monkeypatch):
    state, jobs, previews = client
    monkeypatch.setattr(jobs, "_dispatch", lambda: None)
    seen, busy = [], []
    previews.resultReady.connect(seen.append)
    previews.busyChanged.connect(busy.append)
    previews.request(req([(1, BK7)]))
    previews.request(req([(1, SF2)]))  # replaces the unsent one
    assert busy == [True]
    wait_for(qapp, lambda: previews._request is not None)
    assert jobs._serial == 1
    sent = previews._request.parameters["request"]
    assert sent.swaps[0][1].name == "SF2"
    assert sent.generation == previews.generation
    _finish(jobs, previews, previews.generation)
    assert len(seen) == 1 and not previews.busy and busy == [True, False]


def test_client_drops_results_after_document_change(client, qapp, monkeypatch):
    state, jobs, previews = client
    monkeypatch.setattr(jobs, "_dispatch", lambda: None)
    seen = []
    previews.resultReady.connect(seen.append)
    previews.request(req([(1, BK7)]))
    wait_for(qapp, lambda: previews._request is not None)
    old = previews.generation
    request = previews._request
    state.change()
    assert previews.generation == old + 1 and previews._request is None
    previews._request = request  # a late result for the old request
    _finish(jobs, previews, old)
    assert seen == []


def test_client_rejects_result_with_stale_generation(client, qapp, monkeypatch):
    state, jobs, previews = client
    monkeypatch.setattr(jobs, "_dispatch", lambda: None)
    seen = []
    previews.resultReady.connect(seen.append)
    previews.request(req([(1, BK7)]))
    wait_for(qapp, lambda: previews._request is not None)
    _finish(jobs, previews, previews.generation, result_gen=previews.generation - 1)
    assert seen == []


def test_client_heavy_flag_and_throttle(client, qapp, monkeypatch):
    state, jobs, previews = client
    monkeypatch.setattr(jobs, "_dispatch", lambda: None)
    flips = []
    previews.heavyChanged.connect(lambda h, r: flips.append((h, r)))
    previews._set_heavy(0.4)
    assert previews.heavy and "400 ms" in previews.heavy_reason
    assert previews._interval() == pytest.approx(0.25)
    previews._set_heavy(0.05)
    assert not previews.heavy and previews.heavy_reason == ""
    assert [h for h, _ in flips] == [True, False]


def test_client_failure_surfaces_error_result(client, qapp, monkeypatch):
    state, jobs, previews = client
    monkeypatch.setattr(jobs, "_dispatch", lambda: None)
    seen = []
    previews.resultReady.connect(seen.append)
    previews.request(req([(1, BK7)]))
    wait_for(qapp, lambda: previews._request is not None)
    request = previews._request
    previews._on_finished(
        JobResult(request, "failed", error="boom", current=jobs.is_current(request))
    )
    assert seen and seen[0].error == "boom"
