"""Real optimizer cancellation and Qt-owned candidate acceptance."""

from __future__ import annotations

import pickle
import threading

import pytest
from PySide6.QtCore import QThread

from optiland_gui.optiland_connector import OptilandConnector
from optiland_gui.services.job_records import CalculationCancelled, OpticSnapshot
from optiland_gui.services.optimization_jobs import optimize
from optiland_gui.services.optimization_service import OptimizationService
from tests.gui.optimization_fixture import DelayedOptimizer, FailedOptimizer
from tests.gui.test_calculation_jobs import wait_for


def definitions():
    return (
        [{"surface_number": 1, "type": "thickness", "min_val": 1.0, "max_val": 15.0}],
        [
            {
                "type": "total_track",
                "target": 53.0,
                "weight": 1.0,
                "input_data_str": "{}",
            }
        ],
    )


def parameters(algorithm, kwargs):
    variables, operands = definitions()
    return {
        "optimizer": f"{algorithm.__module__}:{algorithm.__qualname__}",
        "optimizer_kwargs": kwargs,
        "variables": variables,
        "operands": operands,
        "operand_metadata": {},
    }


@pytest.fixture
def owned_service(qapp, minimal_optic):
    connector = OptilandConnector()
    connector._optic = minimal_optic
    connector.opticLoaded.emit()
    service = connector._optimization_service
    service._variables, service._operands = definitions()
    yield connector, service
    connector.calculation_jobs.shutdown()
    wait_for(qapp, lambda: connector.calculation_jobs._process is None)


def test_least_squares_candidate_matches_reference_without_mutating_input(
    set_test_backend,
    minimal_optic,
):
    from optiland.optimization.optimizer.scipy import LeastSquares

    snapshot = OpticSnapshot.capture(minimal_optic)
    before = pickle.dumps(minimal_optic.to_dict())
    messages = []
    result = optimize(
        snapshot,
        parameters(LeastSquares, {"method_choice": "trf", "maxiter": 30}),
        lambda *args, **kwargs: messages.append(kwargs),
        threading.Event(),
    )
    candidate = result["candidate"].restore()
    assert candidate.surfaces[1].thickness == pytest.approx(8.0, abs=1e-5)
    assert pickle.dumps(minimal_optic.to_dict()) == before
    assert result["converged"]
    assert result["final_merit"] < 1e-5
    assert any("details" in message for message in messages)


def test_solver_success_does_not_accept_ignored_variable_bounds(minimal_optic):
    from optiland.optimization.optimizer.scipy import OptimizerGeneric

    options = parameters(OptimizerGeneric, {"method": "BFGS", "disp": False})
    options["variables"][0]["max_val"] = 6.0
    result = optimize(
        OpticSnapshot.capture(minimal_optic),
        options,
        lambda *args, **kwargs: None,
        threading.Event(),
    )
    assert result["candidate"].restore().surfaces[1].thickness > 6.0
    assert not result["converged"]
    assert "violates configured bounds" in result["message"]


@pytest.mark.parametrize(
    "group,index",
    [
        ("Local", 0),
        ("Local", 1),
        ("Local", 2),
        ("Local", 3),
        ("Global", 0),
        ("Global", 1),
        ("Global", 2),
        ("Global", 3),
    ],
)
def test_every_exposed_family_stops_at_evaluation_boundary(
    minimal_optic, group, index, monkeypatch
):
    import itertools

    clock = itertools.count()
    monkeypatch.setattr(
        "optiland_gui.services.optimization_jobs.time.monotonic",
        lambda: next(clock) * 0.3,
    )
    algorithm = OptimizationService.get_optimizer_groups()[group][index][1]
    kwargs = (
        {"max_iter": 3} if algorithm.__name__ == "OrthogonalDescent" else {"maxiter": 3}
    )
    if algorithm.__name__ == "LeastSquares":
        kwargs["method_choice"] = "trf"
    options = parameters(algorithm, kwargs)
    if algorithm.__name__ == "BasinHopping":
        options["variables"][0].update(min_val=None, max_val=None)
    cancelled = threading.Event()

    def progress(stage, **payload):
        if payload.get("details", {}).get("evaluations", 0) >= 1:
            cancelled.set()

    with pytest.raises(CalculationCancelled):
        optimize(OpticSnapshot.capture(minimal_optic), options, progress, cancelled)


def test_actual_process_commit_and_callbacks_use_gui_thread(qapp, owned_service):
    connector, service = owned_service
    original = connector.get_optic()
    callbacks, errors, threads = [], [], []
    service.run(
        DelayedOptimizer,
        {},
        lambda n: threads.append(QThread.currentThread()),
        lambda summary: (
            callbacks.append(summary),
            threads.append(QThread.currentThread()),
        ),
        errors.append,
    )
    assert connector.get_optic() is original
    assert not connector._undo_redo_manager.can_undo()
    wait_for(qapp, lambda: callbacks or errors, timeout=25)
    assert not errors
    assert connector.get_optic() is not original
    assert original.surfaces[1].thickness == 5.0
    assert connector.get_optic().surfaces[1].thickness == 8.0
    assert len(connector._undo_redo_manager._undo_stack) == 1
    assert all(thread is qapp.thread() for thread in threads)
    connector.undo()
    assert connector.get_optic().surfaces[1].thickness == 5.0


@pytest.mark.parametrize("kind", ["metadata", "optical", "replacement"])
def test_intervening_edit_keeps_candidate_separate(qapp, owned_service, kind):
    connector, service = owned_service
    original = connector.get_optic()
    completed, errors = [], []
    service.run(
        DelayedOptimizer, {}, on_finished=completed.append, on_error=errors.append
    )
    original.surfaces[1].comment = "User edit"
    connector.notify_change(kind)
    wait_for(qapp, lambda: completed or errors, timeout=25)
    assert not errors
    assert connector.get_optic() is original
    assert original.surfaces[1].comment == "User edit"
    assert not connector._undo_redo_manager.can_undo()
    assert service.take_candidate() is not None


def test_cancel_and_failure_leave_model_and_undo_unchanged(qapp, owned_service):
    connector, service = owned_service
    original = connector.get_optic()
    completed, errors = [], []
    service.run(
        DelayedOptimizer,
        {"delay": 10},
        on_finished=completed.append,
        on_error=errors.append,
    )
    wait_for(qapp, lambda: connector.calculation_jobs.active_request is not None)
    service.stop()
    wait_for(qapp, lambda: completed or errors)
    assert completed and "cancelled" in completed[0].lower()
    assert not errors
    service.run(
        FailedOptimizer, {}, on_finished=completed.append, on_error=errors.append
    )
    wait_for(qapp, lambda: errors, timeout=25)
    assert "intentional optimization failure" in errors[0]
    assert connector.get_optic() is original
    assert not connector._undo_redo_manager.can_undo()


def test_definition_edit_prevents_stale_candidate_commit(qapp, owned_service):
    connector, service = owned_service
    original = connector.get_optic()
    completed, errors = [], []
    service.run(
        DelayedOptimizer, {}, on_finished=completed.append, on_error=errors.append
    )
    service.set_operand(0, {**service.get_operands()[0], "target": 60.0})
    wait_for(qapp, lambda: completed or errors, timeout=25)
    assert not errors
    assert connector.get_optic() is original
    assert not connector._undo_redo_manager.can_undo()
    assert "definitions changed" in completed[0]
    assert service.take_candidate() is not None


def test_bad_operand_fails_setup_without_silently_dropping_it(qapp, owned_service):
    connector, service = owned_service
    original = connector.get_optic()
    service.add_operand({"type": "invalid-operand", "target": 0.0})
    errors = []
    service.run(DelayedOptimizer, {}, on_error=errors.append)
    wait_for(qapp, lambda: errors, timeout=25)
    assert connector.get_optic() is original
    assert not connector._undo_redo_manager.can_undo()
    assert "invalid-operand" in errors[0]


def test_candidate_preview_and_panel_slots_do_not_modify_live_document(
    qapp, owned_service
):
    from optiland_gui.optimization_panel import OptimizationPanel

    connector, service = owned_service
    original = connector.get_optic()
    panel = OptimizationPanel(connector)
    panel._refresh_variables_table()
    panel.chkLiveVars.setChecked(True)
    service.preview_options = {"enabled": True, "frequency": 3}
    completed, errors, progress = [], [], []
    service.progressChanged.connect(progress.append)
    service.run(
        DelayedOptimizer, {}, on_finished=completed.append, on_error=errors.append
    )
    connector.notify_change("metadata")
    wait_for(qapp, lambda: completed or errors, timeout=25)
    try:
        assert not errors
        assert any("preview" in item for item in progress)
        # The monitor follows a run that was not started from the panel.
        assert panel.monitor.has_run
        assert panel.monitor._viewer.ax.lines
        assert panel.monitor._merits
        assert connector.get_optic() is original
        panel.update_theme("light")
        assert panel.monitor._viewer.current_theme == "light"
        assert panel.btnRun.isEnabled()
        assert not panel.btnStop.isEnabled()
        assert not panel.resultBar.isHidden()
        assert not panel.resultBar.btnApply.isHidden()
    finally:
        panel.close()


def test_retained_candidate_applies_as_one_undoable_step(qapp, owned_service):
    connector, service = owned_service
    original = connector.get_optic()
    completed, errors, outcomes = [], [], []
    service.outcomeChanged.connect(outcomes.append)
    original.surfaces[1].comment = "User edit"
    service.run(
        DelayedOptimizer, {}, on_finished=completed.append, on_error=errors.append
    )
    connector.notify_change("metadata")
    wait_for(qapp, lambda: completed or errors, timeout=25)
    assert not errors
    assert service.has_candidate and service.candidate_is_stale
    assert outcomes[-1]["state"] == "retained" and outcomes[-1]["stale"]
    assert service.apply_candidate()
    assert not service.has_candidate
    assert connector.get_optic() is not original
    assert connector.get_optic().surfaces[1].thickness == 8.0
    assert outcomes[-1]["state"] == "applied"
    assert service.can_undo_applied
    connector.undo()
    assert connector.get_optic().surfaces[1].thickness == 5.0
    assert not service.apply_candidate()


def test_discard_candidate_leaves_document_alone(qapp, owned_service):
    connector, service = owned_service
    original = connector.get_optic()
    completed, errors, available, outcomes = [], [], [], []
    service.candidateAvailable.connect(available.append)
    service.outcomeChanged.connect(outcomes.append)
    service.run(
        DelayedOptimizer, {}, on_finished=completed.append, on_error=errors.append
    )
    connector.notify_change("metadata")
    wait_for(qapp, lambda: completed or errors, timeout=25)
    assert service.has_candidate
    service.discard_candidate()
    assert not service.has_candidate
    assert available[-1] is False and outcomes[-1] == {"state": "none"}
    assert connector.get_optic() is original
    assert not connector._undo_redo_manager.can_undo()


def native_dls_parameters():
    """A focal-length target on a radius: nonlinear, several accepted steps."""
    from optiland_gui.services.optimization_jobs import DampedLeastSquares

    options = parameters(DampedLeastSquares, {"maxiter": 200, "tol": 1e-14})
    options["variables"] = [{"surface_number": 1, "type": "radius"}]
    options["operands"] = [
        {"type": "f2", "target": 80.0, "weight": 1.0, "input_data_str": "{}"}
    ]
    return options


@pytest.fixture
def slow_clock(monkeypatch):
    """Advance the job clock 0.3 s per read so no step is throttled."""
    import itertools

    clock = itertools.count()
    monkeypatch.setattr(
        "optiland_gui.services.optimization_jobs.time.monotonic",
        lambda: next(clock) * 0.3,
    )


def test_native_dls_candidate_streams_steps_without_mutating_input(
    set_test_backend, minimal_optic, slow_clock
):
    before = pickle.dumps(minimal_optic.to_dict())
    steps = []
    result = optimize(
        OpticSnapshot.capture(minimal_optic),
        native_dls_parameters(),
        lambda *args, **kwargs: steps.append(kwargs.get("details", {})),
        threading.Event(),
    )
    candidate = result["candidate"].restore()
    assert pickle.dumps(minimal_optic.to_dict()) == before
    assert result["converged"]
    assert result["final_merit"] < 1e-6
    reported = [step for step in steps if step.get("iteration", 0) >= 1]
    assert [step["iteration"] for step in reported] == list(range(1, len(reported) + 1))
    assert reported[-1]["merit"] < result["initial_merit"]
    assert all(len(step["x"]) == 1 for step in reported)
    assert float(candidate.surfaces[1].geometry.radius) != pytest.approx(50.0)


def test_native_dls_cancel_maps_to_token(minimal_optic, monkeypatch, slow_clock):
    from optiland.optimization.observers import cancel as cancel_module

    checks = []
    original = cancel_module.CancelCriterion.should_stop

    def should_stop(self, state):
        stopped = original(self, state)
        checks.append(stopped)
        return stopped

    monkeypatch.setattr(cancel_module.CancelCriterion, "should_stop", should_stop)
    cancelled = threading.Event()

    def progress(stage, **payload):
        if payload.get("details", {}).get("iteration", 0) >= 1:
            cancelled.set()

    with pytest.raises(CalculationCancelled):
        optimize(
            OpticSnapshot.capture(minimal_optic),
            native_dls_parameters(),
            progress,
            cancelled,
        )
    # The run ended through the token, at the first step, which saw the cancel.
    assert checks == [(True, "cancelled by user")]


def test_event_cancel_token_follows_job_event():
    from optiland_gui.services.optimization_jobs import EventCancelToken

    event = threading.Event()
    token = EventCancelToken(event)
    assert not token.cancelled
    event.set()
    assert token.cancelled
    token.reset()
    assert not event.is_set()
    token.cancel()
    assert event.is_set()


def test_progress_is_throttled_to_ten_hertz(minimal_optic, monkeypatch):
    import itertools

    clock = itertools.count()
    # Each clock read advances 30 ms, so steps arrive faster than 10 Hz.
    monkeypatch.setattr(
        "optiland_gui.services.optimization_jobs.time.monotonic",
        lambda: next(clock) * 0.03,
    )
    times = []

    def progress(stage, **payload):
        if "details" in payload:
            times.append(payload["details"]["elapsed"])

    optimize(
        OpticSnapshot.capture(minimal_optic),
        native_dls_parameters(),
        progress,
        threading.Event(),
    )
    gaps = [later - earlier for earlier, later in itertools.pairwise(times)]
    assert gaps
    assert all(gap >= 0.1 - 1e-12 for gap in gaps)
    # Seven accepted steps arrive 30 ms apart; only some are sent.
    assert len(times) < 1 + 7


def test_step_applies_x_to_gui_copy_not_live_document(qapp, owned_service):
    from types import SimpleNamespace

    from optiland_gui.services.optimization_service import CandidatePreview

    connector, service = owned_service
    original = connector.get_optic()
    request = SimpleNamespace(
        job_id="job",
        parameters={"variables": service._variables, "operands": service._operands},
    )
    service._request = request
    service._preview = CandidatePreview(
        OpticSnapshot.capture(original), service._variables
    )
    x = float(service._preview._variables[0].variable.scale(8.0))
    steps, details = [], []
    service.stepChanged.connect(lambda *step: steps.append(step))
    service.progressChanged.connect(details.append)
    service._on_progress(
        request,
        {
            "stage": "Optimizing",
            "details": {"iteration": 2, "merit": 0.5, "x": [x], "callbacks": 2},
        },
    )
    assert steps == [(2, 0.5, [x])]
    assert details[-1]["variables"] == pytest.approx([8.0])
    assert service._preview.optic.surfaces[1].thickness == pytest.approx(8.0)
    assert original.surfaces[1].thickness == 5.0
    service._request = None


def test_panel_shows_each_operands_share_of_the_merit(qapp, owned_service):
    from optiland_gui.optimization_panel import OptimizationPanel

    connector, _service = owned_service
    panel = OptimizationPanel(connector)
    assert panel.tblOperands.horizontalHeaderItem(6).text() == "% of Merit"
    row = panel._operand_previews.rows[0]
    row.update(value=50.0, error="", state="current", share=42.0)
    panel._queue_operand_rows([0])
    panel._install_operand_rows()
    assert panel.tblOperands.item(0, 6).text() == "42.00"
    row.update(state="stale")
    panel._queue_operand_rows([0])
    panel._install_operand_rows()
    assert panel.tblOperands.item(0, 6).text() == "—"
    panel.close()


def test_panel_selects_native_dls_by_default(qapp, owned_service):
    from optiland_gui.optimization_panel import OptimizationPanel
    from optiland_gui.services.optimization_jobs import DampedLeastSquares

    connector, _service = owned_service
    panel = OptimizationPanel(connector)
    assert panel.cmbAlgorithm.currentData() is DampedLeastSquares
    assert set(panel._collect_optimizer_kwargs()) == {"maxiter", "tol", "scheme"}
    panel.close()


def test_native_dls_process_run_commits_only_at_the_end(qapp, owned_service):
    from optiland_gui.services.optimization_jobs import DampedLeastSquares

    connector, service = owned_service
    original = connector.get_optic()
    completed, errors = [], []
    service.run(
        DampedLeastSquares,
        {"maxiter": 200, "tol": 1e-10},
        on_finished=completed.append,
        on_error=errors.append,
    )
    assert service._preview is not None
    wait_for(qapp, lambda: completed or errors, timeout=25)
    assert not errors
    assert original.surfaces[1].thickness == 5.0
    assert connector.get_optic().surfaces[1].thickness == pytest.approx(8.0, abs=1e-5)
    assert len(connector._undo_redo_manager._undo_stack) == 1
    assert service._preview is None
