"""The requirements service: state, scheduling and its worker handlers."""

from __future__ import annotations

import json
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from PySide6.QtCore import QObject, Signal

from optiland.design import LensSpec
from optiland.samples.objectives import CookeTriplet
from optiland_gui.optiland_connector import OptilandConnector
from optiland_gui.services import requirements_jobs
from optiland_gui.services.job_records import (
    CalculationCancelled,
    JobRequest,
    JobResult,
    OpticSnapshot,
)
from optiland_gui.services.requirements_service import (
    DEBOUNCE_MS,
    TARGET,
    RequirementsService,
)
from tests.gui.test_calculation_jobs import wait_for

WORKER_TIMEOUT = 90


class FakeJobs(QObject):
    """Records submissions; the test decides when and how they end."""

    finished = Signal(object)

    def __init__(self, document) -> None:
        super().__init__()
        self.document = document
        self.submitted: list[JobRequest] = []
        self.cancelled = 0
        self.refuse = ""

    def submit(self, target, handler, snapshot, parameters, **options) -> JobRequest:
        if self.refuse:
            raise RuntimeError(self.refuse)
        request = JobRequest(
            len(self.submitted) + 1,
            self.document.token,
            target,
            0,
            handler,
            snapshot,
            parameters,
            priority=options.get("priority", "normal"),
        )
        self.submitted.append(request)
        return request

    def cancel_target(self, target) -> None:
        assert target == TARGET
        self.cancelled += 1

    def is_current(self, request) -> bool:
        return request.document == self.document.token

    def finish(self, data=None, status="succeeded", error="", index=-1) -> None:
        request = self.submitted[index]
        self.finished.emit(JobResult(request, status, data, error))

    def answer(self) -> dict:
        """Finish the last request with what the worker would return."""
        request = self.submitted[-1]
        handler = getattr(requirements_jobs, request.handler.split(":")[1])
        data = handler(
            request.snapshot, request.parameters, lambda *_a, **_k: None,
            threading.Event(),
        )  # fmt: skip
        self.finish(data)
        return data


class Bench:
    """A real document with a recorded job queue and a controllable optimizer."""

    def __init__(self, optic=None) -> None:
        self.connector = OptilandConnector()
        self.connector.load_optic_from_object(optic or CookeTriplet())
        self.jobs = FakeJobs(self.connector.document_state)
        self.optimizing = False
        facade = SimpleNamespace(
            calculation_jobs=self.jobs,
            document_state=self.connector.document_state,
            gui_state=self.connector.gui_state,
            gui_state_edit=self.connector.gui_state_edit,
            get_optic=self.connector.get_optic,
            is_optimization_running=lambda: self.optimizing,
            optimization_service=self.connector.optimization_service,
        )
        self.service = RequirementsService(facade, debounce_ms=10)

    def spec(self) -> LensSpec:
        return LensSpec(50, 5, 20).require("rms_spot_um", max=20)

    def start(self) -> None:
        self.service.set_active(True)
        self.service.edit(self.spec(), "Start")

    def set_optimizing(self, running: bool) -> None:
        self.optimizing = running
        self.connector.optimization_service.stateChanged.emit(
            "running" if running else "succeeded"
        )

    def touch_lens(self) -> None:
        self.connector.set_surface_data(1, self.connector.COL_THICKNESS, "3.3")


@pytest.fixture
def bench(qapp):
    bench = Bench()
    yield bench
    bench.connector.calculation_jobs.shutdown()
    bench.connector.tolerancing_lane.shutdown()


def submitted(qapp, bench, count):
    wait_for(qapp, lambda: len(bench.jobs.submitted) >= count, timeout=3)
    return bench.jobs.submitted[-1]


# ------------------------------------------------------------ scheduling


def test_debounce_matches_the_spec():
    assert DEBOUNCE_MS == 500


def test_edits_within_the_debounce_become_one_low_priority_job(qapp, bench):
    bench.start()
    bench.service.edit(bench.spec().require("rms_wfe_waves", max=1), "Add")
    assert bench.jobs.submitted == []
    assert bench.service.state == "updating"
    request = submitted(qapp, bench, 1)
    assert request.priority == "low"
    assert len(request.parameters["spec"]["requirements"]) == 2
    qapp.processEvents()
    assert len(bench.jobs.submitted) == 1


def test_a_finished_job_publishes_the_report(qapp, bench):
    seen = []
    bench.service.reportChanged.connect(lambda: seen.append(bench.service.report))
    bench.start()
    submitted(qapp, bench, 1)
    data = bench.jobs.answer()
    assert bench.service.state == "ready"
    assert seen[-1] == data and bench.service.is_report_current
    assert [r["metric"] for r in data["results"]][-1] == "rms_spot_um"


def test_a_lens_change_cancels_and_keeps_the_old_report(qapp, bench):
    bench.start()
    submitted(qapp, bench, 1)
    data = bench.jobs.answer()
    bench.touch_lens()
    assert bench.service.report == data, "old values stay on screen"
    assert not bench.service.is_report_current
    submitted(qapp, bench, 2)
    before = bench.jobs.cancelled
    bench.connector.set_surface_data(1, bench.connector.COL_THICKNESS, "3.4")
    assert bench.jobs.cancelled > before
    submitted(qapp, bench, 3)


def test_a_stale_result_is_dropped(qapp, bench):
    bench.start()
    submitted(qapp, bench, 1)
    first = bench.jobs.answer()
    bench.touch_lens()
    submitted(qapp, bench, 2)
    bench.connector.set_surface_data(1, bench.connector.COL_THICKNESS, "3.4")
    bench.jobs.finish({"results": ["stale"]}, index=1)
    assert bench.service.report == first
    submitted(qapp, bench, 3)


def test_changes_that_leave_the_optics_alone_do_not_recalculate(qapp, bench):
    bench.start()
    submitted(qapp, bench, 1)
    bench.jobs.answer()
    bench.connector.set_surface_data(1, bench.connector.COL_COMMENT, "front")
    time.sleep(0.03)
    qapp.processEvents()
    assert bench.service.is_report_current
    assert len(bench.jobs.submitted) == 1


def test_nothing_runs_while_an_optimization_runs(qapp, bench):
    bench.start()
    submitted(qapp, bench, 1)
    bench.set_optimizing(True)
    assert bench.jobs.cancelled and bench.service.state == "paused"
    bench.touch_lens()
    time.sleep(0.03)
    qapp.processEvents()
    assert len(bench.jobs.submitted) == 1
    # The service still counts as running while its last state is announced.
    bench.connector.optimization_service.stateChanged.emit("succeeded")
    assert bench.service.state == "paused"
    bench.optimizing = False
    bench.connector.optimization_service.completed.emit("done")
    submitted(qapp, bench, 2)
    bench.jobs.answer()
    assert bench.service.state == "ready"


def test_a_hidden_panel_costs_nothing_and_catches_up(qapp, bench):
    bench.service.edit(bench.spec(), "Start")
    time.sleep(0.03)
    qapp.processEvents()
    assert bench.jobs.submitted == []
    bench.service.set_active(True)
    submitted(qapp, bench, 1)
    bench.jobs.answer()
    bench.service.set_active(False)
    bench.service.set_active(True)
    time.sleep(0.03)
    qapp.processEvents()
    assert len(bench.jobs.submitted) == 1, "a current report is not repeated"


def test_a_failed_job_is_reported_and_can_be_retried(qapp, bench):
    bench.start()
    submitted(qapp, bench, 1)
    bench.jobs.finish(status="failed", error="Traceback\nMemoryError: no room")
    assert bench.service.state == "failed"
    assert bench.service.error == "MemoryError: no room"
    bench.service.refresh()
    submitted(qapp, bench, 2)
    bench.jobs.answer()
    assert (bench.service.state, bench.service.error) == ("ready", "")


def test_a_full_queue_is_a_failure_not_a_crash(qapp, bench):
    bench.jobs.refuse = "Calculation queue is full."
    bench.start()
    wait_for(qapp, lambda: bench.service.state == "failed", timeout=3)
    assert bench.service.error == "Calculation queue is full."


# ----------------------------------------------- state saved with the lens


def test_capture_and_restore_round_trip(bench):
    assert bench.service.capture() == {"spec": None}
    bench.service.edit(bench.spec(), "Start")
    data = json.loads(json.dumps(bench.service.capture()))
    bench.service.restore(None)
    assert bench.service.spec is None and bench.service.report is None
    bench.service.restore(data)
    assert bench.service.spec == bench.spec()


def test_the_spec_travels_with_the_lens_file(bench, tmp_path):
    connector, service = bench.connector, bench.service
    service.edit(bench.spec(), "Start")
    with_spec, without = str(tmp_path / "a.json"), str(tmp_path / "b.json")
    connector.save_optic_to_file(with_spec)
    connector.new_system()
    assert service.spec is None
    connector.save_optic_to_file(without)
    connector.load_optic_from_file(with_spec)
    assert service.spec == bench.spec() and not connector.is_modified()
    connector.load_optic_from_file(without)
    assert service.spec is None, "another lens replaces the spec"


@pytest.mark.parametrize(
    "payload",
    [
        {"schema": 99, "spec": {"anything": 1}},
        {"schema": 1, "spec": {"schema": 99, "efl": 1, "fno": 1, "hfov": 1}},
        {"schema": 1, "spec": "nonsense"},
    ],
)
def test_a_newer_or_broken_spec_is_skipped_with_a_warning(bench, payload):
    bench.service.edit(bench.spec(), "Start")
    warnings = bench.connector.gui_state.restore({"schema": 1, "requirements": payload})
    assert len(warnings) == 1
    assert bench.service.spec is None


def test_each_edit_is_one_undo_step(bench):
    connector, service = bench.connector, bench.service
    connector.set_modified(False)
    service.edit(bench.spec(), "Start")
    service.edit(bench.spec().require("rms_wfe_waves", max=1), "Add")
    assert connector.is_modified()
    connector.undo()
    assert service.spec == bench.spec()
    connector.undo()
    assert service.spec is None
    connector.redo()
    assert service.spec == bench.spec()


def test_undoing_a_lens_edit_keeps_the_spec_quiet(bench):
    bench.service.edit(bench.spec(), "Start")
    bench.touch_lens()
    changed = MagicMock()
    bench.service.specChanged.connect(changed)
    bench.connector.undo()
    changed.assert_not_called()


def test_open_and_save_a_spec_file(bench, tmp_path):
    path = tmp_path / "spec.json"
    bench.spec().save(path)
    bench.service.open_file(str(path))
    assert bench.service.spec == bench.spec()
    copy = tmp_path / "copy.json"
    bench.service.save_file(str(copy))
    assert LensSpec.load(copy) == bench.spec()
    path.write_text("{", encoding="utf-8")
    with pytest.raises(ValueError):
        bench.service.open_file(str(path))
    assert bench.service.spec == bench.spec()


# --------------------------------------------------- start from the lens


def test_without_a_spec_the_service_reads_the_goals_of_the_lens(qapp, bench):
    bench.service.set_active(True)
    request = submitted(qapp, bench, 1)
    assert request.handler.endswith(":measure_goals")
    bench.jobs.answer()
    assert bench.service.goals == {"efl": 50.0, "fno": 5.0, "hfov": 20.0}
    assert bench.service.report is None and bench.service.state == "ready"
    bench.touch_lens()
    assert bench.service.goals is None  # until the changed lens is read


def test_goals_the_lens_cannot_give_are_left_open():
    optic = CookeTriplet()
    optic.surfaces[0].thickness = 100.0
    optic.updater.set_thickness(100.0, 0)
    goals = requirements_jobs.measure_goals(
        OpticSnapshot.capture(optic), {}, lambda *_: None, threading.Event()
    )
    assert goals["hfov"] is None and goals["fno"] > 0


# --------------------------------------------------------------- worker


def test_the_handler_returns_the_report_and_the_field_scale():
    optic = CookeTriplet()
    spec = LensSpec(50, 5, 20).require("mtf", min=0.3, frequency=20)
    data = requirements_jobs.evaluate_requirements(
        OpticSnapshot.capture(optic),
        {"spec": spec.to_dict()},
        lambda *_: None,
        threading.Event(),
    )
    assert data.pop("max_field") == 20.0 and data.pop("field_type") == "angle"
    assert data == spec.evaluate(optic).to_dict()
    json.dumps(data)


def test_the_handler_stops_when_cancelled():
    cancelled = threading.Event()
    cancelled.set()
    with pytest.raises(CalculationCancelled):
        requirements_jobs.evaluate_requirements(
            OpticSnapshot.capture(CookeTriplet()),
            {"spec": LensSpec(50, 5, 20).to_dict()},
            lambda *_: None,
            cancelled,
        )


def test_the_evaluation_runs_in_the_worker_process(qapp, monkeypatch):
    """The GUI process neither evaluates the spec nor waits for the result."""
    connector = OptilandConnector()
    connector.load_optic_from_object(CookeTriplet())
    monkeypatch.setattr(
        LensSpec, "evaluate", lambda *_: pytest.fail("evaluated in the GUI process")
    )
    service = RequirementsService(connector, debounce_ms=0)
    try:
        service.set_active(True)
        started = time.perf_counter()
        service.edit(LensSpec(50, 5, 20).require("rms_spot_um", max=20), "Start")
        qapp.processEvents()
        assert time.perf_counter() - started < 1.0
        wait_for(qapp, lambda: service.is_report_current, timeout=WORKER_TIMEOUT)
        assert service.report["passed"]
    finally:
        connector.calculation_jobs.shutdown()
        connector.tolerancing_lane.shutdown()
        wait_for(qapp, lambda: connector.calculation_jobs._process is None)
