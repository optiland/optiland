"""The tuning session: live frames, commits, holds and the starting lens."""

from __future__ import annotations

import copy
import threading

import pytest
from PySide6.QtCore import QObject, Signal

from optiland.design import LensSpec
from optiland.samples.objectives import CookeTriplet, DoubleGauss
from optiland_gui.optiland_connector import OptilandConnector
from optiland_gui.services import tune_jobs
from optiland_gui.services.job_records import JobRequest, JobResult
from optiland_gui.services.tune_model import focal_length, paraxial_defocus
from optiland_gui.services.tune_service import TuneService
from optiland_gui.services.tune_session import read_value
from tests.gui.test_calculation_jobs import wait_for


class FakeJobs(QObject):
    """Records submissions; the test decides when they end."""

    finished = Signal(object)

    def __init__(self, document) -> None:
        super().__init__()
        self.document = document
        self.waiting: list[JobRequest] = []
        self.count = 0

    def submit(self, target, handler, snapshot, parameters, **options) -> JobRequest:
        self.count += 1
        request = JobRequest(
            self.count,
            self.document.token,
            target,
            0,
            handler,
            snapshot,
            copy.deepcopy(parameters),
            options["cancel_on_document_change"],
            options["context"],
        )
        self.waiting.append(request)
        return request

    def answer(self, error: str = "") -> dict | None:
        """End the waiting job with what the worker would return."""
        request = self.waiting.pop()
        assert not self.waiting, "more than one frame at a time"
        if error:
            self.finished.emit(JobResult(request, "failed", None, error))
            return None
        data = getattr(tune_jobs, request.handler.split(":")[1])(
            request.snapshot,
            request.parameters,
            lambda *_a, **_k: None,
            threading.Event(),
        )
        self.finished.emit(JobResult(request, "succeeded", data, ""))
        return data

    def settle(self) -> None:
        while self.waiting:
            self.answer()


class TuneBench:
    """A real document with a tuning session and a recorded job queue."""

    def __init__(self, spec=None) -> None:
        self.connector = OptilandConnector()
        self.connector.load_optic_from_object(CookeTriplet())
        self.real_jobs = self.connector.calculation_jobs
        self.jobs = FakeJobs(self.connector.document_state)
        self.connector.calculation_jobs = self.jobs
        self.service = TuneService(self.connector, lambda: spec)
        self.connector.calculation_jobs = self.real_jobs
        self.service.set_active(True)
        self.events: list[str] = []
        self.service.previewMoved.connect(lambda *_: self.events.append("moved"))
        self.service.previewDropped.connect(lambda: self.events.append("dropped"))
        self.service.previewCommitted.connect(lambda: self.events.append("committed"))

    @property
    def optic(self):
        return self.connector.get_optic()

    def value(self, row, key):
        return read_value(self.optic, row, key)

    def pin(self, *knobs):
        for row, key in knobs or ((1, "radius"),):
            assert self.service.add(row, key)
        self.jobs.settle()
        self.events.clear()

    def close(self):
        self.real_jobs.shutdown()
        self.connector.tolerancing_lane.shutdown()


@pytest.fixture
def bench(qapp):
    bench = TuneBench()
    yield bench
    bench.close()
    qapp.processEvents()


def keys(service):
    return [(knob.row, knob.key) for knob in service.knobs]


# ---------------------------------------------------------- moving and commit


def test_moving_previews_and_leaves_the_lens_alone(bench):
    bench.pin()
    depth = bench.connector.document.undo_stack.depth
    before = bench.connector.document.capture()
    bench.service.set_value(0, 23.0)
    bench.jobs.answer()
    assert bench.events == ["moved"]
    assert bench.connector.document.undo_stack.depth == depth
    assert (
        bench.value(1, "radius")
        == before["surface_group"]["surfaces"][1]["geometry"]["radius"]
    )
    assert bench.service.is_moving and not bench.service.is_changed


def test_a_release_is_one_undo_step_and_matches_the_preview(bench):
    bench.pin()
    service, stack = bench.service, bench.connector.document.undo_stack
    old, gap, depth = bench.value(1, "radius"), bench.value(6, "thickness"), stack.depth
    service.set_hold_efl(True)
    for radius in (22.5, 23.0, 23.5):
        service.set_value(0, radius)
    bench.jobs.settle()
    frame = service.frames.current
    assert service.commit()
    assert bench.events[-1] == "committed" and stack.depth == depth + 1
    assert bench.value(1, "radius") == 23.5
    for row, key, value in frame["adjusted"]:
        assert bench.value(row, key) == pytest.approx(value, rel=1e-12)
    bench.connector.undo()
    assert bench.value(1, "radius") == old
    assert bench.value(6, "thickness") == gap


def test_only_the_newest_value_is_calculated_next(bench):
    bench.pin()
    for radius in (22.5, 23.0, 23.5, 24.0):
        bench.service.set_value(0, radius)
    assert len(bench.jobs.waiting) == 1
    bench.jobs.answer()
    (request,) = bench.jobs.waiting
    assert request.parameters["edit"].values == ((1, "radius", 24.0),)
    assert not request.parameters["complete"]
    bench.jobs.answer()
    assert not bench.jobs.waiting


def test_a_resting_slider_gets_merit_and_requirements(qapp):
    spec = LensSpec(50, 5, 20).require("rms_spot_um", max=40).to_dict()
    bench = TuneBench(spec)
    try:
        bench.connector.optimization_service.add_operand(
            {"type": "f2", "target": 55.0, "weight": 1.0}
        )
        bench.pin()
        first = bench.service.frames.start
        assert first["merit"] == pytest.approx(25.0, rel=1e-3)
        assert first["requirements"] == (4, 4)
        bench.service.set_value(0, 24.0)
        quick = bench.jobs.answer()
        assert quick["merit"] is None
        shown = bench.service.frames.current
        assert shown["merit"] == first["merit"] and not shown["complete"]
        wait_for(qapp, lambda: bench.jobs.waiting, 5)
        bench.jobs.answer()
        assert bench.service.frames.current["complete"]
        assert bench.service.frames.current["merit"] != first["merit"]
    finally:
        bench.close()


def test_giving_up_restores_the_values(bench):
    bench.pin()
    old = bench.service.knobs[0].value
    bench.service.set_value(0, 23.0)
    bench.service.cancel()
    assert bench.service.knobs[0].value == old and bench.events == ["dropped"]
    bench.jobs.settle()  # the frame of the abandoned value must not show up
    assert "moved" not in bench.events
    assert not bench.service.commit()


def test_impossible_values_are_given_back_with_a_reason(bench):
    bench.pin((6, "radius"))
    old = bench.service.knobs[0].value
    before = bench.connector.document.capture()
    bench.service.set_value(0, 20.0)
    bench.jobs.answer()
    assert "inside the lens" in bench.service.frames.error
    assert not bench.service.commit()
    assert "inside the lens" in bench.service.frames.error
    assert bench.service.knobs[0].value == old
    assert bench.value(6, "radius") == old
    assert bench.connector.document.capture().keys() == before.keys()
    bench.service.set_value(0, old * 1.01)
    bench.jobs.settle()
    assert bench.service.frames.error == ""


def test_a_failed_calculation_is_reported_once(bench):
    bench.pin()
    bench.service.set_value(0, 23.0)
    bench.jobs.answer(error="Traceback\nValueError: no light")
    assert bench.service.frames.error == "ValueError: no light"
    assert not bench.jobs.waiting


# ---------------------------------------------------------------------- holds


def test_hold_focus_is_on_and_hold_efl_is_optional(bench):
    bench.pin()
    service = bench.service
    efl, defocus = focal_length(bench.optic), paraxial_defocus(bench.optic)
    assert service.holds.focus and not service.holds.efl
    service.set_value(0, 23.0)
    service.commit()
    assert focal_length(bench.optic) != pytest.approx(efl, rel=1e-3)
    assert paraxial_defocus(bench.optic) == pytest.approx(defocus, abs=1e-8)
    efl = focal_length(bench.optic)
    service.set_hold_efl(True)
    service.set_efl_row(5)
    service.set_value(0, 24.0)
    service.commit()
    assert focal_length(bench.optic) == pytest.approx(efl, rel=1e-8)
    assert service.holds.efl_row == 5


def test_tuning_the_image_distance_releases_the_focus(bench):
    bench.pin((6, "thickness"))
    assert not bench.service.holds.focus
    gap = bench.value(6, "thickness")
    bench.service.set_value(0, gap + 0.2)
    bench.service.commit()
    assert bench.value(6, "thickness") == pytest.approx(gap + 0.2)
    bench.service.remove(0)
    assert bench.service.holds.focus


# ------------------------------------------------------------- starting lens


def test_back_to_start_is_exact_and_one_step(bench):
    bench.pin((1, "radius"), (2, "thickness"))
    service, stack = bench.service, bench.connector.document.undo_stack
    service.set_hold_efl(True)
    start = {key: bench.value(*key) for key in keys(service)}
    start |= {(6, "radius"): bench.value(6, "radius")}
    start |= {(6, "thickness"): bench.value(6, "thickness")}
    service.set_value(0, 23.0)
    service.commit()
    service.set_value(1, 5.5)
    service.commit()
    assert service.is_changed and service.knobs[0].start == start[(1, "radius")]
    depth = stack.depth
    assert service.back_to_start()
    assert stack.depth == depth + 1 and not service.is_changed
    for key, value in start.items():
        assert bench.value(*key) == pytest.approx(value, rel=1e-12)
    assert not service.back_to_start()


def test_undo_and_redo_keep_the_start(bench):
    bench.pin()
    old = bench.value(1, "radius")
    bench.service.set_value(0, 23.0)
    bench.service.commit()
    bench.jobs.settle()
    first = bench.service.frames.start
    for step, value in ((bench.connector.undo, old), (bench.connector.redo, 23.0)):
        step()
        bench.jobs.settle()
        (knob,) = bench.service.knobs
        assert (knob.value, knob.start) == (value, old)
        assert bench.service.frames.start is first


def test_another_edit_is_a_new_start(bench):
    bench.pin()
    bench.service.set_value(0, 23.0)
    bench.service.commit()
    bench.connector.set_surface_data(2, 2, "-300")
    (knob,) = bench.service.knobs
    assert knob.start == knob.value == 23.0 and not bench.service.is_changed
    bench.jobs.settle()
    assert bench.service.frames.start is not None


def test_set_as_start_compares_with_the_present_lens(bench):
    bench.pin()
    bench.service.set_value(0, 23.0)
    bench.service.commit()
    bench.service.set_start()
    assert bench.service.knobs[0].start == 23.0 and not bench.service.is_changed


# --------------------------------------------------------- the lens changes


def test_another_lens_ends_the_session(bench):
    bench.pin()
    bench.connector.load_optic_from_object(DoubleGauss())
    assert bench.service.knobs == () and bench.service.frames.current is None


def test_knobs_follow_an_inserted_surface(bench):
    bench.pin((3, "radius"))
    radius = bench.value(3, "radius")
    bench.connector.add_surface(2)
    ((row, key),) = keys(bench.service)
    assert key == "radius" and bench.value(row, key) == radius
    assert row == 4
    bench.connector.undo()  # history does not say where surfaces went
    assert bench.service.knobs == ()


def test_a_removed_surface_takes_its_knob_along(bench):
    bench.pin((3, "radius"))
    bench.connector.remove_surface(3)
    assert bench.service.knobs == () and bench.service.frames.start is None


def test_a_pickup_takes_a_knob_out(bench):
    bench.pin((2, "radius"), (1, "radius"))
    document = bench.connector.document
    before = document.capture()
    bench.optic.pickups.add(1, "radius", 2)
    document.commit(before)
    assert keys(bench.service) == [(1, "radius")]


def test_at_most_six_and_each_once(bench):
    service = bench.service
    for row in range(1, 7):
        assert service.add(row, "radius")
    assert not service.add(1, "thickness") and service.choices(1) == []
    service.remove(0)
    assert not service.add(2, "radius")
    assert service.add(1, "thickness")


def test_free_variables_bring_their_bounds(bench):
    bench.connector.add_optimization_variable(
        {"type": "thickness", "surface_number": 2, "min_val": 4.0, "max_val": 9.0}
    )
    assert bench.service.add_free_variables() == 1
    scale = bench.service.knobs[0].scale
    assert (scale.low, scale.high) == (4.0, 9.0)


def test_a_slider_at_its_end_gets_a_new_range(bench):
    bench.pin((2, "thickness"))
    scale = bench.service.knobs[0].scale
    bench.service.set_value(0, scale.high)
    assert bench.service.knobs[0].scale is scale
    bench.service.commit()
    assert bench.service.knobs[0].scale.high > scale.high


def test_an_optimization_pauses_tuning(bench, monkeypatch):
    bench.pin()
    bench.service.set_value(0, 23.0)
    running = [True]
    monkeypatch.setattr(
        type(bench.connector), "is_optimization_running", lambda _self: running[0]
    )
    optimizer = bench.connector.optimization_service
    optimizer.stateChanged.emit("running")
    assert bench.service.paused and not bench.service.is_moving
    bench.service.set_value(0, 24.0)
    assert not bench.service.is_moving and not bench.service.commit()
    running[0] = False
    optimizer.stateChanged.emit("idle")
    assert not bench.service.paused


def test_a_hidden_panel_calculates_nothing(bench):
    bench.service.set_active(False)
    bench.service.add(1, "radius")
    assert not bench.jobs.waiting
    bench.service.set_active(True)
    assert len(bench.jobs.waiting) == 1


def test_the_worker_process_returns_a_frame(qapp):
    connector = OptilandConnector()
    connector.load_optic_from_object(CookeTriplet())
    service = TuneService(connector)
    scenes = []
    service.previewMoved.connect(lambda scene, ghost: scenes.append((scene, ghost)))
    try:
        service.set_active(True)
        service.add(1, "radius")
        wait_for(qapp, lambda: service.frames.start, 90)
        service.set_value(0, 23.0)
        wait_for(qapp, lambda: scenes, 30)
        assert scenes[0][0]["primitives"] and scenes[0][1]["primitives"]
    finally:
        connector.calculation_jobs.shutdown()
        connector.tolerancing_lane.shutdown()
