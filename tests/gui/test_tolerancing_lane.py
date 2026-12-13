"""Tests for the tolerancing job lane."""

from __future__ import annotations

import sys
import time

import pytest

from optiland_gui.services.calculation_jobs import DocumentState
from optiland_gui.services.tolerancing_lane import TolerancingLane
from tests.gui.test_calculation_jobs import wait_for

COMMAND = [sys.executable, "-u", "-m", "tests.gui.tolerancing_lane_fixture"]
HANDLERS = "optiland_gui._tolerancing_test_handlers"


@pytest.fixture
def make_lane(qapp):
    lanes = []

    def make(**kwargs):
        lane = TolerancingLane(DocumentState(), worker_command=COMMAND, **kwargs)
        lanes.append(lane)
        lane.results, lane.messages = [], []
        lane.finished.connect(lane.results.append)
        lane.progress.connect(lambda _request, message: lane.messages.append(message))
        return lane

    yield make
    for lane in lanes:
        lane.shutdown()
        wait_for(qapp, lambda lane=lane: lane.jobs._process is None, timeout=60)


def alive(pid):
    if sys.platform != "win32":
        raise NotImplementedError
    import ctypes

    kernel32 = ctypes.windll.kernel32
    handle = kernel32.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
    if not handle:
        return False
    try:
        return kernel32.WaitForSingleObject(handle, 0) == 0x102  # WAIT_TIMEOUT
    finally:
        kernel32.CloseHandle(handle)


def test_lazy_start_and_stale_runs_keep_streaming(qapp, make_lane):
    lane = make_lane()
    assert lane.jobs._process is None
    request = lane.submit("mc", f"{HANDLERS}:echo", None, {"value": 7, "delay": 0.3})
    assert not request.cancel_on_document_change
    wait_for(qapp, lambda: lane.messages, timeout=60)
    lane.document.change()
    wait_for(qapp, lambda: lane.results, timeout=60)

    result = lane.results[0]
    assert result.status == "succeeded"
    assert result.data["value"] == 7
    assert not result.current
    assert [m["stage"] for m in lane.messages] == ["started", "done"]


def test_idle_worker_stops_and_restarts(qapp, make_lane):
    lane = make_lane(idle_timeout_ms=50)
    lane.submit("mc", f"{HANDLERS}:echo", None, {"value": 1})
    wait_for(qapp, lambda: lane.results, timeout=60)
    first = lane.results[0].data["pid"]
    wait_for(qapp, lambda: lane.jobs._process is None, timeout=60)

    lane.submit("mc", f"{HANDLERS}:echo", None, {"value": 2})
    wait_for(qapp, lambda: len(lane.results) == 2, timeout=60)

    assert lane.results[1].status == "succeeded"
    assert lane.results[1].data["pid"] != first


def test_job_submitted_while_the_worker_stops_runs_in_a_new_one(qapp, make_lane):
    lane = make_lane()
    lane.submit("mc", f"{HANDLERS}:echo", None, {"value": 1})
    wait_for(qapp, lambda: lane.results, timeout=60)
    lane.jobs.release_worker()

    lane.submit("mc", f"{HANDLERS}:echo", None, {"value": 2})
    wait_for(qapp, lambda: len(lane.results) == 2, timeout=60)

    assert lane.results[1].status == "succeeded"


@pytest.mark.skipif(sys.platform != "win32", reason="job objects are Windows only")
def test_cancel_kills_the_worker_and_its_children_quickly(qapp, make_lane):
    lane = make_lane()
    lane.submit("mc", f"{HANDLERS}:pool_and_hang", None, {})
    wait_for(qapp, lambda: lane.messages, timeout=60)
    pids = lane.messages[0]["details"]
    assert alive(pids["child"])

    start = time.monotonic()
    lane.cancel_target("mc")
    wait_for(qapp, lambda: lane.results, timeout=60)
    wait_for(
        qapp, lambda: not alive(pids["child"]) and not alive(pids["worker"]), timeout=60
    )

    assert lane.results[0].status == "cancelled"
    assert time.monotonic() - start < 2.5
