"""Rules of the analysis pages, tested without a panel or a QApplication."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from optiland_gui.services.analysis_pages import PAGE_LIMIT, AnalysisPages
from optiland_gui.services.job_records import (
    BackendConfig,
    DocumentToken,
    JobRequest,
    JobResult,
    OpticSnapshot,
)
from optiland_gui.services.preferences import preferences
from tests.gui.analysis_job_fakes import result_data


class Bench:
    """Pages with a clock and a document revision that the test sets."""

    def __init__(self):
        self.now = 0.0
        self.document = SimpleNamespace(token=DocumentToken("doc", 0))
        self.pages = AnalysisPages(self.document, clock=lambda: self.now)

    def open(self, name="Ray Fan"):
        page = self.pages.new_page(name)
        self.pages.items.append(page)
        return page

    def submit(self, page, *, auto=False, **constructor_args):
        parameters = {"constructor_args": constructor_args, "view_args": {}}
        request = JobRequest(
            1,
            self.document.token,
            page["page_id"],
            0,
            "",
            OpticSnapshot(b"", BackendConfig.capture()),
            parameters,
            auto,
        )
        self.pages.record_request(page, request)
        return request

    def run(self, page, seconds=0.1, **result):
        request = self.submit(page)
        self.now += seconds
        data = {**result_data(), **result}
        return self.pages.record_result(
            page["page_id"], JobResult(request, "succeeded", data)
        )

    def edit_lens(self):
        self.document.token = DocumentToken("doc", self.document.token.revision + 1)


@pytest.fixture
def bench():
    return Bench()


@pytest.mark.parametrize(
    ("current", "removed", "expected"),
    [(0, 0, 0), (1, 0, 0), (0, 2, 0), (2, 2, 1), (-1, 0, -1)],
)
def test_removing_a_page_keeps_the_current_one_or_its_neighbor(
    bench, current, removed, expected
):
    for _ in range(3):
        bench.open()
    bench.pages.current_index = current
    bench.pages.remove(removed)
    assert bench.pages.current_index == expected


def test_removing_the_only_page_leaves_no_current_page(bench):
    bench.open()
    bench.pages.current_index = 0
    bench.pages.remove(0)
    assert bench.pages.current_index == -1
    assert bench.pages.current is None


def test_pages_are_full_at_the_limit(bench):
    for _ in range(PAGE_LIMIT):
        assert not bench.pages.is_full
        bench.open()
    assert bench.pages.is_full


def test_clone_does_not_wait_for_the_job_of_the_original(bench):
    page = bench.run(bench.open())
    bench.submit(page)
    page["error"] = "boom"
    bench.pages.clone(0)
    assert bench.pages.items[1]["state"] == "succeeded"
    assert bench.pages.items[1]["error"] == ""
    bench.submit(bench.open())
    bench.pages.clone(2)
    assert bench.pages.items[3]["state"] == "idle"


def test_duration_excludes_the_time_in_the_queue(bench):
    page = bench.open()
    request = bench.submit(page)
    bench.now = 5.0
    bench.pages.record_state(page["page_id"], "running")
    bench.now = 5.5
    bench.pages.record_result(
        page["page_id"], JobResult(request, "succeeded", result_data())
    )
    assert bench.pages.last_duration("Ray Fan") == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("auto", "state", "has_plot"),
    [(True, "cancelled", False), (False, "succeeded", True)],
)
def test_late_result_is_dropped_only_for_an_automatic_run(bench, auto, state, has_plot):
    page = bench.open()
    request = bench.submit(page, auto=auto)
    bench.edit_lens()
    bench.pages.record_result(
        page["page_id"], JobResult(request, "succeeded", result_data())
    )
    assert page["state"] == state
    assert bool(page["prepared"]) is has_plot


def test_result_of_a_removed_page_is_ignored(bench):
    page = bench.open()
    request = bench.submit(page)
    bench.pages.remove(0)
    result = JobResult(request, "succeeded", result_data())
    assert bench.pages.record_result(page["page_id"], result) is None


def test_result_budget_counts_data_shared_with_a_clone_once(bench):
    bench.pages.result_budget = 200
    bench.run(bench.open(), size_bytes=100)
    bench.pages.clone(0)
    third = bench.run(bench.open(), size_bytes=100)
    assert third["state"] == "succeeded"
    fourth = bench.run(bench.open(), size_bytes=1)
    assert fourth["state"] == "failed"
    assert "128 MiB" in fourth["error"]


def test_failed_rerun_keeps_the_previous_result(bench):
    page = bench.run(bench.open())
    plot = page["prepared"]
    request = bench.submit(page)
    bench.pages.record_result(
        page["page_id"], JobResult(request, "failed", error="Traceback\nboom")
    )
    assert page["prepared"] is plot
    assert bench.pages.status_text(page).startswith(
        "Failed \u00b7 result revision 0 \u00b7 boom"
    )


@pytest.mark.parametrize(("seconds", "wanted"), [(0.9, True), (1.0, False)])
def test_only_a_stale_fast_analysis_wants_a_refresh(bench, seconds, wanted):
    page = bench.run(bench.open(), seconds)
    assert not bench.pages.wants_auto_refresh(page)
    bench.edit_lens()
    assert bench.pages.shows_stale_plot(page)
    assert bench.pages.wants_auto_refresh(page) is wanted
    preferences().set("compute/auto_refresh_analyses", False)
    assert not bench.pages.wants_auto_refresh(page)


def test_an_interrupted_first_run_wants_a_refresh(bench):
    page = bench.open()
    bench.submit(page)
    bench.edit_lens()
    assert not bench.pages.wants_auto_refresh(page)
    bench.pages.record_state(page["page_id"], "cancelled")
    assert bench.pages.wants_auto_refresh(page)
    assert not bench.pages.shows_stale_plot(page)


def test_status_text_tells_applied_from_changed_settings(bench):
    page = bench.run(bench.open())
    assert "settings" not in bench.pages.status_text(page)
    bench.pages.record_draft(page, {"num_points": 32})
    assert bench.pages.status_text(page).endswith("Apply to recalculate")
    bench.submit(page, num_points=32)
    assert bench.pages.status_text(page).endswith("Result uses previous settings")
