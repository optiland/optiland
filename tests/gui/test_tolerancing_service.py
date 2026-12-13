"""TolerancingService and results panel: fake lane and real worker process."""

from __future__ import annotations

import csv
import time
from contextlib import contextmanager

import pytest
from PySide6.QtCore import QObject, Signal

from optiland_gui.services import tolerancing_jobs
from optiland_gui.services.calculation_jobs import CalculationJobs, DocumentState
from optiland_gui.services.gui_state import GuiStateRegistry
from optiland_gui.services.job_records import (
    CalculationCancelled,
    JobRequest,
    JobResult,
)
from optiland_gui.services.tolerancing_service import (
    TolerancingService,
    meets,
    wilson_interval,
)
from optiland_gui.tolerancing_results_panel import TolerancingResultsPanel
from tests.gui.test_calculation_jobs import wait_for
from tests.gui.tolerancing_fixtures import Recorder, setup, singlet


class Connector:
    """The parts of ``OptilandConnector`` the service uses."""

    def __init__(self):
        """Start empty."""
        self.document_state = DocumentState()
        self.optic = singlet()
        self.gui_state = GuiStateRegistry()
        self.edits = []

    def get_optic(self):
        """Return the lens."""
        return self.optic

    @contextmanager
    def gui_state_edit(self, label):
        """Record the edit label."""
        yield
        self.edits.append(label)


class Lane(QObject):
    """Runs the real handlers synchronously, on request."""

    progress = Signal(object, dict)
    finished = Signal(object)

    def __init__(self):
        """Start empty."""
        super().__init__()
        self.queue = []
        self._serial = 0

    def submit(self, target, handler, snapshot, parameters, **options):
        """Queue a job."""
        self._serial += 1
        request = JobRequest(
            self._serial,
            None,
            target,
            0,
            handler,
            snapshot,
            parameters,
            context=options["context"],
        )
        self.queue.append(request)
        return request

    def cancel_target(self, target):
        """Cancel the queued jobs of a target."""
        for request in [r for r in self.queue if r.target == target]:
            self.queue.remove(request)
            self.finished.emit(JobResult(request, "cancelled"))

    def run(self):
        """Execute the queued jobs."""
        while self.queue:
            request = self.queue.pop(0)
            recorder = Recorder()

            def progress(
                stage,
                completed=None,
                total=None,
                *,
                details=None,
                request=request,
            ):
                message = {
                    "stage": stage,
                    "completed": completed,
                    "total": total,
                    "details": details,
                }
                self.progress.emit(request, message)

            name = request.handler.split(":")[1]
            try:
                data = getattr(tolerancing_jobs, name)(
                    request.snapshot,
                    request.parameters,
                    progress,
                    recorder.cancelled,
                )
            except CalculationCancelled:
                self.finished.emit(JobResult(request, "cancelled"))
            except Exception as exc:
                error = f"Traceback\nValueError: {exc}"
                self.finished.emit(JobResult(request, "failed", error=error))
            else:
                self.finished.emit(JobResult(request, "succeeded", data))


def make_service():
    connector = Connector()
    lane = Lane()
    service = TolerancingService(connector, lane)
    service.restore(setup(trials=60).to_dict())
    return connector, lane, service


def collect(signal):
    seen = []
    signal.connect(lambda *args: seen.append(args))
    return seen


def test_statistics_helpers():
    assert meets(1.0, None, None) and not meets(float("nan"), None, None)
    assert meets(1.0, "<=", 1.0) and not meets(1.0, "<", 1.0)
    low, high = wilson_interval(935, 1000)
    assert low == pytest.approx(0.918, abs=1e-3)
    assert high == pytest.approx(0.949, abs=1e-3)
    assert wilson_interval(0, 0) == (0.0, 1.0)


def test_registers_section_and_edits_through_one_undo_step(qapp):
    connector, _lane, service = make_service()
    changed = collect(service.setupChanged)
    service.edit_setup(lambda s: s.rows.pop(), "Delete tolerance")
    assert connector.edits == ["Delete tolerance"] and len(changed) == 1
    assert len(connector.gui_state.capture()["tolerancing"]["rows"]) == 2

    def broken(value):
        value.rows.clear()
        raise RuntimeError("no")

    with pytest.raises(RuntimeError):
        service.edit_setup(broken, "Broken")
    assert len(service.setup.rows) == 2


def test_works_without_the_merge_time_connector_features(qapp):
    class Bare:
        document_state = DocumentState()

        def get_optic(self):
            return singlet()

    service = TolerancingService(Bare())
    service.edit_setup(lambda s: None, "Nothing")
    assert service.state == "idle"
    service.shutdown()


def test_monte_carlo_streams_and_goes_stale(qapp):
    connector, lane, service = make_service()
    states = collect(service.stateChanged)
    rows = collect(service.mcRowsAppended)
    stale = collect(service.staleChanged)
    service.run_monte_carlo()
    service.run_sensitivity()  # ignored: one job at a time
    assert len(lane.queue) == 1
    lane.run()
    data = service.last_monte_carlo
    assert [s for (s,) in states] == ["running", "idle"]
    assert data.complete and data.finished and len(data.records) == 60
    assert isinstance(data, dict) and set(data["nominal"]) == {"efl", "spot"}
    assert sum(len(batch) for (batch,) in rows) == 60
    assert service.last_seed == 7 and not service.is_stale

    # limits do not invalidate a run, numbers and the lens do
    service.edit_setup(lambda s: setattr(s.criteria[0], "limit", 49.0), "Limit")
    assert not service.is_stale
    service.edit_setup(lambda s: setattr(s.rows[0], "plus", 0.7), "Edit")
    assert service.is_stale and stale == [(True,)]
    service.edit_setup(lambda s: setattr(s.rows[0], "plus", 0.5), "Edit")
    connector.document_state.change()
    assert service.is_stale


def test_pinning_the_drawn_seed_is_not_stale(qapp):
    _connector, lane, service = make_service()
    service.edit_setup(lambda s: setattr(s.mc, "seed", None), "Random")
    service.run_monte_carlo()
    lane.run()
    seed = service.last_seed
    service.edit_setup(lambda s: setattr(s.mc, "seed", seed), "Pin")
    assert not service.is_stale


def test_sensitivity_shares_reproduce_and_inverse(qapp):
    _connector, lane, service = make_service()
    ready = collect(service.sensitivityReady)
    service.run_sensitivity()
    lane.run()
    assert len(ready) == 1 and service.selected_criterion == "efl"
    assert set(service.last_sensitivity["nominal"]) == {"efl", "spot"}
    shares = service.sensitivity_shares()
    assert max(shares.values()) == 1.0 and set(shares) == {"r1", "t1", "r1b"}
    assert shares["r1b"] < shares["r1"]
    assert service.sensitivity_seconds_per_trial > 0
    # the trial count is not part of a sensitivity run
    service.edit_setup(lambda s: setattr(s.mc, "trials", 99), "Trials")
    assert not service.is_stale

    reproduced = collect(service.reproduced)
    service.reproduce(row_uid="r1", side="plus")
    lane.run()
    assert reproduced[0][0]["row_uid"] == "r1" and not reproduced[0][0]["stale"]

    inverse = collect(service.inverseReady)
    service.run_inverse()
    lane.run()
    assert set(inverse[0][0].limits) == {"r1", "t1", "r1b"}


def test_bulk_sources_become_tagged_rows(qapp):
    _connector, lane, service = make_service()
    expanded = collect(service.tableExpanded)
    service.expand_table({"values": {"thickness": 0.1}}, "Shop")
    lane.run()
    rows, name = expanded[0]
    assert name == "Shop" and rows[0].source == "table"
    assert rows[0].source_name == "Shop" and rows[0].plus == 0.1


def test_failures_stop_remap_and_reset(qapp):
    _connector, lane, service = make_service()
    failures = collect(service.failed)
    service.edit_setup(lambda s: s.criteria.clear(), "Clear")
    service.run_sensitivity()
    lane.run()
    assert failures[-1][0].endswith("No criteria to evaluate.")
    assert service.state == "idle"

    service.run_monte_carlo()
    service.stop()
    assert service.state == "idle" and service.last_monte_carlo is None

    messages = service.remap_surfaces({1: None, 2: 1, 3: 2})
    assert messages == ["3 tolerances"]
    assert service.setup.rows == []
    service.restore(None)
    assert service.setup.criteria == []


def test_another_lens_drops_the_results(qapp):
    _connector, lane, service = make_service()
    service.run_monte_carlo()
    lane.run()
    service.restore(service.capture())  # undo/redo of the same setup
    assert service.last_monte_carlo is not None
    service.restore(None)
    assert service.last_monte_carlo is None and not service.is_stale


def test_results_panel_shows_and_exports_every_tab(qapp, tmp_path):
    _connector, lane, service = make_service()
    panel = TolerancingResultsPanel(service)
    panel.resize(900, 700)
    panel.show()
    selected = collect(service.rowSelectionRequested)
    assert panel.csv_rows() == []

    service.run_sensitivity()
    lane.run()
    changes = [max(abs(i.minus), abs(i.plus)) for i in panel.tornado.items]
    assert changes == sorted(changes, reverse=True)
    assert panel.rss_table.rowCount() == 3
    assert "RSS predicted" in panel.rss_label.text()
    panel.tornado.barClicked.emit("t1")
    assert selected == [("t1",)]
    assert len(panel.csv_rows()) == 7

    service.run_monte_carlo()
    lane.run()
    qapp.processEvents()
    assert panel.trials_model.rowCount() == 60
    assert sum(panel.histogram.bins.counts) == 60
    assert panel.yield_chip.label.text().startswith("Yield ")
    assert "Wilson" in panel.yield_chip.label.text()
    assert set(panel.compensator_histograms) == {"quick_focus"}
    panel.tabs.setCurrentIndex(1)
    summary = panel.csv_rows()
    assert summary[1][3] == 60 and summary[2][0] == "EFL"
    path = tmp_path / "yield.csv"
    panel.export_csv(str(path))
    with path.open(encoding="utf-8") as stream:
        assert len(list(csv.reader(stream))) == len(summary)

    panel._filter_bin(*panel.histogram.bins.bin_range(0))
    assert panel.tabs.currentIndex() == 2
    assert panel.trials_filter.rowCount() == panel.histogram.bins.counts[0]
    panel._clear_filter()
    assert panel.trials_filter.rowCount() == 60
    assert len(panel.csv_rows()) == 61
    reproduced = collect(service.reproduced)
    panel.trials_view.selectRow(3)
    panel.inspect_button.click()
    lane.run()
    assert reproduced[0][0]["index"] == 3

    service.edit_setup(lambda s: setattr(s.rows[0], "plus", 0.9), "Edit")
    assert panel.stale_banner.isVisible()
    for theme in ("light", "dark"):
        panel.set_theme(theme)
        for tab in range(3):
            panel.tabs.setCurrentIndex(tab)
            assert not panel.grab().isNull()
    panel.close()


def test_panel_counts_failed_trials_against_yield(qapp):
    _connector, lane, service = make_service()
    panel = TolerancingResultsPanel(service)
    service.run_monte_carlo()
    lane.run()
    data = service.last_monte_carlo
    data.records[0]["failed"] = True
    data.records[0]["criteria"]["efl"] = float("nan")
    data.complete, data.total = False, 80
    panel.refresh()
    assert panel.histogram.bins.failed == 1
    assert "1 failed trials excluded" in panel.failed_label.text()
    assert "Partial result: 60 of 80" in panel.failed_label.text()
    panel._filter_failed()
    assert panel.trials_filter.rowCount() == 1


@pytest.fixture
def real_lane(qapp):
    connector = Connector()
    try:
        # its worker also ends pool processes when it is killed
        from optiland_gui.services.tolerancing_lane import TolerancingLane
    except ImportError:
        lane = jobs = CalculationJobs(connector.document_state)
    else:
        lane = TolerancingLane(connector.document_state)
        jobs = lane.jobs
    yield connector, lane
    lane.shutdown()
    wait_for(qapp, lambda: jobs._process is None)


@pytest.mark.parametrize("workers", [1, 2])
def test_real_worker_runs_and_stops(qapp, real_lane, workers, monkeypatch):
    connector, lane = real_lane
    service = TolerancingService(connector, lane)
    problem = setup(trials=20, workers=workers)
    service.restore(problem.to_dict())
    service.run_monte_carlo()
    wait_for(qapp, lambda: service.state == "idle", timeout=120)
    data = service.last_monte_carlo
    assert data.complete, data.error
    assert len(data.records) == 20

    # short chunks, so that a parallel run stops itself without a worker kill,
    # which on this fallback lane would leave pool processes behind
    service.edit_setup(lambda s: setattr(s.mc, "trials", 400), "Long")
    service.run_monte_carlo()
    wait_for(
        qapp,
        lambda: (
            service.last_monte_carlo is not data and service.last_monte_carlo.records
        ),
        timeout=120,
    )
    started = time.monotonic()
    service.stop()
    wait_for(qapp, lambda: service.state == "idle", timeout=30)
    assert time.monotonic() - started < 5
    assert not service.last_monte_carlo.complete
    assert service.last_monte_carlo.error == "Stopped"
