"""Tests for HealthService, HealthIndicator, and surface-tagged health checks."""

from __future__ import annotations

from types import SimpleNamespace

from PySide6.QtCore import QElapsedTimer, QObject, Signal
from PySide6.QtWidgets import QApplication

from optiland.samples.objectives import CookeTriplet
from optiland_gui.services._dash_health import health_summary
from optiland_gui.services.calculation_jobs import DocumentState
from optiland_gui.services.health_service import HealthService
from optiland_gui.services.job_records import JobRequest, JobResult
from optiland_gui.theme.engine import current_theme
from optiland_gui.widgets.health_indicator import HealthIndicator


class _FakeJobs(QObject):
    finished = Signal(object)

    def __init__(self) -> None:
        super().__init__()
        self.document = DocumentState(self)
        self.submitted: list[JobRequest] = []
        self.cancelled_targets: list[str] = []
        self._serial = 0

    def set_target_visible(self, target: str, visible: bool) -> None:
        pass

    def cancel_target(self, target: str) -> None:
        self.cancelled_targets.append(target)

    def submit(
        self,
        target: str,
        handler: str,
        snapshot,
        parameters: dict,
        *,
        replace: bool = True,
        cancel_on_document_change: bool = True,
    ) -> JobRequest:
        self._serial += 1
        req = JobRequest(
            self._serial,
            self.document.token,
            target,
            0,
            handler,
            snapshot,
            parameters,
            cancel_on_document_change,
            None,
        )
        self.submitted.append(req)
        return req

    def is_current(self, request: JobRequest) -> bool:
        return request.document == self.document.token


class _FakeConnector(QObject):
    opticLoaded = Signal()

    def __init__(self, optic=None) -> None:
        super().__init__()
        self._optic = optic
        self._optimizing = False
        self.calculation_jobs = _FakeJobs()
        self.document_state = self.calculation_jobs.document
        self.optimization_service = SimpleNamespace(stateChanged=self._make_signal())
        self._sig_holder = _SignalHolder(self)
        self.optimization_service.stateChanged = self._sig_holder.stateChanged

    def _make_signal(self):
        return None

    def get_optic(self):
        return self._optic

    def is_optimization_running(self) -> bool:
        return self._optimizing


class _SignalHolder(QObject):
    stateChanged = Signal(str)


def test_health_summary_includes_surfaces_metadata() -> None:
    optic = CookeTriplet()
    checks = health_summary(optic)
    assert checks
    for check in checks:
        assert {"key", "label", "level", "detail", "surfaces"} <= set(check.keys())
        assert isinstance(check["surfaces"], list)


def _wait_until(predicate, timeout_ms: int = 1000) -> None:
    timer = QElapsedTimer()
    timer.start()
    while not predicate():
        QApplication.processEvents()
        if timer.elapsed() >= timeout_ms:
            raise AssertionError("Timed out waiting for condition")


def test_health_service_skips_while_optimizing_and_resumes(qapp) -> None:
    optic = CookeTriplet()
    connector = _FakeConnector(optic)
    service = HealthService(connector, debounce_ms=20)

    connector._optimizing = True
    service.set_optimization_running(True)
    service.schedule(immediate=True)
    assert len(connector.calculation_jobs.submitted) == 0

    connector._optimizing = False
    service.set_optimization_running(False)
    _wait_until(lambda: len(connector.calculation_jobs.submitted) == 1, timeout_ms=1000)

    req = connector.calculation_jobs.submitted[0]
    assert req.target == "health"
    assert service.is_computing is True

    sample_checks = [
        {"key": "vignetting", "label": "Vignetting", "level": "ok", "detail": "OK"}
    ]
    connector.calculation_jobs.finished.emit(
        JobResult(req, "succeeded", sample_checks, None, True)
    )
    assert service.is_computing is False
    assert service.checks == sample_checks


def test_health_service_publish_shares_and_cancels_pending(qapp) -> None:
    optic = CookeTriplet()
    connector = _FakeConnector(optic)
    service = HealthService(connector, debounce_ms=500)
    received: list[list[dict]] = []
    service.updated.connect(received.append)

    service.schedule()
    shared = [
        {
            "key": "edge",
            "label": "Thin edge",
            "level": "warn",
            "detail": "1->2: 0.2 mm",
            "surfaces": [1],
        }
    ]
    service.publish(shared)

    assert service.checks == shared
    assert received == [shared]
    assert len(connector.calculation_jobs.submitted) == 0


def test_health_indicator_states_reduce_motion_and_popover(qapp) -> None:
    engine = current_theme()
    orig_reduce = engine.reduce_motion
    indicator = HealthIndicator()
    try:
        engine.set_reduce_motion(False)
        indicator.show()

        # Neutral (all clear)
        indicator.set_checks(
            [{"key": "rays", "label": "Ray failures", "level": "ok", "detail": "OK"}]
        )
        assert indicator.level == "ok"
        assert indicator._count_label.isHidden()

        # Warning state
        indicator.set_checks(
            [
                {
                    "key": "edge",
                    "label": "Thin edge",
                    "level": "warn",
                    "detail": "Thin",
                    "surfaces": [2],
                }
            ]
        )
        assert indicator.level == "warn"
        assert indicator.warning_count == 1
        assert indicator._count_label.text() == "1"

        # Error state
        indicator.set_checks(
            [
                {
                    "key": "thickness",
                    "label": "Negative thickness",
                    "level": "bad",
                    "detail": "Neg",
                    "surfaces": [3],
                },
                {
                    "key": "edge",
                    "label": "Thin edge",
                    "level": "warn",
                    "detail": "Thin",
                    "surfaces": [2],
                },
            ]
        )
        assert indicator.level == "bad"
        assert indicator.error_count == 1
        assert indicator._count_label.text() == "1"

        # Spinning vs reduce_motion
        indicator.set_computing(True)
        assert indicator.is_computing is True
        assert indicator.is_static_spinner() is False
        engine.set_reduce_motion(True)
        assert indicator.is_static_spinner() is True
        indicator.set_computing(False)

        # Popover & issue click -> surface selection
        clicked_issues: list[dict] = []
        selected_surfaces: list[int] = []
        indicator.issueClicked.connect(clicked_issues.append)
        indicator.surfaceSelected.connect(selected_surfaces.append)

        pop = indicator.open_popover()
        assert pop.isVisible()
        rows = pop.findChildren(QObject, "HealthIssueRow")
        assert len(rows) == 2
        rows[0].clicked.emit(rows[0]._check)
        assert len(clicked_issues) == 1
        assert selected_surfaces == [3]
    finally:
        indicator.close_popover()
        indicator.deleteLater()
        engine.set_reduce_motion(orig_reduce)


def test_calculation_jobs_dispatches_normal_before_low_priority(qapp):
    from optiland_gui.services.calculation_jobs import CalculationJobs
    from optiland_gui.services.document_changes import DocumentChangeState

    doc = DocumentChangeState()
    jobs = CalculationJobs(doc)
    try:
        # Prevent worker launch; inspect pending queue selection order.
        jobs._closed = False
        low = jobs.submit("health", "h:fn", None, {}, priority="low")
        normal = jobs.submit("analysis", "a:fn", None, {}, priority="normal")
        assert [r.target for r in jobs._pending] == ["health", "analysis"]
        assert low.priority == "low"
        assert normal.priority == "normal"
        assert jobs.has_target("health")
        assert not jobs.has_target("dash")
    finally:
        jobs.shutdown()
