"""GUI-side coordinator of tolerancing: the setup, the runs and their results.

``TolerancingService`` owns the :class:`ToleranceSetup`, submits jobs to the
tolerancing lane and keeps the last results. Results are not saved with the
lens; the setup is, as the ``"tolerancing"`` GUI state section.
"""

from __future__ import annotations

import math
import operator
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import QCoreApplication, QObject, Signal, Slot

from optiland_gui.services.job_records import OpticSnapshot
from optiland_gui.services.tolerancing_model import (
    MonteCarloSettings,
    ToleranceRow,
    ToleranceSetup,
    new_uid,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from optiland_gui.services.job_records import JobRequest, JobResult

_HANDLERS = "optiland_gui.services.tolerancing_jobs:"
_RUN_TARGET = "tolerancing.run"
_COMPARISONS = {
    "<=": operator.le,
    "<": operator.lt,
    ">=": operator.ge,
    ">": operator.gt,
}
#: Normal quantile of a 95 % confidence interval.
_Z95 = 1.959963984540054


def meets(value: float, limit_op: str | None, limit: float | None) -> bool:
    """Return whether a criterion value passes its yield limit.

    A criterion without a limit passes; a non-finite value always fails.

    Args:
        value: The trial value.
        limit_op: One of ``"<="``, ``"<"``, ``">="``, ``">"`` or None.
        limit: The limit, or None.
    """
    if not math.isfinite(value):
        return False
    if limit_op not in _COMPARISONS or limit is None:
        return True
    return bool(_COMPARISONS[limit_op](value, limit))


def wilson_interval(passed: int, total: int, z: float = _Z95) -> tuple[float, float]:
    """Return the Wilson score interval of a pass fraction.

    Args:
        passed: Number of passing trials.
        total: Number of trials.
        z: Normal quantile; the default gives 95 % confidence.

    Returns:
        ``(low, high)`` between 0 and 1; ``(0, 1)`` without trials.
    """
    if total <= 0:
        return 0.0, 1.0
    p = passed / total
    denominator = 1.0 + z * z / total
    centre = (p + z * z / (2.0 * total)) / denominator
    half = z * math.sqrt(p * (1.0 - p) / total + z * z / (4.0 * total * total))
    half /= denominator
    return max(0.0, centre - half), min(1.0, centre + half)


class RunData(dict):
    """An analysis result: a dict whose keys also read as attributes.

    Every result has:

    Attributes:
        setup: Copy of the setup the run used.
        snapshot: The nominal lens the run used.
        token: Optical document token at submission.
        fingerprint: Setup fingerprint at submission.
        meta: Names of the run's tolerances, criteria and compensators.
        elapsed: Run time in seconds.
    """

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = value


class SensitivityData(RunData):
    """Result of a sensitivity run.

    Attributes:
        rows: One dict per tolerance side: ``uid``, ``side``, ``value``,
            ``criteria`` and ``compensators``.
        nominal: Compensated nominal value per criterion uid.
        rss: Root-sum-square change per criterion uid.
        seconds_per_trial: Mean time of one trial.
    """

    def worst_changes(self, criterion_uid: str) -> dict[str, float]:
        """Return the largest absolute change from nominal per tolerance.

        Args:
            criterion_uid: The criterion.

        Returns:
            Row uid to change; NaN if a side could not be evaluated.
        """
        nominal = self.nominal.get(criterion_uid)
        worst: dict[str, float] = {}
        if nominal is None:
            return worst
        for row in self.rows:
            change = abs(row["criteria"][criterion_uid] - nominal)
            previous = worst.get(row["uid"], 0.0)
            worst[row["uid"]] = (
                math.nan
                if math.isnan(change) or math.isnan(previous)
                else max(previous, change)
            )
        return worst


class MonteCarloData(RunData):
    """Result of a Monte Carlo run, growing while it runs.

    Attributes:
        nominal: Compensated nominal value per criterion uid.
        records: One dict per finished trial: ``index``, ``criteria``,
            ``compensators``, ``perturbations`` and ``failed``.
        seed: The seed of the run.
        total: Number of trials requested.
        workers: Worker processes used.
        complete: False while running and for partial results.
        finished: True once no more rows will arrive.
        error: Why the result is partial, or an empty string.
    """


class InverseData(RunData):
    """Result of an inverse sensitivity run.

    Attributes:
        limits: Row uid to ``minus``, ``plus``, ``capped_minus``,
            ``capped_plus``, ``limiting_minus`` and ``limiting_plus``.
    """


@dataclass
class _Job:
    """GUI-only context of a lane request."""

    kind: str
    setup: ToleranceSetup
    snapshot: OpticSnapshot
    token: Any
    name: str = ""
    extra: dict = field(default_factory=dict)
    data: RunData | None = None


class TolerancingService(QObject):
    """Owns the tolerancing setup and runs its analyses.

    Args:
        connector: The GUI's ``OptilandConnector``.
        lane: A ``CalculationJobs``-compatible job lane. Defaults to the
            connector's ``tolerancing_lane``, or a private one.
        parent: Qt parent.
    """

    name = "tolerancing"
    schema = 1

    setupChanged = Signal()
    stateChanged = Signal(str)
    progress = Signal(dict)
    sensitivityReady = Signal(object)
    mcRowsAppended = Signal(object)
    mcFinished = Signal(object)
    inverseReady = Signal(object)
    staleChanged = Signal(bool)
    failed = Signal(str)
    tableExpanded = Signal(object, str)
    drawingImported = Signal(object, object)
    reproduced = Signal(object)
    criterionSelected = Signal(str)
    rowSelectionRequested = Signal(str)
    exportRequested = Signal()
    #: Emitted after every committed document change.
    documentCommitted = Signal()
    #: Emitted with the kind of a run that has just started.
    runStarted = Signal(str)

    def __init__(
        self, connector: Any, lane: Any = None, parent: QObject | None = None
    ) -> None:
        super().__init__(parent)
        self._connector = connector
        self._document = connector.document_state
        lane = lane or getattr(connector, "tolerancing_lane", None)
        if lane is None:
            from optiland_gui.services.calculation_jobs import CalculationJobs

            lane = CalculationJobs(self._document, self)
            app = QCoreApplication.instance()
            if app is not None:
                app.aboutToQuit.connect(lane.shutdown)
        self._lane = lane
        self._setup = ToleranceSetup()
        self._state = "idle"
        self._request: JobRequest | None = None
        self._sensitivity: SensitivityData | None = None
        self._monte_carlo: MonteCarloData | None = None
        self._inverse: InverseData | None = None
        self._criterion: str | None = None
        self._stale = False
        lane.progress.connect(self._on_progress)
        lane.finished.connect(self._on_finished)
        self._document.committed.connect(self._on_document_committed)
        registry = getattr(connector, "gui_state", None)
        if registry is not None:
            registry.register(self)

    # -- properties -----------------------------------------------------

    @property
    def setup(self) -> ToleranceSetup:
        """The current setup. Change it only through ``edit_setup``."""
        return self._setup

    @property
    def state(self) -> str:
        """``"idle"`` or ``"running"``."""
        return self._state

    @property
    def is_stale(self) -> bool:
        """Whether any kept result no longer matches the lens or setup."""
        return any(
            self.is_result_stale(result)
            for result in (self._sensitivity, self._monte_carlo, self._inverse)
        )

    @property
    def selected_criterion(self) -> str | None:
        """Uid of the criterion results are shown for."""
        return self._criterion

    @property
    def last_sensitivity(self) -> SensitivityData | None:
        """The last completed sensitivity run."""
        return self._sensitivity

    @property
    def last_monte_carlo(self) -> MonteCarloData | None:
        """The current or last Monte Carlo run."""
        return self._monte_carlo

    @property
    def last_inverse(self) -> InverseData | None:
        """The last completed inverse sensitivity run."""
        return self._inverse

    @property
    def sensitivity_seconds_per_trial(self) -> float | None:
        """Mean trial time of the last sensitivity run, for runtime estimates."""
        data = self._sensitivity
        return None if data is None else data.seconds_per_trial

    @property
    def last_seed(self) -> int | None:
        """Seed of the current or last Monte Carlo run."""
        data = self._monte_carlo
        return None if data is None else data.seed

    def is_result_stale(self, data: RunData | None) -> bool:
        """Return whether one result no longer matches the lens or setup.

        Args:
            data: A result, or None.
        """
        if data is None:
            return False
        if data.token != self._document.token:
            return True
        setup = self._setup
        if isinstance(data, MonteCarloData):
            seed = setup.mc.seed
            # pinning the seed a run drew does not change its numbers
            if data.setup.mc.seed is None and seed == data.seed:
                setup = replace(setup, mc=replace(setup.mc, seed=None))
        else:
            setup = replace(setup, mc=MonteCarloSettings())
        budgets = isinstance(data, InverseData)
        return setup.fingerprint(budgets=budgets) != data.fingerprint

    # -- GUI state section ----------------------------------------------

    def capture(self) -> dict:
        """Return the setup as a JSON-serializable dict."""
        return self._setup.to_dict()

    def restore(self, data: dict | None) -> None:
        """Replace the setup, as on lens load and undo/redo.

        Results are dropped when the new setup shares no tolerance with them,
        which is the case for another lens.

        Args:
            data: Output of ``capture``, or None for an empty setup.
        """
        setup = ToleranceSetup() if data is None else ToleranceSetup.from_dict(data)
        for warning in setup.load_warnings:
            self.failed.emit(warning)
        self._setup = setup
        uids = {row.uid for row in setup.rows}
        results = [self._sensitivity, self._monte_carlo, self._inverse]
        if any(r is not None for r in results) or self._request is not None:
            used = {
                row.uid
                for result in results
                if result is not None
                for row in result.setup.rows
            }
            job = None if self._request is None else self._request.context
            if job is not None:
                used.update(row.uid for row in job.setup.rows)
            if not uids & used:
                self._drop_results()
        self._after_setup_change()

    def remap_surfaces(self, mapping: dict[int, int | None]) -> list[str]:
        """Follow surfaces that were inserted, deleted or moved.

        Args:
            mapping: Old surface number to new number, or None if deleted.

        Returns:
            What was removed, such as ``["3 tolerances"]``.
        """
        before = (len(self._setup.compensators), len(self._setup.criteria))
        removed = self._setup.remap_surfaces(mapping)
        counts = (
            (len(removed), "tolerance"),
            (before[0] - len(self._setup.compensators), "compensator"),
            (before[1] - len(self._setup.criteria), "criterion"),
        )
        removals = []
        for count, noun in counts:
            if count:
                plural = "criteria" if noun == "criterion" else f"{noun}s"
                removals.append(f"{count} {noun if count == 1 else plural}")
        self._after_setup_change()
        return removals

    # -- setup edits and selection --------------------------------------

    def edit_setup(self, mutator: Callable[[ToleranceSetup], None], label: str) -> None:
        """Change the setup as one undoable step.

        Args:
            mutator: Changes the setup in place. If it raises, the setup is
                left as it was.
            label: Name of the undo step.
        """
        before = self._setup.to_dict()
        edit = getattr(self._connector, "gui_state_edit", None)
        with edit(label) if edit is not None else nullcontext():
            try:
                mutator(self._setup)
            except Exception:
                self._setup = ToleranceSetup.from_dict(before)
                raise
        self._after_setup_change()

    def set_selected_criterion(self, uid: str | None) -> None:
        """Choose the criterion results are shown for.

        Args:
            uid: A criterion uid.
        """
        if uid != self._criterion:
            self._criterion = uid
            self.criterionSelected.emit(uid or "")

    def select_row(self, uid: str) -> None:
        """Ask the setup UI to select a tolerance row.

        Args:
            uid: Row uid.
        """
        self.rowSelectionRequested.emit(uid)

    def request_export(self) -> None:
        """Ask the results panel to export."""
        self.exportRequested.emit()

    def sensitivity_shares(self, criterion_uid: str | None = None) -> dict[str, float]:
        """Return each tolerance's RSS contribution relative to the largest.

        Args:
            criterion_uid: Defaults to the selected criterion.

        Returns:
            Row uid to a value from 0 to 1. A tolerance whose trial could not be
            evaluated counts as 1.
        """
        data = self._sensitivity
        uid = criterion_uid or self._criterion
        if data is None or uid is None:
            return {}
        squares = {k: v * v for k, v in data.worst_changes(uid).items()}
        largest = max((v for v in squares.values() if math.isfinite(v)), default=0.0)
        return {
            key: 1.0
            if not math.isfinite(value)
            else (value / largest if largest else 0.0)
            for key, value in squares.items()
        }

    # -- runs -----------------------------------------------------------

    def run_sensitivity(self) -> None:
        """Start a sensitivity analysis."""
        self._start_run("sensitivity", "sensitivity")

    def run_monte_carlo(self) -> None:
        """Start a Monte Carlo analysis."""
        self._start_run("monte_carlo", "monte_carlo")

    def run_inverse(self) -> None:
        """Start an inverse sensitivity analysis; needs a criterion budget."""
        if not any(c.enabled and c.budget is not None for c in self._setup.criteria):
            self.failed.emit("Inverse limits need a criterion with a budget.")
            return
        self._start_run("inverse", "inverse")

    def stop(self) -> None:
        """Cancel the running analysis."""
        if self._request is not None:
            self._lane.cancel_target(_RUN_TARGET)

    def reproduce(
        self,
        index: int | None = None,
        row_uid: str | None = None,
        side: str | None = None,
    ) -> None:
        """Rebuild one trial's perturbed system; emits ``reproduced``.

        Args:
            index: Monte Carlo trial index.
            row_uid: Or a tolerance of the sensitivity run.
            side: ``"minus"`` or ``"plus"``, with ``row_uid``.
        """
        data = self._monte_carlo if index is not None else self._sensitivity
        if data is None or (index is None and (row_uid is None or side is None)):
            self.failed.emit("Run the analysis before inspecting a trial.")
            return
        parameters: dict = {"setup": data.setup.to_dict()}
        if index is not None:
            parameters.update(index=int(index), seed=data.seed, total=data.total)
        else:
            parameters.update(row_uid=row_uid, side=side)
        job = _Job("reproduce", data.setup, data.snapshot, data.token)
        self._submit("tolerancing.reproduce", "reproduce", job, parameters)

    def expand_table(self, table: dict, name: str) -> None:
        """Place a grade table on the lens; emits ``tableExpanded``.

        Args:
            table: The table or its ``values`` mapping.
            name: Source name of the new rows.
        """
        job = self._capture_job("table", name)
        if job is not None:
            parameters = {
                "table": table,
                "test_wavelength": self._setup.test_wavelength,
            }
            self._submit("tolerancing.table", "expand_table", job, parameters)

    def import_drawings(self, paths: list[str]) -> None:
        """Read ISO 10110 drawing files; emits ``drawingImported``.

        Args:
            paths: Drawing specification files.
        """
        job = self._capture_job("drawing")
        if job is not None:
            parameters = {"paths": [str(path) for path in paths]}
            self._submit("tolerancing.drawing", "drawing_import", job, parameters)

    def shutdown(self) -> None:
        """Close the job lane this service created."""
        if self._lane.parent() is self:
            self._lane.shutdown()

    # -- internals ------------------------------------------------------

    def _capture_job(self, kind: str, name: str = "") -> _Job | None:
        setup = ToleranceSetup.from_dict(self._setup.to_dict())
        try:
            snapshot = OpticSnapshot.capture(self._connector.get_optic())
        except Exception as exc:  # unsupported custom components
            self.failed.emit(str(exc))
            return None
        return _Job(kind, setup, snapshot, self._document.token, name)

    def _submit(
        self, target: str, handler: str, job: _Job, parameters: dict
    ) -> JobRequest | None:
        try:
            return self._lane.submit(
                target,
                _HANDLERS + handler,
                job.snapshot,
                parameters,
                cancel_on_document_change=False,
                context=job,
            )
        except RuntimeError as exc:
            self.failed.emit(str(exc))
            return None

    def _start_run(self, kind: str, handler: str) -> None:
        if self._state == "running":
            return
        job = self._capture_job(kind)
        if job is None:
            return
        self._request = self._submit(
            _RUN_TARGET, handler, job, {"setup": job.setup.to_dict()}
        )
        if self._request is not None:
            self._set_state("running")
            self.runStarted.emit(kind)

    def _set_state(self, state: str) -> None:
        if state != self._state:
            self._state = state
            self.stateChanged.emit(state)

    def _monte_carlo_data(
        self, job: _Job, meta: dict, nominal: dict, seed: int, total: int, workers: int
    ) -> MonteCarloData:
        return self._run_data(
            MonteCarloData,
            job,
            meta,
            elapsed=0.0,
            nominal=nominal,
            records=[],
            seed=seed,
            total=total,
            workers=workers,
            complete=False,
            finished=False,
            error="",
        )

    def _run_data(self, cls: type, job: _Job, meta: dict, **values: Any) -> Any:
        setup = job.setup
        if cls is not MonteCarloData:
            setup = replace(setup, mc=MonteCarloSettings())
        return cls(
            setup=job.setup,
            snapshot=job.snapshot,
            token=job.token,
            fingerprint=setup.fingerprint(budgets=cls is InverseData),
            meta=meta,
            **values,
        )

    @Slot(object, dict)
    def _on_progress(self, request: JobRequest, message: dict) -> None:
        if request is not self._request:
            return
        job = request.context
        details = message.get("details") or {}
        if "meta" in details:
            meta = details["meta"]
            job.data = self._monte_carlo_data(
                job,
                meta,
                details["nominal"],
                meta["seed"],
                message["total"],
                meta["workers"],
            )
            self._monte_carlo = job.data
            self._ensure_criterion()
            self._update_stale()
        rows = details.get("rows")
        if rows and job.kind == "monte_carlo" and job.data is not None:
            job.data.records.extend(rows)
            self.mcRowsAppended.emit(rows)
        self.progress.emit(
            {
                "kind": job.kind,
                "stage": message["stage"],
                "completed": message["completed"],
                "total": message["total"],
            }
        )

    @Slot(object)
    def _on_finished(self, result: JobResult) -> None:
        job = result.request.context
        if not isinstance(job, _Job):
            return
        is_run = result.request.target == _RUN_TARGET
        if is_run:
            if result.request is not self._request:
                return
            self._request = None
        error = ""
        if result.status == "failed":
            lines = result.error.strip().splitlines()
            error = lines[-1] if lines else "Tolerancing job failed."
        if job.kind == "monte_carlo":
            self._finish_monte_carlo(job, result, error)
        elif result.status == "succeeded":
            self._finish(job, result.data)
        if is_run:
            self._set_state("idle")
        if error:
            self.failed.emit(error)

    def _finish(self, job: _Job, data: dict) -> None:
        if job.kind == "sensitivity":
            self._sensitivity = self._run_data(
                SensitivityData,
                job,
                data["meta"],
                elapsed=data["elapsed"],
                rows=data["rows"],
                nominal=data["nominal"],
                rss=data["rss"],
                seconds_per_trial=data["seconds_per_trial"],
            )
            self._ensure_criterion()
            self._update_stale()
            self.sensitivityReady.emit(self._sensitivity)
        elif job.kind == "inverse":
            self._inverse = self._run_data(
                InverseData,
                job,
                data["meta"],
                elapsed=data["elapsed"],
                limits=data["limits"],
            )
            self._update_stale()
            self.inverseReady.emit(self._inverse)
        elif job.kind == "reproduce":
            stale = job.token != self._document.token
            self.reproduced.emit({**data, "stale": stale})
        elif job.kind == "table":
            rows = self._new_rows(data["rows"], "table", job.name)
            self.tableExpanded.emit(rows, job.name)
            if data["skipped"]:
                self.failed.emit("; ".join(data["skipped"]))
        elif job.kind == "drawing":
            rows = self._new_rows(data["rows"], "drawing")
            self.drawingImported.emit(rows, data["skipped"])

    def _finish_monte_carlo(self, job: _Job, result: JobResult, error: str) -> None:
        data = job.data
        if result.status == "succeeded":
            payload = result.data
            if data is None:  # the lens changed before the first progress
                data = self._monte_carlo_data(
                    job,
                    payload["meta"],
                    payload["nominal"],
                    payload["seed"],
                    payload["total"],
                    payload["workers"],
                )
                self._monte_carlo = data
                self._ensure_criterion()
            data.records[:] = payload["records"]
            data.elapsed = payload["elapsed"]
            data.complete = payload["complete"]
            data.error = payload["error"]
        elif data is None:
            return
        else:
            data.error = error or "Stopped"
        data.finished = True
        self._update_stale()
        self.mcFinished.emit(data)
        if result.status == "succeeded" and data.error:
            self.failed.emit(
                f"Monte Carlo stopped after {len(data.records)} of "
                f"{data.total} trials: {data.error}"
            )

    @staticmethod
    def _new_rows(
        rows: Iterable[dict], source: str, name: str = ""
    ) -> list[ToleranceRow]:
        return [
            ToleranceRow(
                new_uid(),
                row["type"],
                row["target"],
                row["minus"],
                row["plus"],
                row["distribution"],
                source=source,
                source_name=row.get("source_name", name),
            )
            for row in rows
        ]

    def _drop_results(self) -> None:
        running, self._request = self._request, None
        self._sensitivity = self._monte_carlo = self._inverse = None
        if running is not None:
            self._lane.cancel_target(_RUN_TARGET)
            self._set_state("idle")

    def _ensure_criterion(self) -> None:
        enabled = [c.uid for c in self._setup.criteria if c.enabled]
        if self._criterion not in enabled:
            self.set_selected_criterion(enabled[0] if enabled else None)

    def _after_setup_change(self) -> None:
        self._ensure_criterion()
        self.setupChanged.emit()
        self._update_stale()

    def _update_stale(self) -> None:
        stale = self.is_stale
        if stale != self._stale:
            self._stale = stale
            self.staleChanged.emit(stale)

    @Slot(object)
    def _on_document_committed(self, _change: Any) -> None:
        self._update_stale()
        self.documentCommitted.emit()
