"""Batched execution of the core sensitivity analysis.

Used by :func:`optiland_gui.services.tolerancing_jobs.sensitivity`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from optiland.tolerancing import SensitivityAnalysis, Tolerancing

from ._tolerancing_problem import _Problem, _Throttle
from .job_records import check_cancelled

if TYPE_CHECKING:
    from collections.abc import Callable
    from threading import Event

#: Most tolerances, and most criteria, in one run of ``SensitivityAnalysis``.
SENSITIVITY_BATCH = 6


def _batches(items: list) -> list[list]:
    size = SENSITIVITY_BATCH
    return [items[i : i + size] for i in range(0, len(items), size)]


def _compensate_with(tolerancing: Tolerancing, operands: list) -> None:
    """Keep compensating against every criterion while a batch is evaluated."""
    compensate = tolerancing.apply_compensators

    def apply_compensators() -> dict:
        batch, tolerancing.operands = tolerancing.operands, operands
        try:
            return compensate()
        finally:
            tolerancing.operands = batch

    tolerancing.apply_compensators = apply_compensators


class _SensitivityRun:
    """Results and progress shared by the batches of one sensitivity analysis.

    Args:
        problem: The built problem; its operands and tolerances are the whole
            setup's.
        progress: Worker progress reporter.
        cancelled: Cancellation flag.
        total: Number of core trials over all batches.
    """

    def __init__(
        self,
        problem: _Problem,
        progress: Callable[..., None],
        cancelled: Event,
        total: int,
    ) -> None:
        self._problem = problem
        self._progress = progress
        self._cancelled = cancelled
        self._total = total
        self._throttle = _Throttle()
        self._pending: list[dict] = []
        self._done = 0
        self.rows: dict[tuple[str, str], dict] = {}
        self.nominal: dict[str, float] = {}
        self.squares: dict[str, float] = {}

    def analyse(self, indices: list[int], batch: list) -> None:
        """Run the core analysis for one criterion batch and tolerance batch.

        Args:
            indices: Positions of the criteria of this batch in the problem.
            batch: The tolerances of this batch.
        """
        tolerancing = self._problem.tolerancing
        perturbations, operands = tolerancing.perturbations, tolerancing.operands
        uids = [self._problem.criterion_uids[i] for i in indices]
        tolerancing.operands = [operands[i] for i in indices]
        tolerancing.perturbations = batch
        try:
            analysis = SensitivityAnalysis(tolerancing)
            names = analysis.operand_names

            def callback(index: int, count: int, row: dict) -> None:
                self._record(index, row, names, uids)

            analysis.run(callback=callback)
            estimate = analysis.rss_estimate()
        finally:
            tolerancing.operands = operands
            tolerancing.perturbations = perturbations
        for uid, value, change in zip(
            uids, estimate["nominal"], estimate["rss_change"], strict=True
        ):
            self.nominal[uid] = float(value)
            self.squares[uid] = self.squares.get(uid, 0.0) + float(change) ** 2

    def _record(self, index: int, row: dict, names: list[str], uids: list[str]) -> None:
        """Merge one core result row into the record of its tolerance side."""
        check_cancelled(self._cancelled)
        key = (row["perturbation_type"], "minus" if index % 2 == 0 else "plus")
        record = self.rows.setdefault(
            key,
            {
                "uid": key[0],
                "side": key[1],
                "value": float(row["perturbation_value"]),
                "criteria": {},
                "compensators": self._problem.compensator_values(row),
            },
        )
        for uid, name in zip(uids, names, strict=True):
            record["criteria"][uid] = float(row[name])
        self._done += 1
        # a row is complete once the last criterion batch saw it
        if len(record["criteria"]) == len(self._problem.criterion_uids):
            self._pending.append(record)
        if self._throttle.ready(self._done == self._total):
            self._progress(
                "Running sensitivity",
                self._done,
                self._total,
                details={"rows": self._pending[:]},
            )
            self._pending.clear()
