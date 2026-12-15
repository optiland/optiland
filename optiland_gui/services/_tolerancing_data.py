"""Result containers and pure helpers of the tolerancing service.

Re-exported by :mod:`optiland_gui.services.tolerancing_service`. No Qt.
"""

from __future__ import annotations

import math
import operator
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from .tolerancing_model import MonteCarloSettings

if TYPE_CHECKING:
    from collections.abc import Iterable

    from .tolerancing_model import ToleranceSetup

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


def sensitivity_shares(data: SensitivityData, criterion_uid: str) -> dict[str, float]:
    """Return each tolerance's RSS contribution relative to the largest.

    Args:
        data: The sensitivity result.
        criterion_uid: The criterion.

    Returns:
        Row uid to a value from 0 to 1. A tolerance whose trial could not be
        evaluated counts as 1.
    """
    squares = {k: v * v for k, v in data.worst_changes(criterion_uid).items()}
    largest = max((v for v in squares.values() if math.isfinite(v)), default=0.0)
    return {
        key: 1.0 if not math.isfinite(value) else (value / largest if largest else 0.0)
        for key, value in squares.items()
    }


def result_is_stale(data: RunData, setup: ToleranceSetup, token: Any) -> bool:
    """Return whether a result no longer matches the lens or setup.

    Args:
        data: A result.
        setup: The current setup.
        token: The current optical document token.
    """
    if data.token != token:
        return True
    if isinstance(data, MonteCarloData):
        seed = setup.mc.seed
        # pinning the seed a run drew does not change its numbers
        if data.setup.mc.seed is None and seed == data.seed:
            setup = replace(setup, mc=replace(setup.mc, seed=None))
    else:
        setup = replace(setup, mc=MonteCarloSettings())
    budgets = isinstance(data, InverseData)
    return setup.fingerprint(budgets=budgets) != data.fingerprint


def used_row_uids(results: Iterable[RunData | None], job_setup: Any) -> set[str]:
    """Return the uids of every tolerance row a result or a running job used.

    Args:
        results: Kept results; None entries are skipped.
        job_setup: The setup of the running job, or None.
    """
    used = {
        row.uid for result in results if result is not None for row in result.setup.rows
    }
    if job_setup is not None:
        used.update(row.uid for row in job_setup.rows)
    return used


def removal_lines(tolerances: int, compensators: int, criteria: int) -> list[str]:
    """Describe removed setup entries, such as ``["3 tolerances"]``.

    Args:
        tolerances: Number of removed tolerance rows.
        compensators: Number of removed compensators.
        criteria: Number of removed criteria.
    """
    removals = []
    for count, noun in (
        (tolerances, "tolerance"),
        (compensators, "compensator"),
        (criteria, "criterion"),
    ):
        if count:
            plural = "criteria" if noun == "criterion" else f"{noun}s"
            removals.append(f"{count} {noun if count == 1 else plural}")
    return removals
