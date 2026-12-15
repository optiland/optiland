"""The built core problem behind the tolerancing job handlers.

Re-exported by :mod:`optiland_gui.services.tolerancing_jobs`.
"""

from __future__ import annotations

import math
import time
from typing import TYPE_CHECKING

from optiland.tolerancing.tolerance import Tolerance

from .tolerancing_model import ToleranceSetup, build_tolerancing

if TYPE_CHECKING:
    from .job_records import OpticSnapshot
    from .tolerancing_model import BuildResult

#: Minimum seconds between progress messages, so at most 10 per second.
PROGRESS_INTERVAL = 0.1
#: Key of the quick focus compensator in trial records.
QUICK_FOCUS_KEY = "quick_focus"


class _UidTolerance(Tolerance):
    """A tolerance whose result column is the row uid.

    Core result tables are keyed by label, and two rows can share a label.
    Module level, so that it can be pickled into Monte Carlo pool processes.
    """

    uid = ""

    @property
    def label(self) -> str:
        """Return the row uid."""
        return self.uid


class _Throttle:
    """True at most once per ``PROGRESS_INTERVAL``."""

    def __init__(self) -> None:
        self._last = -math.inf

    def ready(self, force: bool = False) -> bool:
        now = time.monotonic()
        if not force and now - self._last < PROGRESS_INTERVAL:
            return False
        self._last = now
        return True


class _Problem:
    """A built core problem with the names needed to translate its results."""

    def __init__(self, snapshot: OpticSnapshot, parameters: dict) -> None:
        self.optic = snapshot.restore()
        self.setup = ToleranceSetup.from_dict(parameters["setup"])
        built: BuildResult = build_tolerancing(self.optic, self.setup)
        self.tolerancing = built.tolerancing
        self.row_uids = built.row_uids
        self.criterion_uids = built.criterion_uids
        self.invalid = built.invalid
        perturbations = self.tolerancing.perturbations
        by_uid = {row.uid: row for row in self.setup.rows}
        self.tolerances = []
        for k, (uid, old) in enumerate(zip(self.row_uids, perturbations, strict=True)):
            self.tolerances.append(
                {
                    "uid": uid,
                    "label": old.label,
                    "type": by_uid[uid].type,
                    "units": old.type.units,
                    "minus": old.minus,
                    "plus": old.plus,
                }
            )
            new = _UidTolerance(old.type, old.minus, old.plus, old.distribution)
            new.uid = uid
            perturbations[k] = new

        criteria = {c.uid: c for c in self.setup.criteria}
        self.criteria = [
            {"uid": uid, "label": criteria[uid].label or criteria[uid].operand_type}
            for uid in self.criterion_uids
        ]
        self.compensators = []
        if self.tolerancing.quick_focus is not None:
            self.compensators.append(
                {"key": QUICK_FOCUS_KEY, "label": "Quick focus: image distance"}
            )
        enabled = [c for c in self.setup.compensators if c.enabled]
        for compensator, variable in zip(
            enabled, self.tolerancing.compensator.variables, strict=False
        ):
            self.compensators.append({"key": compensator.uid, "label": str(variable)})
        self._optimizer_keys = [c.uid for c in enabled]

    def meta(self) -> dict:
        """Names and order of everything a trial record refers to."""
        return {
            "tolerances": self.tolerances,
            "criteria": self.criteria,
            "compensators": self.compensators,
            "invalid": self.invalid,
        }

    def nominal(self) -> dict[str, float]:
        """Return the compensated nominal value of every criterion."""
        self.tolerancing.reset()
        try:
            self.tolerancing.apply_compensators()
            return self.criteria_values(self.tolerancing.evaluate())
        finally:
            self.tolerancing.reset()

    def criteria_values(self, values: list[float]) -> dict[str, float]:
        return dict(zip(self.criterion_uids, map(float, values), strict=True))

    def compensator_values(self, row: dict) -> dict[str, float]:
        """Pick the compensator columns of a core result row."""
        result = {}
        focus = self.tolerancing.quick_focus
        quick_focus = None if focus is None else focus.label
        for name, value in row.items():
            if name == quick_focus:
                result[QUICK_FOCUS_KEY] = float(value)
                continue
            head, separator, _ = name.partition(":")
            if separator and head.startswith("C") and head[1:].isdigit():
                result[self._optimizer_keys[int(head[1:])]] = float(value)
        return result

    def record(self, index: int, row: dict) -> dict:
        """Translate one core Monte Carlo row into a trial record."""
        values = [
            float(row[f"{i}: {operand}"])
            for i, operand in enumerate(self.tolerancing.operands)
        ]
        return {
            "index": int(index),
            "criteria": self.criteria_values(values),
            "compensators": self.compensator_values(row),
            "perturbations": {uid: float(row[uid]) for uid in self.row_uids},
            "failed": not all(map(math.isfinite, values)),
        }
