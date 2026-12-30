"""Worker-side handlers of the Requirements panel.

These run in the calculation process, never in the GUI process.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import optiland.backend as be
from optiland.design import LensSpec, metric_registry
from optiland_gui.services.job_records import check_cancelled
from optiland_gui.services.requirements_model import round_goals

if TYPE_CHECKING:
    from collections.abc import Callable
    from threading import Event

    from optiland.optic import Optic
    from optiland_gui.services.job_records import OpticSnapshot


def evaluate_requirements(
    snapshot: OpticSnapshot,
    parameters: dict[str, Any],
    progress: Callable[..., None],
    cancelled: Event,
) -> dict[str, Any]:
    """Evaluate a spec on a copy of the lens.

    Args:
        snapshot: The lens.
        parameters: ``{"spec": LensSpec.to_dict()}``.
        progress: Progress callback of the lane.
        cancelled: Set when the result is no longer wanted.

    Returns:
        ``SpecReport.to_dict()`` with ``max_field`` and ``field_type``, which
        turn its normalized fields into angles or heights.
    """
    check_cancelled(cancelled)
    progress("Checking requirements")
    optic = _restore(snapshot)
    check_cancelled(cancelled)
    report = LensSpec.from_dict(parameters["spec"]).evaluate(optic).to_dict()
    check_cancelled(cancelled)
    definition = type(optic.fields.field_definition).__name__
    return {
        **report,
        "max_field": float(be.to_numpy(optic.fields.max_field)),
        "field_type": definition.replace("Field", "").lower(),
    }


def measure_goals(
    snapshot: OpticSnapshot,
    parameters: dict[str, Any],
    progress: Callable[..., None],
    cancelled: Event,
) -> dict[str, float | None]:
    """Read focal length, F-number and field of the lens, to start a spec.

    Args:
        snapshot: The lens.
        parameters: Unused.
        progress: Progress callback of the lane.
        cancelled: Set when the result is no longer wanted.

    Returns:
        Values for ``efl``, ``fno`` and ``hfov``; None where the lens has none
        that a spec accepts.
    """
    check_cancelled(cancelled)
    progress("Reading the lens")
    optic = _restore(snapshot)
    goals: dict[str, float | None] = {}
    for key, metric, limit in (
        ("efl", "efl_mm", math.inf),
        ("fno", "fno", math.inf),
        ("hfov", "hfov_deg", 90.0),
    ):
        check_cancelled(cancelled)
        value = _measure(optic, metric)
        goals[key] = value if value is not None and 0 < value < limit else None
    return round_goals(goals)


def _restore(snapshot: OpticSnapshot) -> Optic:
    optic = snapshot.restore()
    optic.updater.update()
    return optic


def _measure(optic: Optic, name: str) -> float | None:
    """The metric of the lens, or None if it is undefined or fails."""
    try:
        samples = metric_registry.get(name).measure(optic)
    # What an unfinished lens raises depends on what is missing from it.
    except (
        ValueError,
        TypeError,
        AttributeError,
        ArithmeticError,
        LookupError,
        RuntimeError,
    ):
        return None
    return float(samples[0].value) if samples else None
