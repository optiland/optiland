"""Worker-side frames of Live Tune.

These run in the calculation process, never in the GUI process.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from optiland._epoch import evaluation_epoch
from optiland.design import LensSpec
from optiland_gui.services.dash_tasks import (
    first_order_summary,
    merit_summary,
    spot_summary,
)
from optiland_gui.services.job_records import CalculationCancelled, check_cancelled
from optiland_gui.services.layout_tasks import layout_2d
from optiland_gui.services.outline_recorder import OutlineRecorder
from optiland_gui.services.tune_model import (
    LENS_ERRORS,
    HoldError,
    TuneEdit,
    apply_edit,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from threading import Event

    from optiland.optic import Optic
    from optiland_gui.services.job_records import OpticSnapshot

logger = logging.getLogger(__name__)


def prepare_frame(
    snapshot: OpticSnapshot,
    parameters: dict[str, Any],
    progress: Callable[..., None],
    cancelled: Event,
) -> dict[str, Any]:
    """Apply an edit to a copy of the lens and describe the result.

    Args:
        snapshot: The open lens.
        parameters: ``edit`` (:class:`TuneEdit`), ``layout`` (ray settings of
            the viewer) and, for a complete frame, ``complete`` set to True with
            ``operands``, ``operand_metadata`` and ``spec``.
        progress: Progress callback of the lane.
        cancelled: Set when the result is no longer wanted.

    Returns:
        ``error``, empty if the edit is possible, and then ``complete``, ``adjusted``,
        ``scene``, ``spots``, ``first_order``, ``merit`` and ``requirements``.
    """
    check_cancelled(cancelled)
    optic = snapshot.restore()
    optic.updater.update()
    edit: TuneEdit = parameters["edit"]
    try:
        adjusted = apply_edit(optic, edit)
    except HoldError as error:
        return {"error": str(error)}
    # The lens stays as it is from here on, so all parts share one memo of
    # paraxial data and glass indices.
    with evaluation_epoch([optic]):
        frame = {
            "error": "",
            "complete": bool(parameters.get("complete")),
            "adjusted": adjusted,
            "scene": layout_2d(
                optic, parameters["layout"], progress, cancelled, OutlineRecorder()
            ),
            "first_order": first_order_summary(optic),
            "spots": _optional(lambda: spot_summary(optic)["fields"]),
            "merit": None,
            "requirements": None,
        }
        check_cancelled(cancelled)
        if frame["complete"]:
            frame["merit"] = _optional(lambda: _merit(optic, parameters))
    if frame["complete"]:
        check_cancelled(cancelled)
        frame["requirements"] = _optional(lambda: _requirements(optic, parameters))
    return frame


def _optional(calculate: Callable[[], Any]) -> Any:
    """Return a part of the frame, or None if it fails for this lens."""
    try:
        return calculate()
    except CalculationCancelled:
        raise
    except LENS_ERRORS:
        logger.debug("A part of the tuning frame failed.", exc_info=True)
        return None


def _merit(optic: Optic, parameters: dict[str, Any]) -> float | None:
    summary = merit_summary(
        optic, parameters["operands"], parameters["operand_metadata"]
    )
    return None if summary is None else summary["merit"]


def _requirements(optic: Optic, parameters: dict[str, Any]) -> tuple[int, int] | None:
    """Return how many requirements are met, and how many there are."""
    if parameters["spec"] is None:
        return None
    report = LensSpec.from_dict(parameters["spec"]).evaluate(optic).to_dict()
    results = report["results"]
    return sum(entry["status"] == "pass" for entry in results), len(results)
