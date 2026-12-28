"""Ray aiming status of a lens, computed in the calculation worker.

Worker-side only. The result is plain data: a ``state`` and the numbers the
status line of :mod:`optiland_gui.services.aiming_status` needs.
"""

from __future__ import annotations

import logging
import warnings
from typing import TYPE_CHECKING

from optiland.rays.ray_aiming._check import check_paraxial_aiming
from optiland_gui.services.job_records import CalculationCancelled, check_cancelled

if TYPE_CHECKING:
    from collections.abc import Callable
    from threading import Event

    from optiland.optic import Optic
    from optiland_gui.services.job_records import OpticSnapshot

logger = logging.getLogger(__name__)

#: The aiming mode without real ray aiming.
PARAXIAL_MODE = "paraxial"
#: Number of hexapolar rings traced per field to count lost rays.
STATUS_RINGS = 6


def _paraxial_status(optic: Optic) -> dict:
    check = check_paraxial_aiming(optic)
    if check is None:
        return {"state": "unavailable"}
    return {
        "state": "unaimed",
        "good": bool(check.is_good),
        "miss": float(check.miss),
        "lost": int(check.lost),
        "field": int(check.field_index) + 1,
    }


def _traced_status(optic: Optic, cancelled: Event | None) -> dict:
    """Trace every field with real aiming and count the rays it loses."""
    wavelength = optic.primary_wavelength
    total = 0
    lost_per_field = []
    for hx, hy in optic.fields.get_field_coords():
        if cancelled is not None:
            check_cancelled(cancelled)
        error = None
        try:
            optic.trace(hx, hy, wavelength, STATUS_RINGS, "hexapolar")
        except ValueError as exc:
            # Aiming raises if no ray, or for "iterative" not every ray, is
            # solved. Its report still holds the counts.
            error = exc
        aimer = optic.ray_tracer.ray_generator.aimer
        report = getattr(getattr(aimer, "wrapped_aimer", aimer), "last_report", None)
        if report is None:
            raise error or ValueError("The aimer gave no report.")
        total += report.num_rays
        lost_per_field.append(report.num_rays - report.num_converged)
    if not total:
        return {"state": "unavailable"}
    return {
        "state": "traced",
        "lost": sum(lost_per_field),
        "total": total,
        "field": lost_per_field.index(max(lost_per_field)) + 1,
    }


def aiming_status(optic: Optic, cancelled: Event | None = None) -> dict:
    """Describe how well the ray aiming of ``optic`` fills its stop.

    Args:
        optic: A detached copy of the lens. It is traced.
        cancelled: Set when the result is no longer wanted.

    Returns:
        A dict whose ``state`` is ``"unaimed"``, ``"traced"`` or
        ``"unavailable"``. A lens that cannot be evaluated never raises.
    """
    try:
        # The status line is the only place these warnings are shown.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if optic.ray_tracer.ray_aiming_config.get("mode") == PARAXIAL_MODE:
                return _paraxial_status(optic)
            return _traced_status(optic, cancelled)
    except CalculationCancelled:
        raise
    except Exception:
        logger.debug("No ray aiming status.", exc_info=True)
        return {"state": "unavailable"}


def prepare_aiming_status(
    snapshot: OpticSnapshot,
    parameters: dict,
    progress: Callable,
    cancelled: Event,
) -> dict:
    """Calculation handler: restore the lens and report its ray aiming.

    Args:
        snapshot: The detached lens.
        parameters: Unused.
        progress: Unused.
        cancelled: Set when the result is no longer wanted.

    Returns:
        The dict of :func:`aiming_status`.
    """
    try:
        optic = snapshot.restore()
    except Exception:
        logger.debug("No ray aiming status.", exc_info=True)
        return {"state": "unavailable"}
    return aiming_status(optic, cancelled)
