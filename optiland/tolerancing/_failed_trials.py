"""Handling of tolerancing trials that cannot be evaluated.

A large perturbation can make rays fail. Such a trial either raises a
``ValueError`` or gives non-finite operand values, and must not end the run.

Kramer Harrison, 2026
"""

from __future__ import annotations

import math
import warnings
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from optiland.tolerancing.core import Tolerancing


def compensate_and_evaluate(
    tolerancing: Tolerancing,
) -> tuple[dict[str, float], list[float], ValueError | None]:
    """Apply the compensators and evaluate the operands of a perturbed system.

    Args:
        tolerancing: The tolerancing system, with its perturbations applied.

    Returns:
        The compensator values, the operand values and the error. If a
        ``ValueError`` (which includes ``LinAlgError``) was raised, there are
        no compensator values, every operand is NaN and the error is returned.
        Otherwise the error is None.
    """
    try:
        compensators = tolerancing.apply_compensators()
        return compensators, tolerancing.evaluate(), None
    except ValueError as error:
        return {}, [math.nan] * len(tolerancing.operands), error


def warn_failed_trials(
    rows: list[dict],
    operand_names: list[str],
    first_error: ValueError | None,
) -> None:
    """Warn once if any trial of a run has a non-finite operand value.

    Args:
        rows: The result rows of all trials.
        operand_names: Result column names of the operands.
        first_error: The first exception raised by a trial, or None.
    """
    failed = sum(
        not all(math.isfinite(row[name]) for name in operand_names) for row in rows
    )
    if not failed:
        return
    message = f"{failed} of {len(rows)} trials have non-finite operand values."
    if first_error is not None:
        message += f" The first exception was: {first_error}"
    # this function, the run method and its silent_aiming wrapper
    warnings.warn(message, UserWarning, stacklevel=4)
