"""Translation of a GUI tolerancing setup into a core ``Tolerancing`` problem.

Re-exported by :mod:`optiland_gui.services.tolerancing_model`.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, NamedTuple

from optiland.tolerancing import Tolerancing

if TYPE_CHECKING:
    from .tolerancing_model import ToleranceRow, ToleranceSetup

logger = logging.getLogger(__name__)


class BuildResult(NamedTuple):
    """A core tolerancing problem and how it maps back to the GUI setup.

    Attributes:
        tolerancing: The core problem.
        row_uids: Row uid per tolerance, in ``perturbations`` order.
        criterion_uids: Criterion uid per operand, in ``operands`` order.
        invalid: ``(row uid, reason)`` of rows the core rejected.
    """

    tolerancing: Tolerancing
    row_uids: list[str]
    criterion_uids: list[str]
    invalid: list[tuple[str, str]]


def _add_row(tolerancing: Tolerancing, row: ToleranceRow) -> None:
    if row.minus == 0 and row.plus == 0:
        raise ValueError("Both limits are zero.")
    tolerancing.add_tolerance(
        row.type,
        minus=row.minus,
        plus=row.plus,
        distribution=row.distribution,
        **row.target,
    )


def validate_row(optic: Any, row: ToleranceRow) -> str | None:
    """Return why a row cannot be run on ``optic``, or None if it can.

    The optic is only read.

    Args:
        optic: The lens.
        row: The tolerance.

    Returns:
        A human-readable reason, or None.
    """
    try:
        _add_row(Tolerancing(optic), row)
    except Exception as exc:  # any core rejection makes the row invalid
        logger.debug("Invalid tolerance row.", exc_info=True)
        return str(exc) or type(exc).__name__
    return None


def _add_criteria(tolerancing: Tolerancing, optic: Any, setup: ToleranceSetup) -> list:
    """Add the enabled criteria as operands; return their uids in order."""
    criterion_uids = []
    for criterion in setup.criteria:
        if not criterion.enabled:
            continue
        input_data = dict(criterion.input_data)
        if input_data.get("wavelength") == "primary":
            input_data["wavelength"] = optic.primary_wavelength
        tolerancing.add_operand(criterion.operand_type, {"optic": optic, **input_data})
        criterion_uids.append(criterion.uid)
    return criterion_uids


def _add_rows(
    tolerancing: Tolerancing, setup: ToleranceSetup
) -> tuple[list[str], list[tuple[str, str]]]:
    """Add the enabled rows; return the accepted uids and the rejected rows."""
    row_uids, invalid = [], []
    for row in setup.rows:
        if not row.enabled:
            continue
        try:
            _add_row(tolerancing, row)
        except Exception as exc:  # reported to the user, not fatal
            logger.debug("Skipped a tolerance row.", exc_info=True)
            invalid.append((row.uid, str(exc) or type(exc).__name__))
        else:
            row_uids.append(row.uid)
    return row_uids, invalid


def _add_compensators(tolerancing: Tolerancing, setup: ToleranceSetup) -> None:
    """Add quick focus and the enabled optimizer compensators."""
    if setup.quick_focus:
        tolerancing.add_compensator("quick_focus", **setup.quick_focus_kwargs)
    for compensator in setup.compensators:
        if compensator.enabled:
            tolerancing.add_compensator(
                compensator.variable_type,
                min_val=compensator.min_val,
                max_val=compensator.max_val,
                **compensator.kwargs,
            )


def build_tolerancing(optic: Any, setup: ToleranceSetup) -> BuildResult:
    """Build the core tolerancing problem of a setup.

    Criteria targets are captured at the optic's current, nominal state.

    Args:
        optic: The nominal lens. Runs perturb it in place.
        setup: The GUI setup.

    Returns:
        The problem, the uid mappings and the rejected rows.
    """
    tolerancing = Tolerancing(
        optic, method=setup.compensator_method, tol=setup.compensator_tol
    )
    criterion_uids = _add_criteria(tolerancing, optic, setup)
    row_uids, invalid = _add_rows(tolerancing, setup)
    _add_compensators(tolerancing, setup)
    return BuildResult(tolerancing, row_uids, criterion_uids, invalid)
