"""Resolution of optimization definitions against an owned optic.

Shared by the optimization job, the Dash merit card and the operand previews;
re-exported by :mod:`optiland_gui.services.optimization_jobs`.
"""

from __future__ import annotations

import json
import math
from numbers import Real
from typing import TYPE_CHECKING, Any

from optiland.optimization import OptimizationProblem

if TYPE_CHECKING:
    from optiland.optic import Optic


def resolve_wavelength(optic: Optic, value: Any) -> float:
    """Resolve a dialog selector to one positive wavelength, without execution.

    The shared wavelength menu also serves analyses that accept multiple values;
    optimization variables and ray operands require one scalar wavelength.
    """
    message = "Select one positive wavelength or Primary for this optimization input."
    if isinstance(value, str):
        value = value.strip()
        if value in {"primary", "'primary'", '"primary"'}:
            value = optic.wavelengths.primary_wavelength.value
        else:
            try:
                value = json.loads(value)
            except (ValueError, TypeError) as error:
                raise ValueError(message) from error
    if isinstance(value, list | tuple):
        if len(value) != 1:
            raise ValueError(message)
        value = value[0]
    if isinstance(value, str) and value == "primary":
        value = optic.wavelengths.primary_wavelength.value
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(message)
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(message)
    return value


def variable_arguments(optic: Optic, definition: dict) -> dict:
    """Share all configured variable inputs between display and computation."""
    values = {
        key: value
        for key, value in definition.items()
        if key not in {"type", "optic", "configuration"} and value is not None
    }
    if "wavelength" in values:
        values["wavelength"] = resolve_wavelength(optic, values["wavelength"])
    return values


def operand_arguments(optic, definition, operand_metadata):
    """Resolve one operand's inputs against the explicitly owned optic."""
    values = definition.get("input_data")
    values = (
        dict(values)
        if isinstance(values, dict)
        else json.loads(definition.get("input_data_str") or "{}")
    )
    if not isinstance(values, dict):
        raise ValueError("Operand parameters must be a JSON object.")
    if "wavelength" in values or "wavelength" in operand_metadata.get(
        definition["type"], {}
    ):
        values["wavelength"] = resolve_wavelength(
            optic, values.get("wavelength", "primary")
        )
    values["optic"] = optic
    return values


def add_operands(
    problem: OptimizationProblem,
    optic: Optic,
    operands: list[dict],
    operand_metadata: dict,
) -> None:
    """Add operand definitions to a problem, in list order."""
    for definition in operands:
        problem.add_operand(
            operand_type=definition["type"],
            target=definition.get("target"),
            min_val=definition.get("min_val"),
            max_val=definition.get("max_val"),
            weight=definition.get("weight", 1.0),
            input_data=operand_arguments(optic, definition, operand_metadata),
        )


def build_problem(
    optic: Optic, variables: list[dict], operands: list[dict], operand_metadata: dict
) -> OptimizationProblem:
    """Fail setup explicitly instead of silently optimizing an incomplete problem."""
    problem = OptimizationProblem()
    for definition in variables:
        problem.add_variable(
            optic, definition["type"], **variable_arguments(optic, definition)
        )
    add_operands(problem, optic, operands, operand_metadata)
    if not len(problem.variables) or not len(problem.operands):
        raise ValueError("Optimization needs at least one variable and one operand.")
    return problem
