"""Free cells of the active configuration, as optimization variables.

The free state of the active column is not in the table: it is the variable list
of the optimization setup, which the lens table and the Inspector also show.
These functions translate between that list and cells. They change nothing in
place.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .model import Freedom
from .parameters import same_variable, usable_parameter

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from optiland.optic import Optic

    from .model import Column, ParameterKey

#: The variable definition, without bounds, of each row that can be free.
RowVariables = dict["ParameterKey", dict]


def row_variables(optic: Optic, keys: Iterable[ParameterKey]) -> RowVariables:
    """Return the variables of the rows that the optimizer can change.

    Args:
        optic: The lens.
        keys: The rows of the table.
    """
    found = {}
    for key in keys:
        parameter, _ = usable_parameter(optic, key)
        definition = None if parameter is None else parameter.variable()
        if definition is not None:
            found[key] = definition
    return found


def row_of(definition: Mapping[str, Any], rows: RowVariables) -> ParameterKey | None:
    """Return the row that a variable belongs to, None if it is shared."""
    return next((k for k, row in rows.items() if same_variable(row, definition)), None)


def freedom_of(variables: list[dict], definition: Mapping[str, Any]) -> Freedom | None:
    """Return the bounds of a value, None if it is not free.

    Args:
        variables: The variables of the optimization setup.
        definition: The variable of the value; its bounds are ignored.
    """
    for variable in variables:
        if same_variable(variable, definition):
            return Freedom(variable.get("min_val"), variable.get("max_val"))
    return None


def _bounded(definition: Mapping[str, Any], freedom: Freedom) -> dict:
    return {**definition, "min_val": freedom.min_val, "max_val": freedom.max_val}


def with_freedom(
    variables: list[dict], definition: Mapping[str, Any], freedom: Freedom | None
) -> list[dict]:
    """Return the variables after one value was freed, bounded or fixed.

    Args:
        variables: The variables of the optimization setup.
        definition: The variable of the value; its bounds are ignored.
        freedom: The new bounds, None to fix the value.
    """
    changed, found = [], False
    for variable in variables:
        if not same_variable(variable, definition):
            changed.append(variable)
        elif freedom is not None and not found:
            changed.append(_bounded(variable, freedom))
            found = True
    if freedom is not None and not found:
        changed.append(_bounded(definition, freedom))
    return changed


def switch_variables(
    variables: list[dict], rows: RowVariables, column: Column
) -> list[dict]:
    """Return the variables after another configuration became the active one.

    Args:
        variables: The variables of the optimization setup.
        rows: The variables of the rows, see :func:`row_variables`.
        column: The cells of the configuration that becomes active.

    Returns:
        The list with the free cells of ``column`` as variables. The variables
        of shared values stay as they are.
    """
    for key, definition in rows.items():
        variables = with_freedom(variables, definition, column[key].freedom)
    return variables
