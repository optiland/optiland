"""Pure helpers on the optimization definitions of the GUI.

Variables and operands are plain dicts. These functions validate them, follow
surface renumbering and format a run's summary, without touching Qt or an optic.
"""

from __future__ import annotations

import json
from typing import Any


def remap_inputs(values: dict, mapping: dict[int, int | None]) -> bool:
    """Remap the surface numbers of a definition in place.

    Args:
        values: Variable definition or operand inputs.
        mapping: Old surface number to new number, or None if deleted.

    Returns:
        False if a referenced surface was deleted.
    """
    for key, old in list(values.items()):
        is_surface = key == "surface_number" or key.endswith("_surface_idx")
        if is_surface and old in mapping:
            if mapping[old] is None:
                return False
            values[key] = mapping[old]
    return True


def remap_variables(
    variables: list[dict], mapping: dict[int, int | None]
) -> tuple[list[dict], bool]:
    """Follow surfaces in variable definitions; drop those losing a surface.

    Args:
        variables: Variable definitions; not changed.
        mapping: Old surface number to new number, or None if deleted.

    Returns:
        The surviving (copied) definitions and whether any was renumbered.
    """
    kept, changed = [], False
    for variable in variables:
        values = dict(variable)
        if remap_inputs(values, mapping):
            changed |= values != variable
            kept.append(values)
    return kept, changed


def remap_operand(
    operand: dict, mapping: dict[int, int | None]
) -> tuple[dict | None, bool]:
    """Follow surfaces in one operand definition.

    Args:
        operand: Operand definition; not changed.
        mapping: Old surface number to new number, or None if deleted.

    Returns:
        The copied definition, or None if it loses a surface, and whether it
        was renumbered. Definitions without readable inputs pass unchanged.
    """
    entry = dict(operand)
    inputs = entry.get("input_data")
    as_text = not isinstance(inputs, dict)
    if as_text:
        try:
            inputs = json.loads(entry.get("input_data_str") or "{}")
        except json.JSONDecodeError:
            inputs = None
    if not isinstance(inputs, dict):
        return entry, False
    remapped = dict(inputs)
    if not remap_inputs(remapped, mapping):
        return None, False
    if remapped == inputs:
        return entry, False
    if as_text:
        entry["input_data_str"] = json.dumps(remapped)
    else:
        entry["input_data"] = remapped
    return entry, True


def removal_messages(variables: int, operands: int) -> list[str]:
    """Describe removed definitions, such as ``["2 optimization variables"]``.

    Args:
        variables: Number of removed variables.
        operands: Number of removed operands.
    """
    removals = []
    for count, noun in (
        (variables, "optimization variable"),
        (operands, "operand"),
    ):
        if count:
            removals.append(f"{count} {noun}{'s' if count > 1 else ''}")
    return removals


def _is_variable(value: Any) -> bool:
    """Return whether ``value`` is a well-formed variable definition."""
    return (
        isinstance(value, dict)
        and isinstance(value.get("type"), str)
        and isinstance(value.get("surface_number"), int)
    )


def _is_operand(value: Any) -> bool:
    """Return whether ``value`` is a well-formed operand definition."""
    return isinstance(value, dict) and isinstance(value.get("type"), str)


def is_valid_setup(
    variables: Any, operands: Any, optimizer: Any, settings: Any
) -> bool:
    """Return whether a captured optimization setup is well formed.

    Args:
        variables: The ``variables`` entry.
        operands: The ``operands`` entry.
        optimizer: The ``optimizer`` entry, a class name or None.
        settings: The ``settings`` entry.
    """
    variables_ok = isinstance(variables, list) and all(
        _is_variable(v) for v in variables
    )
    operands_ok = isinstance(operands, list) and all(_is_operand(o) for o in operands)
    choice_ok = isinstance(optimizer, str | None) and isinstance(settings, dict)
    return variables_ok and operands_ok and choice_ok


def operand_extra_data(definition: dict) -> Any:
    """Return an operand's extra inputs, optic excluded.

    Args:
        definition: Operand definition with ``input_data`` or
            ``input_data_str``.

    Returns:
        A copy of ``input_data``, else the parsed ``input_data_str``; ``{}`` if
        that is not valid JSON.
    """
    value = definition.get("input_data")
    if isinstance(value, dict):
        return dict(value)
    try:
        return json.loads(definition.get("input_data_str") or "{}")
    except json.JSONDecodeError:
        return {}


def run_summary(outcome: str, data: dict) -> str:
    """Format the text shown after a finished run.

    Args:
        outcome: The headline.
        data: The job result.
    """
    iterations = data["iterations"]
    if iterations is None:
        iterations = "not reported"
    return (
        f"{outcome}\nInitial merit: {data['initial_merit']:.6f}\n"
        f"Final merit: {data['final_merit']:.6f}\n"
        f"Evaluations: {data['evaluations']}; iterations: {iterations}\n"
        f"Elapsed: {data['elapsed']:.2f} s\n{data['message']}"
    )
