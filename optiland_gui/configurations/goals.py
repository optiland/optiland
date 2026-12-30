"""Goals that differ between configurations.

A goal is an operand definition of the optimization setup. Its optional entry
``"per_configuration"`` maps a configuration id to the values that differ there:
``enabled``, ``target``, ``min_val``, ``max_val`` and ``weight``. The entry
travels with the goal, so sorting, copying, undo and saving need no other code.

The functions return changed copies and never edit their arguments.
"""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterable

    from .model import Configuration

KEY = "per_configuration"
#: What an override can change.
FIELDS = ("enabled", "target", "min_val", "max_val", "weight")
LIMITS = ("min_val", "max_val")


def resolve(goal: dict, configuration: Configuration) -> dict | None:
    """Return the goal as one configuration sees it.

    Args:
        goal: The goal, with or without overrides.
        configuration: The configuration.

    Returns:
        A plain goal whose weight includes that of the configuration, or None
        if the goal is off there.
    """
    plain = goal_in(goal, configuration.id)
    if plain is not None:
        plain["weight"] = plain.get("weight", 1.0) * configuration.weight
    return plain


def goal_in(goal: dict, configuration_id: str) -> dict | None:
    """Return the goal as one configuration sees it, without its weight.

    Args:
        goal: The goal, with or without overrides.
        configuration_id: The configuration.

    Returns:
        A plain goal, or None if it is off there.
    """
    plain = {key: value for key, value in goal.items() if key != KEY}
    override = dict(goal.get(KEY, {}).get(configuration_id, {}))
    if not override.pop("enabled", True):
        return None
    # An operand takes a target or limits, not both. An override of one kind
    # therefore replaces a goal of the other kind.
    if override.get("target") is not None:
        plain.update(dict.fromkeys(LIMITS))
    elif any(override.get(name) is not None for name in LIMITS):
        plain["target"] = None
    return {**plain, **override}


def set_override(goal: dict, configuration_id: str, **values: Any) -> dict:
    """Change a goal in one configuration only.

    Args:
        goal: The goal.
        configuration_id: The configuration.
        **values: New values, named as in :data:`FIELDS`.

    Raises:
        ValueError: If a name is not in :data:`FIELDS`.
    """
    unknown = values.keys() - set(FIELDS)
    if unknown:
        raise ValueError(f"A goal cannot override {', '.join(sorted(unknown))}.")
    overrides = goal.get(KEY, {})
    changed = {**overrides.get(configuration_id, {}), **values}
    return {**goal, KEY: {**overrides, configuration_id: changed}}


def clear_overrides(goal: dict, configuration_ids: Iterable[str] | None = None) -> dict:
    """Make a goal the same again.

    Args:
        goal: The goal.
        configuration_ids: Where to drop the override; None means everywhere.
    """
    dropped = set(goal.get(KEY, {}) if configuration_ids is None else configuration_ids)
    kept = {i: v for i, v in goal.get(KEY, {}).items() if i not in dropped}
    plain = {key: value for key, value in goal.items() if key != KEY}
    return {**plain, KEY: kept} if kept else plain


def overrides_for(goal: dict, kind: str) -> dict:
    """Return the ``"per_configuration"`` entry of a goal that is edited.

    Args:
        goal: The goal before the edit.
        kind: Its type after the edit. The targets and limits of another type
            have another meaning, so only weight and on/off are kept.

    Returns:
        A dict with the entry, empty if nothing differs.
    """
    entry = goal.get(KEY, {})
    if kind != goal.get("type"):
        kept = ("enabled", "weight")
        entry = {i: {k: v[k] for k in kept if k in v} for i, v in entry.items()}
        entry = {i: values for i, values in entry.items() if values}
    return {KEY: entry} if entry else {}


def remove_configuration(goals: list[dict], configuration_id: str) -> list[dict]:
    """Drop the overrides of a deleted configuration from every goal."""
    return [clear_overrides(goal, (configuration_id,)) for goal in goals]


def copy_configuration(goals: list[dict], source: str, target: str) -> list[dict]:
    """Give a new configuration the overrides of the one it was copied from."""
    copied = []
    for goal in goals:
        values = goal.get(KEY, {}).get(source)
        copied.append(
            set_override(goal, target, **copy.deepcopy(values)) if values else goal
        )
    return copied


def collapse(goals: list[dict], configuration_id: str) -> list[dict]:
    """Return the plain goals of a lens that keeps only one configuration.

    Goals that are off in that configuration are left out.
    """
    merged = (goal_in(goal, configuration_id) for goal in goals)
    return [goal for goal in merged if goal is not None]
