"""Pinned parameters and the starting lens of a tuning session (no Qt)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from optiland_gui.services import tune_model as model
from optiland_gui.services.history_service import same_state
from optiland_gui.services.surface_parameters import free_descriptors, get_descriptor

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from optiland.optic import Optic
    from optiland_gui.services.surface_parameters import ParameterDescriptor

#: Share of the travel at each end where a knob gets a new range.
_EDGE = 0.02


@dataclass(frozen=True)
class Knob:
    """One pinned parameter.

    Attributes:
        row: Surface index.
        key: Key of the parameter within the surface.
        label: Its name.
        unit: Its unit, may be empty.
        value: The value on the slider.
        start: The value in the starting lens.
        scale: Travel of the slider.
    """

    row: int
    key: str
    label: str
    unit: str
    value: float
    start: float
    scale: model.KnobScale

    @property
    def identity(self) -> tuple[int, str, model.KnobScale]:
        """What a slider is built from; the rest can change while it stays."""
        return self.row, self.key, self.scale


def read_value(optic: Optic, row: int, key: str) -> float | None:
    """Return a parameter of a lens, or None if it does not exist."""
    item = get_descriptor(optic, row, key)
    return None if item is None else item.value(optic)


def is_same(first: float | None, second: float | None) -> bool:
    """Whether two values differ at most by rounding."""
    if first is None or second is None:
        return first is second
    return first == second or math.isclose(first, second, rel_tol=1e-12)


class TuneStart:
    """What the starting lens was, and what tuning has changed since."""

    def __init__(self, state: dict[str, Any] | None = None) -> None:
        """Start from a lens.

        Args:
            state: Its captured state, or None without a session.
        """
        self._values: dict[model.Key, float] = {}
        self._states = [] if state is None else [state]

    @property
    def values(self) -> tuple[tuple[int, str, float], ...]:
        """``(row, key, value)`` that turn the tuned lens into the start."""
        return tuple((row, key, value) for (row, key), value in self._values.items())

    def value(self, key: model.Key, default: float) -> float:
        """Return the starting value of a parameter.

        Args:
            key: The parameter.
            default: Its value in the open lens.
        """
        return self._values.get(key, default)

    def is_changed(self, optic: Optic) -> bool:
        """Whether tuning has changed the open lens since the start."""
        return any(
            not is_same(read_value(optic, row, key), value)
            for row, key, value in self.values
        )

    def before_edit(self, optic: Optic, keys: Iterable[model.Key]) -> None:
        """Remember the values that an edit is about to change.

        Args:
            optic: The open lens.
            keys: The parameters of the edit.
        """
        for row, key in keys:
            self._values.setdefault((row, key), read_value(optic, row, key))

    def after_edit(self, state: dict[str, Any]) -> None:
        """Remember a state that differs from the start only by tuning."""
        self._states.append(state)

    def knows(self, state: dict[str, Any]) -> bool:
        """Whether undo or redo led to a state of this session."""
        return any(same_state(state, known) for known in self._states)


def make_knob(
    optic: Optic,
    item: ParameterDescriptor,
    start: TuneStart,
    variables: Sequence[Mapping[str, Any]],
    scale: model.KnobScale | None = None,
) -> Knob:
    """Return the knob of a parameter at its value in the lens.

    Args:
        optic: The open lens.
        item: The parameter.
        start: The starting lens.
        variables: Optimization variables, whose bounds set the range.
        scale: Travel to keep, or None for a new one.
    """
    value = item.value(optic)
    key = (item.surface_index, item.key)
    if scale is None:
        free = free_descriptors(optic, variables).get(key)
        bounds = (free[1].min_val, free[1].max_val) if free else (None, None)
        scale = model.knob_scale(optic, item, *bounds)
    return Knob(*key, item.label, item.unit, value, start.value(key, value), scale)


def follow_lens(
    optic: Optic,
    knobs: Sequence[Knob],
    start: TuneStart,
    variables: Sequence[Mapping[str, Any]],
    *,
    rescale: bool,
) -> list[Knob]:
    """Return the knobs at the values of the lens.

    Knobs whose parameter is gone or controlled by a pickup or solve are left
    out.

    Args:
        optic: The open lens.
        knobs: The knobs.
        start: The starting lens.
        variables: See :func:`make_knob`.
        rescale: Give a knob near the end of its travel a new range.
    """
    items = {
        (row, item.key): item
        for row in {knob.row for knob in knobs}
        if row < optic.surfaces.num_surfaces
        for item in model.tunable_parameters(optic, row)
    }
    followed = []
    for knob in knobs:
        item = items.get((knob.row, knob.key))
        if item is None:
            continue
        position = knob.scale.position(item.value(optic))
        keep = not rescale or _EDGE < position < 1 - _EDGE
        scale = knob.scale if keep else None
        followed.append(make_knob(optic, item, start, variables, scale))
    return followed
