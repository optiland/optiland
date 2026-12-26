"""Values, ranges and holds of Live Tune (no Qt).

A tuning edit sets a few surface parameters and can then restore two properties
of the lens: its focal length, by re-solving one curvature, and its focus, by
moving the image surface. The same function runs in the calculation process for
the preview and on the open lens when the edit is committed, so both agree.
"""

from __future__ import annotations

import copy
import logging
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

import optiland.backend as be
from optiland.solves.curvature import CurvatureSolve
from optiland.solves.quick_focus import QuickFocusSolve
from optiland.solves.thickness import ThicknessSolve
from optiland_gui.services.shape_columns import write_shape_role
from optiland_gui.services.surface_parameters import (
    KIND_COEFFICIENT,
    ParameterDescriptor,
    describe_surface,
    get_descriptor,
)

if TYPE_CHECKING:
    from collections.abc import Collection

    from optiland.optic import Optic

logger = logging.getLogger(__name__)

#: Most parameters that can be tuned at the same time.
MAX_KNOBS = 6

CURVATURE = "curvature"
LINEAR = "linear"

_ROLES = ("radius", "conic", "thickness")
_EFL_TOLERANCE = 1e-9
_EFL_STEPS = 12
#: A slope smaller than this has no usable focus.
_FLAT_RAY = 1e-12

#: What an extreme lens can raise while it is solved or traced.
LENS_ERRORS = (ValueError, TypeError, ArithmeticError, LookupError, RuntimeError)

Key = tuple[int, str]


class HoldError(ValueError):
    """The focal length or the focus cannot be held for these values."""


@dataclass(frozen=True)
class TuneEdit:
    """Everything that turns the open lens into the tuned one.

    Attributes:
        values: ``(row, key, value)`` of the tuned parameters.
        efl: Focal length to hold, or None.
        efl_row: Surface whose radius holds the focal length.
        defocus: Distance from the paraxial focus to hold, or None.
    """

    values: tuple[tuple[int, str, float], ...]
    efl: float | None = None
    efl_row: int | None = None
    defocus: float | None = None


@dataclass(frozen=True)
class Holds:
    """Which properties of a lens are kept while tuning.

    Attributes:
        focus: Whether the image surface follows the focus.
        focus_blocker: Why it cannot, or ``""``.
        defocus: Distance from the paraxial focus to keep.
        efl: Whether the focal length is kept.
        efl_blocker: Why it cannot be kept, or ``""``.
        efl_value: Focal length to keep.
        efl_row: Surface whose radius keeps it.
        efl_choices: Surfaces that could.
    """

    focus: bool = False
    focus_blocker: str = ""
    defocus: float | None = None
    efl: bool = False
    efl_blocker: str = ""
    efl_value: float = math.nan
    efl_row: int | None = None
    efl_choices: tuple[int, ...] = ()

    def edit(self, values: tuple[tuple[int, str, float], ...]) -> TuneEdit:
        """Return the edit that sets values and keeps what is held.

        Args:
            values: ``(row, key, value)`` of the tuned parameters. Without any,
                the lens stays as it is.
        """
        if not values:
            return TuneEdit(())
        return TuneEdit(
            values,
            self.efl_value if self.efl else None,
            self.efl_row if self.efl else None,
            self.defocus if self.focus else None,
        )


@dataclass(frozen=True)
class KnobScale:
    """Maps the travel of a slider, from 0 to 1, to values.

    A radius moves evenly in curvature, so that it can pass through a plane.

    Attributes:
        kind: :data:`CURVATURE` or :data:`LINEAR`.
        low: Curvature or value at 0.
        high: Curvature or value at 1.
    """

    kind: str
    low: float
    high: float

    @property
    def is_curvature(self) -> bool:
        """Whether the values are radii, which may be infinite."""
        return self.kind == CURVATURE

    def position(self, value: float) -> float:
        """Return where a value sits, limited to the ends of the travel."""
        number = _curvature_of(value) if self.is_curvature else value
        return min(1.0, max(0.0, (number - self.low) / (self.high - self.low)))

    def value(self, position: float) -> float:
        """Return the value at a position."""
        number = self.low + position * (self.high - self.low)
        if self.kind == LINEAR:
            return number
        # Rounding leaves a remainder at zero, which would be a huge radius.
        flat = abs(number) < 1e-9 * (self.high - self.low)
        return math.inf if flat else 1.0 / number


def _curvature_of(radius: float) -> float:
    return 0.0 if not math.isfinite(radius) or radius == 0 else 1.0 / radius


def _number(value: Any) -> float:
    return float(np.ravel(be.to_numpy(value))[0])


# -- which parameters can be tuned ------------------------------------------


def controlled_parameters(optic: Optic) -> set[Key]:
    """Return the parameters that a pickup or solve sets.

    A key of ``"coeff:"`` stands for all coefficients of the surface.

    Args:
        optic: The lens.
    """
    locked: set[Key] = set()
    last = optic.surfaces.num_surfaces - 1
    for solve in optic.solves.solves:
        if isinstance(solve, CurvatureSolve):
            locked.add((int(solve.surface_idx), "radius"))
        elif isinstance(solve, ThicknessSolve):
            # It moves its surface, which changes the gap in front of it.
            locked.add((int(solve.surface_idx) - 1, "thickness"))
        elif isinstance(solve, QuickFocusSolve):
            locked.add((last - 1, "thickness"))
    for pickup in optic.pickups.pickups:
        kind = pickup.attr_type
        key = kind if kind in _ROLES else "coeff:"
        locked.add((int(pickup.target_surface_idx), key))
    return locked


def tunable_parameters(optic: Optic, row: int) -> list[ParameterDescriptor]:
    """Return the parameters of a surface that a slider can move.

    Args:
        optic: The lens.
        row: Surface index.
    """
    locked = controlled_parameters(optic)
    found = []
    for item in describe_surface(optic, row):
        if item.kind == KIND_COEFFICIENT:
            usable = item.setter is not None and (row, "coeff:") not in locked
        else:
            usable = item.lde_column in _ROLES
        value = item.value(optic)
        if not usable or value is None or (row, item.key) in locked:
            continue
        if math.isfinite(value) or item.lde_column == "radius":
            found.append(item)
    return found


def efl_rows(optic: Optic, tuned: Collection[Key] = ()) -> list[int]:
    """Return the surfaces whose radius can hold the focal length.

    Args:
        optic: The lens.
        tuned: Parameters that are being tuned and must not be changed.
    """
    index = np.ravel(be.to_numpy(optic.surfaces.n(optic.primary_wavelength)))
    locked = controlled_parameters(optic) | set(tuned)
    rows = []
    for row in range(1, optic.surfaces.num_surfaces - 1):
        reflective = optic.surfaces[row].interaction_model.is_reflective
        bends = reflective or abs(index[row] - index[row - 1]) > 1e-6
        item = get_descriptor(optic, row, "radius")
        if bends and item is not None and (row, "radius") not in locked:
            rows.append(row)
    return rows


# -- ranges -------------------------------------------------------------------


def _semi_aperture(optic: Optic, row: int) -> float:
    """Half the clear diameter of a surface, or of the beam if it is unknown."""
    size = optic.surfaces[row].semi_aperture
    size = _number(size) if size is not None else _number(optic.paraxial.EPD()) / 2
    return size if math.isfinite(size) and size > 0 else 1.0


def _coefficient_span(optic: Optic, item: ParameterDescriptor, value: float) -> float:
    """Return the change that moves the surface edge by 0.01 mm."""
    trial = copy.deepcopy(optic)
    geometry = trial.surfaces[item.surface_index].geometry
    edge = _semi_aperture(optic, item.surface_index)
    angles = be.array([0.0, math.pi / 4, math.pi / 2, math.pi, 3 * math.pi / 2])
    x, y = edge * be.cos(angles), edge * be.sin(angles)
    # The sag is linear in the coefficient, so any step gives the slope. This
    # one keeps the change of order one for every power of the aperture.
    step = max(abs(value), 1e-12)
    for _ in range(40):
        item.setter(trial, value)
        before = be.to_numpy(geometry.sag(x, y))
        item.setter(trial, value + step)
        change = float(np.nanmax(np.abs(be.to_numpy(geometry.sag(x, y)) - before)))
        if change > 1e-6:
            return max(0.01 * step / change, 0.5 * abs(value))
        step *= 10.0
    return max(abs(value), 1.0)


def _default_span(
    optic: Optic, item: ParameterDescriptor, value: float
) -> tuple[float, float]:
    """Return the ends of the travel around the current value."""
    row = item.surface_index
    if item.lde_column == "radius":
        curvature = _curvature_of(value)
        edge = _semi_aperture(optic, row)
        half = max(0.3 * abs(curvature), 0.05 / edge)
        limit = max(0.95 / edge, abs(curvature))
        return max(curvature - half, -limit), min(curvature + half, limit)
    if item.lde_column == "thickness":
        # Focus reacts to a small part of the long gap in front of the image.
        share = 0.03 if row == optic.surfaces.num_surfaces - 2 else 0.5
        half = share * abs(value) or 1.0
    elif item.kind == KIND_COEFFICIENT:
        half = _coefficient_span(optic, item, value)
    else:
        half = max(1.0, 0.5 * abs(value))
    return value - half, value + half


def knob_scale(
    optic: Optic,
    item: ParameterDescriptor,
    low: float | None = None,
    high: float | None = None,
) -> KnobScale:
    """Return the travel of the slider of a parameter.

    Args:
        optic: The lens.
        item: The parameter.
        low: Lower bound set for optimization, if any.
        high: Upper bound set for optimization, if any.

    Returns:
        The bounds if both are set and hold the current value, else a range
        around the current value.
    """
    value = item.value(optic)
    kind = CURVATURE if item.lde_column == "radius" else LINEAR
    if low is not None and high is not None and low < value < high:
        if kind == LINEAR:
            return KnobScale(kind, low, high)
        if low * high > 0:  # else the bounds enclose impossible radii
            return KnobScale(kind, 1.0 / high, 1.0 / low)
    return KnobScale(kind, *_default_span(optic, item, value))


# -- applying an edit -----------------------------------------------------------


def focal_length(optic: Optic) -> float:
    """Return the effective focal length; infinite for an afocal lens."""
    return _number(optic.paraxial.f2())


def paraxial_defocus(optic: Optic) -> float:
    """Return how far the image surface lies behind the paraxial focus.

    Args:
        optic: The lens.

    Raises:
        HoldError: If the lens has no paraxial focus.
    """
    height, slope = optic.paraxial.marginal_ray()
    u = _number(slope[-2])
    y = _number(height[-1])
    if not math.isfinite(u) or abs(u) < _FLAT_RAY:
        raise HoldError("The lens has no focus to hold.")
    return y / u


def _power_error(optic: Optic, goal: float) -> float:
    length = focal_length(optic)
    if math.isnan(length) or length == 0:
        raise HoldError("The focal length is undefined for these values.")
    return (0.0 if math.isinf(length) else 1.0 / length) - goal


def _focus_blocker(optic: Optic, tuned: Collection[Key]) -> str:
    gap = (optic.surfaces.num_surfaces - 2, "thickness")
    if gap in tuned:
        return "The image distance is being tuned."
    if gap in controlled_parameters(optic):
        return "A solve or pickup sets the image distance."
    return ""


def find_holds(
    optic: Optic, tuned: Collection[Key], *, focus: bool, efl: bool, efl_row: int | None
) -> Holds:
    """Find out what can be held for a lens.

    Args:
        optic: The lens.
        tuned: The parameters that are being tuned.
        focus: Whether the focus should be held.
        efl: Whether the focal length should be held.
        efl_row: Preferred surface for it; the last possible one is the default.
    """
    length, rows, defocus = math.nan, [], None
    focus_blocker = "The lens has no focus to hold."
    try:
        length = focal_length(optic)
        rows = efl_rows(optic, tuned)
        defocus = paraxial_defocus(optic)
        focus_blocker = _focus_blocker(optic, tuned)
    except LENS_ERRORS:
        logger.debug("Something cannot be held for this lens.", exc_info=True)
    efl_blocker = ""
    if not math.isfinite(length) or length == 0:
        efl_blocker = "The lens has no focal length to hold."
    elif not rows:
        efl_blocker = "No radius is left that could hold the focal length."
    if efl_row not in rows:
        efl_row = rows[-1] if rows else None
    return Holds(
        focus and not focus_blocker,
        focus_blocker,
        defocus,
        efl and not efl_blocker,
        efl_blocker,
        length,
        efl_row,
        tuple(rows),
    )


def _hold_efl(optic: Optic, row: int, target: float) -> None:
    """Solve the curvature of a surface for a focal length.

    The power of a lens is linear in one curvature, so the secant step is exact
    unless pickups follow this surface; then a few more steps are needed.
    """
    goal = 1.0 / target
    failure = HoldError(f"Surface {row} cannot hold the focal length here.")

    def error(curvature: float) -> float:
        write_shape_role(optic, row, "radius", _radius(curvature))
        optic.updater.update()
        return _power_error(optic, goal)

    old = _curvature_of(get_descriptor(optic, row, "radius").value(optic))
    old_error = _power_error(optic, goal)
    if abs(old_error) <= _EFL_TOLERANCE * abs(goal):
        return
    new = old + 0.01 / _semi_aperture(optic, row)
    for _ in range(_EFL_STEPS):
        new_error = error(new)
        if abs(new_error) <= _EFL_TOLERANCE * abs(goal):
            break
        if new_error == old_error:
            raise failure
        step = new_error * (new - old) / (new_error - old_error)
        old, old_error = new, new_error
        new -= step
    else:
        raise failure
    if abs(new) * _semi_aperture(optic, row) >= 1.0:
        raise failure


def _radius(curvature: float) -> float:
    return math.inf if curvature == 0 else 1.0 / curvature


def _hold_focus(optic: Optic, target: float) -> None:
    """Move the image surface to its old distance from the paraxial focus."""
    row = optic.surfaces.num_surfaces - 2
    gap = _number(optic.surfaces.get_thickness(row))
    new = gap - (paraxial_defocus(optic) - target)
    if not math.isfinite(new) or new * gap <= 0:
        raise HoldError("The focus moved inside the lens.")
    optic.updater.set_thickness(new, row)
    optic.updater.update()


def apply_edit(optic: Optic, edit: TuneEdit) -> list[tuple[int, str, float]]:
    """Set the tuned values and restore what is held.

    Args:
        optic: The lens to change. After an error it is partly changed, so pass
            a copy or be ready to restore it.
        edit: The edit.

    Returns:
        ``(row, key, value)`` of the parameters that the holds changed.

    Raises:
        HoldError: If the focal length or the focus cannot be held.
        ValueError: If a parameter does not exist.
    """
    for row, key, value in edit.values:
        item = get_descriptor(optic, row, key)
        if item is None:
            raise ValueError(f"Surface {row} has no parameter {key!r}.")
        if item.setter is not None:
            item.setter(optic, value)
        elif item.lde_column == "thickness":
            optic.updater.set_thickness(value, row)
        else:
            write_shape_role(optic, row, item.lde_column, value)
    optic.updater.update()
    adjusted = []
    if edit.efl is not None and edit.efl_row is not None:
        _hold_efl(optic, edit.efl_row, edit.efl)
        adjusted.append((edit.efl_row, "radius"))
    if edit.defocus is not None:
        _hold_focus(optic, edit.defocus)
        adjusted.append((optic.surfaces.num_surfaces - 2, "thickness"))
    return [
        (row, key, get_descriptor(optic, row, key).value(optic))
        for row, key in adjusted
    ]
