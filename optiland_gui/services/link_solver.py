"""Write the links of a lens and bring the linked values up to date.

Pure logic without Qt, see :mod:`~optiland_gui.services.surface_links` for what
a link is.
"""

from __future__ import annotations

import logging
import math
from contextlib import contextmanager
from typing import TYPE_CHECKING

import numpy as np

import optiland.backend as be
from optiland.optic import Optic
from optiland.paraxial_path import UnsupportedParaxialGeometryError
from optiland.pickup import Pickup
from optiland.utils import get_attr_by_path

from .surface_links import (
    PARAMETERS,
    SOLVE_KINDS,
    FollowSpec,
    LinkError,
    SolveSpec,
    absolute_index,
    as_float,
    check_spec,
    iter_owners,
    pickup_parameter,
    read_value,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

logger = logging.getLogger(__name__)

#: One update applies all pickups before all solves, so a value that passes
#: through several links needs more than one update to arrive.
_MAX_UPDATES = 40
_RTOL = 1e-6
_ATOL = 1e-7

#: The chief ray angle solve stops 1e-5 away from its target.
_TARGET_TOLERANCE = 5e-5


def _sorted_pickups(optic: Optic) -> list[Pickup]:
    """Return the pickups with every source before the cells that follow it."""
    pickups = list(optic.pickups.pickups)
    by_target: dict[tuple[int, str], list[Pickup]] = {}
    for pickup in pickups:
        cell = (
            absolute_index(optic, pickup.target_surface_idx),
            pickup_parameter(pickup),
        )
        by_target.setdefault(cell, []).append(pickup)
    done: list[Pickup] = []
    seen: set[int] = set()

    def visit(pickup: Pickup) -> None:
        if id(pickup) in seen:
            return
        seen.add(id(pickup))
        if pickup.source_optic is optic:
            source = absolute_index(optic, pickup.source_surface_idx)
            for upstream in by_target.get((source, pickup_parameter(pickup)), ()):
                visit(upstream)
        done.append(pickup)

    for pickup in pickups:
        visit(pickup)
    return done


def drop_link(optic: Optic, row: int, parameter: str) -> None:
    """Remove every link on a cell; the cell keeps its present value.

    Args:
        optic: The lens to change.
        row: Surface index.
        parameter: One of :data:`PARAMETERS`, or the path of a generic pickup.
    """
    store_gaps(optic)
    owners = {id(o) for r, p, o in iter_owners(optic) if (r, p) == (row, parameter)}
    pickups, solves = optic.pickups, optic.solves
    pickups.pickups = [p for p in pickups.pickups if id(p) not in owners]
    solves.solves = [s for s in solves.solves if id(s) not in owners]


def put_link(optic: Optic, spec: FollowSpec | SolveSpec) -> None:
    """Set the link of a cell in place of any it has.

    Args:
        optic: The lens to change. Call :func:`settle` afterwards.
        spec: A link that passed :func:`check_spec`.

    Raises:
        LinkError: If the core cannot apply it.
    """
    drop_link(optic, spec.row, spec.parameter)
    with _plain_errors():
        if isinstance(spec, SolveSpec):
            surface = SOLVE_KINDS[spec.kind].surface(spec.row)
            optic.solves.add(spec.kind, surface, spec.target)
            return
        optic.pickups.add(
            spec.source, spec.parameter, spec.row, spec.scale, spec.offset
        )
    optic.pickups.pickups = _sorted_pickups(optic)


# ----------------------------------------------------------------------
# Applying links
# ----------------------------------------------------------------------


@contextmanager
def _plain_errors() -> Iterator[None]:
    """Turn an error of the core pickups and solves into a :class:`LinkError`."""
    try:
        yield
    except LinkError:
        raise
    except UnsupportedParaxialGeometryError as error:
        raise LinkError(
            "This lens is folded or tilted. Thickness links and ray solves need a "
            "straight optical axis."
        ) from error
    except Exception as error:
        logger.debug("A link could not be applied.", exc_info=True)
        raise LinkError(f"The linked values cannot be calculated: {error}") from error


def store_gaps(optic: Optic) -> None:
    """Record the present gaps as the surfaces' stored thicknesses.

    Solves move surfaces without changing ``Surface.thickness``, and the next
    thickness edit rebuilds all positions from those stored values. Without this,
    a solved gap jumps back as soon as its solve is gone.
    """
    if not optic.surfaces.build_paraxial_path().positions_are_global_z:
        return
    surfaces = list(optic.surfaces)
    for surface, following in zip(surfaces[1:-1], surfaces[2:], strict=True):
        gap = as_float(following.geometry.cs.z) - as_float(surface.geometry.cs.z)
        if not math.isclose(gap, as_float(surface.thickness), rel_tol=1e-12):
            surface.thickness = gap


def _linked_values(optic: Optic) -> list[np.ndarray]:
    """Return the values that links set, for comparing two updates."""
    values = []
    for row, parameter, owner in iter_owners(optic):
        if parameter in PARAMETERS:
            values.append(np.array([read_value(optic, row, parameter)]))
        elif isinstance(owner, Pickup):
            value = get_attr_by_path(optic, owner.attr_type.replace("[i]", f"[{row}]"))
            try:
                values.append(np.asarray(be.to_numpy(value), dtype=float).reshape(-1))
            except (TypeError, ValueError):  # a material, for example
                values.append(np.zeros(0))
    return values


def _same_values(first: list[np.ndarray], second: list[np.ndarray]) -> bool:
    return all(
        a.shape == b.shape and np.allclose(a, b, _RTOL, _ATOL, equal_nan=True)
        for a, b in zip(first, second, strict=True)
    )


def _check_values(optic: Optic) -> None:
    """Refuse linked values that no lens can have."""
    for row, parameter, _owner in iter_owners(optic):
        if parameter not in PARAMETERS:
            continue
        value = read_value(optic, row, parameter)
        # A radius may be infinite: that is a flat surface. So may the distance
        # of the object, which only a file can link.
        may_be_infinite = parameter == "radius" or row == 0
        if math.isnan(value) or (math.isinf(value) and not may_be_infinite):
            raise LinkError(f"This gives surface {row} no usable {parameter}.")
        if parameter == "radius" and value == 0:
            raise LinkError(f"This gives surface {row} a radius of 0.")


def settle(optic: Optic) -> bool:
    """Apply all links until no linked value changes any more.

    Args:
        optic: The lens to update.

    Returns:
        False if the values still change after many updates.

    Raises:
        LinkError: If a link cannot be applied or gives an unusable value.
    """
    if not (optic.pickups or optic.solves):
        return True
    with _plain_errors():
        before = _linked_values(optic)
        for _ in range(_MAX_UPDATES):
            optic.updater.update()
            store_gaps(optic)
            after = _linked_values(optic)
            if _same_values(before, after):
                break
            before = after
        else:
            _check_values(optic)
            return False
        _check_values(optic)
    return True


def can_settle(data: dict) -> bool:
    """Whether the links of a serialized lens can be applied.

    Args:
        data: Result of ``Optic.to_dict``.
    """
    try:
        with _plain_errors():
            settle(Optic.from_dict(data))
    except LinkError:
        return False
    return True


def _miss_reason(optic: Optic, spec: SolveSpec) -> str:
    """Say why a solve does not reach its target."""
    kind = SOLVE_KINDS[spec.kind]
    surface = kind.surface(spec.row)
    if kind.parameter == "thickness":
        if kind.ray == "chief" and surface == optic.surfaces.stop_index:
            return f"Surface {surface} is the stop: the chief ray height is always 0."
        slope = as_float(getattr(optic.paraxial, f"{kind.ray}_ray")()[1][surface - 1])
        if abs(slope) < 1e-12:
            return (
                f"The {kind.ray} ray is parallel to the axis before surface "
                f"{surface}, so this thickness cannot change its height."
            )
        return f"The {kind.ray} ray cannot reach this height at surface {surface}."
    wavelength = optic.primary_wavelength
    before, after = (
        as_float(optic.surfaces[index].material_post.n(wavelength))
        for index in (surface - 1, surface)
    )
    if before == after:
        return (
            f"Surface {surface} has the same index on both sides, so its radius "
            "cannot bend the ray."
        )
    return f"The {kind.ray} ray cannot reach this angle after surface {surface}."


def measure(optic: Optic, spec: SolveSpec) -> float:
    """Return the present height or slope that a solve would control.

    Raises:
        LinkError: If the lens has no such ray.
    """
    with _plain_errors():
        return SOLVE_KINDS[spec.kind].measured(optic, spec.row)


def try_link(optic: Optic, spec: FollowSpec | SolveSpec) -> float:
    """Put a link on a detached copy of the lens and check the result.

    Args:
        optic: A copy that may be left in any state.
        spec: The wanted link.

    Returns:
        The value that the cell gets.

    Raises:
        LinkError: If the link makes no sense or does not work.
    """
    check_spec(optic, spec)
    put_link(optic, spec)
    settled = settle(optic)
    if isinstance(spec, SolveSpec):
        miss = measure(optic, spec) - spec.target
        if not abs(miss) <= _TARGET_TOLERANCE * max(1.0, abs(spec.target)):
            raise LinkError(_miss_reason(optic, spec), "target")
    if not settled:
        raise LinkError("This link and the others chase each other and never settle.")
    return read_value(optic, spec.row, spec.parameter)
