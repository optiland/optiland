"""Make the links of a lens follow inserted, deleted and moved surfaces.

The core may or may not renumber pickups and solves itself when a surface is
added or removed. :func:`capture_links` therefore records every link before the
edit, and :func:`renumber_links` writes the recorded links back with absolute
surface numbers that come only from the mapping of the GUI. The result is the
same whatever the core did in between.

What happens to a link:

- A pickup follows its two surfaces. If one is deleted, the pickup is dropped.
- A thickness solve follows the surface at which it holds the ray height, not the
  row of the table: a solve that keeps the image in focus stays with the image
  when a surface is inserted before it, and then sets the new last gap. If that
  surface is deleted, there is nothing left to hold, and the solve is dropped.
- A solve that would land on a cell which already has an owner (a link or a free
  variable) or on the object distance is dropped. The present owner stays.

A cell whose link is dropped keeps its value.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from optiland.solves.quick_focus import QuickFocusSolve

from .link_solver import store_gaps
from .surface_links import PARAMETERS, absolute_index, pickup_parameter, solve_cell

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from optiland.optic import Optic
    from optiland.pickup import Pickup
    from optiland.solves.base import BaseSolve

Cell = tuple[int, str]


@dataclass
class CapturedLinks:
    """The links of a lens with the surface numbers from before an edit.

    Attributes:
        pickups: ``(pickup, source surface, target surface)``.
        solves: ``(solve, its surface or None, cell)``.
    """

    pickups: list[tuple[Pickup, int, int]] = field(default_factory=list)
    solves: list[tuple[BaseSolve, int | None, Cell]] = field(default_factory=list)


def capture_links(optic: Optic) -> CapturedLinks:
    """Record the links before surfaces are added, removed or moved.

    Args:
        optic: The lens. Its stored thicknesses are brought up to date, because
            the edit rebuilds the surface positions from them.
    """
    if not (optic.pickups or optic.solves):
        return CapturedLinks()
    store_gaps(optic)
    return CapturedLinks(
        [
            (
                p,
                absolute_index(optic, p.source_surface_idx),
                absolute_index(optic, p.target_surface_idx),
            )
            for p in optic.pickups.pickups
        ],
        [
            (s, getattr(s, "surface_idx", None), solve_cell(optic, s))
            for s in optic.solves.solves
        ],
    )


def _names_surfaces(pickup: Pickup) -> bool:
    """Whether a pickup uses its surface numbers; a system-wide path does not."""
    return pickup.attr_type in PARAMETERS or "[i]" in pickup.attr_type


def _renumber_pickups(
    optic: Optic, captured: CapturedLinks, mapping: Mapping[int, int | None]
) -> tuple[list[Pickup], list[Cell]]:
    """Return the pickups that stay, and the cells of those that do not."""
    kept, dropped = [], []
    for pickup, old_source, old_target in captured.pickups:
        source, target = old_source, old_target
        if _names_surfaces(pickup):
            target = mapping.get(old_target, old_target)
            # The numbers of another lens do not change with this one.
            if pickup.source_optic is optic:
                source = mapping.get(old_source, old_source)
        if source is None or target is None:
            dropped.append((old_target, pickup_parameter(pickup)))
            continue
        pickup.source_surface_idx, pickup.target_surface_idx = source, target
        kept.append(pickup)
    return kept, dropped


def _move_solve(
    optic: Optic,
    solve: BaseSolve,
    old_surface: int | None,
    mapping: Mapping[int, int | None],
) -> Cell | None:
    """Give a solve its new surface; return its cell, or None if it has to go."""
    if old_surface is None:
        few = isinstance(solve, QuickFocusSolve) and len(optic.surfaces) <= 2
        return None if few else solve_cell(optic, solve)
    surface = mapping.get(old_surface, old_surface)
    if surface is None:
        return None
    solve.surface_idx = surface
    return solve_cell(optic, solve)


def _renumber_solves(
    optic: Optic,
    captured: CapturedLinks,
    mapping: Mapping[int, int | None],
    taken: set[Cell],
) -> tuple[list[BaseSolve], list[Cell]]:
    """Return the solves that stay, and the cells of those that do not."""
    cells = [
        _move_solve(optic, solve, surface, mapping)
        for solve, surface, _ in captured.solves
    ]
    # A solve that keeps its cell comes before one that moves to it.
    stays = [
        cell == (mapping.get(old[0], old[0]), old[1])
        for cell, (_, _, old) in zip(cells, captured.solves, strict=True)
    ]
    taken = taken | {cell for cell, stay in zip(cells, stays, strict=True) if stay}
    kept, dropped = [], []
    for (solve, _, old), cell, stay in zip(captured.solves, cells, stays, strict=True):
        if stay or (cell is not None and cell not in taken and cell[0] >= 1):
            taken.add(cell)
            kept.append(solve)
        else:
            dropped.append(old)
    return kept, dropped


def renumber_links(
    optic: Optic,
    captured: CapturedLinks,
    mapping: Mapping[int, int | None],
    variables: Iterable[Cell] = (),
) -> list[Cell]:
    """Write captured links back with the surface numbers after an edit.

    Args:
        optic: The lens after the edit.
        captured: Result of :func:`capture_links` from before the edit.
        mapping: Old surface number to new number, or None if deleted. Unchanged
            surfaces may be absent.
        variables: Cells that are free for optimization, by old surface number.

    Returns:
        The cells whose link was dropped, by old surface number.
    """
    if not (captured.pickups or captured.solves):
        return []
    pickups, dropped = _renumber_pickups(optic, captured, mapping)
    taken = {(p.target_surface_idx, pickup_parameter(p)) for p in pickups}
    taken |= {(mapping.get(row, row), parameter) for row, parameter in variables}
    solves, dropped_solves = _renumber_solves(optic, captured, mapping, taken)
    optic.pickups.pickups, optic.solves.solves = pickups, solves
    return dropped + dropped_solves
