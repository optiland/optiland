"""New surface numbers after a surface is inserted or removed.

Pickups and solves refer to surfaces by number. The functions here give the maps
that keep those numbers on the same surfaces. Negative numbers count from the end.
Appending a surface changes no number: a lens can be cleared and built again, and -1
is still its last surface.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from optiland.surfaces.surface_group import SurfaceGroup

SurfaceMap = Callable[[int], int | None]


def renumber_links(group: SurfaceGroup, remap_func: SurfaceMap) -> None:
    """Give the pickups and solves of a group's optic their new surface numbers.

    Args:
        group: The surfaces that were edited.
        remap_func: Maps an old surface number to the new one, or to None if the
            surface was removed.
    """
    optic = group.optic
    # A group that was replaced still names its optic, but is no longer in use.
    if optic is not None and optic.surfaces is group:
        try:
            optic.pickups.remap_surface_indices(remap_func)
        finally:  # also when the warning about a dropped pickup is an error
            optic.solves.remap_surface_indices(remap_func)


def insertion_map(index: int, num_surfaces: int) -> SurfaceMap:
    """Return the map from old to new surface numbers for an insertion.

    Args:
        index: The number that the new surface gets.
        num_surfaces: The number of surfaces before the insertion.

    Returns:
        The map.
    """

    def remap(old: int) -> int:
        if index == num_surfaces:
            return old
        if old < 0:
            return old if old + num_surfaces >= index else old - 1
        return old + 1 if old >= index else old

    return remap


def removal_map(index: int, num_surfaces: int) -> SurfaceMap:
    """Return the map from old to new surface numbers for a removal.

    Args:
        index: The number of the removed surface, not negative.
        num_surfaces: The number of surfaces before the removal.

    Returns:
        The map. It gives None for the removed surface.
    """

    def remap(old: int) -> int | None:
        position = old + num_surfaces if old < 0 else old
        if position == index:
            return None
        if old < 0:
            return old if position > index else old + 1
        return old - 1 if old > index else old

    return remap
