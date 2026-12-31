"""Setting the medium between the surfaces of an optic."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from optiland.materials.base import BaseMaterial
    from optiland.surfaces.surface_group import SurfaceGroup


def set_medium_after(
    surfaces: SurfaceGroup, surface_number: int, material: BaseMaterial
) -> None:
    """Set the medium behind a surface.

    A mirror reflects the light back into the medium in front of it. If the next
    surface is a mirror, the medium behind it is therefore the same one, and so on
    through consecutive mirrors.

    Args:
        surfaces: The surfaces of the optic.
        surface_number: The index of the surface in front of the medium.
        material: The new medium.
    """
    surfaces[surface_number].material_post = material
    if surface_number < 0:
        surface_number += len(surfaces)
    for surface in surfaces[surface_number + 1 :]:
        if not surface.interaction_model.is_reflective:
            break
        surface.material_post = material
