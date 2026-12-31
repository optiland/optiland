"""The state of a surface that is saved besides its constructor arguments.

``Surface`` and ``ObjectSurface`` build their dictionaries separately, because their
constructors take different arguments. The attributes here are set after
construction, in the same way for both.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import optiland.backend as be

if TYPE_CHECKING:
    from optiland.surfaces.standard_surface import Surface
    from optiland.surfaces.surface_group import SurfaceGroup


def _float_or_none(value: Any) -> float | None:
    # A ray height taken from a paraxial trace is an array of one element.
    return None if value is None else float(be.to_numpy(value).item())


def saved_state(surface: Surface) -> dict[str, Any]:
    """Give the entries of a surface's dictionary for this state.

    A derived semi-aperture is saved as None. It follows from the rest of the
    system, and the next paraxial update computes it again.

    Args:
        surface: The surface to save.

    Returns:
        The entries, for ``restore_state``.
    """
    is_derived = surface.semi_aperture_is_derived
    return {
        "thickness": surface.thickness,
        "surface_type": surface.surface_type,
        "semi_aperture": None if is_derived else _float_or_none(surface.semi_aperture),
        "mirror_thickness": _float_or_none(surface.mirror_thickness),
    }


def restore_state(surface: Surface, data: dict[str, Any]) -> None:
    """Set the state from a surface's dictionary.

    Files saved by earlier versions lack some of the entries. The surface then
    keeps the value that its constructor gave it.

    Args:
        surface: The surface to change.
        data: The dictionary of the surface.
    """
    for name in ("thickness", "surface_type", "semi_aperture", "mirror_thickness"):
        if name in data:
            setattr(surface, name, data[name])


def fill_thicknesses(group: SurfaceGroup) -> None:
    """Set the thicknesses that nobody has set, from the surface positions.

    A change of one gap rebuilds all positions from the thicknesses, and the
    Zemax writer reads them. Surfaces placed by ``z``, and files saved by earlier
    versions, have positions but still the thickness 0 of a new surface.

    Behind a fold a gap does not follow from global z. Such a lens stays as it is.

    Args:
        group: The surfaces to change.
    """
    unset = [
        index
        for index, surface in enumerate(group.surfaces[:-1])
        if float(be.to_numpy(surface.thickness).item()) == 0
    ]
    if unset and group.build_paraxial_path().positions_are_global_z:
        z = be.to_numpy(group.global_z_positions).ravel()
        for index in unset:
            group.surfaces[index].thickness = float(z[index + 1] - z[index])
