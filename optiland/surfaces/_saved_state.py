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
