"""Decenter and tilt rows of the Surface Inspector's Position section.

This module is pure logic (no Qt). The coordinate system of a surface
geometry stores the decenters ``x`` and ``y`` in lens units and the tilts
``rx``, ``ry`` and ``rz`` in radians. The Inspector shows and edits tilts in
degrees.

The rows are edit-only: none of them can be freed for optimization yet. Lens
configurations hold tilts and decenters as ``"pose"`` parameters, through the
optimizer's own variables, so the rows name that kind and configurations do not
offer them a second time. Tilt Z has no pose parameter, so configurations cannot
vary it.

The ``z`` coordinate is not offered here: the thickness of the previous
surface sets it.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import optiland.backend as be

# A module import, so either module may be imported first.
from . import surface_parameters as sp

if TYPE_CHECKING:
    from .surface_parameters import ParameterDescriptor

#: ``(key, label, coordinate system attribute, unit)``.
_POSITION_ROWS = (
    ("decenter_x", "Decenter X", "x", "mm"),
    ("decenter_y", "Decenter Y", "y", "mm"),
    ("tilt_x", "Tilt X", "rx", "deg"),
    ("tilt_y", "Tilt Y", "ry", "deg"),
    ("tilt_z", "Tilt Z", "rz", "deg"),
)

# The core rotates a surface about its vertex, x first, then y, then z, and
# then shifts the vertex along the axes of the frame the surface is placed in.
_TOOLTIPS = {
    "mm": "Shift of the surface vertex along this axis of the surface's frame",
    "deg": "Rotation about the surface vertex, in degrees. "
    "Tilts apply in the order X, Y, Z",
}


def _coordinate_system(optic: Any, row: int) -> Any:
    """Return the coordinate system of surface *row*, or ``None``."""
    geometry = getattr(optic.surfaces.surfaces[row], "geometry", None)
    return getattr(geometry, "cs", None)


def _read(optic: Any, row: int, attribute: str, scale: float) -> float | None:
    """Read one coordinate in display units, ``None`` without a value."""
    cs = _coordinate_system(optic, row)
    if cs is None:
        return None
    return float(be.to_numpy(getattr(cs, attribute)).reshape(-1)[0]) * scale


def _write(optic: Any, row: int, attribute: str, scale: float, value: float) -> None:
    """Write one coordinate given in display units; other coordinates stay."""
    if not math.isfinite(value):
        raise ValueError("A decenter or tilt must be finite.")
    cs = _coordinate_system(optic, row)
    if cs is None:
        raise ValueError(f"Surface {row} has no coordinate system.")
    setattr(cs, attribute, be.array(float(value) / scale))


def position_descriptors(optic: Any, row: int) -> list[ParameterDescriptor]:
    """Return the decenter and tilt rows of one surface.

    Args:
        optic: The optical system.
        row: Surface index. The object surface and a surface without a
            coordinate system return no rows; the image surface has them.

    Returns:
        Descriptors for Decenter X/Y (mm) and Tilt X/Y/Z (degrees) in the
        Position section.
    """
    surfaces = optic.surfaces.surfaces
    if not 0 < row < len(surfaces) or _coordinate_system(optic, row) is None:
        return []
    out = []
    for key, label, attribute, unit in _POSITION_ROWS:
        scale = math.degrees(1.0) if unit == "deg" else 1.0
        out.append(
            sp.ParameterDescriptor(
                key,
                label,
                sp.SECTION_POSITION,
                sp.KIND_SCALAR,
                row,
                lambda o, a=attribute, s=scale: _read(o, row, a, s),
                setter=lambda o, v, a=attribute, s=scale: _write(o, row, a, s, v),
                unit=unit,
                tooltip=_TOOLTIPS[unit],
                configuration_kind="pose",
            )
        )
    return out


def frame_name(optic: Any, row: int | None) -> str | None:
    """Name the frame that the decenters and tilts of a surface are measured in.

    Args:
        optic: The optical system.
        row: Surface index, or ``None`` for no surface.

    Returns:
        ``"Global axes"``, ``"Axes of surface <k>"`` when the surface is placed
        in the frame of surface ``k``, ``"Axes of a reference frame"`` for
        another frame, or ``None`` if the surface has no decenter and tilt rows.
    """
    if row is None or not 0 < row < len(optic.surfaces.surfaces):
        return None
    cs = _coordinate_system(optic, row)
    if cs is None:
        return None
    reference = cs.reference_cs
    if reference is None:
        return "Global axes"
    for index, surface in enumerate(optic.surfaces.surfaces):
        if getattr(getattr(surface, "geometry", None), "cs", None) is reference:
            return f"Axes of surface {index}"
    return "Axes of a reference frame"
