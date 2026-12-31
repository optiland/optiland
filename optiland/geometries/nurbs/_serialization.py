"""Conversion of a NURBS geometry to and from a dictionary.

The state is stored and restored attribute by attribute: the constructor derives
several of them from its arguments, so it cannot reproduce a surface that was
changed or refitted afterwards.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import optiland.backend as be
from optiland.coordinate_system import CoordinateSystem

if TYPE_CHECKING:
    from .nurbs_geometry import NurbsGeometry

# Dictionary key to attribute name
_ATTRIBUTES = {
    "radius": "radius",
    "conic": "k",
    "nurbs_norm_x": "nurbs_norm_x",
    "nurbs_norm_y": "nurbs_norm_y",
    "x_center": "x_center",
    "y_center": "y_center",
    "normalization_mode": "normalization_mode",
    "is_fitted": "is_fitted",
    "surface_type": "surface_type",
    "ndim": "ndim",
    "control_points": "P",
    "weights": "W",
    "u_degree": "p",
    "v_degree": "q",
    "u_knots": "U",
    "v_knots": "V",
    "n_points_u": "P_size_u",
    "n_points_v": "P_size_v",
    "tol": "tol",
    "max_iter": "max_iter",
    "max_stall": "max_stall",
}

# A geometry may lack these: no surface_type until a fitted one has been fitted,
# and no grid size for a NURBS with its own knots. Saved as None.
_OPTIONAL = {"surface_type", "n_points_u", "n_points_v"}


def _plain(value: Any) -> Any:
    """Plain Python form of a value, for serialization.

    Args:
        value: A number, string, array, tensor or None.

    Returns:
        The value as None, str, int, float, bool or nested lists of numbers.
    """
    if value is None or isinstance(value, str):
        return value
    return be.to_numpy(value).tolist()


def nurbs_to_dict(geometry: NurbsGeometry) -> dict[str, Any]:
    """Current state of a NURBS geometry, without type and coordinate system.

    Args:
        geometry: The geometry, which is not changed.

    Returns:
        The state as plain Python values.
    """
    data = {}
    for key, name in _ATTRIBUTES.items():
        default = (None,) if key in _OPTIONAL else ()
        data[key] = _plain(getattr(geometry, name, *default))
    return data


def nurbs_from_dict(
    geometry_class: type[NurbsGeometry], data: dict[str, Any]
) -> NurbsGeometry:
    """Create a NURBS geometry with the stored state, without fitting it again.

    Args:
        geometry_class: The class to create.
        data: A dictionary representation of the geometry.

    Returns:
        An instance of ``geometry_class``.

    Raises:
        ValueError: If the dictionary holds no shape of the surface.
    """
    if "control_points" not in data:
        raise ValueError(
            "The file holds no shape of the NURBS surface, because it was "
            "saved by an older version. Build the lens again and save it."
        )

    geometry = geometry_class(CoordinateSystem.from_dict(data["cs"]))
    for key, name in _ATTRIBUTES.items():
        value = data[key]
        if key in _OPTIONAL and value is None:
            # The constructor may have set it
            vars(geometry).pop(name, None)
            continue
        setattr(geometry, name, be.asarray(value) if isinstance(value, list) else value)
    return geometry
