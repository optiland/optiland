"""Geometry configuration for changing the type of a surface.

This module is pure logic (no Qt). When a surface changes type, the new
geometry must start from something usable: the vertex radius and conic of the
old geometry, any coefficients that mean the same thing in the new type, and
sensible, all-zero default terms otherwise. A polynomial-type surface created
with no terms would show nothing to edit or free, so every such type is seeded
with a small set of terms here.
"""

from __future__ import annotations

from typing import Any

import optiland.backend as be

#: Number of ``r^2 ... r^2N`` terms seeded on an even asphere.
EVEN_ASPHERE_TERMS = 5
#: Number of ``r^1 ... r^N`` terms seeded on an odd asphere.
ODD_ASPHERE_TERMS = 5
#: Edge length of the square coefficient grid of polynomial surfaces.
POLYNOMIAL_ORDERS = 3
#: Number of Zernike terms seeded on a Zernike surface.
ZERNIKE_TERMS = 9
#: Number of Forbes Q-bfs radial terms seeded.
FORBES_QBFS_TERMS = 4
#: Number of Forbes Q-2D terms seeded.
FORBES_Q2D_TERMS = 9
#: Samples per axis of a seeded grid-sag surface.
GRID_SAG_SAMPLES = 5
#: Control points per axis of a seeded NURBS surface.
NURBS_POINTS = 5
#: Default grating period in mm (100 lines/mm).
GRATING_PERIOD = 0.01
#: Semi-diameter assumed when the surface has none yet.
FALLBACK_SEMI_DIAMETER = 10.0

#: Surface types that force a particular interaction model.
FORCED_INTERACTION = {"paraxial": "thin_lens", "grating": "diffractive"}
DEFAULT_INTERACTION = "refractive_reflective"


class SurfaceTypeError(ValueError):
    """A surface type change was refused; the message is meant for the user."""


def q2d_term_keys(count: int) -> list[tuple[str, int, int]]:
    """Return the first *count* Forbes Q-2D term keys in canonical order.

    Terms are ordered by radial order ``n``, then azimuthal frequency ``m``;
    every ``m > 0`` has a cosine (``"a"``) and a sine (``"b"``) term. Keys
    follow the Zemax convention ``(kind, m, n)``.

    Args:
        count: How many keys to return.

    Returns:
        The keys, ``count`` long.
    """
    keys: list[tuple[str, int, int]] = []
    n = 0
    while len(keys) < count:
        for m in range(n + 1):
            keys.append(("a", m, n))
            if m > 0:
                keys.append(("b", m, n))
        n += 1
    return keys[:count]


def q2d_order(key: tuple[str, int, int]) -> tuple[int, int, int]:
    """Sort key placing Q-2D terms in canonical order."""
    kind, m, n = key
    return (n, m, 0 if kind == "a" else 1)


def _float(value: Any, default: float) -> float:
    try:
        array = be.to_numpy(value)
        return float(array.reshape(-1)[0])
    except Exception:
        return default


def vertex_radius_and_conic(geometry: Any) -> tuple[float, float]:
    """Read the vertex radius and conic that a geometry carries.

    Args:
        geometry: Any optiland geometry.

    Returns:
        ``(radius, conic)``; a plane has an infinite radius.
    """
    inf = float("inf")
    for name in ("radius", "R_yz", "Ry"):
        if hasattr(geometry, name):
            radius = _float(getattr(geometry, name), inf)
            break
    else:
        radius = inf
    for name in ("k", "k_yz", "ky"):
        if hasattr(geometry, name):
            conic = _float(getattr(geometry, name), 0.0)
            break
    else:
        conic = 0.0
    return radius, conic


def _zeros_2d(size: int) -> list[list[float]]:
    return [[0.0] * size for _ in range(size)]


def _compatible_2d(geometry: Any) -> list[list[float]] | None:
    """Return the coefficient grid of a polynomial/Chebyshev geometry."""
    if type(geometry).__name__ not in (
        "PolynomialGeometry",
        "ChebyshevPolynomialGeometry",
    ):
        return None
    array = be.to_numpy(be.atleast_2d(geometry.coefficients))
    if array.size == 0:
        return None
    return [[float(v) for v in row] for row in array]


def geometry_kwargs(
    new_type: str, old_geometry: Any, semi_diameter: float | None
) -> dict[str, Any]:
    """Build the ``GeometryFactory`` keyword arguments for a type change.

    Args:
        new_type: Target surface type key.
        old_geometry: Geometry of the surface before the change.
        semi_diameter: Semi-diameter of the surface, if known.

    Returns:
        Keyword arguments for ``GeometryFactory.create``. Unknown (plugin)
        types get just the radius and conic.
    """
    radius, conic = vertex_radius_and_conic(old_geometry)
    half = semi_diameter if semi_diameter and semi_diameter > 0 else None
    half = half if half is not None else FALLBACK_SEMI_DIAMETER
    base: dict[str, Any] = {"radius": radius, "conic": conic}

    if new_type == "even_asphere":
        return {**base, "coefficients": [0.0] * EVEN_ASPHERE_TERMS}
    if new_type == "odd_asphere":
        return {**base, "coefficients": [0.0] * ODD_ASPHERE_TERMS}
    if new_type in ("polynomial", "chebyshev"):
        grid = _compatible_2d(old_geometry) or _zeros_2d(POLYNOMIAL_ORDERS)
        return {**base, "coefficients": grid}
    if new_type == "zernike":
        return {**base, "coefficients": [0.0] * ZERNIKE_TERMS}
    if new_type == "toroidal":
        if hasattr(old_geometry, "R_rot"):
            return {
                "radius_x": _float(old_geometry.R_rot, radius),
                "radius_y": radius,
                "conic": conic,
                "toroidal_coeffs_poly_y": [
                    float(v)
                    for v in be.to_numpy(be.atleast_1d(old_geometry.coeffs_poly_y))
                ],
            }
        return {"radius_x": radius, "radius_y": radius, "conic": conic}
    if new_type == "biconic":
        if hasattr(old_geometry, "Rx"):
            return {
                "radius_x": _float(old_geometry.Rx, radius),
                "radius_y": _float(old_geometry.Ry, radius),
                "conic_x": _float(old_geometry.kx, 0.0),
                "conic_y": _float(old_geometry.ky, 0.0),
            }
        return {
            "radius_x": radius,
            "radius_y": radius,
            "conic_x": conic,
            "conic_y": conic,
        }
    if new_type == "forbes_qbfs":
        return {
            **base,
            "radial_terms": dict.fromkeys(range(FORBES_QBFS_TERMS), 0.0),
            "norm_radius": None,
        }
    if new_type == "forbes_q2d":
        return {
            **base,
            "freeform_coeffs": dict.fromkeys(q2d_term_keys(FORBES_Q2D_TERMS), 0.0),
            "norm_radius": None,
        }
    if new_type == "grating":
        return {
            **base,
            "grating_order": 1,
            "grating_period": GRATING_PERIOD,
            "groove_orientation_angle": 0.0,
        }
    if new_type == "grid_sag":
        axis = [
            float(v)
            for v in be.to_numpy(be.linspace(-half, half, GRID_SAG_SAMPLES)).tolist()
        ]
        return {
            "x_coordinates": axis,
            "y_coordinates": axis,
            "sag_values": _zeros_2d(GRID_SAG_SAMPLES),
        }
    if new_type == "nurbs":
        return {
            **base,
            "nurbs_norm_x": half,
            "nurbs_norm_y": half,
            "n_points_u": NURBS_POINTS,
            "n_points_v": NURBS_POINTS,
        }
    return base


def interaction_for(new_type: str, current: str) -> str | None:
    """Decide whether the interaction model must change with the surface type.

    Args:
        new_type: Target surface type key.
        current: ``interaction_type`` of the surface's present model.

    Returns:
        The interaction type to switch to, or ``None`` to keep the model.
    """
    forced = FORCED_INTERACTION.get(new_type)
    if forced is not None:
        return None if current == forced else forced
    if current in FORCED_INTERACTION.values():
        return DEFAULT_INTERACTION
    return None


_GEOMETRY_TYPES = {
    "EvenAsphere": "even_asphere",
    "OddAsphere": "odd_asphere",
    "PolynomialGeometry": "polynomial",
    "ChebyshevPolynomialGeometry": "chebyshev",
    "ZernikePolynomialGeometry": "zernike",
    "ToroidalGeometry": "toroidal",
    "BiconicGeometry": "biconic",
    "ForbesQNormalSlopeGeometry": "forbes_qbfs",
    "ForbesQ2dGeometry": "forbes_q2d",
    "GridSagGeometry": "grid_sag",
    "NurbsGeometry": "nurbs",
    "PlaneGrating": "grating",
    "StandardGratingGeometry": "grating",
}


def infer_surface_type(surface: Any) -> str | None:
    """Infer the type key of a surface whose ``surface_type`` was lost.

    The type is not part of the serialized surface, so an undo, a redo or a
    loaded file brings every surface back with ``surface_type=None``.

    Args:
        surface: An optiland surface.

    Returns:
        The type key, or ``None`` for an ordinary standard/plane surface.
    """
    model = getattr(surface, "interaction_model", None)
    if getattr(model, "interaction_type", "") == "thin_lens":
        return "paraxial"
    return _GEOMETRY_TYPES.get(type(surface.geometry).__name__)


def ensure_surface_type(surface: Any) -> None:
    """Fill in a missing ``surface_type`` from the geometry and interaction."""
    if getattr(surface, "surface_type", None) is None:
        inferred = infer_surface_type(surface)
        if inferred is not None:
            surface.surface_type = inferred
