"""Geometry configuration for changing the type of a surface.

This module is pure logic (no Qt). When a surface changes type, the new
geometry must start from something usable: the vertex radius and conic of the
old geometry, any coefficients that mean the same thing in the new type, and
sensible, all-zero default terms otherwise. A polynomial-type surface created
with no terms would show nothing to edit or free, so every such type is seeded
with a small set of terms here.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from optiland.surfaces.factories._geometry_seeds import (
    _biconic_kwargs,
    _even_asphere_kwargs,
    _float,
    _forbes_q2d_kwargs,
    _forbes_qbfs_kwargs,
    _grating_kwargs,
    _grid_sag_kwargs,
    _nurbs_kwargs,
    _odd_asphere_kwargs,
    _polynomial_kwargs,
    _Seed,
    _toroidal_kwargs,
    _zernike_kwargs,
)

if TYPE_CHECKING:
    from collections.abc import Callable

#: Semi-diameter assumed when the surface has none yet.
FALLBACK_SEMI_DIAMETER = 10.0

#: Surface types that force a particular interaction model.
FORCED_INTERACTION = {"paraxial": "thin_lens", "grating": "diffractive"}
DEFAULT_INTERACTION = "refractive_reflective"


class SurfaceTypeError(ValueError):
    """A surface type change was refused; the message is meant for the user."""


def q2d_order(key: tuple[str, int, int]) -> tuple[int, int, int]:
    """Sort key placing Q-2D terms in canonical order."""
    kind, m, n = key
    return (n, m, 0 if kind == "a" else 1)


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


_SEED_BUILDERS: dict[str, Callable[[_Seed], dict[str, Any]]] = {
    "even_asphere": _even_asphere_kwargs,
    "odd_asphere": _odd_asphere_kwargs,
    "polynomial": _polynomial_kwargs,
    "chebyshev": _polynomial_kwargs,
    "zernike": _zernike_kwargs,
    "toroidal": _toroidal_kwargs,
    "biconic": _biconic_kwargs,
    "forbes_qbfs": _forbes_qbfs_kwargs,
    "forbes_q2d": _forbes_q2d_kwargs,
    "grating": _grating_kwargs,
    "grid_sag": _grid_sag_kwargs,
    "nurbs": _nurbs_kwargs,
}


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
    seed = _Seed(radius, conic, half, old_geometry)
    builder = _SEED_BUILDERS.get(new_type)
    return seed.base if builder is None else builder(seed)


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
