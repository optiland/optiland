"""Geometry configuration for changing the type of a surface.

This module is pure logic (no Qt). What each type starts from, and how it is
recognized, stands in its descriptor
(:mod:`optiland.surfaces.factories.geometry_descriptors`).
"""

from __future__ import annotations

from typing import Any

from optiland.surfaces.factories._geometry_seeds import _float, _Seed
from optiland.surfaces.factories.geometry_configs import (
    config_registry,
    descriptor_for_type,
)

#: Semi-diameter assumed when the surface has none yet.
FALLBACK_SEMI_DIAMETER = 10.0

DEFAULT_INTERACTION = "refractive_reflective"

#: Surface types that force a particular interaction model.
FORCED_INTERACTION = {"paraxial": "thin_lens", "grating": "diffractive"}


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


def geometry_kwargs(
    new_type: str, old_geometry: Any, semi_diameter: float | None
) -> dict[str, Any]:
    """Build the ``GeometryFactory`` keyword arguments for a type change.

    Args:
        new_type: Target surface type key.
        old_geometry: Geometry of the surface before the change.
        semi_diameter: Semi-diameter of the surface, if known.

    Returns:
        Keyword arguments for ``GeometryFactory.create``. A type without start
        values gets just the radius and conic. A type that is recognized by its
        interaction model also gets that model's focal length as ``f``.
    """
    radius, conic = vertex_radius_and_conic(old_geometry)
    half = semi_diameter if semi_diameter and semi_diameter > 0 else None
    half = half if half is not None else FALLBACK_SEMI_DIAMETER
    seed = _Seed(radius, conic, half, old_geometry)
    builder = descriptor_for_type(new_type).seed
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
    interaction = getattr(model, "interaction_type", "")
    geometry = type(surface.geometry).__name__
    by_geometry = None
    for surface_type in config_registry:
        descriptor = descriptor_for_type(surface_type)
        if descriptor.by_interaction:
            if FORCED_INTERACTION.get(surface_type) == interaction:
                return surface_type
        elif by_geometry is None and geometry in descriptor.geometries:
            by_geometry = surface_type
    return by_geometry


def ensure_surface_type(surface: Any) -> None:
    """Fill in a missing ``surface_type`` from the geometry and interaction."""
    if getattr(surface, "surface_type", None) is None:
        inferred = infer_surface_type(surface)
        if inferred is not None:
            surface.surface_type = inferred
