"""OSLO Surface Handler Registry

Defines BaseSurfaceHandler and concrete per-surface-type handlers used by
both the reader (parse) and writer (format) paths.

Kramer Harrison, 2026
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

from optiland.fileio._surface_common import (
    SurfaceHandlerBase,
    SurfaceHandlerRegistry,
    parse_surface_kwargs,
)
from optiland.geometries import EvenAsphere, Plane, StandardGeometry

if TYPE_CHECKING:
    from optiland.surfaces.standard_surface import Surface

# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

_registry = SurfaceHandlerRegistry("oslo_type", "OSLO")
_REGISTRY = _registry.handlers
register = _registry.register


def get_handler(oslo_type: str) -> BaseSurfaceHandler:
    """Look up a registered handler by OSLO surface type string.

    Args:
        oslo_type: The OSLO surface type identifier (e.g. ``"standard"``).

    Returns:
        The registered handler instance.

    Raises:
        NotImplementedError: If ``oslo_type`` is not in the registry.
    """
    return _registry.get(oslo_type)


def get_handler_for_optiland_type(optiland_type: str) -> BaseSurfaceHandler:
    """Look up a registered handler by Optiland surface type string.

    Args:
        optiland_type: The Optiland surface type string
            (e.g. ``"standard"``).

    Returns:
        The registered handler instance.

    Raises:
        NotImplementedError: If no handler matches ``optiland_type``.
    """
    return _registry.get_for_optiland_type(optiland_type)


# ---------------------------------------------------------------------------
# Base handler
# ---------------------------------------------------------------------------


class BaseSurfaceHandler(SurfaceHandlerBase):
    """Handles serialisation and deserialisation for one OSLO surface type."""

    oslo_type: ClassVar[str]


# ---------------------------------------------------------------------------
# Concrete handlers
# ---------------------------------------------------------------------------


@register
class StandardSurfaceHandler(BaseSurfaceHandler):
    """Handler for standard (spherical/conic) surfaces."""

    oslo_type: ClassVar[str] = "standard"
    optiland_type: ClassVar[str] = "standard"

    def parse(self, raw: dict[str, Any]) -> dict[str, Any]:
        return parse_surface_kwargs(self.optiland_type, raw, "RD", "CC")

    def format(self, surface: Surface) -> dict[str, Any]:
        geom = surface.geometry
        # surface_type is mutable metadata, not proof of the actual sag model.
        if type(geom) not in {StandardGeometry, Plane}:
            raise NotImplementedError(
                "OSLO writer cannot export this geometry as a standard surface"
            )
        return {
            "RD": float(geom.radius),
            "CC": float(getattr(geom, "k", 0.0)),
        }


@register
class EvenAsphereSurfaceHandler(BaseSurfaceHandler):
    """Handler for even asphere surfaces (ad, ae, af, ag)."""

    oslo_type: ClassVar[str] = "even_asphere"
    optiland_type: ClassVar[str] = "even_asphere"

    def parse(self, raw: dict[str, Any]) -> dict[str, Any]:
        # OSLO ad=4th, ae=6th, af=8th, ag=10th
        coeffs = [
            0.0,  # Optiland starts at r^2; OSLO AD starts at r^4.
            raw.get("AD", 0.0),
            raw.get("AE", 0.0),
            raw.get("AF", 0.0),
            raw.get("AG", 0.0),
        ]
        return parse_surface_kwargs(self.optiland_type, raw, "RD", "CC", coeffs)

    def format(self, surface: Surface) -> dict[str, Any]:
        geom = surface.geometry
        if type(geom) is not EvenAsphere:
            raise NotImplementedError(
                "OSLO writer cannot export this geometry as an even asphere"
            )
        coeffs = list(geom.coefficients) if geom.coefficients else []
        while len(coeffs) < 5:
            coeffs.append(0.0)
        if coeffs[0] != 0 or any(c != 0 for c in coeffs[5:]):
            return {
                "RD": float(geom.radius),
                "CC": float(getattr(geom, "k", 0.0)),
                "ASP": "ASR",
                **{f"AS{i + 1}": float(c) for i, c in enumerate(coeffs)},
            }
        return {
            "RD": float(geom.radius),
            "CC": float(getattr(geom, "k", 0.0)),
            "AD": float(coeffs[1]),
            "AE": float(coeffs[2]),
            "AF": float(coeffs[3]),
            "AG": float(coeffs[4]),
        }
