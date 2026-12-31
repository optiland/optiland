"""Zemax Surface Handler Registry

Defines BaseSurfaceHandler and concrete per-surface-type handlers used by
both the reader (parse) and writer (format) paths. Adding support for a new
Zemax surface type requires only a new registered subclass.

Kramer Harrison, 2024
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, ClassVar

import optiland.backend as be
from optiland.fileio._surface_common import (
    RadiusConicMixin,
    SurfaceHandlerBase,
    SurfaceHandlerRegistry,
    parse_surface_kwargs,
    radius_and_conic,
)

if TYPE_CHECKING:
    from optiland.surfaces.standard_surface import Surface

# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

_registry = SurfaceHandlerRegistry("zemax_type", "Zemax")
_REGISTRY = _registry.handlers
register = _registry.register


def get_handler(zemax_type: str) -> BaseSurfaceHandler:
    """Look up a registered handler by Zemax surface type string.

    Args:
        zemax_type: The Zemax surface type identifier (e.g. ``"STANDARD"``).

    Returns:
        The registered handler instance.

    Raises:
        NotImplementedError: If ``zemax_type`` is not in the registry.
    """
    return _registry.get(zemax_type)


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


def parameter_length_power(optiland_type: str, number: int) -> int:
    """The power of length in the units of a surface's ``PARM <number>``.

    Args:
        optiland_type: The Optiland surface type string (e.g. ``"even_asphere"``).
        number: The parameter number in the file, from 1.

    Returns:
        1 for a length, -3 for an r^4 coefficient, and so on. 0 for a value
        without a length unit, and for a surface type that has no handler.
    """
    for handler in _REGISTRY.values():
        if handler.optiland_type == optiland_type:
            return handler.parameter_length_power(number)
    return 0


# ---------------------------------------------------------------------------
# Base handler
# ---------------------------------------------------------------------------


class BaseSurfaceHandler(SurfaceHandlerBase):
    """Handles serialisation and deserialisation for one Zemax surface type.

    Subclasses must declare class-level ``zemax_type`` and
    ``optiland_type`` strings and implement ``parse()`` and ``format()``.
    """

    zemax_type: ClassVar[str]

    def parameter_length_power(self, number: int) -> int:
        """The power of length in the units of ``PARM <number>``.

        Args:
            number: The parameter number in the file, from 1.

        Returns:
            The power; 0 for a parameter without a length unit.
        """
        return 0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _curvature(radius: float) -> float:
    """Return Zemax curvature (1/R), handling infinite radius as 0.0."""
    if be.isinf(radius) or radius == 0:
        return 0.0
    return 1.0 / float(radius)


def _radius(curvature: float) -> float:
    """Return radius from Zemax curvature, handling 0 as infinity."""
    if curvature == 0.0:
        return float(be.inf)
    return 1.0 / curvature


def _format_asphere(zemax_type: str, surface: Surface) -> dict[str, Any]:
    """Format an even/odd asphere surface to a Zemax operand dict.

    Args:
        zemax_type: The Zemax surface type string to emit.
        surface: The Optiland surface.

    Returns:
        Raw operand dict with ``CURV``, ``CONI`` and ``PARM_1``..``PARM_8``.
    """
    radius, conic = radius_and_conic(surface)
    coeffs: list[float] = (
        list(surface.geometry.coefficients) if surface.geometry.coefficients else []
    )
    # Pad to 8 terms
    while len(coeffs) < 8:
        coeffs.append(0.0)
    result: dict[str, Any] = {
        "TYPE": zemax_type,
        "CURV": _curvature(radius),
        "CONI": conic,
    }
    for i, c in enumerate(coeffs[:8]):
        result[f"PARM_{i + 1}"] = float(c)
    return result


# ---------------------------------------------------------------------------
# Concrete handlers
# ---------------------------------------------------------------------------


@register
class StandardSurfaceHandler(RadiusConicMixin, BaseSurfaceHandler):
    """Handler for STANDARD (spherical/conic) surfaces."""

    zemax_type: ClassVar[str] = "STANDARD"
    optiland_type: ClassVar[str] = "standard"

    type_attr: ClassVar[str] = "zemax_type"
    out_type_key: ClassVar[str] = "TYPE"
    out_radius_key: ClassVar[str] = "CURV"
    out_conic_key: ClassVar[str] = "CONI"
    encode_radius = staticmethod(_curvature)


@register
class ParaxialSurfaceHandler(BaseSurfaceHandler):
    """Handler for PARAXIAL surfaces."""

    zemax_type: ClassVar[str] = "PARAXIAL"
    optiland_type: ClassVar[str] = "paraxial"

    def parameter_length_power(self, number: int) -> int:
        """See the base class. PARM 1 is the focal length."""
        return 1 if number == 1 else 0

    def parse(self, raw: dict[str, Any]) -> dict[str, Any]:
        """Parse a PARAXIAL surface raw dict.

        Args:
            raw: Raw surface dict from ZemaxDataParser.

        Returns:
            Kwargs for ``optic.surfaces.add()``.
        """
        return {
            "surface_type": self.optiland_type,
            "radius": raw.get("radius", float(be.inf)),
        }

    def format(self, surface: Surface) -> dict[str, Any]:
        """Format a paraxial surface to Zemax operand dict.

        Args:
            surface: The Optiland surface.

        Returns:
            Raw operand dict for ZemaxFileEncoder.
        """
        geom = surface.geometry
        return {
            "TYPE": self.zemax_type,
            "CURV": _curvature(float(geom.radius)),
            "PARM_1": float(surface.interaction_model.f),
            # PARM 2 is OpticStudio's OPD mode. It changes wavefront results,
            # not rays, and OpticStudio's own files carry 1.
            "PARM_2": 1.0,
        }


class _PolyAsphereHandler(BaseSurfaceHandler):
    """Shared parse/format for the even and odd polynomial asphere types."""

    def parse(self, raw: dict[str, Any]) -> dict[str, Any]:
        """Parse an asphere surface raw dict (up to 8 polynomial terms).

        Args:
            raw: Raw surface dict from ZemaxDataParser.

        Returns:
            Kwargs for ``optic.surfaces.add()``.
        """
        coeffs = [raw.get(f"param_{k}", 0.0) for k in range(8)]
        return parse_surface_kwargs(self.optiland_type, raw, "radius", "conic", coeffs)

    def format(self, surface: Surface) -> dict[str, Any]:
        """Format an asphere surface to Zemax operand dict.

        Args:
            surface: The Optiland surface.

        Returns:
            Raw operand dict for ZemaxFileEncoder.
        """
        return _format_asphere(self.zemax_type, surface)


@register
class EvenAsphereSurfaceHandler(_PolyAsphereHandler):
    """Handler for EVENASPH (even asphere) surfaces."""

    zemax_type: ClassVar[str] = "EVENASPH"
    optiland_type: ClassVar[str] = "even_asphere"

    def parameter_length_power(self, number: int) -> int:
        """See the base class. PARM n multiplies r^(2n)."""
        return 1 - 2 * number


@register
class OddAsphereSurfaceHandler(_PolyAsphereHandler):
    """Handler for ODDASPHE (odd asphere) surfaces."""

    zemax_type: ClassVar[str] = "ODDASPHE"
    optiland_type: ClassVar[str] = "odd_asphere"

    def parameter_length_power(self, number: int) -> int:
        """See the base class. PARM n multiplies r^n."""
        return 1 - number


@register
class CoordinateBreakSurfaceHandler(BaseSurfaceHandler):
    """Handler for COORDBRK (coordinate break) surfaces.

    In the read direction, COORDBRK surfaces are consumed by the converter
    to build cumulative coordinate systems; they do not become Optiland
    surfaces directly.

    In the write direction, this handler is called internally by
    OpticToZemaxConverter to synthesise COORDBRK entries for surfaces that
    carry a non-trivial coordinate system.
    """

    zemax_type: ClassVar[str] = "COORDBRK"
    optiland_type: ClassVar[str] = "coordinate_break"

    def parameter_length_power(self, number: int) -> int:
        """See the base class. PARM 1 and 2 are the decenters."""
        return 1 if number in (1, 2) else 0

    def parse(self, raw: dict[str, Any]) -> dict[str, Any]:
        """Parse a COORDBRK surface raw dict.

        Args:
            raw: Raw surface dict from ZemaxDataParser.

        Returns:
            Kwargs dict (coordinate breaks are handled specially by the
            converter and this result is not used directly).
        """
        return {
            "surface_type": self.optiland_type,
            "dx": raw.get("param_0", 0.0),
            "dy": raw.get("param_1", 0.0),
            "rx": be.deg2rad(be.array(raw.get("param_2", 0.0))),
            "ry": be.deg2rad(be.array(raw.get("param_3", 0.0))),
            "rz": be.deg2rad(be.array(raw.get("param_4", 0.0))),
            "order_flag": raw.get("param_5", 0.0),
        }

    def format(self, surface: Surface) -> dict[str, Any]:  # pragma: no cover
        """Format a coordinate-break entry.

        This method is not called for real Optiland surfaces; coordinate
        breaks are synthesised by OpticToZemaxConverter based on the
        surface's coordinate system.

        Args:
            surface: Unused.

        Returns:
            Empty dict.
        """
        return {}

    def format_cs(
        self,
        dx: float,
        dy: float,
        dz: float,
        rx_deg: float,
        ry_deg: float,
        rz_deg: float,
        order: int = 0,
    ) -> dict[str, Any]:
        """Build a COORDBRK raw operand dict from explicit decenter/tilt values.

        Args:
            dx: X decenter in lens units.
            dy: Y decenter in lens units.
            dz: Z thickness of the coordinate break.
            rx_deg: X tilt in degrees.
            ry_deg: Y tilt in degrees.
            rz_deg: Z tilt in degrees.
            order: Order flag (0 = decenter then tilt; 1 = tilt then decenter).

        Returns:
            Raw operand dict for ZemaxFileEncoder.
        """
        return {
            "TYPE": self.zemax_type,
            "CURV": 0.0,
            "DISZ": dz,
            "PARM_1": dx,
            "PARM_2": dy,
            "PARM_3": rx_deg,
            "PARM_4": ry_deg,
            "PARM_5": rz_deg,
            "PARM_6": float(order),
        }


@register
class ToroidalSurfaceHandler(BaseSurfaceHandler):
    """Handler for TOROIDAL surfaces."""

    zemax_type: ClassVar[str] = "TOROIDAL"
    optiland_type: ClassVar[str] = "toroidal"

    def parameter_length_power(self, number: int) -> int:
        """See the base class. PARM 1 is a radius, PARM n > 1 a y^(2n - 2) term."""
        return 1 if number == 1 else 3 - 2 * number

    def parse(self, raw: dict[str, Any]) -> dict[str, Any]:
        """Parse a TOROIDAL surface raw dict.

        In Zemax, CURV is the Y-radius and PARM 1 is the X-radius (R_rot).
        Polynomial coefficients start at PARM 2.

        Args:
            raw: Raw surface dict from ZemaxDataParser.

        Returns:
            Kwargs for ``optic.surfaces.add()``.
        """
        # The parser stores PARM n as param_{n-1}.
        radius_x = raw.get("param_0", 0.0)
        if radius_x == 0.0:
            radius_x = float(be.inf)
        coeffs = [raw.get(f"param_{k}", 0.0) for k in range(1, 9)]
        return {
            "surface_type": self.optiland_type,
            "radius_y": raw.get("radius", float(be.inf)),
            "radius_x": radius_x,
            "conic": raw.get("conic", 0.0),
            "toroidal_coeffs_poly_y": coeffs,
        }

    def format(self, surface: Surface) -> dict[str, Any]:
        """Format a toroidal surface to Zemax operand dict.

        Args:
            surface: The Optiland surface.

        Returns:
            Raw operand dict for ZemaxFileEncoder.
        """
        geom = surface.geometry
        r_yz = float(geom.R_yz)
        r_rot = float(geom.R_rot)

        # PARM 1 is the radius of rotation itself; R_rot == inf -> PARM 1 = 0
        parm1 = 0.0 if math.isinf(r_rot) else r_rot

        raw_coeffs = geom.coeffs_poly_y
        coeffs: list[float] = (
            [float(c) for c in raw_coeffs] if raw_coeffs is not None else []
        )
        while len(coeffs) < 8:
            coeffs.append(0.0)

        result: dict[str, Any] = {
            "TYPE": self.zemax_type,
            "CURV": _curvature(r_yz),
            "CONI": float(getattr(geom, "k_yz", 0.0)),
            "PARM_1": parm1,
        }
        for i, c in enumerate(coeffs[:8]):
            result[f"PARM_{i + 2}"] = float(c)
        return result
