"""CODE V Surface Handler Registry

Defines BaseSurfaceHandler and concrete per-surface-type handlers used by
both the reader (parse) and writer (format) paths. Adding support for a new
CODE V surface type requires only a new registered subclass.

Kramer Harrison, 2026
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

_registry = SurfaceHandlerRegistry("codev_type", "CODE V")
_REGISTRY = _registry.handlers
register = _registry.register


def get_handler(codev_type: str) -> BaseSurfaceHandler:
    """Look up a registered handler by CODE V surface type string.

    Args:
        codev_type: The CODE V surface type identifier (e.g. ``"SPH"``).

    Returns:
        The registered handler instance.

    Raises:
        NotImplementedError: If ``codev_type`` is not in the registry.
    """
    return _registry.get(codev_type)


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
    """Handles serialisation and deserialisation for one CODE V surface type.

    Subclasses must declare class-level ``codev_type`` and
    ``optiland_type`` strings and implement ``parse()`` and ``format()``.
    """

    codev_type: ClassVar[str]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _radius_from_raw(val: float) -> float:
    """Return a radius from a raw value, treating 0.0 as infinity (planar).

    Args:
        val: Raw radius value from the file.

    Returns:
        The radius, or ``float(be.inf)`` if ``val`` is 0.0.
    """
    if val == 0.0:
        return float(be.inf)
    return float(val)


def _raw_from_radius(radius: float) -> float:
    """Return the raw file value for a radius, treating infinity as 0.0.

    Args:
        radius: Optiland surface radius.

    Returns:
        The radius as a float, or 0.0 for infinite/planar surfaces.
    """
    if be.isinf(radius) or radius == 0:
        return 0.0
    return float(radius)


# ---------------------------------------------------------------------------
# Concrete handlers
# ---------------------------------------------------------------------------


@register
class StandardSurfaceHandler(RadiusConicMixin, BaseSurfaceHandler):
    """Handler for SPH (spherical/conic/planar) surfaces."""

    codev_type: ClassVar[str] = "SPH"
    optiland_type: ClassVar[str] = "standard"

    type_attr: ClassVar[str] = "codev_type"
    out_type_key: ClassVar[str] = "profile"
    out_radius_key: ClassVar[str] = "radius"
    out_conic_key: ClassVar[str] = "conic"
    encode_radius = staticmethod(_raw_from_radius)


@register
class EvenAsphereSurfaceHandler(BaseSurfaceHandler):
    """Handler for ASP (even asphere) surfaces."""

    codev_type: ClassVar[str] = "ASP"
    optiland_type: ClassVar[str] = "even_asphere"

    # Ordered coefficient keys as used by the encoder/parser (4th–20th order).
    _COEFF_KEYS: ClassVar[tuple[str, ...]] = (
        "A",
        "B",
        "C",
        "D",
        "E",
        "F",
        "G",
        "H",
        "J",
    )

    def parse(self, raw: dict[str, Any]) -> dict[str, Any]:
        """Parse an ASP surface raw dict.

        Args:
            raw: Raw surface dict from CodeVDataParser.

        Returns:
            Kwargs for ``optic.surfaces.add()``.
        """
        coeffs = [raw.get(f"coeff_{k}", 0.0) for k in range(len(self._COEFF_KEYS))]
        return parse_surface_kwargs(self.optiland_type, raw, "radius", "conic", coeffs)

    def format(self, surface: Surface) -> dict[str, Any]:
        """Format an even-asphere surface to CODE V operand dict.

        Optiland's ``coefficients[i]`` multiplies ``r**(2i+2)``; CODE V letter
        ``A`` multiplies ``r**4`` and ``J`` multiplies ``r**20``. Letter ``j`` is
        therefore written from ``coefficients[j + 1]`` and returned as
        ``coeff_j``.

        Args:
            surface: The Optiland surface.

        Returns:
            Raw operand dict for CodeVFileEncoder (radius, conic and the letters
            ``coeff_0`` .. ``coeff_8`` for A..J).

        Raises:
            ValueError: If any coefficient is NaN or infinite.
            NotImplementedError: If ``coefficients[0]`` (the r^2 term, which CODE V
                has no way to carry) or any term above r^20 (``coefficients[10:]``)
                is non-zero.
        """
        geom = surface.geometry
        # No truthiness test on the container: after optimization ``coefficients``
        # can be a numpy array, whose truth value is ambiguous.
        coeffs = [float(c) for c in geom.coefficients]
        # Finiteness first: a NaN must not be reported as an unsupported term.
        for i, c in enumerate(coeffs):
            if not math.isfinite(c):
                raise ValueError(
                    f"non-finite even-asphere coefficient coefficients[{i}] ({c!r})"
                )
        # Exact zero test: how large a term must be to matter depends on the
        # aperture and the power, so any non-zero value is a real term.
        if coeffs and coeffs[0] != 0.0:
            raise NotImplementedError(
                "r^2 aspheric term (coefficients[0]) has no CODE V equivalent"
            )
        n_letters = len(self._COEFF_KEYS)
        if any(c != 0.0 for c in coeffs[n_letters + 1 :]):
            raise NotImplementedError(
                "aspheric terms above r^20 (coefficients[10:]) cannot be "
                "exported to CODE V"
            )
        radius, conic = radius_and_conic(surface)
        raw: dict[str, Any] = {
            "profile": self.codev_type,
            "radius": _raw_from_radius(radius),
            "conic": conic,
        }
        for j, c in enumerate(coeffs[1 : n_letters + 1]):
            raw[f"coeff_{j}"] = c
        return raw
