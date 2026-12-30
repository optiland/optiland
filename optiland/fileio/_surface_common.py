"""Shared building blocks for the per-format surface handler modules.

The Zemax, CODE V and OSLO ``surfaces`` modules each keep a registry of
surface handlers keyed by a format-specific type string. The registry
mechanics and the format-independent parts of parsing live here; each
format module keeps its own public ``BaseSurfaceHandler``, ``register``,
``get_handler`` and ``get_handler_for_optiland_type`` names.

Kramer Harrison, 2026
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, ClassVar

import optiland.backend as be

if TYPE_CHECKING:
    from collections.abc import Sequence

    from optiland.surfaces.standard_surface import Surface

# Keywords of ``optic.surfaces.add()`` that the readers use for the shape.
_SHAPE_KEYWORDS = (
    "radius",
    "radius_x",
    "radius_y",
    "conic",
    "coefficients",
    "toroidal_coeffs_poly_y",
)


class SurfaceHandlerBase(ABC):
    """Private common base of the per-format ``BaseSurfaceHandler`` classes.

    Subclasses declare a class-level ``optiland_type`` string (plus their
    own format type key) and implement ``parse()`` and ``format()``.
    """

    optiland_type: ClassVar[str]

    @abstractmethod
    def parse(self, raw: dict[str, Any]) -> dict[str, Any]:
        """Convert a raw parser surface dict to optiland surface kwargs.

        Args:
            raw: The raw surface dictionary produced by the format's parser
                for one surface.

        Returns:
            A dict of keyword arguments suitable for ``optic.surfaces.add()``.
        """

    @abstractmethod
    def format(self, surface: Surface) -> dict[str, Any]:
        """Convert an Optiland Surface to a raw dict for the format's encoder.

        Args:
            surface: The Optiland Surface to serialise.

        Returns:
            A dict of raw operand values keyed by the format's operand names.
        """


class SurfaceHandlerRegistry:
    """Registry of surface handlers keyed by a format-specific type string.

    Args:
        type_attr: Name of the handler class attribute holding the format
            type key (e.g. ``"zemax_type"``).
        label: Human-readable format name used in error messages
            (e.g. ``"Zemax"``).
    """

    def __init__(self, type_attr: str, label: str) -> None:
        self.handlers: dict[str, SurfaceHandlerBase] = {}
        self._type_attr = type_attr
        self._label = label

    def register(self, handler: type[Any]) -> type[Any]:
        """Register a handler class under its format type key.

        Args:
            handler: The handler class to register.

        Returns:
            The handler class unchanged (so it can still be used as a class).
        """
        self.handlers[getattr(handler, self._type_attr)] = handler()
        return handler

    def get(self, format_type: str) -> Any:
        """Look up a registered handler by the format's type string.

        Args:
            format_type: The format's surface type identifier.

        Returns:
            The registered handler instance.

        Raises:
            NotImplementedError: If ``format_type`` is not registered.
        """
        if format_type not in self.handlers:
            raise NotImplementedError(
                f"{self._label} surface type '{format_type}' is not supported. "
                "Supported types: " + ", ".join(sorted(self.handlers))
            )
        return self.handlers[format_type]

    def get_for_optiland_type(self, optiland_type: str) -> Any:
        """Look up a registered handler by Optiland surface type string.

        Args:
            optiland_type: The Optiland surface type string
                (e.g. ``"standard"``).

        Returns:
            The registered handler instance.

        Raises:
            NotImplementedError: If no handler matches ``optiland_type``.
        """
        for handler in self.handlers.values():
            if handler.optiland_type == optiland_type:
                return handler
        raise NotImplementedError(
            f"No handler registered for Optiland surface type '{optiland_type}'. "
            "Supported types: "
            + ", ".join(h.optiland_type for h in self.handlers.values())
        )


def parse_surface_kwargs(
    optiland_type: str,
    raw: dict[str, Any],
    radius_key: str,
    conic_key: str,
    coefficients: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Build ``optic.surfaces.add()`` kwargs from a raw radius/conic dict.

    Args:
        optiland_type: Optiland surface type string.
        raw: Raw surface dict from the format's parser.
        radius_key: Key of the radius entry in ``raw``.
        conic_key: Key of the conic entry in ``raw``.
        coefficients: Aspheric coefficients to include, or None for none.

    Returns:
        Kwargs for ``optic.surfaces.add()``.
    """
    kwargs: dict[str, Any] = {
        "surface_type": optiland_type,
        "radius": raw.get(radius_key, float(be.inf)),
        "conic": raw.get(conic_key, 0.0),
    }
    if coefficients is not None:
        kwargs["coefficients"] = list(coefficients)
    return kwargs


def remove_paraxial_shape(params: dict[str, Any]) -> None:
    """Remove the shape from the kwargs of a paraxial surface, which is flat.

    Args:
        params: Kwargs for ``optic.surfaces.add()``, changed in place. Nothing
            happens for other surface types.
    """
    if params["surface_type"] == "paraxial":
        for name in _SHAPE_KEYWORDS:
            params.pop(name, None)


def radius_and_conic(surface: Surface) -> tuple[float, float]:
    """Return the radius and conic constant of a surface as plain floats.

    Args:
        surface: The Optiland surface.

    Returns:
        Tuple ``(radius, conic)``; the conic is 0.0 for geometries without one.
    """
    geom = surface.geometry
    return float(geom.radius), float(getattr(geom, "k", 0.0))


class RadiusConicMixin:
    """Mixin giving a handler plain radius/conic ``parse()`` and ``format()``.

    Place before the format's ``BaseSurfaceHandler`` in the bases so that
    these methods satisfy the abstract ones. Subclasses set the key names of
    their format and may override ``encode_radius``.
    """

    optiland_type: ClassVar[str]
    type_attr: ClassVar[str]
    radius_key: ClassVar[str] = "radius"
    conic_key: ClassVar[str] = "conic"
    out_type_key: ClassVar[str]
    out_radius_key: ClassVar[str]
    out_conic_key: ClassVar[str]

    @staticmethod
    def encode_radius(radius: float) -> float:
        """Convert an Optiland radius to the format's raw radius value.

        Args:
            radius: Optiland surface radius.

        Returns:
            The raw value written to the file.
        """
        return radius

    def parse(self, raw: dict[str, Any]) -> dict[str, Any]:
        """Parse a raw surface dict holding a radius and conic constant.

        Args:
            raw: Raw surface dict from the format's parser.

        Returns:
            Kwargs for ``optic.surfaces.add()``.
        """
        return parse_surface_kwargs(
            self.optiland_type, raw, self.radius_key, self.conic_key
        )

    def format(self, surface: Surface) -> dict[str, Any]:
        """Format a radius/conic surface to the format's raw operand dict.

        Args:
            surface: The Optiland surface.

        Returns:
            Raw operand dict for the format's encoder.
        """
        radius, conic = radius_and_conic(surface)
        return {
            self.out_type_key: getattr(self, self.type_attr),
            self.out_radius_key: self.encode_radius(radius),
            self.out_conic_key: conic,
        }
