"""Geometry Configuration Module

This module contains the dataclasses for configuring different geometry types.

Kramer Harrison, 2025
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar

import optiland.backend as be
from optiland.surfaces.factories.geometry_descriptors import (
    _ABBE_LENS,
    _BICONIC,
    _CHEBYSHEV,
    _EVEN_ASPHERE,
    _FORBES_Q2D,
    _FORBES_QBFS,
    _GRATING,
    _GRID_SAG,
    _NURBS,
    _ODD_ASPHERE,
    _PARAXIAL,
    _PLANE,
    _POLYNOMIAL,
    _STANDARD,
    _TOROIDAL,
    _ZERNIKE,
    _default_descriptor,
)

if TYPE_CHECKING:
    from optiland._types import ZernikeType
    from optiland.surfaces.factories.geometry_descriptors import GeometryDescriptor

config_registry: dict[str, type[GeometryConfig]] = {}


def descriptor_for_type(surface_type: str) -> GeometryDescriptor:
    """Return the descriptor of a surface type.

    Args:
        surface_type: The surface type key, e.g. ``"even_asphere"``.

    Returns:
        The descriptor on the type's configuration class. A type without one
        is described by its key, a radius and a conic.
    """
    config = config_registry.get(surface_type)
    own = vars(config) if config is not None else {}
    if getattr(config, "surface_type", None) == surface_type:
        descriptor = getattr(config, "descriptor", None)
    elif "surface_type" not in own:
        # A plugin configuration that extends a built-in one is another type,
        # so an inherited descriptor does not count.
        descriptor = own.get("descriptor")
    else:
        # A plugin type that borrows the configuration class of a built-in one.
        descriptor = None
    if descriptor is not None:
        return descriptor
    return _default_descriptor(str(surface_type).replace("_", " ").title())


def descriptor_for_geometry(geometry: Any) -> GeometryDescriptor:
    """Return the descriptor that lists the parameters of a geometry.

    The type of a surface and its geometry can differ: a biconic surface with
    infinite radii is stored as a plane. This function follows the geometry.

    Args:
        geometry: Any optiland geometry.

    Returns:
        The descriptor that names the exact class of the geometry, or else one
        with a radius, a conic and the shared parameters that it has.
    """
    name = type(geometry).__name__
    for surface_type in config_registry:
        descriptor = descriptor_for_type(surface_type)
        if name in descriptor.geometries:
            return descriptor
    return _default_descriptor(name, geometry)


class GeometryConfig:
    """Base class for geometry configurations."""

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if hasattr(cls, "surface_type"):
            config_registry[cls.surface_type] = cls


@dataclass
class StandardConfig(GeometryConfig):
    """Configuration for a standard geometry."""

    surface_type: ClassVar[str] = "standard"
    descriptor = _STANDARD
    radius: float = be.inf
    conic: float = 0.0


@dataclass
class PlaneConfig(GeometryConfig):
    """Configuration for a plane geometry."""

    surface_type: ClassVar[str] = "plane"
    descriptor = _PLANE


@dataclass
class EvenAsphereConfig(GeometryConfig):
    """Configuration for a even_asphere geometry."""

    surface_type: ClassVar[str] = "even_asphere"
    descriptor = _EVEN_ASPHERE
    radius: float = be.inf
    conic: float = 0.0
    coefficients: list[float] = field(default_factory=list)
    tol: float = 1e-10
    max_iter: int = 100


@dataclass
class OddAsphereConfig(GeometryConfig):
    """Configuration for a odd_asphere geometry."""

    surface_type: ClassVar[str] = "odd_asphere"
    descriptor = _ODD_ASPHERE
    radius: float = be.inf
    conic: float = 0.0
    coefficients: list[float] = field(default_factory=list)
    tol: float = 1e-10
    max_iter: int = 100


@dataclass
class PolynomialConfig(GeometryConfig):
    """Configuration for a polynomial geometry."""

    surface_type: ClassVar[str] = "polynomial"
    descriptor = _POLYNOMIAL
    radius: float = be.inf
    conic: float = 0.0
    coefficients: list[float] = field(default_factory=list)
    tol: float = 1e-10
    max_iter: int = 100


@dataclass
class GratingConfig(GeometryConfig):
    """Configuration for a grating geometry."""

    surface_type: ClassVar[str] = "grating"
    descriptor = _GRATING
    radius: float = be.inf
    conic: float = 0.0
    grating_order: int = 0
    grating_period: float = be.inf
    groove_orientation_angle: float = 0.0


@dataclass
class ChebyshevConfig(GeometryConfig):
    """Configuration for a chebyshev geometry."""

    surface_type: ClassVar[str] = "chebyshev"
    descriptor = _CHEBYSHEV
    radius: float = be.inf
    conic: float = 0.0
    coefficients: list[float] = field(default_factory=list)
    tol: float = 1e-10
    max_iter: int = 100
    norm_x: float | None = None
    norm_y: float | None = None


@dataclass
class ZernikeConfig(GeometryConfig):
    """Configuration for a zernike geometry."""

    surface_type: ClassVar[str] = "zernike"
    descriptor = _ZERNIKE
    radius: float = be.inf
    conic: float = 0.0
    coefficients: list[float] = field(default_factory=list)
    tol: float = 1e-10
    max_iter: int = 100
    norm_radius: float | None = None
    zernike_type: ZernikeType = "fringe"


@dataclass
class BiconicConfig(GeometryConfig):
    """Configuration for a biconic geometry."""

    surface_type: ClassVar[str] = "biconic"
    descriptor = _BICONIC
    radius_x: float = be.inf
    radius_y: float = be.inf
    conic_x: float = 0.0
    conic_y: float = 0.0
    tol: float = 1e-10
    max_iter: int = 100


@dataclass
class ToroidalConfig(GeometryConfig):
    """Configuration for a toroidal geometry."""

    surface_type: ClassVar[str] = "toroidal"
    descriptor = _TOROIDAL
    radius_x: float = be.inf
    radius_y: float = be.inf
    conic: float = 0.0
    toroidal_coeffs_poly_y: list[float] = field(default_factory=list)
    tol: float = 1e-10
    max_iter: int = 100


@dataclass
class ForbesQbfsConfig(GeometryConfig):
    """Configuration for a forbes_qbfs geometry."""

    surface_type: ClassVar[str] = "forbes_qbfs"
    descriptor = _FORBES_QBFS
    radius: float = be.inf
    conic: float = 0.0
    radial_terms: dict[int, float] = field(default_factory=dict)
    norm_radius: float | None = None
    tol: float = 1e-10
    max_iter: int = 100


@dataclass
class ForbesQ2dConfig(GeometryConfig):
    """Configuration for a forbes_q2d geometry."""

    surface_type: ClassVar[str] = "forbes_q2d"
    descriptor = _FORBES_Q2D
    radius: float = be.inf
    conic: float = 0.0
    freeform_coeffs: dict[tuple[str, int, int], float] = field(default_factory=dict)
    norm_radius: float | None = None
    tol: float = 1e-10
    max_iter: int = 100


@dataclass
class NurbsConfig(GeometryConfig):
    """Configuration for a nurbs geometry."""

    surface_type: ClassVar[str] = "nurbs"
    descriptor = _NURBS
    radius: float = be.inf
    conic: float = 0.0
    control_points: list[list[list[float]]] | None = None
    weights: list[float] | None = None
    u_knots: list[float] | None = None
    v_knots: list[float] | None = None
    nurbs_norm_x: float | None = None
    nurbs_norm_y: float | None = None
    nurbs_x_center: float = 0.0
    nurbs_y_center: float = 0.0
    u_degree: int = 3
    v_degree: int = 3
    n_points_u: int = 5
    n_points_v: int = 5
    tol: float = 1e-10
    max_iter: int = 100
    # Kept in step with NurbsGeometry's own default -- without this field the
    # factory cannot pass one, and every surface on a bench took the constructor's
    max_stall: int = 12


@dataclass
class GridSagConfig(GeometryConfig):
    """Configuration for a grid_sag geometry."""

    surface_type: ClassVar[str] = "grid_sag"
    descriptor = _GRID_SAG
    x_coordinates: list[float] = field(default_factory=list)
    y_coordinates: list[float] = field(default_factory=list)
    sag_values: list[list[float]] = field(default_factory=list)
    # GridSagGeometry has its own loop, without a round-off floor: a tighter
    # tolerance would run it to max_iter in float32, and adds no accuracy.
    tol: float = 1e-6
    max_iter: int = 100


@dataclass
class ParaxialConfig(GeometryConfig):
    """Configuration for a paraxial geometry."""

    surface_type: ClassVar[str] = "paraxial"
    descriptor = _PARAXIAL


@dataclass
class AbbeLensConfig(GeometryConfig):
    """Configuration for an Abbe lens geometry."""

    surface_type: ClassVar[str] = "abbe_lens"
    descriptor = _ABBE_LENS
