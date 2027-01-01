# ruff: noqa: B027
"""Base Geometry

The base geometry class for all geometries.
Geometries are used to define the shape of optical elements.

Kramer Harrison, 2024
"""

from __future__ import annotations

import inspect
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from optiland.rays import RealRays


class BaseGeometry(ABC):
    """Base geometry for all geometries.

    Args:
        cs (CoordinateSystem): The coordinate system of the geometry.

    """

    _registry = {}

    def __init__(self, coordinate_system):
        self.cs = coordinate_system

    def __init_subclass__(cls, **kwargs):
        """Automatically register subclasses."""
        super().__init_subclass__(**kwargs)
        BaseGeometry._registry[cls.__name__] = cls

    def __str__(self):
        return f"{self.__class__.__name__}"  # pragma: no cover

    @abstractmethod
    def sag(self, x=0, y=0):
        """Calculate the surface sag of the geometry.

        Args:
            x (float or be.ndarray, optional): The x-coordinate(s). Defaults to 0.
            y (float or be.ndarray, optional): The y-coordinate(s). Defaults to 0.

        Returns:
            float or be.ndarray: The surface sag of the geometry at the given
            coordinates.

        """
        # pragma: no cover

    @abstractmethod
    def distance(self, rays):
        """Find the propagation distance to the geometry.

        Implementations may additionally accept an optional ``aperture``
        keyword argument (the surface's physical aperture). When the
        signature accepts it, the tracer passes the aperture so the geometry
        can prefer intersections on the used region of the surface -- this
        matters for surfaces where several intersections are geometrically
        valid, e.g. off-axis conic mirrors. Implementations with the plain
        ``distance(rays)`` signature are fully supported and simply never
        receive the aperture.

        Args:
            rays (RealRays): The rays for which to calculate the distance to
                the geometry.

        Returns:
            be.ndarray: An array of propagation distances from each ray's
            current position to the geometry surface along the ray's direction.

        """
        # pragma: no cover

    @abstractmethod
    def scale(self, scale_factor: float):
        """Scale the geometry parameters.

        Args:
            scale_factor (float): The factor by which to scale the geometry.
        """
        # pragma: no cover

    @abstractmethod
    def surface_normal(self, rays):
        """Find the surface normal of the geometry at the given ray positions.

        Args:
            rays (RealRays): The rays, positioned at the surface, for which to
                calculate the surface normal.

        Returns:
            tuple[be.ndarray, be.ndarray, be.ndarray]: A tuple containing three
            arrays (nx, ny, nz) representing the x, y, and z components of the
            surface normals at each ray's intersection point.

        """
        # pragma: no cover

    @abstractmethod
    def flip(self):
        """Flip the geometry.

        This method should modify the geometry parameters such that the
        surface is mirrored in z, as happens when the surface order of a
        system is reversed: afterwards ``sag(x, y)`` returns the negative of
        its previous value. The radius of curvature and every aspheric or
        polynomial sag term should change sign. Conic constants and
        normalization radii should not change. The coordinate system of the
        geometry should not be modified.
        """
        pass  # pragma: no cover

    def set_radius(self, value: float) -> None:
        """Set the radius of curvature.

        Args:
            value (float): The new radius of curvature.

        Raises:
            AttributeError: If the geometry type does not support setting a radius.
        """
        raise AttributeError(
            f"Geometry type '{self.__class__.__name__}' does not support set_radius()."
        )

    def set_conic(self, value: float) -> None:
        """Set the conic constant.

        A geometry that traces with another attribute than ``k`` overrides this.

        Args:
            value: The new conic constant.
        """
        self.k = value

    def update_normalization(self, semi_aperture: float) -> None:
        """Update the normalization attributes of the geometry based on
        its defined normalization_mode ('auto' or 'manual').
        Base geometry generally does not maintain a normalization radius.

        Args:
            semi_aperture (float): The current semi-aperture of the surface.
        """
        pass  # pragma: no cover

    def localize(self, rays):
        """Convert rays from the global coordinate system to the local
        coordinate system.

        Args:
            rays (RealRays): The rays to convert.

        """
        self.cs.localize(rays)

    def globalize(self, rays):
        """Convert rays from the local coordinate system to the global
        coordinate system.

        Args:
            rays (RealRays): The rays to convert.

        """
        self.cs.globalize(rays)

    def to_dict(self):
        """Convert the geometry to a dictionary.

        Returns:
            dict: The dictionary representation of the geometry.

        """
        return {"type": self.__class__.__name__, "cs": self.cs.to_dict()}

    @classmethod
    def from_dict(cls, data):
        """Create a geometry from a dictionary.

        Args:
            data (dict): A dictionary containing the geometry data, including
                its 'type' and coordinate system 'cs'.

        Returns:
            BaseGeometry: An instance of a specific geometry subclass created
            from the dictionary data.

        """
        geometry_type = data.get("type")
        if geometry_type not in cls._registry:
            raise ValueError(f"Unknown geometry type: {geometry_type}")

        geometry_class = cls._registry[geometry_type]
        # An inherited copy of this method would call itself without end
        if geometry_class.from_dict.__func__ is BaseGeometry.from_dict.__func__:
            raise NotImplementedError(
                f"Geometry '{geometry_type}' cannot be loaded: the class needs its "
                "own from_dict method."
            )

        # Delegate to the correct subclass's from_dict
        return geometry_class.from_dict(data)


def _aperture_aware_distance(surface, rays: RealRays):
    """Intersection distance from a surface's geometry, aperture-aware when
    the geometry supports it.

    Geometries whose ``distance`` accepts an ``aperture`` keyword receive the
    surface's physical aperture so they can prefer intersections on the used
    region of the surface (see
    :func:`optiland.geometries.standard._conic_intersection_distance`).
    Custom geometries with the plain ``distance(rays)`` signature keep
    working unchanged. The capability check is cached on ``surface``, keyed
    to the geometry object so a swapped geometry is re-inspected.

    A module-level function rather than a ``Surface`` method so that every
    surface-like object works without forwarding: ``SurfaceView`` dispatches
    the tracing kernels through ``type(base_surface)`` bound to itself, and
    this helper only needs ``surface.geometry`` / ``surface.aperture``, which
    views resolve through their passthrough properties.

    Args:
        surface: A surface-like object exposing ``geometry`` and ``aperture``.
        rays (RealRays): The rays, localized to the surface.

    Returns:
        be.ndarray: Propagation distance per ray.

    """
    geometry = surface.geometry
    cached = getattr(surface, "_distance_capability", None)
    if cached is None or cached[0] is not geometry:
        parameters = inspect.signature(geometry.distance).parameters
        accepts_aperture = "aperture" in parameters or any(
            p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()
        )
        cached = (geometry, accepts_aperture)
        surface._distance_capability = cached
    if cached[1]:
        return geometry.distance(rays, aperture=surface.aperture)
    return geometry.distance(rays)
