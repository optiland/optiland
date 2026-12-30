"""Standard Grating Geometry

The Standard grating geometry represents a surface defined by a sphere or conic in two
dimensions. The surface is defined as:

z = r^2 / (R * (1 + sqrt(1 - (1 + k) * r^2 / R^2)))

where
- r^2 = x^2 + y^2
- R is the radius of curvature
- k is the conic constant

Kramer Harrison, 2024  Matteo Taccola 2025
"""

from __future__ import annotations

import optiland.backend as be
from optiland.coordinate_system import CoordinateSystem
from optiland.geometries.base import BaseGeometry
from optiland.geometries.standard import (
    _conic_intersection_distance,
    _is_radius_infinite,
)


class StandardGratingGeometry(BaseGeometry):
    """Represents a standard geometry with a given coordinate system, radius, and
    conic.

    Args:
        coordinate_system (CoordinateSystem): The coordinate system of the geometry.
        radius (float): The radius of curvature of the geometry.
        grating_order (int): The grating diffraction order
        grating_period (float): The grating period (units micrometers)
        groove_orientation_angle (float): The groove orientation angle (units radians)
        conic (float, optional): The conic constant of the geometry. Defaults to 0.0.

    Methods:
        sag(x=0, y=0): Calculates the surface sag of the geometry at the given
            coordinates.
        distance(rays): Finds the propagation distance to the geometry for the
            given rays.
        surface_normal(rays): Calculates the surface normal of the geometry at
            the given ray positions.
        grating_vector(rays): Compute the grating vector at the given ray positions.


    """

    def __init__(
        self,
        coordinate_system,
        radius,
        grating_order,
        grating_period,
        groove_orientation_angle,
        conic=0.0,
    ):
        super().__init__(coordinate_system)
        self.radius = be.array(radius)
        self.k = be.array(conic)
        self.grating_order = be.array(grating_order)
        self.grating_period = be.array(grating_period)
        self.groove_orientation_angle = be.array(groove_orientation_angle)
        self.is_symmetric = True

    def __str__(self):
        return "StandardGrating"

    def set_radius(self, value: float) -> None:
        """Set the radius of curvature.

        Args:
            value (float): The new radius of curvature.
        """
        self.radius = be.array(value)

    def flip(self):
        """Flip the geometry.

        Changes the sign of the radius of curvature.
        The conic constant remains unchanged.
        """
        self.radius = -self.radius

    def scale(self, scale_factor: float):
        """Scale the geometry parameters.

        This is the bare geometric scaling that thermal expansion needs, so the
        grating period stretches too. ``OpticUpdater.scale_system`` restores the
        period afterwards, to keep the diffraction angles.

        Args:
            scale_factor (float): The factor by which to scale the geometry.
        """
        self.radius = self.radius * scale_factor
        self.grating_period = self.grating_period * scale_factor

    def sag(self, x=0, y=0):
        """Calculate the surface sag of the geometry at the given coordinates.

        Args:
            x (float or be.ndarray, optional): The x-coordinate(s). Defaults to 0.
            y (float or be.ndarray, optional): The y-coordinate(s). Defaults to 0.

        Returns:
            be.ndarray or float: The sag value(s) at the given coordinates.

        """
        r2 = x**2 + y**2
        if _is_radius_infinite(self.radius):
            # A flat surface has no sag. An expression with R = inf puts inf in
            # the autograd graph and gives NaN gradients (inf * 0). The zero
            # keeps the type and the shape of the conic expression, and r2 in
            # the graph.
            return be.zeros_like(self.radius) * r2
        return r2 / (
            self.radius * (1 + be.sqrt(1 - (1 + self.k) * r2 / self.radius**2))
        )

    def _tangent(self, x=0, y=0, alfa=0):
        """Compute the unit vector that is lying on the tangent plane in (x,y,z) and
        tangent to the grating line

        Args:
            x (float or be.ndarray, optional): The x-coordinate(s). Defaults to 0.
            y (float or be.ndarray, optional): The y-coordinate(s). Defaults to 0.
            alfa (float): The groove orientation angle in radians. Defaults to 0.

        Returns:
            tuple[be.ndarray, be.ndarray, be.ndarray]: The x, y, and z
            components of the tangent vector.
        """
        if _is_radius_infinite(self.radius):
            # A flat surface: the expression below is inf / inf. The tangent of the
            # plane is (1, tan(alfa), 0), normalized (see ``sag``).
            dzdx = be.zeros_like(self.radius) * (x + y * be.tan(alfa))
            tx = be.ones_like(dzdx)
            ty = be.ones_like(dzdx) * be.tan(alfa)
            norm_t = be.sqrt(tx**2 + ty**2 + dzdx**2)
            return tx / norm_t, ty / norm_t, dzdx / norm_t
        dzdx = (
            (x + y * be.tan(alfa))
            * (
                2
                * self.radius**2
                * be.sqrt(
                    (self.radius**2 - (self.k + 1) * (x**2 + y**2)) / self.radius**2
                )
                * (
                    be.sqrt(
                        (self.radius**2 - (self.k + 1) * (x**2 + y**2)) / self.radius**2
                    )
                    + 1
                )
                + (self.k + 1) * (x**2 + y**2)
            )
            / (
                self.radius**3
                * be.sqrt(
                    (self.radius**2 - (self.k + 1) * (x**2 + y**2)) / self.radius**2
                )
                * (
                    be.sqrt(
                        (self.radius**2 - (self.k + 1) * (x**2 + y**2)) / self.radius**2
                    )
                    + 1
                )
                ** 2
            )
        )

        tx = be.ones_like(dzdx)
        ty = be.ones_like(dzdx) * be.tan(alfa)
        tz = dzdx

        # Normalize t
        norm_t = be.sqrt(tx**2 + ty**2 + tz**2)
        tx = tx / norm_t
        ty = ty / norm_t
        tz = tz / norm_t
        return tx, ty, tz

    def distance(self, rays, aperture=None):
        """Find the propagation distance to the geometry for the given rays.

        Args:
            rays (RealRays): The rays for which to calculate the distance.
            aperture (BaseAperture, optional): The physical aperture of the
                surface this geometry belongs to. When given, intersections
                landing inside the aperture are preferred over intersections
                the aperture would clip (see
                :meth:`optiland.geometries.standard.StandardGeometry.distance`).

        Returns:
            be.ndarray: An array of distances from each ray's current position
            to its intersection point with the geometry.

        """
        return _conic_intersection_distance(rays, self.radius, self.k, aperture)

    def surface_normal(self, rays):
        """Calculate the surface normal of the geometry at the given points.

        Args:
            rays (RealRays): The rays, positioned at the surface, for which to
                calculate the surface normals.

        Returns:
            tuple[be.ndarray, be.ndarray, be.ndarray]: The x, y, and z
            components of the surface normal vectors.

        """
        if _is_radius_infinite(self.radius):
            # A flat surface has zero slopes (see ``sag``).
            zero = be.zeros_like(self.radius)
            dfdx = zero * rays.x
            dfdy = zero * rays.y
        else:
            r2 = rays.x**2 + rays.y**2

            denom = self.radius * be.sqrt(1 - (1 + self.k) * r2 / self.radius**2)
            dfdx = rays.x / denom
            dfdy = rays.y / denom
        dfdz = -1

        mag = be.sqrt(dfdx**2 + dfdy**2 + dfdz**2)

        nx = dfdx / mag
        ny = dfdy / mag
        nz = dfdz / mag

        return nx, ny, nz

    def grating_vector(self, rays):
        """Calculate the grating normal vector of the geometry at the given points.

        Args:
            rays (RealRays): The rays, positioned at the surface, for which to
                calculate the surface normals.

        Returns:
            tuple[be.ndarray, be.ndarray, be.ndarray]: The x, y, and z
            components of the grating vector.

        """
        nx, ny, nz = self.surface_normal(rays)
        tx, ty, tz = self._tangent(rays.x, rays.y, self.groove_orientation_angle)
        fx = ny * tz - nz * ty
        fy = -nx * tz + nz * tx
        fz = nx * ty - ny * tx

        mag = be.sqrt(fx**2 + fy**2 + fz**2)
        fx = fx / mag
        fy = fy / mag
        fz = fz / mag

        return -fx, -fy, -fz

    def vertex_grating_component_y(self):
        """Calculate the y component of the grating vector at the vertex.

        This is the closed form of ``grating_vector`` at x = y = 0, where the
        groove direction is (1, tan(a), 0) normalized. The component is thus
        never negative.

        Returns:
            be.ndarray or float: The y component.

        """
        return be.abs(be.cos(self.groove_orientation_angle))

    def to_dict(self):
        """Convert the geometry to a dictionary.

        Returns:
            dict: The dictionary representation of the geometry.

        """
        geometry_dict = super().to_dict()
        geometry_dict.update(
            {
                "radius": float(self.radius),
                "conic": float(self.k),
                "order": float(self.grating_order),
                "period": float(self.grating_period),
                "angle": float(self.groove_orientation_angle),
            }
        )
        return geometry_dict

    @classmethod
    def from_dict(cls, data):
        """Create a geometry from a dictionary.

        Args:
            data (dict): The dictionary representation of the geometry.

        Returns:
            StandardGratingGeometry: An instance of StandardGratingGeometry.

        """
        required_keys = {"cs", "radius", "order", "period", "angle"}
        if not required_keys.issubset(data):
            missing = required_keys - data.keys()
            raise ValueError(f"Missing required keys: {missing}")

        cs = CoordinateSystem.from_dict(data["cs"])

        return cls(
            cs,
            data["radius"],
            data["order"],
            data["period"],
            data["angle"],
            data.get("conic", 0.0),
        )
