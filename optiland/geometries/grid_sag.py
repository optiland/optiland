"""Grid Sag Geometry

This module defines a geometry based on a grid of sag values, which are
interpolated to find the surface shape.

Kramer Harrison, 2025
"""

from __future__ import annotations

from typing import Any

import optiland.backend as be
from optiland.coordinate_system import CoordinateSystem
from optiland.geometries.base import BaseGeometry
from optiland.utils import machine_eps


class GridSagGeometry(BaseGeometry):
    """Represents a geometry defined by a grid of sag values.

    The sag of the surface at any (x, y) point is determined by bilinearly
    interpolating the surrounding points in the sag grid.

    Args:
        coordinate_system (CoordinateSystem): The coordinate system of the geometry.
        x_coordinates (list[float]): 1D list of x-coordinates for the grid.
        y_coordinates (list[float]): 1D list of y-coordinates for the grid.
        sag_values (ArrayLike): 2D array-like (list of lists, numpy array, or
            torch tensor) of sag values, with shape (len(y_coordinates),
            len(x_coordinates)).
        tol (float, optional): Tolerance for the iterative ray intersection solver.
            Defaults to 1e-6.
        max_iter (int, optional): Maximum number of iterations for the solver.
            Defaults to 100.
    """

    def __init__(
        self,
        coordinate_system: CoordinateSystem,
        x_coordinates: list[float],
        y_coordinates: list[float],
        sag_values: Any,
        tol: float = 1e-6,
        max_iter: int = 100,
    ):
        super().__init__(coordinate_system)
        self.x_grid = be.asarray(x_coordinates)
        self.y_grid = be.asarray(y_coordinates)
        self.sag_grid = be.asarray(sag_values)
        self.tol = tol
        self.max_iter = max_iter
        self.is_symmetric = False

        if self.sag_grid.shape != (len(self.y_grid), len(self.x_grid)):
            raise ValueError(
                f"Shape of sag_values {self.sag_grid.shape} must match "
                f"(len(y_coordinates), len(x_coordinates)) = "
                f"({len(self.y_grid)}, {len(self.x_grid)})."
            )

    def __str__(self) -> str:
        return "Grid Sag"

    @property
    def radius(self):
        """Estimated vertex radius of curvature from the sag grid.

        A polynomial in x and y of total degree up to 4 is fitted by least
        squares to the samples around the vertex ``(0, 0)``. The radius is the
        reciprocal of the mean of its two second derivatives at the vertex.
        The quartic terms absorb the conic and fourth-order aspheric part of
        the sag, so that they do not shift the radius, and the fit over many
        samples averages out measurement noise.

        The fit uses the samples with ``|x| <= hx`` and ``|y| <= hy``. Each
        half-width is a quarter of the distance from the vertex to the nearer
        grid edge along that axis, but at least large enough to hold the five
        samples nearest the vertex. A wider window averages out more noise,
        but lets sixth- and higher-order aspheric terms shift the quadratic
        terms of the fit. Along an axis with fewer than five samples
        in this window, the degree in that coordinate is lowered to the
        number of samples minus one, down to a quadratic for three samples.

        Returns:
            The estimated vertex radius. Infinity when the grid does not
            cover the vertex, has fewer than three samples along an axis, or
            has zero curvature at the vertex within round-off.
        """
        if (
            bool(self.x_grid[0] > 0)
            or bool(self.x_grid[-1] < 0)
            or bool(self.y_grid[0] > 0)
            or bool(self.y_grid[-1] < 0)
        ):
            return be.array(be.inf)

        in_x, hx = self._vertex_window(self.x_grid)
        in_y, hy = self._vertex_window(self.y_grid)
        order_x = min(4, int(be.sum(in_x)) - 1)
        order_y = min(4, int(be.sum(in_y)) - 1)
        if order_x < 2 or order_y < 2:
            return be.array(be.inf)

        # Fit in coordinates scaled to [-1, 1] to keep the matrix well
        # conditioned in single precision.
        sag = self.sag_grid[in_y][:, in_x]
        u = be.ones_like(sag) * (self.x_grid[in_x] / hx)[None, :]
        v = be.ones_like(sag) * (self.y_grid[in_y] / hy)[:, None]
        u, v, sag = be.ravel(u), be.ravel(v), be.ravel(sag)
        powers = [
            (i, j)
            for i in range(order_x + 1)
            for j in range(order_y + 1)
            if i + j <= max(order_x, order_y)
        ]
        design = be.stack([u**i * v**j for i, j in powers], axis=1)
        coefficients = be.lstsq(design, sag[:, None])[:, 0]

        # Second derivatives at the vertex are 2 * a20 and 2 * a02
        a20 = coefficients[powers.index((2, 0))] / hx**2
        a02 = coefficients[powers.index((0, 2))] / hy**2
        curvature = a20 + a02

        tol = 100.0 * machine_eps(sag) * be.max(be.abs(sag)) / (hx * hy)
        flat = be.abs(curvature) <= tol
        safe_curvature = be.where(flat, be.ones_like(curvature), curvature)
        return be.where(flat, be.full_like(curvature, be.inf), 1.0 / safe_curvature)

    @staticmethod
    def _vertex_window(coords):
        """Select the samples along one grid axis used to fit the vertex.

        Args:
            coords: The sorted grid coordinates along one axis.

        Returns:
            tuple: A mask of the samples in the window, and its half-width.
        """
        distance = be.abs(coords)
        nearest = be.sort(distance)[min(4, len(coords) - 1)]
        to_edge = be.maximum(be.minimum(-coords[0], coords[-1]), 0.0 * coords[0])
        half_width = be.maximum(0.25 * to_edge, nearest)
        # A tolerance keeps samples at exactly the half-width despite round-off
        in_window = distance <= half_width * (1 + 1e-9)
        return in_window, half_width

    def _interpolate(self, x, y):
        """Performs bilinear interpolation and calculates derivatives."""
        # Find indices for lower-left corner of the interpolation cell
        # be.searchsorted with side="right" returns the index after elements equal to
        # x/y, so we subtract 1 to get the lower bound index for interpolation.
        i = be.searchsorted(self.x_grid, x, side="right") - 1
        j = be.searchsorted(self.y_grid, y, side="right") - 1

        # Handle out-of-bounds cases
        nan_mask = (
            (x < self.x_grid[0])
            | (x > self.x_grid[-1])
            | (y < self.y_grid[0])
            | (y > self.y_grid[-1])
        )
        i = be.where(i < 0, 0, i)
        j = be.where(j < 0, 0, j)
        i = be.where(i >= len(self.x_grid) - 1, len(self.x_grid) - 2, i)
        j = be.where(j >= len(self.y_grid) - 1, len(self.y_grid) - 2, j)

        # Get corner coordinates and sag values
        x1, x2 = self.x_grid[i], self.x_grid[i + 1]
        y1, y2 = self.y_grid[j], self.y_grid[j + 1]
        z11, z12 = self.sag_grid[j, i], self.sag_grid[j, i + 1]
        z21, z22 = self.sag_grid[j + 1, i], self.sag_grid[j + 1, i + 1]

        # Calculate interpolation weights
        tx = (x - x1) / (x2 - x1)
        ty = (y - y1) / (y2 - y1)

        # Interpolate
        z_y1 = z11 * (1 - tx) + z12 * tx
        z_y2 = z21 * (1 - tx) + z22 * tx
        sag = z_y1 * (1 - ty) + z_y2 * ty

        # Calculate derivatives
        ds_dx = ((z12 - z11) * (1 - ty) + (z22 - z21) * ty) / (x2 - x1)
        ds_dy = ((z21 - z11) * (1 - tx) + (z22 - z12) * tx) / (y2 - y1)

        sag = be.where(nan_mask, be.nan, sag)
        return sag, ds_dx, ds_dy

    def sag(self, x=0, y=0):
        """Calculate the surface sag of the geometry."""
        sag_val, _, _ = self._interpolate(x, y)
        return sag_val

    def distance(self, rays):
        """Find the propagation distance to the geometry."""
        t = be.zeros_like(rays.x)  # Initial guess for distance
        unsettled = False
        for _ in range(self.max_iter):
            x_intersect = rays.x + t * rays.L
            y_intersect = rays.y + t * rays.M
            z_intersect = rays.z + t * rays.N

            sag_val, ds_dx, ds_dy = self._interpolate(x_intersect, y_intersect)

            # Function f(t) = sag(x(t), y(t)) - z(t)
            f = sag_val - z_intersect

            # Derivative f'(t) = (ds/dx * dx/dt + ds/dy * dy/dt) - dz/dt
            f_prime = ds_dx * rays.L + ds_dy * rays.M - rays.N

            # Newton-Raphson step
            dt = -f / f_prime
            t = t + dt

            largest_step = be.max(be.abs(dt))
            if not largest_step >= self.tol:  # converged, or NaN
                # NaN: a ray left the grid, where there is no sag to step on
                if be.isnan(largest_step):
                    t, unsettled = self._distance_off_grid(rays)
                break

        # Clip rays that miss the grid
        x_final = rays.x + t * rays.L
        y_final = rays.y + t * rays.M
        out_of_bounds = (
            (x_final < self.x_grid[0])
            | (x_final > self.x_grid[-1])
            | (y_final < self.y_grid[0])
            | (y_final > self.y_grid[-1])
        )
        return be.where(out_of_bounds | unsettled, be.nan, t)

    def _distance_off_grid(self, rays):
        """Solve for the distance when rays start or step outside the grid.

        Args:
            rays (RealRays): The rays to intersect with the grid.

        Returns:
            tuple: The distances, and a mask of the rays that needed the sag
            outside the grid and did not converge.
        """
        x_min, x_max = self.x_grid[0], self.x_grid[-1]
        y_min, y_max = self.y_grid[0], self.y_grid[-1]

        # Start at the ray origin if it is over the grid. If not, there is no
        # sag there, so start where the ray meets the local plane z = 0.
        strayed = ~(
            (rays.x >= x_min)
            & (rays.x <= x_max)
            & (rays.y >= y_min)
            & (rays.y <= y_max)
        )
        to_plane = strayed & (rays.N != 0)
        t = be.where(to_plane, -rays.z / be.where(to_plane, rays.N, 1.0), 0.0)
        dt = be.zeros_like(t)

        for _ in range(self.max_iter):
            x = rays.x + t * rays.L
            y = rays.y + t * rays.M

            # A step can leave the grid on its way to a hit inside it, so
            # continue the edge sag outwards, flat in the clipped direction.
            x_clip = be.clip(x, x_min, x_max)
            y_clip = be.clip(y, y_min, y_max)
            sag_val, ds_dx, ds_dy = self._interpolate(x_clip, y_clip)
            x_out = x_clip != x
            y_out = y_clip != y
            ds_dx = be.where(x_out, 0.0, ds_dx)
            ds_dy = be.where(y_out, 0.0, ds_dy)
            outside = x_out | y_out
            strayed = strayed | outside

            f = sag_val - (rays.z + t * rays.N)
            f_prime = ds_dx * rays.L + ds_dy * rays.M - rays.N

            # A flat step outside the grid cannot reach it. Stay there, so
            # that the ray is dropped later, and do not divide by zero.
            f_prime = be.where(outside & (f_prime == 0), be.inf, f_prime)

            dt = -f / f_prime
            t = t + dt

            # NaN compares False, so a lost ray does not hold up the others
            if not be.any(be.abs(dt) >= self.tol):
                break

        # A ray that was ever outside the grid must have converged, else its t
        # is arbitrary. Round-off can keep dt above tol in float32.
        settled = be.abs(dt) <= self.tol + 100 * machine_eps(t) * be.abs(t)
        return t, strayed & ~settled

    def surface_normal(self, rays):
        """Find the surface normal of the geometry at the given ray positions."""
        _, ds_dx, ds_dy = self._interpolate(rays.x, rays.y)

        # Normal vector is (-ds/dx, -ds/dy, 1), normalized
        nx, ny, nz = -ds_dx, -ds_dy, be.ones_like(rays.x)
        mag = be.sqrt(nx**2 + ny**2 + nz**2)
        return nx / mag, ny / mag, nz / mag

    def flip(self):
        """Flip the geometry by negating the sag values."""
        self.sag_grid = -self.sag_grid

    def scale(self, scale_factor: float):
        """Scale the geometry parameters.

        Args:
            scale_factor (float): The factor by which to scale the geometry.
        """
        self.x_grid = self.x_grid * scale_factor
        self.y_grid = self.y_grid * scale_factor
        self.sag_grid = self.sag_grid * scale_factor

    def to_dict(self):
        """Convert the geometry to a dictionary."""
        geometry_dict = super().to_dict()
        geometry_dict.update(
            {
                "x_coordinates": self.x_grid.tolist(),
                "y_coordinates": self.y_grid.tolist(),
                "sag_values": self.sag_grid.tolist(),
                "tol": self.tol,
                "max_iter": self.max_iter,
            }
        )
        return geometry_dict

    @classmethod
    def from_dict(cls, data):
        """Create a geometry from a dictionary."""
        cs = CoordinateSystem.from_dict(data["cs"])
        return cls(
            cs,
            data["x_coordinates"],
            data["y_coordinates"],
            data["sag_values"],
            data.get("tol", 1e-6),
            data.get("max_iter", 100),
        )
