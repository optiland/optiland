"""Ray Path Module

This module predicts how the optical path of traced rays changes when a surface
or a material deviates slightly from nominal, without tracing again. It holds
the first-order model behind the as-built merit.

By Fermat's principle the optical path of a ray does not change, to first
order, when its points on the surfaces move along the surfaces. So a small
displacement ``delta_k`` of surface ``k`` changes the path of the *nominal* ray
by

``dOPL = sum_k (n_{k-1} d_{k-1} - n_k d_k) . delta_k``

with ``d`` the unit direction and ``n`` the index before and after the surface.
A change of index changes the path by the length of the segment times the
change. The small change of the pupil coordinates of a ray (when the stop or a
surface in front of it moves) is neglected.

Kramer Harrison, 2026
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

import optiland.backend as be
from optiland.geometries.base import BaseGeometry
from optiland.geometries.plane import Plane
from optiland.optimization.failure import ConfigurationError
from optiland.optimization.variable.element import euler_matrix

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from optiland._types import BEArray
    from optiland.optic import Optic

    Vector = Sequence[BEArray | float]

# Allowed relative error of a slope when the base of a geometry is checked.
_SLOPE_TOL = 1e-2


class UnsupportedDeviationError(ConfigurationError):
    """The first-order model has no analytic form for a deviation."""


class RayPath:
    """The nominal rays on every surface, and what moves their optical path.

    The methods ``translate``, ``rotate``, ``add_sag``, ``change_curvature``,
    ``change_conic`` and ``change_index`` return the change of the optical path
    of each ray per unit of the deviation, in lens units. The optic is read at
    each call and never changed.

    Args:
        optic: The optic the rays were traced through.
        positions: Global ``x``, ``y`` and ``z`` of the rays, each of shape
            ``(surfaces, rays)``.
        directions: Direction cosines ``L``, ``M`` and ``N`` after each
            surface, of the same shape.
        index: Refractive index after each surface, of the same shape.
        check_geometry: Also verify that the radius and the conic constant of
            a surface act on its sag as assumed. Meant for one call before an
            optimization.
    """

    def __init__(
        self,
        optic: Optic,
        positions: Sequence[BEArray],
        directions: Sequence[BEArray],
        index: BEArray,
        check_geometry: bool = False,
    ) -> None:
        self.optic = optic
        self.positions = list(positions)
        self.directions = list(directions)
        self.index = index
        self._check_geometry = check_geometry
        self._last = index.shape[0] - 1
        momenta = [index * d for d in directions]
        # The object point only emits, and the path ends on the image surface.
        self._force = [
            be.concatenate([-p[:1], p[:-2] - p[1:-1], p[-2:-1]]) for p in momenta
        ]

    @property
    def last_surface(self) -> int:
        """The number of the image surface."""
        return self._last

    def image_shifts(self) -> tuple[BEArray, BEArray]:
        """Return the path changes of a shift of the image point.

        One for each local axis, x and y, of the image surface. They are the
        tilts of the wavefront.
        """
        x, y = (
            sum(
                u * d[-1]
                for u, d in zip(
                    self.axis(self._last, name), self.directions, strict=True
                )
            )
            for name in "xy"
        )
        return x, y

    def translate(self, first: int, last: int, direction: Vector) -> BEArray:
        """Move the surfaces ``first`` to ``last`` along a global direction.

        Args:
            first: The first surface that moves.
            last: The last surface that moves (inclusive).
            direction: The displacement per unit deviation, ``(x, y, z)``.

        Returns:
            The path change of each ray.
        """
        part = self._range(first, last)
        return sum(
            u * be.sum(f[part], axis=0)
            for u, f in zip(direction, self._force, strict=True)
        )

    def rotate(self, first: int, last: int, axis: Vector, pivot: Vector) -> BEArray:
        """Rotate the surfaces ``first`` to ``last`` about a global axis.

        Args:
            first: The first surface that moves.
            last: The last surface that moves (inclusive).
            axis: The unit vector of the rotation axis, ``(x, y, z)``.
            pivot: A point on the axis, ``(x, y, z)``.

        Returns:
            The path change of each ray per radian.
        """
        part = self._range(first, last)
        x, y, z = (p[part] - q for p, q in zip(self.positions, pivot, strict=True))
        fx, fy, fz = (f[part] for f in self._force)
        # force . (axis x r) = axis . (r x force)
        torque = (y * fz - z * fy, z * fx - x * fz, x * fy - y * fx)
        return sum(u * be.sum(t, axis=0) for u, t in zip(axis, torque, strict=True))

    def axis(self, surface: int, name: str, tilt_order: bool = False) -> list:
        """Return an axis of a surface in global coordinates.

        Args:
            surface: The surface number.
            name: ``"x"``, ``"y"`` or ``"z"``.
            tilt_order: Return the axis about which the tilt variable
                ``rx``, ``ry`` or ``rz`` turns the surface. The tilts are
                applied in the order x, y, z, so it differs from the local
                axis once a later tilt is not zero.

        Raises:
            UnsupportedDeviationError: If the surface is placed relative to
                another coordinate system.
        """
        cs = self._frame(surface)
        angles = [cs.rx, cs.ry, cs.rz]
        column = "xyz".index(name)
        if tilt_order:
            angles[: column + 1] = [be.array(0.0)] * (column + 1)
        return [row[column] for row in euler_matrix(*angles)]

    def vertex(self, surface: int) -> list:
        """Return the vertex of a surface in global coordinates."""
        cs = self._frame(surface)
        return [cs.x, cs.y, cs.z]

    def local_xy(self, surface: int) -> tuple[BEArray, BEArray]:
        """Return the ray points on a surface in its local frame."""
        vertex = self.vertex(surface)
        offset = [p[surface] - v for p, v in zip(self.positions, vertex, strict=True)]
        x, y = (
            sum(u * d for u, d in zip(self.axis(surface, name), offset, strict=True))
            for name in "xy"
        )
        return x, y

    def add_sag(self, surface: int, sag: BEArray) -> BEArray:
        """Add a sag error to a surface, given at the ray points."""
        axis = self.axis(surface, "z")
        return sag * sum(u * f[surface] for u, f in zip(axis, self._force, strict=True))

    def change_curvature(self, surface: int) -> BEArray:
        """Change the vertex curvature ``1 / radius`` of a surface.

        Raises:
            UnsupportedDeviationError: If the radius does not act as the
                radius of a base conic.
        """
        return self._change_conic_sag(surface, 0)

    def change_conic(self, surface: int) -> BEArray:
        """Change the conic constant of a surface.

        Raises:
            UnsupportedDeviationError: If the surface has no base conic.
        """
        return self._change_conic_sag(surface, 1)

    def change_index(self, surface: int, rate: Callable[[BEArray], BEArray]) -> BEArray:
        """Change the index of the material after a surface.

        Args:
            surface: The surface number.
            rate: Returns the change of index per unit deviation from the
                nominal index of each ray.

        Returns:
            The path change of each ray.
        """
        surface = surface % len(self.index)
        step = [p[surface + 1] - p[surface] for p in self.positions]
        length = be.sqrt(sum(s**2 for s in step))
        return length * rate(self.index[surface])

    def _range(self, first: int, last: int) -> slice:
        """The surfaces ``first`` to ``last``; negative numbers count back."""
        count = len(self.index)
        return slice(first % count, last % count + 1)

    def _frame(self, surface: int):
        cs = self.optic.surfaces[surface].geometry.cs
        if cs.reference_cs is not None:
            raise UnsupportedDeviationError(
                f"surface {surface} is placed relative to another coordinate system"
            )
        return cs

    def _change_conic_sag(self, surface: int, parameter: int) -> BEArray:
        geometry = self.optic.surfaces[surface].geometry
        x, y = self.local_xy(surface)
        if self._check_geometry:
            _check_base_conic(geometry, x, y, parameter)
        return self.add_sag(
            surface, conic_sag_slopes(*base_conic(geometry), x**2 + y**2)[parameter]
        )


def base_conic(geometry: BaseGeometry) -> tuple[BEArray, BEArray]:
    """Return the vertex curvature and the conic constant of a geometry."""
    return 1.0 / be.array(geometry.radius), be.array(getattr(geometry, "k", 0.0))


def conic_sag_slopes(c: BEArray, k: BEArray, r2: BEArray) -> tuple[BEArray, BEArray]:
    """Return the derivatives of a conic sag by curvature and conic constant.

    From the implicit form ``c (r^2 + (1 + k) z^2) = 2 z`` of the conic.

    Args:
        c: The vertex curvature.
        k: The conic constant.
        r2: The squared distance from the axis.

    Returns:
        ``(dz/dc, dz/dk)``.
    """
    root = be.sqrt(1 - (1 + k) * c**2 * r2)
    z = c * r2 / (1 + root)
    return (r2 + (1 + k) * z**2) / (2 * root), c * z**2 / (2 * root)


def _check_base_conic(
    geometry: BaseGeometry, x: BEArray, y: BEArray, parameter: int
) -> None:
    """Compare a slope of :func:`conic_sag_slopes` with the real sag.

    The radius of some geometries is not the radius of a base conic (a toroid,
    for example). A copy of the geometry is changed and its sag compared.

    Raises:
        UnsupportedDeviationError: If the slopes differ.
    """
    if parameter == 0 and isinstance(geometry, Plane):
        return  # a deviation replaces the plane by a sphere
    height = np.sqrt(be.to_numpy(x) ** 2 + be.to_numpy(y) ** 2)
    if not np.any(np.isfinite(height) & (height > 0)):
        return  # no ray to check, and none that sees the deviation
    at = 0.35 * float(np.nanmax(height))
    points = be.array([at, 0.0, at]), be.array([0.0, at, at])
    c, k = (float(np.ravel(be.to_numpy(v))[0]) for v in base_conic(geometry))
    step = (0.02 / at, 0.02)[parameter]

    def sag(sign: int) -> np.ndarray:
        copy = BaseGeometry.from_dict(geometry.to_dict())
        if parameter == 0:
            copy.set_radius(1.0 / (c + sign * step))
        else:
            copy.k = k + sign * step
        return be.to_numpy(copy.sag(*points))

    expected = be.to_numpy(
        conic_sag_slopes(be.array(c), be.array(k), points[0] ** 2 + points[1] ** 2)[
            parameter
        ]
    )
    try:
        slope = (sag(1) - sag(-1)) / (2 * step)
        same = np.allclose(slope, expected, rtol=_SLOPE_TOL, atol=1e-6 * at)
    except (AttributeError, KeyError, NotImplementedError, TypeError, ValueError):
        same = False
    if not same:
        name = ("radius", "conic constant")[parameter]
        raise UnsupportedDeviationError(
            f"the {name} of a {type(geometry).__name__} does not act as that of a "
            "base conic"
        )
