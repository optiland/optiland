"""Scatter Module

The scatter module is used to model the scattering of rays based on a
Bidirectional Scattering Distribution Function (BSDF). The BSDF defines the
probability distribution of the scattered ray direction based on the outgoing
(specular or refracted) ray direction and the surface normal. Scattered rays
stay on the side of the surface that the outgoing ray is on.

Kramer Harrison, 2024
"""

from __future__ import annotations

from abc import ABC
from typing import TYPE_CHECKING

import numpy as np
from numba import njit, prange

if TYPE_CHECKING:
    from optiland.rays import RealRays


@njit(fastmath=True, cache=True)
def get_point_lambertian():  # pragma: no cover
    """Generates a random point on the 2D unit disk.

    Returns:
        tuple: A tuple containing the x, y coordinates of the generated point.

    """
    r = np.random.rand()
    theta = np.random.uniform(0, 2 * np.pi)
    x = np.sqrt(r) * np.cos(theta)
    y = np.sqrt(r) * np.sin(theta)
    return x, y


@njit(fastmath=True, cache=True)
def get_point_gaussian(sigma):  # pragma: no cover
    """Generates a random point from a 2D Gaussian distribution using the
    Box-Muller transform.

    Returns:
        tuple: A tuple containing the x, y coordinates of the generated point.

    """
    u1, u2 = np.random.uniform(0, 1, 2)
    r = np.sqrt(-2 * np.log(u1))
    theta = 2 * np.pi * u2
    z0 = r * np.cos(theta)
    z1 = r * np.sin(theta)
    x = sigma * z0
    y = sigma * z1
    return x, y


def func_wrapper(func, *args):  # pragma: no cover
    """Wrap a numba-jitted function with its args pre-bound and no arguments."""

    @njit(fastmath=True, cache=True)
    def wrapper():
        return func(*args)

    return wrapper


# No fastmath on the two kernels below: it lets the compiler assume there is no
# NaN, but rays that were clipped or failed must stay NaN and must not hang.
@njit(cache=True)
def scatter(L, M, N, nx, ny, nz, get_point):  # pragma: no cover
    """Generate a scattered vector in the global coordinate system.

    The result is on the side of the surface that (L, M, N) points to, so the
    sign of the normal does not matter.

    Args:
        L (float): x-component of the outgoing (specular or refracted) ray,
            on which the scatter is centred.
        M (float): y-component of the outgoing ray.
        N (float): z-component of the outgoing ray.
        nx (float): x-component of the normal vectors.
        ny (float): y-component of the normal vectors.
        nz (float): z-component of the normal vectors.
        get_point (function): Function that generates a point on the unit disk.

    Returns:
        s (numpy.ndarray): Scattered vector in the global coordinate system.

    """
    n = np.array((nx, ny, nz))
    r = np.array((L, M, N))

    # The surface normal may point against the outgoing ray
    if np.dot(r, n) < 0:
        n = -n

    # Reference vector for the cross product, chosen so it is not parallel to n
    arbitrary_vector = np.array((1, 0, 0)) if abs(nx) < 0.999 else np.array((0, 1, 0))

    # First basis vector for the local coordinate system
    a = np.cross(n, arbitrary_vector)
    a /= np.linalg.norm(a)

    # Second basis vector for the local coordinate system
    b = np.cross(n, a)

    while True:
        # Generate point on unit disk
        x, y = get_point()

        # Generate scattered vectors in local coordinate system
        s_loc_x = np.dot(r, a) + x
        s_loc_y = np.dot(r, b) + y
        radicand = 1 - s_loc_x**2 - s_loc_y**2

        # Reject points outside the unit disk. A NaN input fails this test, so it
        # leaves the loop and returns NaN.
        if radicand < 0:
            continue
        s_loc_z = np.sqrt(radicand)

        # Transform scattered vectors to global coordinate system
        s = s_loc_x * a + s_loc_y * b + s_loc_z * n

        return s


@njit(parallel=True, cache=True)
def scatter_parallel(L, M, N, nx, ny, nz, get_point):  # pragma: no cover
    """Perform scatter operation in parallel.

    Args:
        L (numpy.ndarray): Array of L values.
        M (numpy.ndarray): Array of M values.
        N (numpy.ndarray): Array of N values.
        nx (numpy.ndarray): Array of nx values.
        ny (numpy.ndarray): Array of ny values.
        nz (numpy.ndarray): Array of nz values.
        get_point (function): Function to get point.

    Returns:
        numpy.ndarray: Array of scattered vectors.

    """
    size = len(L)
    v = np.empty((size, 3), dtype=np.float64)
    for i in prange(size):
        v[i] = scatter(L[i], M[i], N[i], nx[i], ny[i], nz[i], get_point)
    return v


class BaseBSDF(ABC):  # noqa: B024
    """Abstract base class for Bidirectional Scattering Distribution Function
    (BSDF).

    Attributes:
        scattering_function: The scattering function associated with the BSDF.

    Methods:
        scatter(rays: RealRays, nx: be.ndarray, ny: be.ndarray, nz: be.ndarray):
            Scatters rays according to the BSDF.

    """

    _registry = {}

    def __init_subclass__(cls, **kwargs):
        """Automatically register subclasses."""
        super().__init_subclass__(**kwargs)
        BaseBSDF._registry[cls.__name__] = cls

    def scatter(self, rays: RealRays, nx: np.ndarray, ny: np.ndarray, nz: np.ndarray):
        """Scatter rays according to the BSDF.

        The ray directions passed in are the outgoing (specular or refracted)
        ones; the scattered rays stay on the same side of the surface.

        Args:
            rays (RealRays): The rays to be scattered.
            nx (np.ndarray): The x-component of the surface normal vector.
            ny (np.ndarray): The y-component of the surface normal vector.
            nz (np.ndarray): The z-component of the surface normal vector.

        Returns:
            RealRays: The updated rays after scattering is applied.

        """
        if np.isscalar(nx):
            nx = np.full_like(rays.L, nx)
        if np.isscalar(ny):
            ny = np.full_like(
                rays.M, ny
            )  # Corrected rays.L to rays.M for consistency if ny corresponds to M
        if np.isscalar(nz):
            nz = np.full_like(
                rays.N, nz
            )  # Corrected rays.L to rays.N for consistency if nz corresponds to N

        L, M, N = self._scatter_center(rays, nx, ny, nz)
        scattered_vec = scatter_parallel(
            L,
            M,
            N,
            nx,
            ny,
            nz,
            self.scattering_function,
        )
        rays.L = scattered_vec[:, 0]
        rays.M = scattered_vec[:, 1]
        rays.N = scattered_vec[:, 2]
        return rays

    def _scatter_center(
        self, rays: RealRays, nx: np.ndarray, ny: np.ndarray, nz: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Get the direction the scatter is centred on.

        Args:
            rays: The outgoing (specular or refracted) rays.
            nx: The x-component of the surface normal vector.
            ny: The y-component of the surface normal vector.
            nz: The z-component of the surface normal vector.

        Returns:
            The direction cosines (L, M, N), by default those of the rays.

        """
        return rays.L, rays.M, rays.N

    def to_dict(self):
        """Convert the BSDF to a dictionary.

        Returns:
            dict: A dictionary representation of the BSDF.

        """
        return {"type": self.__class__.__name__}

    @classmethod
    def from_dict(cls, data):
        """Create a BSDF object from a dictionary."""
        bsdf_type = data["type"]
        return cls._registry[bsdf_type].from_dict(data)


class LambertianBSDF(BaseBSDF):
    """Lambertian Bidirectional Scattering Distribution Function (BSDF) class.

    This class represents a Lambertian BSDF, which is generally used to model
    diffuse scattering. The outgoing directions are cosine weighted about the
    surface normal, whatever the incoming direction, on the side of the surface
    that the specular or refracted ray is on.
    """

    def __init__(self):
        self.scattering_function = get_point_lambertian

    def _scatter_center(
        self, rays: RealRays, nx: np.ndarray, ny: np.ndarray, nz: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Get the direction the scatter is centred on: the surface normal.

        Args:
            rays: The outgoing (specular or refracted) rays.
            nx: The x-component of the surface normal vector.
            ny: The y-component of the surface normal vector.
            nz: The z-component of the surface normal vector.

        Returns:
            The normal, turned to the side of the outgoing rays.

        """
        # np.sign keeps failed (NaN) rays NaN
        side = np.sign(rays.L * nx + rays.M * ny + rays.N * nz)
        return side * nx, side * ny, side * nz

    def to_dict(self):
        """Convert the BSDF to a dictionary.

        Returns:
            dict: A dictionary representation of the BSDF.

        """
        return {
            "type": "LambertianBSDF",
        }

    @classmethod
    def from_dict(cls, data):
        """Create a LambertianBSDF object from a dictionary."""
        return cls()


class GaussianBSDF(BaseBSDF):
    """Gaussian Bidirectional Scattering Distribution Function (BSDF) class.

    This class represents a Gaussian BSDF, which models scattering based on a
    2D Gaussian distribution.
    """

    def __init__(self, sigma):
        self.sigma = sigma
        self.scattering_function = func_wrapper(get_point_gaussian, sigma)

    def to_dict(self):
        """Convert the BSDF to a dictionary.

        Returns:
            dict: A dictionary representation of the BSDF.

        """
        return {
            "type": "GaussianBSDF",
            "sigma": self.sigma,
        }

    @classmethod
    def from_dict(cls, data):
        """Create a GaussianBSDF object from a dictionary."""
        return cls(data["sigma"])
