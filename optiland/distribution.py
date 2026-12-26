"""Distribution Module

This module provides various classes representing 2D pupil distributions.

Kramer Harrison, 2024
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np

import optiland.backend as be
from optiland._suggest import options_hint

if TYPE_CHECKING:
    from collections.abc import Callable

    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from optiland._types import BEArray, DistributionType


class BaseDistribution(ABC):
    """Base class for distributions.

    This class provides a base implementation for generating points and
        visualizing the distribution.

    Attributes:
        x: The x-coordinates of the generated points.
        y: The y-coordinates of the generated points.

    """

    def __init__(self):
        self.x: BEArray = be.empty(0)
        self.y: BEArray = be.empty(0)

    @abstractmethod
    def generate_points(self, num_points: int):
        """Generate points based on the distribution.

        Args:
            num_points (int): The number of points to generate.

        """
        # pragma: no cover

    def view(self) -> tuple[Figure, Axes]:
        """Visualize the distribution.

        This method plots the distribution points and a unit circle for
        reference.
        Returns:
            A tuple containing the figure and axes of the plot.
        """
        fig, ax = plt.subplots()
        ax.plot(be.to_numpy(self.x), be.to_numpy(self.y), "k*")
        t = np.linspace(0, 2 * be.pi, 256)
        x, y = np.cos(t), np.sin(t)
        ax.plot(x, y, "r")
        ax.set_xlabel("Normalized Pupil Coordinate X")
        ax.set_ylabel("Normalized Pupil Coordinate Y")
        ax.axis("equal")
        return fig, ax


class LineXDistribution(BaseDistribution):
    """A class representing a line distribution along the x-axis.

    Generates `num_points` along the x-axis.

    Attributes:
        positive_only (bool): Flag indicating whether the distribution should
            be limited to positive values only.
        x: The x-coordinates of the generated points.
        y: The y-coordinates of the generated points.

    """

    def __init__(self, positive_only: bool = False):
        self.positive_only = positive_only

    def generate_points(self, num_points: int):
        """Generates points along the x-axis based on the specified parameters.

        Args:
            num_points (int): The number of points to generate.

        """
        if self.positive_only:
            self.x = be.linspace(0, 1, num_points)
        else:
            self.x = be.linspace(-1, 1, num_points)
        self.y = be.zeros([num_points])


class LineYDistribution(BaseDistribution):
    """A class representing a line distribution along the y-axis.

    Generates `num_points` along the y-axis.

    Attributes:
        positive_only: Flag indicating whether the distribution should
            be positive-only.
        x: The x-coordinates of the generated points.
        y: The y-coordinates of the generated points.

    """

    def __init__(self, positive_only: bool = False):
        self.positive_only = positive_only

    def generate_points(self, num_points: int):
        """Generates points along the line distribution.

        Args:
            num_points (int): The number of points to generate.

        """
        self.x = be.zeros([num_points])
        if self.positive_only:
            self.y = be.linspace(0, 1, num_points)
        else:
            self.y = be.linspace(-1, 1, num_points)


class RandomDistribution(BaseDistribution):
    """A class representing a random distribution.

    Generates `num_points` random points within the unit disk.

    Attributes:
        rng (be.Generator): The random number generator from the backend.
        x: The x-coordinates of the generated points.
        y: The y-coordinates of the generated points.

    """

    def __init__(self, seed=None):
        self.rng = be.default_rng(seed)

    def generate_points(self, num_points: int):
        """Generates random points.

        Args:
            num_points (int): The number of points to generate.

        """
        r = be.random_uniform(size=num_points, generator=self.rng)
        theta = be.random_uniform(0, 2 * be.pi, size=num_points, generator=self.rng)

        self.x = be.sqrt(r) * be.cos(theta)
        self.y = be.sqrt(r) * be.sin(theta)


class UniformDistribution(BaseDistribution):
    """Represents a uniform distribution of points within a square, which is
        masked to the unit disk.

    Generates points on a square grid of `num_points` x `num_points` and then
    masks them to the unit disk. The resulting number of points is
    approximately `num_points^2 * pi / 4`.

    Attributes:
        x: The x-coordinates of the generated points.
        y: The y-coordinates of the generated points.

    """

    def generate_points(self, num_points: int):
        """Generates a grid of points within the unit disk.

        Args:
            num_points (int): The number of points along each axis to generate.

        """
        x = be.linspace(-1, 1, num_points)
        x, y = be.meshgrid(x, x)
        r2 = x**2 + y**2
        self.x = x[r2 <= 1]
        self.y = y[r2 <= 1]


class HexagonalDistribution(BaseDistribution):
    """A class representing a hexagonal distribution.

    Generates points in a hexagonal pattern. The total number of points is
    `1 + 3 * num_rings * (num_rings + 1)`, including the center point.

    Attributes:
        x: Array of x-coordinates of the generated points.
        y: Array of y-coordinates of the generated points.
        weights: Array of quadrature weights over the unit disk, normalized to
            1.0. A mean with equal weights counts the outer ring about twice,
            because half of the area that it stands for is outside the pupil.

    """

    def __init__(self) -> None:
        super().__init__()
        self.weights: BEArray = be.empty(0)

    def generate_points(self, num_rings: int = 6) -> None:
        """Generate points in a hexagonal distribution.

        Args:
            num_rings: Number of rings in the hexagonal distribution.
                Defaults to 6.

        """
        # The center point, then the points of each ring.
        x_rings: list[BEArray] = [be.zeros([1])]
        y_rings: list[BEArray] = [be.zeros([1])]
        center_weight, *ring_weights = self._ring_weights(num_rings)
        weights: list[BEArray] = [be.full((1,), center_weight)]
        r = be.linspace(0, 1, num_rings + 1)

        for i in range(num_rings):
            num_theta = 6 * (i + 1)
            theta = be.linspace(0, 2 * be.pi, num_theta + 1)[:-1]
            x_rings.append(r[i + 1] * be.cos(theta))
            y_rings.append(r[i + 1] * be.sin(theta))
            weights.append(be.full((num_theta,), ring_weights[i] / num_theta))

        # Join the rings once. Joining them one by one copies all earlier
        # points again for each ring, so the number of copies grows with
        # num_rings**3 instead of num_rings**2.
        self.x = be.concatenate(x_rings)
        self.y = be.concatenate(y_rings)
        self.weights = be.concatenate(weights)

    @staticmethod
    def _ring_weights(num_rings: int) -> list[float]:
        """Return the weight of the center point and of each ring; the sum is 1.

        The integral over the disk is the integral of the ring means times
        ``r dr``. The trapezoid rule computes it, with the third-order Gregory
        correction at the pupil edge, where the integrand does not vanish.
        """
        if num_rings < 3:
            # Too few rings for the correction. Each ring gets the area that is
            # closest to it.
            edges = [(i + 0.5) / num_rings for i in range(num_rings)] + [1.0]
            areas = [edge**2 for edge in edges]
            return [areas[0]] + [b - a for a, b in zip(areas, areas[1:], strict=False)]
        factors = [1.0] * (num_rings - 3) + [23 / 24, 7 / 6, 3 / 8]
        rings = [factor * i for i, factor in enumerate(factors, start=1)]
        total = sum(rings)
        return [0.0] + [ring / total for ring in rings]


class CrossDistribution(BaseDistribution):
    """A class representing a cross-shaped distribution.

    This distribution generates points in the shape of a cross, with the
    x-axis and y-axis as the arms of the cross.
    If `num_points` is odd, it generates `2 * num_points - 1` points.
    If `num_points` is even and positive, it generates `2 * num_points` points.
    `num_points` represents the number of points along the full extent of each
    axis before potential origin merging. If `num_points` is 0, 0 points are
    generated.

    Attributes:
        x: Array of x-coordinates of the generated points.
        y: Array of y-coordinates of the generated points.

    """

    def generate_points(self, num_points: int):
        """Generate points in the shape of a cross.

        Args:
            num_points: The number of points to generate in each axis.

        """
        # Generate points for the y-axis (vertical line)
        y_line_x = be.zeros([num_points])
        y_line_y = be.linspace(-1, 1, num_points)

        # Generate points for the x-axis (horizontal line)
        x_line_x = be.linspace(-1, 1, num_points)
        x_line_y = be.zeros([num_points])

        # If num_points is odd, linspace(-1, 1, num_points) includes 0 at the midpoint.
        # This means (0,0) is part of y_line (x=0, y=0) and x_line (x=0, y=0).
        # To avoid duplication, we remove the (0,0) point from the x_line set.
        if num_points % 2 == 1:
            mid_idx = num_points // 2
            # Remove the middle element which corresponds to (0,0) for the x_line
            x_line_x = be.concatenate((x_line_x[:mid_idx], x_line_x[mid_idx + 1 :]))
            x_line_y = be.concatenate((x_line_y[:mid_idx], x_line_y[mid_idx + 1 :]))

        self.x = be.concatenate((y_line_x, x_line_x))
        self.y = be.concatenate((y_line_y, x_line_y))


class GaussianQuadrature(BaseDistribution):
    """A class for Gaussian quadrature on circular domains, based on [1]_.

    Generates points in a circular pattern, with optimal placement for Gaussian
    quadrature over the unit disk. The total number of points is `num_rings *
    num_spokes`.

    Rings are Gauss-Legendre nodes in rho^2 (Forbes, 1988) and the arms are
    equally spaced in angle. Registered as ``"gaussian_quad"`` in
    :func:`create_distribution`.

    Args:
        half_pupil: If True, keep only the x >= 0 half of the pupil. Weights of
            off-axis arms are doubled so that they still sum to 1.0. Valid only
            for integrands even in x, i.e. an optic and field symmetric about
            the y-z plane.

    Attributes:
        x: Array of x-coordinates of the generated points.
        y: Array of y-coordinates of the generated points.
        weights: Array of weights, normalized to 1.0.

    .. [1] William H. Peirce, "Numerical Integration Over the Planar Annulus,",  Journal
            of the Society for Industrial and Applied Mathematics, Vol. 5, No. 2 (Jun.,
            1957), pp. 66-73
    """

    def __init__(self, half_pupil: bool = False):
        super().__init__()
        self.half_pupil = half_pupil
        self.weights: BEArray = be.empty(0)

    def generate_points(self, num_rings: int, num_spokes: int | None = None):
        """Generate radially symmetric points.

        Args:
            num_rings (int): Number of rings.
            num_spokes (int | None): Number of spokes, by default None. If
                None, the number of spokes is `4 * (num_rings + 1)`. In that
                case, the integration over the unit disk is exact for
                polynomials of degree `num_rings` in x and y.

        Raises:
            ValueError: If `num_rings` or `num_spokes` is < 1, or if
                `half_pupil` is set and the number of spokes is odd.
        """
        from scipy.special import roots_legendre

        if num_rings < 1 or num_spokes is not None and num_spokes < 1:
            raise ValueError("The number of ring or spokes has to be ≥ 1")

        k = 4 * num_rings + 3 if num_spokes is None else num_spokes - 1
        theta_i = 2 * be.pi / (k + 1) * be.arange(1, k + 2)

        xi, wi = roots_legendre(num_rings)
        xi = be.array(xi)
        wi = be.array(wi)

        ri = (0.5 + 0.5 * xi) ** 0.5
        wi = 0.5 * wi / (k + 1)

        self.weights = be.tile(wi, k + 1)

        ri, theta_i = be.meshgrid(ri, theta_i)
        x = (ri * be.cos(theta_i)).flatten()
        y = (ri * be.sin(theta_i)).flatten()

        if self.half_pupil:
            if (k + 1) % 2:
                raise ValueError("half_pupil requires an even number of spokes")
            weights = self.weights
            on_axis = be.abs(x) <= 1e-12
            keep = (x > 1e-12) | on_axis
            weights = be.where(on_axis, weights, 2.0 * weights)
            x, y, weights = x[keep], y[keep], weights[keep]
            self.weights = weights

        self.x = x
        self.y = y


class RingDistribution(BaseDistribution):
    """RingDistribution class for generating points along a single ring.

    Generates `num_points` along a single ring at the maximum aperture value
    (radius 1).
    """

    def generate_points(self, num_points: int):
        """Generate points along a ring at the maximum aperture value.

        Args:
            num_points (int): The number of points to generate in each ring.

        """
        theta = be.linspace(0, 2 * be.pi, num_points + 1)[:-1]

        self.x = be.cos(theta)
        self.y = be.sin(theta)


class SobolDistribution(BaseDistribution):
    """A class representing a Sobol distribution.

    Generates `num_points` points using a Sobol low-discrepancy sequence
    within the unit disk.

    Attributes:
        seed (int | None): Seed for the Sobol sequence generator.
        x: The x-coordinates of the generated points.
        y: The y-coordinates of the generated points.
        weights: Array of quadrature weights over the unit disk, normalized to
            1.0. Every point has the same weight, because the points have
            uniform density over the disk.
    """

    def __init__(self, seed: int | None = None):
        super().__init__()
        self.seed = seed
        self.weights: BEArray = be.empty(0)

    def generate_points(self, num_points: int):
        """Generates Sobol points.

        Args:
            num_points (int): The number of points to generate.

        """
        sample = be.sobol_sampler(
            dim=2, num_samples=num_points, scramble=True, seed=self.seed
        )

        u1 = sample[:, 0]
        u2 = sample[:, 1]

        r = be.sqrt(u1)
        theta = 2 * be.pi * u2

        self.x = r * be.cos(theta)
        self.y = r * be.sin(theta)
        # The NumPy backend accepts num_points=0, so do not divide by zero.
        self.weights = be.full((num_points,), 1 / max(num_points, 1))


def create_distribution(distribution_type: DistributionType) -> BaseDistribution:
    """Create a distribution based on the given distribution type.

    Args:
        distribution_type: The type of distribution to create.

    Returns:
        An instance of the specified distribution type.

    Raises:
        ValueError: If an invalid distribution type is provided.

    """
    distribution_classes: dict[
        DistributionType, type[BaseDistribution] | Callable[[], BaseDistribution]
    ] = {
        "line_x": LineXDistribution,
        "line_y": LineYDistribution,
        "positive_line_x": lambda: LineXDistribution(positive_only=True),
        "positive_line_y": lambda: LineYDistribution(positive_only=True),
        "random": RandomDistribution,
        "uniform": UniformDistribution,
        "hexapolar": HexagonalDistribution,
        "cross": CrossDistribution,
        "ring": RingDistribution,
        "sobol": SobolDistribution,
        "gaussian_quad": GaussianQuadrature,
    }

    if distribution_type not in distribution_classes:
        raise ValueError(
            f"Unknown pupil distribution, got {distribution_type!r}."
            f"{options_hint(str(distribution_type), distribution_classes)}"
        )

    return distribution_classes[distribution_type]()
