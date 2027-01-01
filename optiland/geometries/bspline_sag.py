"""B-spline Sag Geometry

A freeform surface whose sag is a base conic plus a bicubic B-spline
departure on a rectangular domain:

    z(x, y) = conic(x, y) + sum_ij C[i, j] * B_i(y) * B_j(x)

The B-splines are cubic with a clamped, uniform knot vector, so the surface
is C2 across the knots and each coefficient moves the surface only locally.
This makes the geometry a good fit for gradient-based freeform design (for
example caustic or illumination optics): the coefficients are differentiable
on the Torch backend, and the Newton-Raphson intersection inherits the
implicit differentiation of :class:`NewtonRaphsonGeometry`.

Outside the domain the departure is never extrapolated. Rays whose
intersection falls outside the domain get a distance of NaN (invalid).
:meth:`BSplineSagGeometry.refine` inserts knots exactly, which supports
coarse-to-fine optimization.

Kramer Harrison, 2026
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np

import optiland.backend as be
from optiland.coordinate_system import CoordinateSystem
from optiland.geometries.newton_raphson import NewtonRaphsonGeometry
from optiland.geometries.standard import StandardGeometry, _is_radius_infinite

_DEGREE = 3


def _clamped_knots(num_spans: int) -> np.ndarray:
    """Clamped uniform cubic knot vector on [0, num_spans]."""
    return np.concatenate(
        [np.zeros(_DEGREE), np.arange(num_spans + 1.0), np.full(_DEGREE, num_spans)]
    )


def _basis_at_span(knots: np.ndarray, span: int, u: float) -> np.ndarray:
    """The four cubic basis values that are non-zero in knot span ``span``.

    Cox-de Boor recursion (The NURBS Book, algorithm A2.2). The values are those
    of the control points ``span - 3 .. span``. ``span`` is a knot index, and
    ``u`` may lie on either end of the span: the polynomial of that span is
    evaluated.
    """
    basis = np.zeros(_DEGREE + 1)
    basis[0] = 1.0
    left = np.zeros(_DEGREE + 1)
    right = np.zeros(_DEGREE + 1)
    for j in range(1, _DEGREE + 1):
        left[j] = u - knots[span + 1 - j]
        right[j] = knots[span + j] - u
        saved = 0.0
        for r in range(j):
            temp = basis[r] / (right[r + 1] + left[j - r])
            basis[r] = saved + right[r + 1] * temp
            saved = left[j - r] * temp
        basis[j] = saved
    return basis


@lru_cache(maxsize=32)
def _span_polynomials(num_spans: int) -> np.ndarray:
    """Power-basis coefficients of the cubic basis functions of every span.

    Returns:
        Array of shape ``(num_spans, 4, 4)``: entry ``[s, k, p]`` is the
        coefficient of ``t**p`` in the basis function of control point
        ``s + k``, with ``t`` in [0, 1] the local coordinate in span ``s``.
    """
    knots = _clamped_knots(num_spans)
    ts = np.array([0.0, 1 / 3, 2 / 3, 1.0])
    vander = np.vander(ts, increasing=True)
    out = np.zeros((num_spans, _DEGREE + 1, _DEGREE + 1))
    for s in range(num_spans):
        samples = np.array(
            [_basis_at_span(knots, s + _DEGREE, s + t) for t in ts]
        )  # (4 samples, 4 basis)
        out[s] = np.linalg.solve(vander, samples).T
    out.flags.writeable = False
    return out


def _basis_matrix(num_spans: int, u: np.ndarray) -> np.ndarray:
    """Matrix ``B[q, j]`` of basis function ``j`` at the parameters ``u[q]``."""
    knots = _clamped_knots(num_spans)
    mat = np.zeros((len(u), num_spans + _DEGREE))
    for q, uq in enumerate(u):
        span = min(int(np.floor(uq)), num_spans - 1)
        mat[q, span : span + _DEGREE + 1] = _basis_at_span(knots, span + _DEGREE, uq)
    return mat


def _refinement_matrix(num_spans: int, factor: int) -> np.ndarray:
    """Matrix ``A`` so that ``new_coeffs = A @ old_coeffs`` inserts knots exactly.

    The refined space contains the old one, so interpolating the old spline at
    as many points as the refined space has coefficients (its Greville
    abscissae, where the collocation matrix is non-singular) reproduces it to
    round-off.
    """
    new_spans = num_spans * factor
    knots = _clamped_knots(new_spans)
    greville = np.array(
        [knots[j + 1 : j + _DEGREE + 1].mean() for j in range(new_spans + _DEGREE)]
    )
    return np.linalg.solve(
        _basis_matrix(new_spans, greville),
        _basis_matrix(num_spans, greville / factor),
    )


def _as_index(values: Any) -> Any:
    """Detached integer copy of a float array, for gathering."""
    if hasattr(values, "detach"):
        return values.detach().nan_to_num(nan=0.0, posinf=0.0, neginf=0.0).long()
    return np.nan_to_num(np.asarray(values), nan=0.0, posinf=0.0, neginf=0.0).astype(
        np.int64
    )


class BSplineSagGeometry(NewtonRaphsonGeometry):
    """A base conic plus a bicubic B-spline departure on a rectangular domain.

    The coefficient array has shape ``(ny, nx)`` with ``nx, ny >= 4``. It is
    the control net of a clamped, uniform cubic B-spline over the domain, so
    ``nx - 3`` by ``ny - 3`` polynomial patches meet with C2 continuity. The
    corner coefficients are the sag departure at the domain corners.

    Intersections outside the domain are invalid (distance NaN); the spline is
    never extrapolated. The sag and normal functions clamp their arguments to
    the domain, so the Newton iteration stays defined while it searches.

    Args:
        coordinate_system (CoordinateSystem): The coordinate system.
        radius (float): Radius of curvature of the base conic (inf: flat).
        domain (tuple[float, float, float, float]): ``(x0, x1, y0, y1)``.
        coefficients (array-like): The ``(ny, nx)`` departure coefficients.
            Differentiable on the Torch backend.
        conic (float, optional): Conic constant of the base. Defaults to 0.
        tol (float, optional): Newton-Raphson tolerance. Defaults to 1e-10.
        max_iter (int, optional): Newton-Raphson iteration cap. Defaults to 100.
        aperture_radius (float, optional): Radius of the clear aperture, a disk
            centered on the vertex. If given, it must lie inside the domain.

    Raises:
        ValueError: If the domain is empty, the coefficient array is smaller
            than 4 x 4 or not 2D, or the clear aperture is not inside the
            domain.
    """

    def __init__(
        self,
        coordinate_system: CoordinateSystem,
        radius: float,
        domain: tuple[float, float, float, float],
        coefficients,
        conic: float = 0.0,
        tol: float = 1e-10,
        max_iter: int = 100,
        aperture_radius: float | None = None,
    ):
        super().__init__(coordinate_system, radius, conic, tol, max_iter)
        x0, x1, y0, y1 = (float(v) for v in domain)
        if not (x1 > x0 and y1 > y0):
            raise ValueError(f"domain must satisfy x1 > x0 and y1 > y0, got {domain}.")
        coefficients = be.array(coefficients)
        if coefficients.ndim != 2 or min(coefficients.shape) < _DEGREE + 1:
            raise ValueError(
                "coefficients must be a 2D array of at least 4 x 4, got shape "
                f"{tuple(coefficients.shape)}."
            )
        if aperture_radius is not None and not (
            x0 <= -aperture_radius
            and aperture_radius <= x1
            and y0 <= -aperture_radius
            and aperture_radius <= y1
        ):
            raise ValueError(
                f"The clear aperture (radius {aperture_radius}) must lie inside "
                f"the domain {(x0, x1, y0, y1)}."
            )
        self.domain = (x0, x1, y0, y1)
        self.coefficients = coefficients
        self.aperture_radius = aperture_radius
        self.is_symmetric = False

    def __str__(self):
        return "B-spline Sag"

    # ------------------------------------------------------------------
    # evaluation
    # ------------------------------------------------------------------

    @property
    def _num_spans(self) -> tuple[int, int]:
        """Number of spans along ``(x, y)``."""
        ny, nx = self.coefficients.shape
        return nx - _DEGREE, ny - _DEGREE

    def _axis(self, v, lo: float, hi: float, spans: int):
        """Span index, power-basis rows and their t-derivative rows along an axis.

        Returns:
            tuple: ``(index, basis, dbasis)``; ``basis[n, k]`` is the value and
            ``dbasis[n, k]`` the derivative with respect to the coordinate
            of the basis function of control point ``index[n] + k``.
        """
        u = be.clip((v - lo) / (hi - lo) * spans, 0.0, float(spans))
        idx = be.clip(_as_index(be.floor(u)), 0, spans - 1)
        t = u - idx
        polys = be.array(_span_polynomials(spans))[idx]  # (N, 4, 4)
        one, zero = be.ones_like(t), be.zeros_like(t)
        powers = be.stack([one, t, t**2, t**3], axis=-1)
        dpowers = be.stack([zero, one, 2 * t, 3 * t**2], axis=-1)
        basis = be.einsum("nkp,np->nk", polys, powers)
        dbasis = be.einsum("nkp,np->nk", polys, dpowers) * (spans / (hi - lo))
        return idx, basis, dbasis

    def _departure(self, x, y):
        """Spline departure and its slopes ``(z, dz/dx, dz/dy)`` at (x, y)."""
        x = be.array(x)
        y = be.array(y)
        xb = x + 0 * y
        yb = y + 0 * x
        shape = xb.shape
        x0, x1, y0, y1 = self.domain
        mx, my = self._num_spans
        # Clamp: the spline is never extrapolated.
        xf = be.clip(xb.reshape(-1), x0, x1)
        yf = be.clip(yb.reshape(-1), y0, y1)
        ix, bx, dbx = self._axis(xf, x0, x1, mx)
        iy, by, dby = self._axis(yf, y0, y1, my)
        offs = be.array(np.arange(_DEGREE + 1))
        offs = _as_index(offs)
        patch = self.coefficients[
            (iy[:, None, None] + offs[None, :, None]),
            (ix[:, None, None] + offs[None, None, :]),
        ]  # (N, 4 y, 4 x)
        z = be.einsum("nab,na,nb->n", patch, by, bx)
        dzdx = be.einsum("nab,na,nb->n", patch, by, dbx)
        dzdy = be.einsum("nab,na,nb->n", patch, dby, bx)
        return z.reshape(shape), dzdx.reshape(shape), dzdy.reshape(shape)

    def _conic_slopes(self, x, y):
        """Slopes of the base conic (zero for a flat base)."""
        if _is_radius_infinite(self.radius):
            zero = be.zeros_like(self.radius)
            return zero * x, zero * y
        root = be.sqrt(1 - (1 + self.k) * (x**2 + y**2) / self.radius**2)
        denom = self.radius * root
        return x / denom, y / denom

    def sag(self, x=0, y=0):
        """Sag of the surface: base conic plus spline departure.

        Args:
            x (float or be.ndarray, optional): x-coordinate(s). Defaults to 0.
            y (float or be.ndarray, optional): y-coordinate(s). Defaults to 0.

        Returns:
            be.ndarray: The sag. Where (x, y) is outside the domain the
            departure is that of the nearest domain point.
        """
        return StandardGeometry.sag(self, x, y) + self._departure(x, y)[0]

    def _surface_normal(self, x, y):
        """Unit normal from the analytic slopes (see :meth:`sag`)."""
        _, dzdx, dzdy = self._departure(x, y)
        cx, cy = self._conic_slopes(x, y)
        return self._normal_from_slopes(cx + dzdx, cy + dzdy)

    def distance(self, rays, aperture=None):
        """Distance to the surface; NaN where the hit is outside the domain.

        Args:
            rays (RealRays): The rays, in the local frame.
            aperture (BaseAperture, optional): See
                :meth:`NewtonRaphsonGeometry.distance`.

        Returns:
            be.ndarray: The distances. A ray whose intersection falls outside
            the domain is invalid (NaN); the spline is never extrapolated.
        """
        t = super().distance(rays, aperture)
        x0, x1, y0, y1 = self.domain
        x = rays.x + t * rays.L
        y = rays.y + t * rays.M
        eps = 1e-12 * max(x1 - x0, y1 - y0)
        outside = (x < x0 - eps) | (x > x1 + eps) | (y < y0 - eps) | (y > y1 + eps)
        return be.where(outside, be.nan, t)

    # ------------------------------------------------------------------
    # geometry operations
    # ------------------------------------------------------------------

    def refine(self, factor: int = 2) -> BSplineSagGeometry:
        """Insert knots exactly: the same surface on a denser coefficient grid.

        Each span is divided into ``factor`` equal spans. The refined surface
        equals this one to round-off, so a coarse optimum is a valid start for
        a finer one.

        Args:
            factor (int, optional): Spans per old span, >= 2. Defaults to 2.

        Returns:
            BSplineSagGeometry: A new geometry; this one is unchanged.
        """
        if int(factor) != factor or factor < 2:
            raise ValueError(f"factor must be an integer >= 2, got {factor}.")
        mx, my = self._num_spans
        ax = be.array(_refinement_matrix(mx, int(factor)))
        ay = be.array(_refinement_matrix(my, int(factor)))
        coefficients = be.matmul(be.matmul(ay, self.coefficients), ax.T)
        return type(self)(
            self.cs,
            self.radius,
            self.domain,
            coefficients,
            self.k,
            self.tol,
            self.max_iter,
            self.aperture_radius,
        )

    def scale(self, scale_factor: float):
        """Scale the surface (radius, domain, aperture and departure).

        Args:
            scale_factor (float): The factor by which to scale the geometry.
        """
        super().scale(scale_factor)
        self.domain = tuple(v * scale_factor for v in self.domain)
        self.coefficients = self.coefficients * scale_factor
        if self.aperture_radius is not None:
            self.aperture_radius = self.aperture_radius * scale_factor

    def flip(self):
        """Flip the sag sign: negate the radius and the departure."""
        super().flip()
        self.coefficients = -self.coefficients

    def to_dict(self):
        """Convert the geometry to a dictionary.

        Returns:
            dict: The dictionary representation of the geometry.
        """
        geometry_dict = super().to_dict()
        geometry_dict.update(
            {
                "domain": list(self.domain),
                "coefficients": be.to_numpy(self.coefficients).tolist(),
                "tol": self.tol,
                "max_iter": self.max_iter,
                "aperture_radius": self.aperture_radius,
            }
        )
        return geometry_dict

    @classmethod
    def from_dict(cls, data):
        """Create the geometry from a dictionary made by :meth:`to_dict`.

        Args:
            data (dict): The dictionary representation.

        Returns:
            BSplineSagGeometry: The geometry.
        """
        required = {"cs", "radius", "domain", "coefficients"}
        if not required.issubset(data):
            raise ValueError(f"Missing required keys: {required - data.keys()}")
        return cls(
            CoordinateSystem.from_dict(data["cs"]),
            data["radius"],
            tuple(data["domain"]),
            data["coefficients"],
            data.get("conic", 0.0),
            data.get("tol", 1e-10),
            data.get("max_iter", 100),
            data.get("aperture_radius"),
        )
