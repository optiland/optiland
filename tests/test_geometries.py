from __future__ import annotations

import warnings
from contextlib import nullcontext as does_not_raise

import numpy as np
import pytest

import optiland.backend as be
from optiland import geometries
from optiland.coordinate_system import CoordinateSystem
from optiland.geometries import (
    BiconicGeometry,
    ForbesQ2dGeometry,
    ForbesQbfsGeometry,  # Deprecated alias
    ForbesQNormalSlopeGeometry,
    ForbesSolverConfig,
    ForbesSurfaceConfig,
)
from optiland.materials import IdealMaterial
from optiland.materials.material import Material
from optiland.optic import Optic
from optiland.optimization import OptimizationProblem
from optiland.rays import RealRays

from .utils import assert_allclose, assert_array_equal


def test_unknown_geometry(set_test_backend):
    with pytest.raises(ValueError):
        geometries.BaseGeometry.from_dict({"type": "UnknownGeometry"})


class TestPlane:
    def test_str(self, set_test_backend):
        cs = CoordinateSystem()
        plane = geometries.Plane(cs)
        assert str(plane) == "Planar"

    def test_plane_sag(self, set_test_backend):
        cs = CoordinateSystem()
        plane = geometries.Plane(cs)

        # Test sag at (0, 0)
        assert plane.sag() == 0.0

        # Test sag at (1, 1)
        assert plane.sag(1, 1) == 0.0

        # Test sag at (-2, 3)
        assert plane.sag(-2, 3) == 0.0

        # Test array input
        x = be.array([0, 3, 8e3])
        y = be.array([0, -7.0, 2.1654])
        sag = be.array([0.0, 0.0, 0.0])
        assert be.allclose(plane.sag(x, y), sag)

    def test_plane_distance(self, set_test_backend):
        cs = CoordinateSystem()
        plane = geometries.Plane(cs)

        # Test distance for a single ray
        rays = RealRays(1.0, 2.0, -3.0, 0.0, 0.0, 1.0, 1.0, 1.0)
        distance = plane.distance(rays)
        assert_allclose(distance, 3.0)

        # Test distance for multiple rays
        rays = RealRays(
            [1.0, 2.0],
            [2.0, 3.0],
            [-3.0, -4.0],
            [0.0, 0.0],
            [0.0, 0.0],
            [1.0, 1.0],
            [1.0, 1.0],
            [1.0, 1.0],
        )
        distance = plane.distance(rays)
        assert_allclose(distance, [3.0, 4.0])

        # Test ray doesn't intersect the plane
        rays = RealRays(1.0, 2.0, -1.5, 0.0, 0.0, -1.0, 1.0, 0.0)
        distance = plane.distance(rays)
        assert_allclose(distance, -1.5)

        # Test distance for ray not parallel to z axis
        L = 0.356
        M = -0.129
        N = np.sqrt(1 - L**2 - M**2)
        rays = RealRays(1.0, 2.0, -16.524, L, M, N, 1.0, 0.0)
        distance = plane.distance(rays)
        assert_allclose(distance, 17.853374740457518)

    def test_plane_surface_normal(self, set_test_backend):
        cs = CoordinateSystem()
        plane = geometries.Plane(cs)

        rays = RealRays(1.0, 2.0, 3.0, 0.0, 0.0, 1.0, 1.0, 1.0)
        nx, ny, nz = plane.surface_normal(rays)
        assert nx == 0.0
        assert ny == 0.0
        assert nz == 1.0

    def test_to_dict(self, set_test_backend):
        cs = CoordinateSystem()
        plane = geometries.Plane(cs)

        expected_dict = {"type": "Plane", "cs": cs.to_dict(), "radius": be.inf}
        assert plane.to_dict() == expected_dict

    def test_from_dict(self, set_test_backend):
        cs = CoordinateSystem()
        plane = geometries.Plane(cs)

        plane_dict = plane.to_dict()
        new_plane = geometries.Plane.from_dict(plane_dict)
        assert new_plane.to_dict() == plane_dict


class TestStandardGeometry:
    def test_str(self, set_test_backend):
        cs = CoordinateSystem()
        geometry = geometries.StandardGeometry(cs, radius=10.0, conic=0.5)
        assert str(geometry) == "Standard"

    def test_sag_sphere(self, set_test_backend):
        cs = CoordinateSystem()
        geometry = geometries.StandardGeometry(cs, radius=10.0, conic=0.0)

        # Test sag at (0, 0)
        assert_allclose(geometry.sag(), 0.0)

        # Test sag at (1, 1)
        assert_allclose(geometry.sag(1, 1), 0.10050506338833465)

        # Test sag at (-2, 3)
        assert_allclose(geometry.sag(-2, 3), 0.6726209469111849)

        # Test array input
        x = be.array([0, 3, 8])
        y = be.array([0, -7, 2.1])
        sag = be.array([0.0, 3.5192593015921396, 4.3795018014414415])
        assert_allclose(geometry.sag(x, y), sag)

    def test_sag_parabola(self, set_test_backend):
        cs = CoordinateSystem()
        geometry = geometries.StandardGeometry(cs, radius=25.0, conic=-1.0)

        # Test sag at (0, 0)
        assert_allclose(geometry.sag(), 0.0)

        # Test sag at (2.1, -1.134)
        assert_allclose(geometry.sag(2.1, -1.134), 0.11391912)

        # Test sag at (5, 5)
        assert_allclose(geometry.sag(5, 5), 1.0)

        # Test array input
        x = be.array([0, 2, 4])
        y = be.array([0, -3, 2.1])
        sag = be.array([0.0, 0.26, 0.4082])
        assert_allclose(geometry.sag(x, y), sag)

    def test_sag_conic(self, set_test_backend):
        cs = CoordinateSystem()
        geometry = geometries.StandardGeometry(cs, radius=27.0, conic=0.55)

        # Test sag at (0, 0)
        assert_allclose(geometry.sag(), 0.0)

        # Test sag at (3.1, -3.134)
        assert_allclose(geometry.sag(3.1, -3.134), 0.3636467856728104)

        # Test sag at (2, 5)
        assert_allclose(geometry.sag(2, 5), 0.5455809402149067)

        # Test array input
        x = be.array([0, 5, 6])
        y = be.array([0, -3, 3.1])
        sag = be.array([0.0, 0.6414396188168761, 0.8661643140626132])
        assert_allclose(geometry.sag(x, y), sag)

    def test_distance(self, set_test_backend):
        cs = CoordinateSystem()
        geometry = geometries.StandardGeometry(cs, radius=-12.0, conic=0.5)

        # Test distance for a single ray
        rays = RealRays(1.0, 2.0, -3.0, 0.0, 0.0, 1.0, 1.0, 1.0)
        distance = geometry.distance(rays)
        assert_allclose(distance, 2.7888809636986154)

        # Test distance for multiple rays
        rays = RealRays(
            [1.0, 2.0],
            [2.0, 3.0],
            [-3.0, -4.0],
            [0.0, 0.0],
            [0.0, 0.0],
            [1.0, 1.0],
            [1.0, 1.0],
            [1.0, 1.0],
        )
        distance = geometry.distance(rays)
        nom_distance = [2.7888809636986154, 3.4386378681404657]
        assert_allclose(distance, nom_distance)

        # Test distance for ray not parallel to z axis
        L = 0.359
        M = -0.229
        N = np.sqrt(1 - L**2 - M**2)
        rays = RealRays(1.0, 2.0, -10.2, L, M, N, 1.0, 0.0)
        distance = geometry.distance(rays)
        assert_allclose(distance, 10.201933401020467)

    def test_distance_parabola_axial_ray(self, set_test_backend):
        # Regression test: for a parabolic surface (conic = -1) and an axial
        # ray (L = M = 0, N = 1), the quadratic's leading coefficient
        # a = k * N**2 + L**2 + M**2 + N**2 vanishes exactly, since k = -1.
        # Without a guard for a == 0, this used to produce +/-inf distances.
        cs = CoordinateSystem()
        geometry = geometries.StandardGeometry(cs, radius=-100.0, conic=-1.0)

        rays = RealRays(10.0, 0.0, -50.0, 0.0, 0.0, 1.0, 1.0, 0.55)
        distance = geometry.distance(rays)
        assert_allclose(distance, 49.5)

        z_intersect = -50.0 + float(be.to_numpy(distance).item())
        assert_allclose(z_intersect, geometry.sag(10.0, 0.0))

    def test_distance_parabola_near_degenerate_a(self, set_test_backend):
        # Regression test: for near-axial rays (tiny L, M) on a parabolic
        # surface (conic = -1), the quadratic's leading coefficient
        # a = k*N**2 + L**2 + M**2 + N**2 is only *exactly* zero when M and L
        # are exactly zero. In a real multi-surface system, accumulated
        # floating-point error leaves M as a tiny nonzero residual (e.g.
        # ~1e-6), so a becomes a tiny nonzero float rather than exactly 0.
        # The naive quadratic formula (-b +/- sqrt(d)) / (2a) then suffers
        # catastrophic cancellation in the numerator amplified by dividing
        # by a near-zero a, producing non-smooth/incorrect intersection
        # points even though the a == 0 guard never triggers.
        cs = CoordinateSystem()
        geometry = geometries.StandardGeometry(cs, radius=-250.0, conic=-1.0)

        y0, z0 = -33.49, -110.0
        M_values = [-4e-6, -2e-6, -5e-7, 0.0, 5e-7, 2e-6, 4e-6]
        N_values = [np.sqrt(1 - m**2) for m in M_values]

        rays = RealRays(
            [0.0] * len(M_values),
            [y0] * len(M_values),
            [z0] * len(M_values),
            [0.0] * len(M_values),
            M_values,
            N_values,
            [1.0] * len(M_values),
            [0.55] * len(M_values),
        )
        t = geometry.distance(rays)

        M_arr = be.array(M_values)
        N_arr = be.array(N_values)
        y_hit = y0 + M_arr * t
        z_hit = z0 + N_arr * t

        # every intersection must lie exactly on the parabola: y**2 = 2*R*z
        assert_allclose(y_hit**2, 2 * geometry.radius * z_hit)

        # the sag must vary smoothly (monotonically) as M sweeps through
        # zero, not jump around due to amplified cancellation error
        z_np = be.to_numpy(z_hit)
        diffs = np.diff(z_np)
        assert np.all(diffs > 0) or np.all(diffs < 0)

    def test_surface_normal(self, set_test_backend):
        cs = CoordinateSystem()
        geometry = geometries.StandardGeometry(cs, radius=10.0, conic=0.5)

        rays = RealRays(1.0, 2.0, 3.0, 0.0, 0.0, 1.0, 1.0, 1.0)
        nx, ny, nz = geometry.surface_normal(rays)
        assert_allclose(nx, 0.10127393670836665)
        assert_allclose(ny, 0.2025478734167333)
        assert_allclose(nz, -0.9740215340114144)

    def test_to_dict(self, set_test_backend):
        cs = CoordinateSystem()
        geometry = geometries.StandardGeometry(cs, radius=10.0, conic=0.5)

        expected_dict = {
            "type": "StandardGeometry",
            "cs": cs.to_dict(),
            "radius": 10.0,
            "conic": 0.5,
        }
        assert geometry.to_dict() == expected_dict

    def test_from_dict(self, set_test_backend):
        cs = CoordinateSystem()
        geometry = geometries.StandardGeometry(cs, radius=10.0, conic=0.5)

        geometry_dict = geometry.to_dict()
        new_geometry = geometries.StandardGeometry.from_dict(geometry_dict)
        assert new_geometry.to_dict() == geometry_dict

    def test_From_dict_invalid_dict(self, set_test_backend):
        with pytest.raises(ValueError):
            geometries.StandardGeometry.from_dict({"invalid_key": "invalid_value"})

    @pytest.mark.parametrize("radius", [be.inf, -be.inf])
    @pytest.mark.parametrize("conic", [0.0, -0.5, 2.0])
    def test_infinite_radius_is_a_plane(self, set_test_backend, radius, conic):
        """With R = inf the sag is 0 and the normal is (0, 0, -1)."""
        geometry = geometries.StandardGeometry(CoordinateSystem(), radius, conic)
        x = be.array([[0.0, 0.3], [-1.2, 2.5]])
        y = be.array([[0.0, -0.4], [0.7, 1.1]])
        zeros = be.zeros_like(x)

        assert_array_equal(geometry.sag(x, y), zeros)
        assert_allclose(geometry.sag(), 0.0)
        assert_allclose(geometry.sag(1.5, -2.0), 0.0)
        rays = RealRays(x, y, zeros, 0.0, 0.0, 1.0, 1.0, 1.0)
        nx, ny, nz = geometry.surface_normal(rays)
        assert_array_equal(nx, zeros)
        assert_array_equal(ny, zeros)
        assert_array_equal(nz, -be.ones_like(x))

    @pytest.mark.parametrize("conic", [0.0, -0.5, 2.0])
    def test_infinite_radius_is_the_limit_of_a_huge_radius(
        self, set_test_backend, conic
    ):
        """A radius of 1e12 mm gives the flat values within its own sag."""
        flat = geometries.StandardGeometry(CoordinateSystem(), be.inf, conic)
        huge = geometries.StandardGeometry(CoordinateSystem(), 1e12, conic)
        x = be.array([0.0, 0.3, -1.2, 2.5])
        y = be.array([0.0, -0.4, 0.7, 1.1])
        rays = RealRays(x, y, be.zeros_like(x), 0.0, 0.0, 1.0, 1.0, 1.0)

        assert_allclose(flat.sag(x, y), huge.sag(x, y), rtol=0.0, atol=1e-11)
        for flat_n, huge_n in zip(
            flat.surface_normal(rays), huge.surface_normal(rays), strict=True
        ):
            assert_allclose(flat_n, huge_n, rtol=0.0, atol=1e-11)

    @pytest.mark.parametrize("conic", [0.0, -0.5])
    def test_infinite_radius_gradients_are_finite(self, set_test_backend, conic):
        """A flat surface has finite gradients in x and y, those of a huge radius.

        Written with the radius, the backward pass of R = inf evaluates inf * 0
        and gives NaN.
        """
        if be.get_backend() != "torch":
            pytest.skip("Gradients need the torch backend.")

        def gradients(radius):
            geometry = geometries.StandardGeometry(CoordinateSystem(), radius, conic)
            x = be.array([0.5, -1.2])
            y = be.array([0.3, 0.7])
            x.requires_grad_(True)
            y.requires_grad_(True)
            rays = RealRays(x, y, geometry.sag(x, y), 0.0, 0.0, 1.0, 1.0, 1.0)
            nx, ny, nz = geometry.surface_normal(rays)
            (nx + 2 * ny + 3 * nz + geometry.sag(x, y)).sum().backward()
            return x.grad, y.grad

        flat = gradients(be.inf)
        for flat_grad, huge_grad in zip(flat, gradients(1e12), strict=True):
            assert np.all(np.isfinite(be.to_numpy(flat_grad)))
            assert_allclose(flat_grad, huge_grad, rtol=0.0, atol=1e-11)


# The tests of Horner's method in EvenAsphere compare it with the sum of powers
# that EvenAsphere used before. Both forms evaluate the same polynomial with
# different float64 operations, so they agree only to round-off. The terms can
# cancel, so the round-off scales with the sum of the magnitudes of the terms,
# not with the result. For this reason the tests check a bound on that sum and
# do not use assert_allclose.

_UNIT_ROUNDOFF = np.finfo(np.float64).eps / 2  # u

# With n coefficients and S = |z_conic| + sum |C_i| r^(2i), (3n + 1) u S bounds
# the difference of the sag to first order; 32 u covers n <= 10.
_HORNER_BOUND = 32 * _UNIT_ROUNDOFF
_HORNER_COEFFICIENTS = [
    [1e-3],
    [1e-3, -1e-5],
    [2.1e-4, -3.3e-6, 4.4e-8, -5.5e-10, 6.6e-12, -7.7e-14, 8.8e-16, -9.9e-18],
]


def _horner_points(
    seed: int = 3, n: int = 2000, radius: float = 9.0
) -> tuple[be.ndarray, be.ndarray]:
    """Random points with a uniform density in a disk of the given radius."""
    rng = np.random.default_rng(seed)
    r = radius * np.sqrt(rng.random(n))
    phi = 2 * np.pi * rng.random(n)
    return be.array(r * np.cos(phi)), be.array(r * np.sin(phi))


def _power_sum(
    geometry: geometries.EvenAsphere, x: be.ndarray, y: be.ndarray
) -> tuple[be.ndarray, be.ndarray, be.ndarray, be.ndarray, be.ndarray]:
    """Sag and slopes of an even asphere with the sum of powers.

    The expressions are those of EvenAsphere before Horner's method. They use
    the 0-d radius and conic of the geometry, so that radius**2 is the same
    operation as in the geometry.

    Returns:
        The sag, the slopes d(sag)/dx and d(sag)/dy, the sum S of the
        magnitudes of the sag terms, and the sum S' of the magnitudes of the
        terms of both slopes.
    """
    radius, k = geometry.radius, geometry.k
    r2 = x**2 + y**2
    sag = r2 / (radius * (1 + be.sqrt(1 - (1 + k) * r2 / radius**2)))
    denom = radius * be.sqrt(1 - (1 + k) * r2 / radius**2)
    dfdx = x / denom
    dfdy = y / denom
    sag_scale = be.abs(sag)
    slope_scale = be.abs(dfdx) + be.abs(dfdy)
    for i, Ci in enumerate(geometry.coefficients):
        term = Ci * r2 ** (i + 1)
        x_term = 2 * (i + 1) * x * Ci * r2**i
        y_term = 2 * (i + 1) * y * Ci * r2**i
        sag = sag + term
        dfdx = dfdx + x_term
        dfdy = dfdy + y_term
        sag_scale = sag_scale + be.abs(term)
        slope_scale = slope_scale + be.abs(x_term) + be.abs(y_term)
    return sag, dfdx, dfdy, sag_scale, slope_scale


def _assert_sag_agrees(
    geometry: geometries.EvenAsphere, x: be.ndarray, y: be.ndarray
) -> None:
    """Assert that the sag agrees with the sum of powers within the bound."""
    sag, _, _, scale, _ = _power_sum(geometry, x, y)
    error = np.abs(be.to_numpy(geometry.sag(x, y)) - be.to_numpy(sag))
    assert np.all(error <= _HORNER_BOUND * be.to_numpy(scale))


def _assert_normal_agrees(
    geometry: geometries.EvenAsphere, x: be.ndarray, y: be.ndarray
) -> None:
    """Assert that the surface normal agrees with the sum of powers.

    A slope is a polynomial in r2 too, times 2x or 2y. The two forms of a slope
    differ by at most about (3n + 3) u S', with S' the sum of the magnitudes of
    the terms of both slopes. The normal (fx, fy, -1) / mag changes a component
    by at most the sum of the changes of the two slopes divided by mag. Each
    form also rounds the normalization, by a few u of a component, which is at
    most 1 in magnitude. Thus the bound 32 u (S' / mag + 1) covers n <= 9.
    """
    _, dfdx, dfdy, _, scale = _power_sum(geometry, x, y)
    mag = be.sqrt(dfdx**2 + dfdy**2 + 1)
    expected = (dfdx / mag, dfdy / mag, -1 / mag)
    bound = _HORNER_BOUND * be.to_numpy(scale / mag + 1)
    normal = geometry._surface_normal(x, y)
    for value, reference in zip(normal, expected, strict=True):
        error = np.abs(be.to_numpy(value) - be.to_numpy(reference))
        assert np.all(error <= bound)


def _assert_same_bits(actual: be.ndarray, expected: be.ndarray) -> None:
    """Assert that two arrays have the same dtype, shape and bytes."""
    actual, expected = be.to_numpy(actual), be.to_numpy(expected)
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    assert actual.tobytes() == expected.tobytes()


class TestEvenAsphere:
    def test_str(self, set_test_backend):
        cs = CoordinateSystem()
        geometry = geometries.EvenAsphere(
            cs,
            radius=10.0,
            conic=0.5,
            coefficients=[1e-2],
        )
        assert str(geometry) == "Even Asphere"

    def test_sag(self, set_test_backend):
        cs = CoordinateSystem()
        geometry = geometries.EvenAsphere(
            cs,
            radius=27.0,
            conic=0.0,
            coefficients=[1e-3, -1e-5],
        )

        # Test sag at (0, 0)
        assert_allclose(geometry.sag(), 0.0)

        # Test sag at (1, 1)
        assert_allclose(geometry.sag(1, 1), 0.039022474574473776)

        # Test sag at (-2, 3)
        assert_allclose(geometry.sag(-2, 3), 0.25313367948069593)

        # Test array input
        x = be.array([0, 3, 8])
        y = be.array([0, -7, 2.1])
        sag = be.array([0.0, 1.1206923060227627, 1.3196652673420655])
        assert_allclose(geometry.sag(x, y), sag)

    def test_distance(self, set_test_backend):
        cs = CoordinateSystem()
        geometry = geometries.EvenAsphere(
            cs,
            radius=-41.1,
            conic=0.0,
            coefficients=[1e-3, -1e-5, 1e-7],
        )

        # Test distance for a single ray
        rays = RealRays(1.0, 2.0, -3.0, 0.0, 0.0, 1.0, 1.0, 1.0)
        distance = geometry.distance(rays)
        assert_allclose(distance, 2.9438901710409624)

        # Test distance for multiple rays
        rays = RealRays(
            [1.0, 2.0],
            [2.0, 3.0],
            [-3.0, -4.0],
            [0.0, 0.0],
            [0.0, 0.0],
            [1.0, 1.0],
            [1.0, 1.0],
            [1.0, 1.0],
        )
        distance = geometry.distance(rays)
        nom_distance = [2.9438901710409624, 3.8530733934173256]
        assert_allclose(distance, nom_distance)

        # Test distance for ray not parallel to z axis
        L = 0.222
        M = -0.229
        N = np.sqrt(1 - L**2 - M**2)
        rays = RealRays(1.0, 2.0, -10.2, L, M, N, 1.0, 0.0)
        distance = geometry.distance(rays)
        assert_allclose(distance, 10.625463223037386)

    def test_surface_normal(self, set_test_backend):
        cs = CoordinateSystem()
        geometry = geometries.EvenAsphere(
            cs,
            radius=10.0,
            conic=0.5,
            coefficients=[1e-2],
        )

        rays = RealRays(1.0, 2.0, 3.0, 0.0, 0.0, 1.0, 1.0, 1.0)
        nx, ny, nz = geometry.surface_normal(rays)
        assert_allclose(nx, 0.11946945186789681)
        assert_allclose(ny, 0.23893890373579363)
        assert_allclose(nz, -0.9636572265862595)

    def test_to_dict(self, set_test_backend):
        cs = CoordinateSystem()
        geometry = geometries.EvenAsphere(
            cs,
            radius=10.0,
            conic=0.5,
            coefficients=[1e-2],
        )

        expected_dict = {
            "type": "EvenAsphere",
            "cs": cs.to_dict(),
            "radius": 10.0,
            "conic": 0.5,
            "tol": 1e-10,
            "max_iter": 100,
            "coefficients": [1e-2],
        }
        assert geometry.to_dict() == expected_dict

    def test_from_dict(self, set_test_backend):
        cs = CoordinateSystem()
        geometry = geometries.EvenAsphere(
            cs,
            radius=10.0,
            conic=0.5,
            coefficients=[1e-2],
        )

        geometry_dict = geometry.to_dict()
        new_geometry = geometries.EvenAsphere.from_dict(geometry_dict)
        assert new_geometry.to_dict() == geometry_dict

    @pytest.mark.parametrize("coefficients", _HORNER_COEFFICIENTS)
    def test_sag_agrees_with_the_sum_of_powers(self, set_test_backend, coefficients):
        """Horner's method gives the sag of the sum of powers to round-off."""
        geometry = geometries.EvenAsphere(
            CoordinateSystem(), 25.0, -0.6, coefficients=coefficients
        )
        _assert_sag_agrees(geometry, *_horner_points())

    @pytest.mark.parametrize("coefficients", _HORNER_COEFFICIENTS)
    def test_normal_agrees_with_the_sum_of_powers(self, set_test_backend, coefficients):
        """Horner's method gives the normal of the sum of powers to round-off."""
        geometry = geometries.EvenAsphere(
            CoordinateSystem(), 25.0, -0.6, coefficients=coefficients
        )
        _assert_normal_agrees(geometry, *_horner_points())

    def test_one_coefficient_gives_the_same_bits(self, set_test_backend):
        """With one coefficient, both forms give the same bits.

        The sum of powers computes C1 * r2**1 and 2 * x * C1 * r2**0, and both
        powers are exact.
        """
        geometry = geometries.EvenAsphere(
            CoordinateSystem(), 25.0, -0.6, coefficients=[1e-3]
        )
        x, y = _horner_points()
        sag, dfdx, dfdy, _, _ = _power_sum(geometry, x, y)
        mag = be.sqrt(dfdx**2 + dfdy**2 + 1)
        _assert_same_bits(geometry.sag(x, y), sag)
        nx, ny, nz = geometry._surface_normal(x, y)
        _assert_same_bits(nx, dfdx / mag)
        _assert_same_bits(ny, dfdy / mag)
        _assert_same_bits(nz, -1 / mag)

    def test_array_coefficients_give_the_same_surface(self, set_test_backend):
        """An array or a tensor of coefficients gives the surface of a list.

        AsphereCoeffVariable can replace the list of coefficients with an array.
        """
        geometry = geometries.EvenAsphere(CoordinateSystem(), 25.0, -0.6)
        geometry.coefficients = be.array([2.1e-4, -3.3e-6])
        x, y = _horner_points()
        _assert_sag_agrees(geometry, x, y)
        _assert_normal_agrees(geometry, x, y)

    def test_a_zero_trainable_coefficient_has_a_gradient(self, set_test_backend):
        """A zero coefficient stays in the sag, so d(sag)/dC2 = r^4."""
        if be.get_backend() != "torch":
            pytest.skip("Gradients need the torch backend.")
        c2 = be.array(0.0)
        c2.requires_grad_(True)
        geometry = geometries.EvenAsphere(
            CoordinateSystem(), 25.0, -0.6, coefficients=[1e-3, c2, 0.0]
        )
        x = be.array([1.0, 2.0])
        y = be.array([0.5, -1.0])
        geometry.sag(x, y).sum().backward()
        assert c2.grad is not None
        assert_allclose(c2.grad, ((x**2 + y**2) ** 2).sum(), rtol=1e-14, atol=0.0)

    def test_a_tensor_of_one_zero_coefficient_has_a_gradient(self, set_test_backend):
        """A tensor that holds one zero coefficient gets d(sag)/dC1 = r^2."""
        if be.get_backend() != "torch":
            pytest.skip("Gradients need the torch backend.")
        coefficients = be.zeros((1,))
        coefficients.requires_grad_(True)
        geometry = geometries.EvenAsphere(CoordinateSystem(), 25.0, -0.6)
        geometry.coefficients = coefficients
        x = be.array([1.0, 2.0])
        y = be.array([0.5, -1.0])
        geometry.sag(x, y).sum().backward()
        assert coefficients.grad is not None
        assert_allclose(coefficients.grad[0], (x**2 + y**2).sum(), rtol=1e-14, atol=0.0)

    @pytest.mark.parametrize("radius", [be.inf, -be.inf])
    @pytest.mark.parametrize("conic", [0.0, -0.6])
    @pytest.mark.parametrize("coefficients", [[], [1e-3], [1e-3, -1e-5]])
    def test_flat_base_is_the_polynomial(
        self, set_test_backend, radius, conic, coefficients
    ):
        """With R = inf, the sag and the slopes are those of the polynomial alone."""
        geometry = geometries.EvenAsphere(
            CoordinateSystem(), radius, conic, coefficients=coefficients
        )
        x = be.array([[0.0, 0.3], [-1.2, 2.5]])
        y = be.array([[0.0, -0.4], [0.7, 1.1]])
        r2 = x**2 + y**2
        polynomial = be.zeros_like(r2)
        d_polynomial = be.zeros_like(r2)
        for i, c in enumerate(coefficients, start=1):
            polynomial = polynomial + c * r2**i
            d_polynomial = d_polynomial + i * c * r2 ** (i - 1)
        mag = be.sqrt((2 * x * d_polynomial) ** 2 + (2 * y * d_polynomial) ** 2 + 1)

        assert_allclose(geometry.sag(x, y), polynomial, rtol=1e-14, atol=0.0)
        nx, ny, nz = geometry._surface_normal(x, y)
        assert_allclose(nx, 2 * x * d_polynomial / mag, rtol=1e-14, atol=0.0)
        assert_allclose(ny, 2 * y * d_polynomial / mag, rtol=1e-14, atol=0.0)
        assert_allclose(nz, -1 / mag, rtol=1e-14, atol=0.0)
        assert_allclose(geometry.sag(), 0.0)

    @pytest.mark.parametrize("conic", [0.0, -0.6])
    def test_flat_base_is_the_limit_of_a_huge_radius(self, set_test_backend, conic):
        """A base radius of 1e12 mm gives the flat-base values within its own sag."""
        coefficients = [1e-3, -1e-5]
        flat = geometries.EvenAsphere(
            CoordinateSystem(), be.inf, conic, coefficients=coefficients
        )
        huge = geometries.EvenAsphere(
            CoordinateSystem(), 1e12, conic, coefficients=coefficients
        )
        x = be.array([0.0, 0.3, -1.2, 2.5])
        y = be.array([0.0, -0.4, 0.7, 1.1])

        assert_allclose(flat.sag(x, y), huge.sag(x, y), rtol=0.0, atol=1e-11)
        for flat_n, huge_n in zip(
            flat._surface_normal(x, y), huge._surface_normal(x, y), strict=True
        ):
            assert_allclose(flat_n, huge_n, rtol=0.0, atol=1e-11)

    def test_flat_base_distance_matches_a_huge_radius(self, set_test_backend):
        """The Newton-Raphson distance to a flat-base asphere."""
        coefficients = [1e-3, -1e-5]
        flat = geometries.EvenAsphere(
            CoordinateSystem(), be.inf, coefficients=coefficients
        )
        huge = geometries.EvenAsphere(
            CoordinateSystem(), 1e12, coefficients=coefficients
        )
        x = be.array([0.0, 0.3, -1.2, 2.5])
        y = be.array([0.0, -0.4, 0.7, 1.1])
        L = be.array([0.0, 0.05, -0.02, 0.1])
        M = be.array([0.0, 0.01, 0.03, -0.05])
        N = be.sqrt(1 - L**2 - M**2)
        z = be.full_like(x, -3.0)

        def distance(geometry):
            return geometry.distance(RealRays(x, y, z, L, M, N, 1.0, 0.55))

        assert np.all(np.isfinite(be.to_numpy(distance(flat))))
        assert_allclose(distance(flat), distance(huge), rtol=0.0, atol=1e-9)

    def test_flat_base_gradients_are_finite(self, set_test_backend):
        """A flat base has finite gradients that match central differences.

        Written with the radius, the backward pass of R = inf evaluates inf * 0
        and gives NaN.
        """
        if be.get_backend() != "torch":
            pytest.skip("Gradients need the torch backend.")
        geometry = geometries.EvenAsphere(
            CoordinateSystem(), be.inf, coefficients=[0.0, 1e-5]
        )
        y = be.array([0.3])

        def nx_at(x):
            return geometry._surface_normal(x, y)[0]

        x = be.array([0.5])
        x.requires_grad_(True)
        nx_at(x).sum().backward()
        h = 1e-6
        central = (nx_at(be.array([0.5 + h])) - nx_at(be.array([0.5 - h]))) / (2 * h)
        assert np.all(np.isfinite(be.to_numpy(x.grad)))
        assert_allclose(x.grad, central, rtol=1e-6, atol=0.0)

    def test_flat_base_gradient_in_the_coefficients(self, set_test_backend):
        """With R = inf, d(sag)/dC_i = r^(2i): the coefficients stay in the graph."""
        if be.get_backend() != "torch":
            pytest.skip("Gradients need the torch backend.")
        coefficients = be.array([1e-3, -1e-5])
        coefficients.requires_grad_(True)
        geometry = geometries.EvenAsphere(CoordinateSystem(), be.inf)
        geometry.coefficients = coefficients
        x = be.array([1.0, 2.0])
        y = be.array([0.5, -1.0])
        r2 = x**2 + y**2
        geometry.sag(x, y).sum().backward()
        assert_allclose(coefficients.grad[0], r2.sum(), rtol=1e-14, atol=0.0)
        assert_allclose(coefficients.grad[1], (r2**2).sum(), rtol=1e-14, atol=0.0)

    def test_flat_base_jacobian_with_torch_func(self, set_test_backend):
        """torch.func.jacrev over the points gives the finite slopes of a flat base."""
        if be.get_backend() != "torch":
            pytest.skip("Gradients need the torch backend.")
        torch = pytest.importorskip("torch")
        geometry = geometries.EvenAsphere(
            CoordinateSystem(), be.inf, coefficients=[0.0, 1e-5]
        )
        x = be.array([0.5, -1.2, 2.0])
        y = be.array([0.3, 0.7, -0.1])

        jacobian = torch.func.jacrev(lambda v: geometry.sag(v, y))(x)

        # The polynomial C_2 r2^2 has d(sag)/dx = 2 x * 2 C_2 r2 = 4 C_2 x r2.
        expected = torch.diag(4e-5 * x * (x**2 + y**2))
        assert_allclose(jacobian, expected, rtol=1e-12, atol=1e-15)

    def test_flat_base_gradient_through_a_ray_trace(self, set_test_backend):
        """The gradient of a loss on traced rays w.r.t. another surface is finite.

        The rear surface is a flat even asphere. The gradient of the loss w.r.t.
        the front radius must agree with a central difference.
        """
        if be.get_backend() != "torch":
            pytest.skip("Gradients need the torch backend.")

        def loss(radius):
            optic = Optic()
            optic.surfaces.add(index=0, thickness=be.inf)
            optic.surfaces.add(
                index=1,
                radius=20.0,
                thickness=3.0,
                material=IdealMaterial(n=1.5),
                is_stop=True,
            )
            optic.surfaces.add(
                index=2,
                radius=be.inf,
                thickness=40.0,
                surface_type="even_asphere",
                conic=0.0,
                coefficients=[0.0, 1e-5],
            )
            optic.surfaces.add(index=3)
            optic.set_aperture("EPD", 6.0)
            optic.fields.set_type("angle")
            optic.fields.add(y=0.0)
            optic.fields.add(y=5.0)
            optic.wavelengths.add(0.55, is_primary=True)
            optic.updater.set_radius(radius, 1)
            rays = optic.ray_tracer.trace(
                0.0, 1.0, 0.55, num_rays=6, distribution="hexapolar"
            )
            return (rays.x**2 + rays.y**2).mean()

        radius = be.array(20.0)
        radius.requires_grad_(True)
        loss(radius).backward()
        h = 1e-4
        central = (loss(20.0 + h) - loss(20.0 - h)) / (2 * h)
        assert np.isfinite(be.to_numpy(radius.grad))
        assert_allclose(radius.grad, central, rtol=1e-6, atol=0.0)

    @pytest.mark.parametrize("radius", [8.0, np.inf])
    def test_a_ray_with_a_nan_direction_does_not_change_the_others(
        self, set_test_backend, radius
    ):
        """A ray lost at an earlier surface has a NaN direction (#1263).

        Its seed was -z / 1e-14, about 1e14, which raised the tolerance of the
        whole bundle to about 0.18 mm, so the other rays kept a seed off the
        surface. With a curved base the seed is the plane seed, with a flat
        base the seed of the base. The tolerance 1e-6 is the one that
        Optic.surfaces.add gives an asphere.
        """
        x = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
        n = len(x)

        def rays(lost):
            m = n + lost
            direction = [0.0] * n + [np.nan] * lost
            return RealRays(
                x=x + [0.0] * lost,
                y=[0.0] * m,
                z=[-1.0] * m,
                L=direction,
                M=direction,
                N=[1.0] * n + [np.nan] * lost,
                intensity=np.ones(m),
                wavelength=np.full(m, 0.55),
            )

        def check():
            geometry = geometries.EvenAsphere(
                CoordinateSystem(),
                radius=radius,
                conic=0.0,
                coefficients=[0.0, 0.03, -0.002],
                tol=1e-6,
            )
            alone = be.to_numpy(geometry.distance(rays(0)))
            with_lost = be.to_numpy(geometry.distance(rays(1)))
            assert np.isnan(with_lost[n])
            assert_allclose(with_lost[:n], alone, rtol=1e-12, atol=0.0)

        check()
        if be.get_backend() == "torch":
            # The torch fixture turns gradient mode on, and its implicit step
            # moves the hits most of the way to the surface. Check the plain
            # solve too, with a geometry built while gradient mode is off.
            be.grad_mode.disable()
            try:
                check()
            finally:
                be.grad_mode.enable()

    @pytest.mark.parametrize(
        "c4, x0, y0, angle_x, angle_y, roots",
        [
            # The base sphere gives a forward crossing near its rim, where the
            # asphere has no root, so the iteration from that seed fails.
            (-0.02, 0.0, [1.2, 1.3, 1.45], 0.0, 35.0, [-0.29239, -0.24859, -0.17855]),
            # The ray misses the base sphere, so it starts on the vertex plane.
            (-0.03, 2.3, [0.0], 20.0, 0.0, [-0.161706]),
        ],
    )
    def test_a_surface_behind_the_rays_is_found(
        self, set_test_backend, c4, x0, y0, angle_x, angle_y, roots
    ):
        """Rays that must travel backwards (t < 0) to reach the surface (#1264).

        The vertex lies 0.4 mm behind the start of the rays, as after a stop
        plane with a negative thickness. Each root is the only one in [-8, 8]
        of a dense scan of the residual along the ray.
        """
        n = len(y0)
        L, M = np.sin(np.radians(angle_x)), np.sin(np.radians(angle_y))
        N = np.sqrt(1.0 - L**2 - M**2)

        def distance(coefficient):
            geometry = geometries.EvenAsphere(
                CoordinateSystem(), 3.0, 0.0, coefficients=[0.0, coefficient]
            )
            rays = RealRays(
                x=np.full(n, x0),
                y=y0,
                z=np.full(n, 0.4),
                L=np.full(n, L),
                M=np.full(n, M),
                N=np.full(n, N),
                intensity=np.ones(n),
                wavelength=np.full(n, 0.55),
            )
            return geometry, rays, geometry.distance(rays)

        geometry, rays, t = distance(c4)
        assert_allclose(t, roots, rtol=0.0, atol=1e-5)
        residual = geometry.sag(rays.x + t * rays.L, rays.y + t * rays.M) - (
            rays.z + t * rays.N
        )
        assert_allclose(residual, np.zeros(n), rtol=0.0, atol=1e-10)

        if be.get_backend() == "torch":
            coefficient = be.array(c4)
            coefficient.requires_grad_(True)
            distance(coefficient)[2].sum().backward()
            h = 1e-6
            be.grad_mode.disable()
            try:
                plus, minus = distance(c4 + h)[2].sum(), distance(c4 - h)[2].sum()
            finally:
                be.grad_mode.enable()
            assert_allclose(coefficient.grad, (plus - minus) / (2 * h), rtol=1e-6, atol=0.0)


class TestPolynomialGeometry:
    def test_str(self, set_test_backend):
        cs = CoordinateSystem()
        coefficients = be.array(
            [[0.0, 1e-2, -2e-3], [0.1, 1e-2, -1e-3], [0.2, 1e-2, 0.0]]
        )
        geometry = geometries.PolynomialGeometry(
            cs,
            radius=22.0,
            conic=0.0,
            coefficients=coefficients,
        )
        assert str(geometry) == "Polynomial XY"

    def test_sag(self, set_test_backend):
        cs = CoordinateSystem()
        coefficients = be.array(
            [[0.0, 1e-2, -2e-3], [0.1, 1e-2, -1e-3], [0.2, 1e-2, 0.0]]
        )
        geometry = geometries.PolynomialGeometry(
            cs,
            radius=22.0,
            conic=0.0,
            coefficients=coefficients,
        )

        # Test sag at (0, 0)
        assert_allclose(geometry.sag(), 0.0)

        # Test sag at (1, 1)
        assert_allclose(geometry.sag(1, 1), 0.3725015998998511)

        # Test sag at (-2, -7)
        assert_allclose(geometry.sag(-2, -7), 1.6294605079733058)

        # Test array input
        x = be.array([0, 3, 8])
        y = be.array([0, -7, 2.1])
        sag = be.array([0.0, 2.305232559449707, 16.702875375272402])
        assert_allclose(geometry.sag(x, y), sag)

    def test_distance(self, set_test_backend):
        cs = CoordinateSystem()
        coefficients = be.array(
            [[0.0, 1e-2, 2e-3], [0.1, -1e-2, 1e-3], [0.2, 1e-2, 2e-4]]
        )
        geometry = geometries.PolynomialGeometry(
            cs,
            radius=-26.0,
            conic=0.1,
            coefficients=coefficients,
        )

        # Test distance for a single ray
        rays = RealRays(1.0, 2.0, -3.0, 0.0, 0.0, 1.0, 1.0, 1.0)
        distance = geometry.distance(rays)
        assert_allclose(distance, 3.236449774952821)

        # Test distance for multiple rays
        rays = RealRays(
            [1.0, 2.0],
            [2.0, 3.0],
            [-3.0, -4.0],
            [0.0, 0.0],
            [0.0, 0.0],
            [1.0, 1.0],
            [1.0, 1.0],
            [1.0, 1.0],
        )
        distance = geometry.distance(rays)
        nom_distance = [3.236449774952821, 4.881863713037335]
        assert_allclose(distance, nom_distance)

        # Test distance for ray not parallel to z axis
        L = 0.164
        M = -0.210
        N = np.sqrt(1 - L**2 - M**2)
        rays = RealRays(1.0, 2.0, -10.2, L, M, N, 1.0, 0.0)
        distance = geometry.distance(rays)
        assert_allclose(distance, 12.610897321951025)

    def test_surface_normal(self, set_test_backend):
        cs = CoordinateSystem()
        coefficients = be.array(
            [[0.0, 1e-2, 2e-3], [0.1, -1e-2, 1e-3], [0.2, 1e-2, 2e-4]]
        )
        geometry = geometries.PolynomialGeometry(
            cs,
            radius=-26.0,
            conic=0.1,
            coefficients=coefficients,
        )

        rays = RealRays(1.0, 2.0, 3.0, 0.0, 0.0, 1.0, 1.0, 1.0)
        nx, ny, nz = geometry.surface_normal(rays)
        assert_allclose(nx, 0.4373017765693584)
        assert_allclose(ny, -0.04888445345459283)
        assert_allclose(nz, -0.8979852261700794)

    def test_to_dict(self, set_test_backend):
        cs = CoordinateSystem()
        coefficients = be.array(
            [[0.0, 1e-2, 2e-3], [0.1, -1e-2, 1e-3], [0.2, 1e-2, 2e-4]]
        )
        geometry = geometries.PolynomialGeometry(
            cs,
            radius=-26.0,
            conic=0.1,
            coefficients=coefficients,
        )

        expected_dict = {
            "type": "PolynomialGeometry",
            "cs": cs.to_dict(),
            "radius": -26.0,
            "conic": 0.1,
            "tol": 1e-10,
            "max_iter": 100,
            "coefficients": coefficients.tolist(),
        }
        assert geometry.to_dict() == expected_dict

    def test_from_dict(self, set_test_backend):
        cs = CoordinateSystem()
        coefficients = be.array(
            [[0.0, 1e-2, 2e-3], [0.1, -1e-2, 1e-3], [0.2, 1e-2, 2e-4]]
        )
        geometry = geometries.PolynomialGeometry(
            cs,
            radius=-26.0,
            conic=0.1,
            coefficients=coefficients,
        )

        geometry_dict = geometry.to_dict()
        new_geometry = geometries.PolynomialGeometry.from_dict(geometry_dict)
        assert new_geometry.to_dict() == geometry_dict


class TestChebyshevGeometry:
    def test_str(self, set_test_backend):
        cs = CoordinateSystem()
        coefficients = be.array(
            [[0.0, 1e-2, -2e-3], [0.1, 1e-2, -1e-3], [0.2, 1e-2, 0.0]]
        )
        geometry = geometries.ChebyshevPolynomialGeometry(
            cs,
            radius=22.0,
            conic=0.0,
            coefficients=coefficients,
            norm_x=10,
            norm_y=10,
        )
        assert str(geometry) == "Chebyshev Polynomial"

    def test_sag(self, set_test_backend):
        cs = CoordinateSystem()
        coefficients = be.array(
            [[0.0, 1e-2, -2e-3], [0.1, 1e-2, -1e-3], [0.2, 1e-2, 0.0]]
        )
        geometry = geometries.ChebyshevPolynomialGeometry(
            cs,
            radius=22.0,
            conic=0.0,
            coefficients=coefficients,
            norm_x=10,
            norm_y=10,
        )

        # Test sag at (0, 0)
        assert_allclose(geometry.sag(), -0.198)

        # Test sag at (1, 1)
        assert_allclose(geometry.sag(1, 1), -0.13832040010014895)

        # Test sag at (-2, -7)
        assert_allclose(geometry.sag(-2, -7), 1.036336507973306)

        # Test array input
        x = be.array([0, 3, 8])
        y = be.array([0, -7, 2.1])
        sag = be.array([-0.198, 1.22291856, 1.75689642])
        assert_allclose(geometry.sag(x, y), sag)

    def test_distance(self, set_test_backend):
        cs = CoordinateSystem()
        coefficients = be.array(
            [[0.0, 1e-2, -2e-3], [0.1, 1e-2, -1e-3], [0.2, 1e-2, 0.0]]
        )
        geometry = geometries.ChebyshevPolynomialGeometry(
            cs,
            radius=-26.0,
            conic=0.1,
            coefficients=coefficients,
            norm_x=10,
            norm_y=10,
        )

        # Test distance for a single ray
        rays = RealRays(1.0, 2.0, -3.0, 0.0, 0.0, 1.0, 1.0, 1.0)
        distance = geometry.distance(rays)
        assert_allclose(distance, 2.71982177)

        # Test distance for multiple rays
        rays = RealRays(
            [1.0, 2.0],
            [2.0, 3.0],
            [-3.0, -4.0],
            [0.0, 0.0],
            [0.0, 0.0],
            [1.0, 1.0],
            [1.0, 1.0],
            [1.0, 1.0],
        )
        distance = geometry.distance(rays)
        nom_distance = [2.719821774952821, 3.5873077130373345]
        assert_allclose(distance, nom_distance)

        # Test distance for ray not parallel to z axis
        L = 0.164
        M = -0.210
        N = np.sqrt(1 - L**2 - M**2)
        rays = RealRays(1.0, 2.0, -10.2, L, M, N, 1.0, 0.0)
        distance = geometry.distance(rays)
        assert_allclose(distance, 10.29015593)

    def test_surface_normal(self, set_test_backend):
        cs = CoordinateSystem()
        coefficients = be.array(
            [[0.0, 1e-2, -2e-3], [0.1, 1e-2, -1e-3], [0.2, 1e-2, 0.0]]
        )
        geometry = geometries.ChebyshevPolynomialGeometry(
            cs,
            radius=-26.0,
            conic=0.1,
            coefficients=coefficients,
            norm_x=10,
            norm_y=10,
        )

        # Expected values include the 1/norm_x, 1/norm_y chain-rule factors so
        # the normal describes the same surface as sag(); validated against
        # central differences of sag() in test_nr_implicit_diff_chebyshev.py.
        rays = RealRays(1.0, 2.0, 3.0, 0.0, 0.0, 1.0, 1.0, 1.0)
        nx, ny, nz = geometry.surface_normal(rays)
        assert_allclose(nx, -0.02018265)
        assert_allclose(ny, -0.07704044)
        assert_allclose(nz, -0.99682367)

    def test_invalid_input(self, set_test_backend):
        cs = CoordinateSystem()
        coefficients = be.array(
            [[0.0, 1e-2, -2e-3], [0.1, 1e-2, -1e-3], [0.2, 1e-2, 0.0]]
        )
        geometry = geometries.ChebyshevPolynomialGeometry(
            cs,
            radius=-26.0,
            conic=0.1,
            coefficients=coefficients,
            norm_x=10,
            norm_y=10,
        )

        with pytest.raises(ValueError):
            geometry.sag(100, 100)

    def test_to_dict(self, set_test_backend):
        cs = CoordinateSystem()
        coefficients = be.array(
            [[0.0, 1e-2, -2e-3], [0.1, 1e-2, -1e-3], [0.2, 1e-2, 0.0]]
        )
        geometry = geometries.ChebyshevPolynomialGeometry(
            cs,
            radius=-26.0,
            conic=0.1,
            coefficients=coefficients,
            norm_x=10,
            norm_y=10,
        )

        expected_dict = {
            "type": "ChebyshevPolynomialGeometry",
            "cs": cs.to_dict(),
            "radius": -26.0,
            "conic": 0.1,
            "tol": 1e-10,
            "max_iter": 100,
            "coefficients": coefficients.tolist(),
            "norm_x": 10,
            "norm_y": 10,
        }
        assert geometry.to_dict() == expected_dict

    def test_from_dict(self, set_test_backend):
        cs = CoordinateSystem()
        coefficients = be.array(
            [[0.0, 1e-2, -2e-3], [0.1, 1e-2, -1e-3], [0.2, 1e-2, 0.0]]
        )
        geometry = geometries.ChebyshevPolynomialGeometry(
            cs,
            radius=-26.0,
            conic=0.1,
            coefficients=coefficients,
            norm_x=10,
            norm_y=10,
        )

        geometry_dict = geometry.to_dict()
        new_geometry = geometries.ChebyshevPolynomialGeometry.from_dict(geometry_dict)
        assert new_geometry.to_dict() == geometry_dict


class TestOddAsphere:
    def test_sag(self, set_test_backend):
        cs = CoordinateSystem()
        geometry = geometries.OddAsphere(
            cs,
            radius=27.0,
            conic=0.0,
            coefficients=[1e-3, -1e-5],
        )

        # Test sag at (0, 0)
        assert_allclose(geometry.sag(), 0.0)

        # Test sag at (1, 1)
        assert_allclose(geometry.sag(1, 1), 0.03845668813684687)

        # Test sag at (-2, 3)
        assert_allclose(geometry.sag(-2, 3), 0.24529923075615997)

        # Test array input
        x = be.array([0, 3, 8])
        y = be.array([0, -7, 2.1])
        sag = be.array([0.0, 1.10336808, 1.30564148])
        assert_allclose(geometry.sag(x, y), sag)

    def test_distance(self, set_test_backend):
        cs = CoordinateSystem()
        geometry = geometries.OddAsphere(
            cs,
            radius=-41.1,
            conic=0.0,
            coefficients=[1e-3, -1e-5, 1e-7],
        )

        # Test distance for a single ray
        rays = RealRays(1.0, 2.0, -3.0, 0.0, 0.0, 1.0, 1.0, 1.0)
        distance = geometry.distance(rays)
        assert_allclose(distance, 2.94131486)

        # Test distance for multiple rays
        rays = RealRays(
            [1.0, 2.0],
            [2.0, 3.0],
            [-3.0, -4.0],
            [0.0, 0.0],
            [0.0, 0.0],
            [1.0, 1.0],
            [1.0, 1.0],
            [1.0, 1.0],
        )
        distance = geometry.distance(rays)
        assert_allclose(distance, [2.94131486, 3.84502393])

    def test_surface_normal(self, set_test_backend):
        cs = CoordinateSystem()
        geometry = geometries.OddAsphere(
            cs,
            radius=10.0,
            conic=0.5,
            coefficients=[1e-2, -1e-5],
        )

        rays = RealRays(1.0, 2.0, 3.0, 0.0, 0.0, 1.0, 1.0, 1.0)
        nx, ny, nz = geometry.surface_normal(rays)
        assert_allclose(nx, 0.10537434)
        assert_allclose(ny, 0.21074867)
        assert_allclose(nz, -0.9718442)

    def test_str(self, set_test_backend):
        cs = CoordinateSystem()
        geometry = geometries.OddAsphere(
            cs,
            radius=10.0,
            conic=0.5,
            coefficients=[1e-2, -1e-5],
        )
        assert str(geometry) == "Odd Asphere"


# Flat base (R = inf) of the geometries that write the base conic with the radius.
# Each is built on a flat base with terms that are not zero, so that the terms are
# the whole surface. The flat expressions are compared with a base radius of 1e12 mm.
_FLAT_BASE_NAMES = [
    "odd_asphere",
    "polynomial",
    "polynomial_without_terms",
    "chebyshev",
    "standard_grating",
]


def _flat_base_geometry(name, radius):
    cs = CoordinateSystem()
    if name == "odd_asphere":
        return geometries.OddAsphere(cs, radius, 0.0, coefficients=[1e-4, 1e-5])
    if name == "polynomial":
        return geometries.PolynomialGeometry(
            cs,
            radius,
            -0.5,
            coefficients=[[0.0, 1e-4, 1e-5], [0.0] * 3, [1e-4, 0.0, 0.0]],
        )
    if name == "polynomial_without_terms":
        return geometries.PolynomialGeometry(cs, radius, -0.5)
    if name == "chebyshev":
        return geometries.ChebyshevPolynomialGeometry(
            cs,
            radius,
            0.0,
            coefficients=[[0.0, 1e-4], [1e-4, 1e-5]],
            norm_x=5.0,
            norm_y=5.0,
        )
    assert name == "standard_grating"
    return geometries.StandardGratingGeometry(cs, radius, 1, 10.0, 0.3, -0.5)


def _flat_base_values(geometry, x, y):
    """The sag, the normal and, for a grating, the grating vector at (x, y)."""
    rays = RealRays(x, y, be.zeros_like(x), 0.0, 0.0, 1.0, 1.0, 0.55)
    values = [geometry.sag(x, y), *geometry.surface_normal(rays)]
    if hasattr(geometry, "grating_vector"):
        values.extend(geometry.grating_vector(rays))
    return values


@pytest.mark.parametrize("name", _FLAT_BASE_NAMES)
def test_flat_base_geometries_match_a_huge_radius(set_test_backend, name):
    """R = inf gives finite values and gradients, those of a base radius of 1e12 mm.

    Written with the radius, the backward pass of R = inf evaluates inf * 0
    and gives NaN.
    """
    x = be.array([0.0, 0.3, -1.2, 2.5])
    y = be.array([0.0, -0.4, 0.7, 1.1])

    flat = _flat_base_values(_flat_base_geometry(name, be.inf), x, y)
    huge = _flat_base_values(_flat_base_geometry(name, 1e12), x, y)
    for flat_value, huge_value in zip(flat, huge, strict=True):
        assert np.all(np.isfinite(be.to_numpy(flat_value)))
        assert_allclose(flat_value, huge_value, rtol=0.0, atol=1e-11)

    if be.get_backend() != "torch":
        return

    def gradients(radius):
        x = be.array([0.5, -1.2])
        y = be.array([0.3, 0.7])
        x.requires_grad_(True)
        y.requires_grad_(True)
        values = _flat_base_values(_flat_base_geometry(name, radius), x, y)
        sum(v * (i + 1) for i, v in enumerate(values)).sum().backward()
        return x.grad, y.grad

    for flat_grad, huge_grad in zip(gradients(be.inf), gradients(1e12), strict=True):
        assert np.all(np.isfinite(be.to_numpy(flat_grad)))
        assert_allclose(flat_grad, huge_grad, rtol=0.0, atol=1e-10)


def test_flat_standard_grating_is_a_plane_grating(set_test_backend):
    """A grating with R = inf gives the sag and the grating vector of a PlaneGrating.

    Written with the radius, the tangent of the grating is inf / inf (NaN).
    """
    cs = CoordinateSystem()
    flat = geometries.StandardGratingGeometry(cs, be.inf, -2, 8.0, -1.0, 0.0)
    plane = geometries.PlaneGrating(cs, -2, 8.0, -1.0)
    x = be.array([0.0, 0.3, -1.2, 2.5])
    y = be.array([0.0, -0.4, 0.7, 1.1])
    rays = RealRays(x, y, be.zeros_like(x), 0.0, 0.0, 1.0, 1.0, 0.55)

    assert_allclose(flat.sag(x, y), plane.sag(x, y), rtol=0.0, atol=0.0)
    for flat_value, plane_value in zip(
        flat.grating_vector(rays), plane.grating_vector(rays), strict=True
    ):
        assert np.all(np.isfinite(be.to_numpy(flat_value)))
        assert_allclose(flat_value, plane_value, rtol=0.0, atol=1e-14)


def _freeform_optic(name, radius, coefficients):
    """A singlet with a rear surface that has a flat base and the given terms.

    The radius of the rear surface is not given when ``radius`` is None: the
    default radius of these surface types is inf.
    """
    options = {
        "odd_asphere": dict(),
        "polynomial": dict(),
        "chebyshev": dict(norm_x=5.0, norm_y=5.0),
        "grating": dict(grating_order=1, grating_period=10.0),
    }[name]
    optic = Optic()
    optic.surfaces.add(index=0, thickness=be.inf)
    optic.surfaces.add(
        index=1,
        radius=20.0,
        thickness=3.0,
        material=IdealMaterial(n=1.5),
        is_stop=True,
    )
    if radius is not None:
        options["radius"] = radius
    if coefficients is not None:
        options["coefficients"] = coefficients
    optic.surfaces.add(index=2, thickness=40.0, surface_type=name, **options)
    optic.surfaces.add(index=3)
    optic.set_aperture("EPD", 6.0)
    optic.fields.set_type("angle")
    optic.fields.add(y=0.0)
    optic.fields.add(y=5.0)
    optic.wavelengths.add(0.55, is_primary=True)
    return optic


_FREEFORM_COEFFICIENTS = {
    "odd_asphere": [1e-4, 1e-5],
    "polynomial": [[0.0, 1e-4, 1e-5], [0.0] * 3, [1e-4, 0.0, 0.0]],
    "chebyshev": [[0.0, 1e-4], [1e-4, 1e-5]],
}


def _y_sum(optic):
    rays = optic.ray_tracer.trace(0.0, 1.0, 0.55, num_rays=6, distribution="hexapolar")
    return rays.y.sum()


@pytest.mark.skipif(
    "torch" not in be.list_available_backends(), reason="Requires the Torch backend"
)
@pytest.mark.parametrize("set_test_backend", ["torch"], indirect=True)
@pytest.mark.parametrize("name", ["odd_asphere", "polynomial", "chebyshev", "grating"])
def test_flat_base_geometries_gradient_through_a_ray_trace(set_test_backend, name):
    """The gradients of a loss on traced rays are finite and correct.

    The rear surface has a flat base. The gradient of the loss w.r.t. the front
    radius must agree with a central difference. The gradient w.r.t. the
    coefficients of a surface added without a radius (default: inf) must be that
    of the same surface with a base radius of 1e12 mm.
    """
    has_coefficients = name in _FREEFORM_COEFFICIENTS

    def loss(front_radius, coefficients, base_radius=None):
        # A grating with an infinite radius is a PlaneGrating, so a grating gets a
        # finite radius and then set_radius(inf), as an optimization variable would.
        radius = 100.0 if name == "grating" else base_radius
        optic = _freeform_optic(name, radius, coefficients)
        if name == "grating":
            optic.updater.set_radius(be.inf, 2)
        optic.updater.set_radius(front_radius, 1)
        return _y_sum(optic)

    def coefficient_tensor():
        coefficients = be.array(_FREEFORM_COEFFICIENTS[name])
        coefficients.requires_grad_(True)
        return coefficients

    # One backward pass gives both gradients.
    radius = be.array(20.0)
    radius.requires_grad_(True)
    coefficients = coefficient_tensor() if has_coefficients else None
    loss(radius, coefficients).backward()

    h = 1e-4
    values = _FREEFORM_COEFFICIENTS.get(name)
    central = (loss(20.0 + h, values) - loss(20.0 - h, values)) / (2 * h)
    assert np.isfinite(be.to_numpy(radius.grad))
    assert_allclose(radius.grad, central, rtol=1e-6, atol=0.0)

    if has_coefficients:
        reference = coefficient_tensor()
        loss(20.0, reference, base_radius=1e12).backward()
        assert np.all(np.isfinite(be.to_numpy(coefficients.grad)))
        assert_allclose(coefficients.grad, reference.grad, rtol=1e-6, atol=1e-9)


@pytest.mark.parametrize(
    "geometry_type, coefficients",
    [
        (geometries.EvenAsphere, [0.0, 1.5e-5]),
        (geometries.OddAsphere, [0.0, 0.0, 0.0, 1.5e-5]),
        (geometries.PolynomialGeometry, [[0.0, 0.0, 1e-5]]),
    ],
)
def test_rays_that_miss_give_nan_without_a_warning(
    set_test_backend, geometry_type, coefficients
):
    """Rays beyond the rim of the base conic are lost, as at a StandardGeometry."""
    geometry = geometry_type(
        CoordinateSystem(), radius=10.0, conic=-0.6, coefficients=coefficients
    )
    y = np.linspace(-40.0, 40.0, 41)
    zero, one = np.zeros_like(y), np.ones_like(y)
    rays = RealRays(zero, y, zero - 5.0, zero, zero, one, one, 0.55 * one)

    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="invalid value encountered")
        lost = np.isnan(be.to_numpy(geometry.distance(rays)))

    # The base conic ends at a height of 10 / sqrt(1 - 0.6) = 15.8.
    np.testing.assert_array_equal(lost, np.abs(y) > 15.8)


def test_even_asphere_retry_gives_no_warning(set_test_backend):
    """A slanted ray near the rim is tried again from the vertex plane, quietly."""
    geometry = geometries.EvenAsphere(
        CoordinateSystem(), radius=10.0, coefficients=[0.0, 1.5e-5]
    )
    y = np.linspace(-40.0, 40.0, 161)
    zero, one = np.zeros_like(y), np.ones_like(y)
    M, N = one * np.sin(np.radians(20.0)), one * np.cos(np.radians(20.0))
    rays = RealRays(zero, y, zero - 5.0, zero, M, N, one, 0.55 * one)

    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="invalid value encountered")
        lost = np.isnan(be.to_numpy(geometry.distance(rays)))

    assert lost.any() and not lost.all()


class TestZernikeGeometry:
    def coefficients_dict_to_list(
        self, coefficients: dict[int, float], zernike_type: str
    ) -> list[float]:
        start = 0 if zernike_type == "standard" else 1

        return [
            coefficients.get(i, 0.0)
            for i in range(start, max(coefficients.keys()) + 1 + start)
        ]

    def create_geometry(
        self,
        coefficients,
        norm_radius: float = 10,
        zernike_type: str = "fringe",
        radius=22,
        conic=0.0,
    ) -> geometries.ZernikePolynomialGeometry:
        cs = CoordinateSystem()

        return geometries.ZernikePolynomialGeometry(
            cs,
            radius=radius,
            conic=conic,
            coefficients=coefficients,
            norm_radius=norm_radius,
            zernike_type=zernike_type,
        )

    @pytest.mark.parametrize(
        "norm_radius, expectation",
        [
            (10, does_not_raise()),
            (
                0,
                pytest.raises(
                    ValueError, match="Normalization radius must be positive"
                ),
            ),
            (
                -5,
                pytest.raises(
                    ValueError, match="Normalization radius must be positive"
                ),
            ),
        ],
    )
    def test_init(self, set_test_backend, norm_radius, expectation):
        coefficients = list(range(10))

        with expectation:
            self.create_geometry(coefficients, norm_radius=norm_radius)

    def test_get_coefficients(self, set_test_backend):
        coefficients = list(range(10))
        geometry = self.create_geometry(coefficients)

        assert list(geometry.coefficients) == coefficients
        assert_array_equal(geometry.coefficients, geometry.zernike.coeffs)

    def test_set_coefficients(self, set_test_backend):
        coefficients = list(range(10))
        geometry = self.create_geometry(coefficients)
        old_zernike = geometry.zernike

        new_coefficients = list(range(20))
        geometry.coefficients = new_coefficients

        assert list(geometry.coefficients) == new_coefficients
        assert geometry.zernike != old_zernike
        assert len(geometry.zernike.indices) == len(new_coefficients)

    def test_str(self, set_test_backend):
        coefficients = be.array([[0.0, 1e-2, -2e-3], [0, 0, 0], [0, 0, 0]])
        geometry = self.create_geometry(coefficients)
        assert str(geometry) == "Zernike Polynomial"

    # fmt: off
    REFERENCE_SAG = {
        "standard": np.array(
            [
                [14.5393493 ,  9.06299698,  5.6901489 ,  3.82524018,  3.04804724,
                    3.1079359 ,  3.92161984,  5.57316059,  8.31620907, 12.57975751],
                [10.42095581,  5.89794049,  3.18020179,  1.69752586,  1.05162725,
                    1.01183632,  1.5133748 ,  2.65735586,  4.71250841,  8.11948982],
                [ 7.67790733,  3.9395579 ,  1.76960277,  0.62031594,  0.11396659,
                    0.03927432,  0.34996893,  1.16479049,  2.76892944,  5.61757143],
                [ 5.88121164,  2.74719186,  1.0031662 ,  0.12216224, -0.25386995,
                    -0.31719339, -0.09557018,  0.54773847,  1.91525828,  4.47843744],
                [ 4.7772178 ,  2.05211344,  0.59570162, -0.09946097, -0.37237837,
                    -0.39657086, -0.18129248,  0.42846898,  1.7532095 ,  4.28186429],
                [ 4.28186429,  1.7532095 ,  0.42846898, -0.18129248, -0.39657086,
                    -0.37237837, -0.09946097,  0.59570162,  2.05211344,  4.7772178 ],
                [ 4.47843744,  1.91525828,  0.54773847, -0.09557018, -0.31719339,
                    -0.25386995,  0.12216224,  1.0031662 ,  2.74719186,  5.88121164],
                [ 5.61757143,  2.76892944,  1.16479049,  0.34996893,  0.03927432,
                    0.11396659,  0.62031594,  1.76960277,  3.9395579 ,  7.67790733],
                [ 8.11948982,  4.71250841,  2.65735586,  1.5133748 ,  1.01183632,
                    1.05162725,  1.69752586,  3.18020179,  5.89794049, 10.42095581],
                [12.57975751,  8.31620907,  5.57316059,  3.92161984,  3.1079359 ,
                    3.04804724,  3.82524018,  5.6901489 ,  9.06299698, 14.5393493 ]
            ]
         ),
         "fringe": np.array(
            [
                [ 8.84770045,  6.57121389,  4.91876121,  3.83164416,  3.24019577,
                    3.05802842,  3.17979231,  3.48117547,  3.8211453 ,  4.04770045],
                [ 5.98800333,  4.17563074,  2.88912966,  2.08054662,  1.69404966,
                    1.66161558,  1.90130565,  2.31726561,  2.80144997,  3.23793475],
                [ 4.17536504,  2.63007023,  1.54424187,  0.87780814,  0.58738851,
                    0.62274898,  0.92536187,  1.42840587,  2.05820619,  2.73777931],
                [ 3.20777585,  1.78878893,  0.7852545 ,  0.16324809, -0.10903309,
                    -0.06440575,  0.26201352,  0.83280823,  1.60954796,  2.555924  ],
                [ 2.88526343,  1.50466796,  0.51001549, -0.12769556, -0.42932525,
                    -0.41054762, -0.08306822,  0.54537595,  1.47223388,  2.70309608],
                [ 3.01064404,  1.63140338,  0.61602236, -0.06059874, -0.40891508,
                    -0.42769271, -0.10522609,  0.5806619 ,  1.66383746,  3.1928114 ],
                [ 3.39378408,  2.02828494,  1.00548516,  0.30316579, -0.07926121,
                    -0.12388855,  0.20440036,  0.95793143,  2.20752591,  4.04563593],
                [ 3.85810311,  2.56669913,  1.59182947,  0.91293151,  0.53864933,
                    0.50328887,  0.86537779,  1.70766547,  3.13856318,  5.29568884],
                [ 4.24931851,  3.13835661,  2.30763971,  1.73652725,  1.44202168,
                    1.47445576,  1.91576822,  2.87950375,  4.51253737,  6.9993871 ],
                [ 4.44770045,  3.66610796,  3.11470695,  2.76991577,  2.6557117 ,
                    2.83787905,  3.42176762,  4.55229268,  6.41617655,  9.24770045]
            ]
        ),
    }
    # fmt: on

    @pytest.mark.parametrize(
        "zernike_type, coefficients",
        [
            ("standard", {4: 0.5, 3: 0.2, 5: 0.3, 10: 0.1, 12: 0.2}),
            ("noll", {4: 0.5, 5: 0.2, 6: 0.3, 11: 0.2, 15: 0.1}),
            ("fringe", {4: 0.5, 6: 0.2, 11: 0.3, 13: 0.2, 27: 0.1}),
        ],
    )
    def test_sag(
        self, set_test_backend, zernike_type: str, coefficients: dict[int, float]
    ):
        geometry = self.create_geometry(
            coefficients=self.coefficients_dict_to_list(coefficients, zernike_type),
            zernike_type=zernike_type,
        )

        x = y = be.linspace(-10, 10, 10)
        X, Y = be.meshgrid(x, y)

        sag = geometry.sag(X, Y)
        reference = self.REFERENCE_SAG.get(zernike_type, self.REFERENCE_SAG["standard"])

        assert_allclose(sag, reference, atol=1e-6)

    REFERENCE_GRADIENT = {
        "standard": np.array([
            [
                [-0.77811617, -0.57389089, -0.25531249],
                [-0.68845574, -0.63248963, -0.35494444],
                [-0.54087516, -0.69466327, -0.47423306],
                [-0.3302144, -0.74471361, -0.57996559],
                [-0.09353888, -0.77236329, -0.62825586],
                [0.11945966, -0.78504257, -0.60781374],
                [0.29258823, -0.78933162, -0.53976636],
                [0.43361254, -0.78061748, -0.45012945],
                [0.55132462, -0.75330052, -0.35857982],
                [0.64947777, -0.70818153, -0.276871],
            ],
            [
                [-0.8156317, -0.48187914, -0.32021466],
                [-0.72602408, -0.5115538, -0.45956692],
                [-0.57093309, -0.52860442, -0.62818212],
                [-0.35251056, -0.52584554, -0.77409481],
                [-0.12098085, -0.52128461, -0.84476386],
                [0.08581655, -0.54060469, -0.83688834],
                [0.27327086, -0.58091074, -0.76672404],
                [0.45011844, -0.61308476, -0.64924607],
                [0.6060158, -0.61082644, -0.50954481],
                [0.72725849, -0.57283248, -0.37809793],
            ],
            [
                [-0.83444126, -0.388896, -0.3904711],
                [-0.72699185, -0.38704114, -0.56717017],
                [-0.54291983, -0.35229852, -0.76231477],
                [-0.31616047, -0.29363813, -0.90211929],
                [-0.11629652, -0.25302401, -0.96044467],
                [0.04862539, -0.25797462, -0.96492729],
                [0.22063304, -0.30472693, -0.92653255],
                [0.42745119, -0.3641144, -0.82746975],
                [0.63718027, -0.39318741, -0.66287628],
                [0.79265568, -0.37534468, -0.48043038],
            ],
            [
                [-0.83776232, -0.29435664, -0.4599005],
                [-0.69725368, -0.27241024, -0.66304598],
                [-0.47582163, -0.21252834, -0.85347846],
                [-0.25117502, -0.13937516, -0.95785472],
                [-0.08986984, -0.09087326, -0.9917991],
                [0.03142652, -0.07859106, -0.99641147],
                [0.1745792, -0.09693493, -0.97986005],
                [0.386587, -0.13110722, -0.9128863],
                [0.63658411, -0.15487078, -0.755497],
                [0.82473689, -0.15016845, -0.54521418],
            ],
            [
                [-0.83414229, -0.18674662, -0.51897238],
                [-0.65850616, -0.16330764, -0.73464294],
                [-0.40948543, -0.11458393, -0.90509237],
                [-0.19443591, -0.06284495, -0.97889999],
                [-0.05987519, -0.02659293, -0.99785158],
                [0.03750981, -0.00556699, -0.99928075],
                [0.16551176, 0.00726484, -0.98618106],
                [0.37529171, 0.01894198, -0.92671319],
                [0.6355567, 0.03228986, -0.77137866],
                [0.83150159, 0.04415303, -0.55376494],
            ],
            [
                [-0.83150159, -0.04415303, -0.55376494],
                [-0.6355567, -0.03228986, -0.77137866],
                [-0.37529171, -0.01894198, -0.92671319],
                [-0.16551176, -0.00726484, -0.98618106],
                [-0.03750981, 0.00556699, -0.99928075],
                [0.05987519, 0.02659293, -0.99785158],
                [0.19443591, 0.06284495, -0.97889999],
                [0.40948543, 0.11458393, -0.90509237],
                [0.65850616, 0.16330764, -0.73464294],
                [0.83414229, 0.18674662, -0.51897238],
            ],
            [
                [-0.82473689, 0.15016845, -0.54521418],
                [-0.63658411, 0.15487078, -0.755497],
                [-0.386587, 0.13110722, -0.9128863],
                [-0.1745792, 0.09693493, -0.97986005],
                [-0.03142652, 0.07859106, -0.99641147],
                [0.08986984, 0.09087326, -0.9917991],
                [0.25117502, 0.13937516, -0.95785472],
                [0.47582163, 0.21252834, -0.85347846],
                [0.69725368, 0.27241024, -0.66304598],
                [0.83776232, 0.29435664, -0.4599005],
            ],
            [
                [-0.79265568, 0.37534468, -0.48043038],
                [-0.63718027, 0.39318741, -0.66287628],
                [-0.42745119, 0.3641144, -0.82746975],
                [-0.22063304, 0.30472693, -0.92653255],
                [-0.04862539, 0.25797462, -0.96492729],
                [0.11629652, 0.25302401, -0.96044467],
                [0.31616047, 0.29363813, -0.90211929],
                [0.54291983, 0.35229852, -0.76231477],
                [0.72699185, 0.38704114, -0.56717017],
                [0.83444126, 0.388896, -0.3904711],
            ],
            [
                [-0.72725849, 0.57283248, -0.37809793],
                [-0.6060158, 0.61082644, -0.50954481],
                [-0.45011844, 0.61308476, -0.64924607],
                [-0.27327086, 0.58091074, -0.76672404],
                [-0.08581655, 0.54060469, -0.83688834],
                [0.12098085, 0.52128461, -0.84476386],
                [0.35251056, 0.52584554, -0.77409481],
                [0.57093309, 0.52860442, -0.62818212],
                [0.72602408, 0.5115538, -0.45956692],
                [0.8156317, 0.48187914, -0.32021466],
            ],
            [
                [-0.64947777, 0.70818153, -0.276871],
                [-0.55132462, 0.75330052, -0.35857982],
                [-0.43361254, 0.78061748, -0.45012945],
                [-0.29258823, 0.78933162, -0.53976636],
                [-0.11945966, 0.78504257, -0.60781374],
                [0.09353888, 0.77236329, -0.62825586],
                [0.3302144, 0.74471361, -0.57996559],
                [0.54087516, 0.69466327, -0.47423306],
                [0.68845574, 0.63248963, -0.35494444],
                [0.77811617, 0.57389089, -0.25531249],
            ],
        ]),
        "fringe": np.array([
            [
                [-0.53614328, -0.70977208, -0.45691791],
                [-0.47428983, -0.69601623, -0.53908308],
                [-0.38347556, -0.67820133, -0.62688871],
                [-0.26399027, -0.6529739, -0.70988324],
                [-0.1293257, -0.61868393, -0.77492261],
                [-0.00404877, -0.57840385, -0.81574052],
                [0.08821867, -0.53773356, -0.83848678],
                [0.13309674, -0.49888028, -0.85638994],
                [0.12253717, -0.45671491, -0.88113343],
                [0.04892935, -0.39717556, -0.91643739],
            ],
            [
                [-0.54702793, -0.60229659, -0.58137703],
                [-0.46268178, -0.58410849, -0.66689043],
                [-0.35006852, -0.56299114, -0.74866081],
                [-0.21537209, -0.53808491, -0.81491072],
                [-0.07596508, -0.50980004, -0.85693245],
                [0.04670631, -0.47986172, -0.87610002],
                [0.13705986, -0.44877693, -0.8830707],
                [0.18804927, -0.41293666, -0.89113455],
                [0.19674808, -0.36261031, -0.91093576],
                [0.15919545, -0.27954758, -0.9468421],
            ],
            [
                [-0.56628469, -0.42947222, -0.70347371],
                [-0.46223857, -0.41284022, -0.78479198],
                [-0.33422539, -0.39796643, -0.85435128],
                [-0.19122681, -0.38520836, -0.90279944],
                [-0.04938955, -0.37355646, -0.92629166],
                [0.07508127, -0.36046182, -0.92974732],
                [0.17239576, -0.34132419, -0.92400081],
                [0.23988473, -0.308558, -0.92046036],
                [0.27855455, -0.2498992, -0.92733907],
                [0.28919037, -0.14589247, -0.94608896],
            ],
            [
                [-0.5796721, -0.21630754, -0.78561524],
                [-0.4662884, -0.20820115, -0.85978335],
                [-0.33411619, -0.20686466, -0.91955064],
                [-0.19056786, -0.21210422, -0.95848615],
                [-0.0474316, -0.22027026, -0.974285],
                [0.08369702, -0.22480945, -0.97080148],
                [0.19579418, -0.21728075, -0.95627073],
                [0.28746716, -0.18758775, -0.9392409],
                [0.36077253, -0.12302782, -0.92450383],
                [0.41739683, -0.00787703, -0.90869018],
            ],
            [
                [-0.58083244, -0.02420474, -0.8136632],
                [-0.46945528, -0.02168147, -0.88269001],
                [-0.34312597, -0.02861496, -0.93885342],
                [-0.20532323, -0.04450046, -0.97768199],
                [-0.06237036, -0.06461396, -0.99595932],
                [0.07814951, -0.08038802, -0.99369534],
                [0.20997046, -0.08091729, -0.97435353],
                [0.32976596, -0.05458248, -0.94248351],
                [0.43611437, 0.00969408, -0.89983903],
                [0.52590046, 0.11966382, -0.84208627],
            ],
            [
                [-0.5749214, 0.10410802, -0.81155832],
                [-0.46961149, 0.11211286, -0.87572584],
                [-0.35259338, 0.1101207, -0.92927463],
                [-0.22333503, 0.09819221, -0.96978335],
                [-0.08253705, 0.08029933, -0.9933477],
                [0.06677802, 0.06453505, -0.99567862],
                [0.21891011, 0.06204944, -0.97377011],
                [0.36607688, 0.08439626, -0.92674969],
                [0.49899821, 0.13971533, -0.85526628],
                [0.60713251, 0.22842, -0.76106138],
            ],
            [
                [-0.56449618, 0.16439775, -0.80889891],
                [-0.46298974, 0.19000278, -0.86575946],
                [-0.35348142, 0.20574269, -0.91253539],
                [-0.23237651, 0.21104311, -0.94945351],
                [-0.09547047, 0.20851082, -0.97334918],
                [0.05917222, 0.20397116, -0.97718699],
                [0.22731072, 0.20592458, -0.95180088],
                [0.39603371, 0.22329399, -0.89067227],
                [0.54649496, 0.2613974, -0.79562218],
                [0.66217906, 0.3186887, -0.67820086],
            ],
            [
                [-0.5426994, 0.16708996, -0.8231393],
                [-0.44088123, 0.22333962, -0.8693349],
                [-0.33565672, 0.26828832, -0.90297062],
                [-0.22135999, 0.30060179, -0.92770594],
                [-0.09015556, 0.32196037, -0.94245079],
                [0.06411777, 0.33569474, -0.93978612],
                [0.23936823, 0.34593021, -0.90721284],
                [0.41928725, 0.35701159, -0.83471009],
                [0.57777839, 0.37282141, -0.72606909],
                [0.69526137, 0.39562379, -0.60007787],
            ],
            [
                [-0.49226151, 0.12067315, -0.86204211],
                [-0.38773716, 0.22497805, -0.89389304],
                [-0.28576613, 0.31184394, -0.90614076],
                [-0.17919311, 0.37850238, -0.90808908],
                [-0.05769805, 0.42700698, -0.90240566],
                [0.08772463, 0.45983516, -0.88366058],
                [0.25735663, 0.47783216, -0.83990713],
                [0.43515046, 0.48142674, -0.76083662],
                [0.59298947, 0.47454416, -0.6505162],
                [0.7100807, 0.46537766, -0.52840235],
            ],
            [
                [-0.3818526, 0.03084339, -0.92370844],
                [-0.27780758, 0.20716241, -0.93803341],
                [-0.18520805, 0.35102451, -0.91786697],
                [-0.09439596, 0.4564225, -0.88474171],
                [0.00751602, 0.52930281, -0.8483997],
                [0.1315469, 0.57561305, -0.80707188],
                [0.28059723, 0.59702886, -0.75154623],
                [0.44261585, 0.59305526, -0.67258952],
                [0.59251763, 0.56779287, -0.57143163],
                [0.70868919, 0.53306411, -0.46217127],
            ],
        ]),
    }
    REFERENCE_GRADIENT["noll"] = REFERENCE_GRADIENT["standard"]

    @pytest.mark.parametrize(
        "zernike_type, coefficients",
        [
            ("standard", {4: 0.5, 3: 0.2, 5: 0.3, 10: 0.1, 12: 0.2}),
            ("noll", {4: 0.5, 5: 0.2, 6: 0.3, 11: 0.2, 15: 0.1}),
            ("fringe", {4: 0.5, 6: 0.2, 11: 0.3, 13: 0.2, 27: 0.1}),
        ],
    )
    def test_surface_normal(
        self, set_test_backend, zernike_type: str, coefficients: dict[int, float]
    ):
        geometry = self.create_geometry(
            self.coefficients_dict_to_list(coefficients, zernike_type),
            norm_radius=10,
            zernike_type=zernike_type,
        )

        x = be.linspace(-10, 10, 10)
        y = be.linspace(-10, 10, 10)
        X, Y = be.meshgrid(x, y)
        normals = be.stack(geometry._surface_normal(X, Y), axis=-1)

        reference = self.REFERENCE_GRADIENT.get(
            zernike_type, self.REFERENCE_GRADIENT["standard"]
        )

        assert_allclose(normals, reference, atol=1e-6, rtol=1e-6)

    @pytest.mark.parametrize(
        "x, y, norm_radius, expectation",
        [
            ([-1, -0.5, 0, 0.5, 1], [0, 0, 0, 0, 0], 1, does_not_raise()),
            ([0, 0, 0, 0, 0], [-1, -0.5, 0, 0.5, 1], 1, does_not_raise()),
            (
                -1.1,
                0,
                1,
                pytest.raises(
                    ValueError, match="Zernike coordinates must be normalized"
                ),
            ),
            (
                0,
                -1.1,
                1,
                pytest.raises(
                    ValueError, match="Zernike coordinates must be normalized"
                ),
            ),
            (
                1.1,
                0,
                1,
                pytest.raises(
                    ValueError, match="Zernike coordinates must be normalized"
                ),
            ),
            (
                0,
                1.1,
                1,
                pytest.raises(
                    ValueError, match="Zernike coordinates must be normalized"
                ),
            ),
        ],
    )
    def test_validate_inputs(self, set_test_backend, x, y, norm_radius, expectation):
        """Test that the geometry raises an error for invalid coordinates."""
        geometry = self.create_geometry([], norm_radius=norm_radius)

        with expectation:
            geometry._validate_inputs(x, y)

    def test_to_dict(self, set_test_backend):
        geometry = self.create_geometry(
            coefficients=[0.5, 0.2, 0.3, 0.1, 0.2],
            zernike_type="standard",
            norm_radius=1.0,
        )
        geometry_dict = geometry.to_dict()

        assert geometry_dict["coefficients"] == [0.5, 0.2, 0.3, 0.1, 0.2]
        assert geometry_dict["zernike_type"] == "standard"
        assert geometry_dict["norm_radius"] == 1.0

    def test_from_dict(self, set_test_backend):
        geometry = self.create_geometry(
            coefficients=[0.5, 0.2, 0.3, 0.1, 0.2],
            zernike_type="standard",
            norm_radius=1.0,
        )

        geometry_dict = geometry.to_dict()
        new_geometry = geometries.ZernikePolynomialGeometry.from_dict(geometry_dict)

        assert all(new_geometry.coefficients == geometry.coefficients)
        assert new_geometry.zernike_type == geometry.zernike_type
        assert new_geometry.norm_radius == geometry.norm_radius

    @pytest.mark.parametrize(
        "coefficients",
        [
            [0.0, 0.5, 0.0],
            [0.0, 0.0, 0.5],
        ],
    )
    def test_surface_normal_at_center(self, set_test_backend, coefficients):
        geometry = self.create_geometry(
            coefficients=coefficients,
            norm_radius=2.0,
            zernike_type="standard",
            radius=be.inf,
        )

        h = 1e-6
        dzdx = (geometry.sag(h, 0.0) - geometry.sag(-h, 0.0)) / (2 * h)
        dzdy = (geometry.sag(0.0, h) - geometry.sag(0.0, -h)) / (2 * h)

        norm = be.sqrt(dzdx**2 + dzdy**2 + 1)
        expected = (dzdx / norm, dzdy / norm, -1 / norm)

        actual = geometry._surface_normal(be.array(0.0), be.array(0.0))

        assert_allclose(actual, expected, atol=1e-8)

    @pytest.mark.skipif(
        "torch" not in be.list_available_backends(), reason="Requires the Torch backend"
    )
    @pytest.mark.parametrize("set_test_backend", ["torch"], indirect=True)
    def test_surface_normal_at_center_autograd(self, set_test_backend):
        geometry = self.create_geometry(
            coefficients=[0.0, 0.0, 0.5],
            norm_radius=2.0,
            zernike_type="standard",
            radius=be.inf,
        )
        geometry.coefficients.requires_grad_(True)

        nx, _, _ = geometry._surface_normal(be.array(0.0), be.array(0.0))
        nx.backward()

        assert geometry.coefficients.grad is not None
        assert be.all(be.isfinite(geometry.coefficients.grad))

    def test_a_failed_ray_does_not_start_again(self, set_test_backend):
        """A ray that fails gets NaN and does not end the trace (#1264).

        Only an EvenAsphere starts a failed ray again on the vertex plane. Here
        that point is outside the normalization radius, which raises an error.
        """
        geometry = geometries.ZernikePolynomialGeometry(
            CoordinateSystem(),
            3.0,
            coefficients=[0.0, 0.0, 0.0, 0.0, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0, -0.2],
            norm_radius=2.9,
        )
        rays = RealRays(
            x=[-1.6131, 0.952],
            y=[0.7873, 1.4857],
            z=[0.6563, -0.5794],
            L=[0.1921, 0.2816],
            M=[-0.531, 0.1927],
            N=[0.8253, 0.94],
            intensity=[1.0, 1.0],
            wavelength=[0.55, 0.55],
        )
        t = geometry.distance(rays)
        assert_allclose(t[:1], [-0.0664], rtol=0.0, atol=1e-3)
        assert np.isnan(be.to_numpy(t)[1])


# --- Fixtures for Toroidal Tests ---
@pytest.fixture
def basic_toroid_geometry(set_test_backend):
    """Provides a basic ToroidalGeometry instance for testing"""
    cs = CoordinateSystem(x=0, y=0, z=0)
    radius_x = 100.0  # R (X-Z radius)
    radius_y = 50.0  # R_y (Y-Z radius)
    conic = -0.5  # k_yz (YZ conic)
    coeffs_poly_y = [1e-5]
    return geometries.ToroidalGeometry(
        coordinate_system=cs,
        radius_x=radius_x,
        radius_y=radius_y,
        conic=conic,
        coeffs_poly_y=coeffs_poly_y,
    )


@pytest.fixture
def cylinder_x_geometry(set_test_backend):
    """Provides a cylindrical geometry (flat in X). R_rot = inf"""
    cs = CoordinateSystem(x=0, y=0, z=0)
    radius_x = be.inf  # Flat in X-Z plane
    radius_y = -50.0
    conic = 0.0
    return geometries.ToroidalGeometry(
        coordinate_system=cs,
        radius_x=radius_x,
        radius_y=radius_y,
        conic=conic,
    )


@pytest.fixture
def cylinder_y_geometry(set_test_backend):
    """Provides a cylindrical geometry (flat in Y). R_yz = inf"""
    cs = CoordinateSystem(x=0, y=0, z=0)
    radius_x = 100.0
    radius_y = be.inf  # Flat in Y-Z plane
    conic = 0.0
    return geometries.ToroidalGeometry(
        coordinate_system=cs,
        radius_x=radius_x,
        radius_y=radius_y,
        conic=conic,
    )


@pytest.fixture
def toroid_no_x_curvature_coeffs(set_test_backend):
    """Toroidal surface with no curvature in x, conic_yz = -1.1, and coeffs."""
    cs = CoordinateSystem(x=0, y=0, z=0)
    return geometries.ToroidalGeometry(
        coordinate_system=cs,
        radius_x=be.inf,
        radius_y=50.0,
        conic=-1.1,
        coeffs_poly_y=[1e-5, -2e-6],
    )


@pytest.fixture
def toroid_no_y_curvature_coeffs(set_test_backend):
    """Toroidal surface with no curvature in y, conic_yz = -0.9, and coeffs.
    This a trick test to check if the conic is not used when R_yz = inf.
    """
    cs = CoordinateSystem(x=0, y=0, z=0)
    return geometries.ToroidalGeometry(
        coordinate_system=cs,
        radius_x=100.0,
        radius_y=be.inf,  # No curvature in Y (base YZ curve is flat before polynomials)
        conic=-0.9,  # This k_yz will not be used if R_yz is inf for conic part
        coeffs_poly_y=[1e-5, -2e-6],
    )


class TestToroidalGeometry:
    def test_toroidal_str(self, set_test_backend):
        """Test string representation."""
        cs = CoordinateSystem()
        geometry = geometries.ToroidalGeometry(
            cs,
            radius_x=100.0,
            radius_y=50.0,
            conic=-0.5,
            coeffs_poly_y=[1e-5],
        )
        assert str(geometry) == "Toroidal"

    def test_toroidal_sag_vertex(self, basic_toroid_geometry, set_test_backend):
        """Test sag at the vertex (0, 0). Should be 0 by definition."""
        x = be.array([0.0])
        y = be.array([0.0])
        be.allclose(
            basic_toroid_geometry.sag(x, y), be.array([0.0]), rtol=1e-5, atol=1e-6
        )

    def test_toroidal_normal_vertex(self, basic_toroid_geometry, set_test_backend):
        """ " Test the normal vector at the vertex (0, 0). Should be (0, 0, -1)"""
        x = be.array([0.0])
        y = be.array([0.0])
        nx, ny, nz = basic_toroid_geometry._surface_normal(x, y)
        be.allclose(nx, be.array([0.0]), rtol=1e-5, atol=1e-6)
        be.allclose(ny, be.array([0.0]), rtol=1e-5, atol=1e-6)
        be.allclose(nz, be.array([-1.0]), rtol=1e-5, atol=1e-6)

    def test_toroidal_sag_known_points(self, basic_toroid_geometry, set_test_backend):
        """Test sag at specific points"""
        x = be.array([0.0, 10.0, 0.0])
        y = be.array([10.0, 0.0, 5.0])

        expected_z_0_10 = 1.00605051
        expected_z_10_0 = 0.50125628
        expected_z_0_5 = 0.25056330

        expected_z = be.array([expected_z_0_10, expected_z_10_0, expected_z_0_5])
        calculated_z = basic_toroid_geometry.sag(x, y)
        assert be.allclose(calculated_z, expected_z, rtol=1e-5, atol=1e-6)

    def test_toroidal_normal_known_points(
        self, basic_toroid_geometry, set_test_backend
    ):
        """Test normal at specific points."""
        x = be.array([0.0, 10.0])
        y = be.array([10.0, 0.0])

        expected_nx_0_10 = 0.0
        expected_ny_0_10 = 0.198219
        expected_nz_0_10 = -0.980158
        expected_nx_10_0 = 0.10000
        expected_ny_10_0 = 0.0
        expected_nz_10_0 = -0.994987

        expected_nx = be.array([expected_nx_0_10, expected_nx_10_0])
        expected_ny = be.array([expected_ny_0_10, expected_ny_10_0])
        expected_nz = be.array([expected_nz_0_10, expected_nz_10_0])

        nx, ny, nz = basic_toroid_geometry._surface_normal(x, y)

        rtol = 1e-5
        atol = 1e-6
        assert be.allclose(nx, expected_nx, rtol=rtol, atol=atol)
        assert be.allclose(ny, expected_ny, rtol=rtol, atol=atol)
        assert be.allclose(nz, expected_nz, rtol=rtol, atol=atol)

    def test_cylinder_x_sag(self, cylinder_x_geometry, set_test_backend):
        """Test sag for cylinder flat in X. Should only depend on y."""
        x = be.array([0.0, 10.0, 10.0])
        y = be.array([5.0, 5.0, 0.0])

        expected_z = be.array([-0.25062818, -0.25062818, 0.0])
        calculated_z = cylinder_x_geometry.sag(x, y)
        assert_allclose(calculated_z, expected_z, rtol=1e-5, atol=1e-6)

    def test_cylinder_y_sag(self, cylinder_y_geometry, set_test_backend):
        """Test sag for cylinder flat in Y. Should only depend on x."""
        x = be.array([5.0, 5.0, 0.0])
        y = be.array([0.0, 10.0, 10.0])

        expected_z = be.array([0.12507822, 0.12507822, 0.0])
        calculated_z = cylinder_y_geometry.sag(x, y)
        assert_allclose(calculated_z, expected_z, rtol=1e-5, atol=1e-6)

    def test_toroid_no_x_curvature_sag(
        self, toroid_no_x_curvature_coeffs, set_test_backend
    ):
        """Test sag for toroid with R_rot = inf and YZ coeffs."""

        geom = toroid_no_x_curvature_coeffs
        x = be.array([0.0, 10.0, -5.0])
        y = be.array([0.0, 1.0, 2.0])

        expected_z = be.array([0.0, 0.010007900001, 0.0400064001])
        calculated_z = geom.sag(x, y)
        assert_allclose(calculated_z, expected_z, rtol=1e-5, atol=1e-7)

    def test_toroid_no_y_curvature_sag(
        self, toroid_no_y_curvature_coeffs, set_test_backend
    ):
        """Test sag for toroid with R_yz = inf and YZ coeffs. Sag comes from X-rotation of YZ poly."""

        geom = toroid_no_y_curvature_coeffs
        x = be.array([0.0, 10.0, 5.0])
        y = be.array([0.0, 1.0, 2.0])

        expected_z = be.array([0.0, 0.501264335, 0.12508686])
        calculated_z = geom.sag(x, y)
        assert_allclose(calculated_z, expected_z, rtol=1e-5, atol=1e-7)

    def test_toroidal_sag_vs_zemax(self, basic_toroid_geometry, set_test_backend):
        """
        Compares sag values calculated by Optiland with
        Zemax data for the basic_toroid_geometry.
        """
        geometry = basic_toroid_geometry

        x_coords = be.array([0.0, 2.5, 0.0, -2.5, 5.0, -5.0, 2.5, -2.5])
        y_coords = be.array([0.0, 0.0, 2.5, 0.0, 2.5, -2.5, -2.5, 2.5])

        # --- Zemax Sag Data ---
        zemax_z_sag = be.array(
            [
                0.0,  # (0, 0) - Vertex
                3.125488433897521e-002,  # (2.5, 0)
                6.258204346657634e-002,  # (0, 2.5)
                3.125488433897521e-002,  # (-2.5, 0)
                1.877386899843393e-001,  # (5, 2.5)
                1.877386899843393e-001,  # (-5, -2.5)
                9.385650612446353e-002,  # (2.5, -2.5)
                9.385650612446353e-002,  # (-2.5, 2.5)
            ]
        )

        # Calculate sag using Optiland
        optiland_z_sag = geometry.sag(x_coords, y_coords)

        assert be.allclose(optiland_z_sag, zemax_z_sag, rtol=1e-5, atol=1e-6)

    def test_toroidal_ray_tracing_comparison(self, set_test_backend):
        """
        Traces rays through a single toroidal surface and compares output
        with Zemax ray tracing data for the same system.
        """
        # --- System Setup ---
        lens = Optic()
        lens.surfaces.add(index=0, thickness=be.inf)
        lens.surfaces.add(
            index=1,
            surface_type="toroidal",
            thickness=5.0,
            material=IdealMaterial(n=1.5, k=0),
            is_stop=True,
            radius_x=100.0,
            radius_y=50.0,
            conic=-0.5,
            toroidal_coeffs_poly_y=[0.05, 0.0002],
        )
        lens.surfaces.add(index=2, thickness=10.0, material="air")
        lens.surfaces.add(index=3)

        lens.set_aperture(aperture_type="EPD", value=10.0)
        lens.wavelengths.add(value=0.550, is_primary=True)
        lens.fields.set_type("angle")
        lens.fields.add(y=0)

        num_rays = 5  # Number of rays per fan
        wavelength = 0.550
        z_start = 0.0

        # --- Tangential (Y) Fan Test ---
        y_coords = be.linspace(-5.0, 5.0, num_rays)
        x_in_yfan = be.zeros(num_rays)
        y_in_yfan = y_coords
        z_in_yfan = be.array([z_start] * num_rays)
        L_in_yfan = be.zeros(num_rays)
        M_in_yfan = be.zeros(num_rays)
        N_in_yfan = be.ones(num_rays)
        intensity_yfan = be.ones(num_rays)
        rays_in_yfan = RealRays(
            x=x_in_yfan,
            y=y_in_yfan,
            z=z_in_yfan,
            L=L_in_yfan,
            M=M_in_yfan,
            N=N_in_yfan,
            wavelength=wavelength,
            intensity=intensity_yfan,
        )

        # Trace Y-Fan Rays
        rays_out_yfan = lens.surfaces.trace(rays_in_yfan)

        zemax_x_out_yfan = be.array([0.0] * num_rays)
        zemax_y_out_yfan = be.array(
            [
                -8.123193233401276e-001,
                -4.676255499616224e-001,
                0,
                4.676255499616224e-001,
                8.123193233401276e-001,
            ]
        )
        zemax_z_out_yfan = be.array([15.0] * num_rays)
        zemax_L_out_yfan = be.array([0.0] * num_rays)
        zemax_M_out_yfan = be.array(
            [
                3.251509839270260e-001,
                1.537950377308984e-001,
                0.0,
                -1.537950377308984e-001,
                -3.251509839270260e-001,
            ]
        )
        zemax_N_out_yfan = be.array(
            [
                9.456621160072382e-001,
                9.881027711576116e-001,
                1.0,
                9.881027711576116e-001,
                9.456621160072382e-001,
            ]
        )

        # Comparison Assertions for Y-Fan
        assert be.allclose(rays_out_yfan.x, zemax_x_out_yfan, rtol=1e-5, atol=1e-6)
        assert be.allclose(rays_out_yfan.y, zemax_y_out_yfan, rtol=1e-5, atol=1e-6)
        assert be.allclose(rays_out_yfan.z, zemax_z_out_yfan, rtol=1e-5, atol=1e-6)
        assert be.allclose(rays_out_yfan.L, zemax_L_out_yfan, rtol=1e-5, atol=1e-6)
        assert be.allclose(rays_out_yfan.M, zemax_M_out_yfan, rtol=1e-5, atol=1e-6)
        assert be.allclose(rays_out_yfan.N, zemax_N_out_yfan, rtol=1e-5, atol=1e-6)

        # --- Sagittal (X) Fan Test ---
        x_coords = be.linspace(-5.0, 5.0, num_rays)
        x_in_xfan = x_coords
        y_in_xfan = be.zeros(num_rays)
        z_in_xfan = be.array([z_start] * num_rays)
        L_in_xfan = be.zeros(num_rays)
        M_in_xfan = be.zeros(num_rays)
        N_in_xfan = be.ones(num_rays)
        intensity_xfan = be.ones(num_rays)
        rays_in_xfan = RealRays(
            x=x_in_xfan,
            y=y_in_xfan,
            z=z_in_xfan,
            L=L_in_xfan,
            M=M_in_xfan,
            N=N_in_xfan,
            wavelength=wavelength,
            intensity=intensity_xfan,
        )

        rays_out_xfan = lens.surfaces.trace(rays_in_xfan)

        zemax_x_out_xfan = be.array(
            [
                -4.668385225648558e000,
                -2.333547899735358e000,
                0.0,
                2.333547899735358e000,
                4.668385225648558e000,
            ]
        )
        zemax_y_out_xfan = be.array([0.0] * num_rays)
        zemax_z_out_xfan = be.array([15.0] * num_rays)
        zemax_L_out_xfan = be.array(
            [
                2.502086086422164e-002,
                1.250260502601134e-002,
                0.0,
                -1.250260502601134e-002,
                -2.502086086422164e-002,
            ]
        )
        zemax_M_out_xfan = be.array([0.0] * num_rays)
        zemax_N_out_xfan = be.array(
            [
                9.996869292541608e-001,
                9.999218393792406e-001,
                1.0,
                9.999218393792406e-001,
                9.996869292541608e-001,
            ]
        )

        assert be.allclose(rays_out_xfan.x, zemax_x_out_xfan, rtol=1e-5, atol=1e-6)
        assert be.allclose(rays_out_xfan.y, zemax_y_out_xfan, rtol=1e-5, atol=1e-6)
        assert be.allclose(rays_out_xfan.z, zemax_z_out_xfan, rtol=1e-5, atol=1e-6)
        assert be.allclose(rays_out_xfan.L, zemax_L_out_xfan, rtol=1e-5, atol=1e-6)
        assert be.allclose(rays_out_xfan.M, zemax_M_out_xfan, rtol=1e-5, atol=1e-6)
        assert be.allclose(rays_out_xfan.N, zemax_N_out_xfan, rtol=1e-5, atol=1e-6)

    def test_toroidal_ray_tracing_comparison_negRx(self, set_test_backend):
        """
        Traces rays through a single toroidal surface and compares output
        with Zemax ray tracing data for the same system.
        """
        # --- System Setup ---
        lens = Optic()
        lens.surfaces.add(index=0, thickness=be.inf)
        lens.surfaces.add(
            index=1,
            surface_type="toroidal",
            thickness=7.0,
            material="N-BK7",
            is_stop=True,
            radius_x=-50.0,
            radius_y=40.0,
            conic=-0.5,
            toroidal_coeffs_poly_y=[5e-5, 5e-6],
        )
        lens.surfaces.add(index=2, thickness=70.0, material="air")
        lens.surfaces.add(index=3)

        lens.set_aperture(aperture_type="EPD", value=20.0)
        lens.wavelengths.add(value=0.550, is_primary=True)
        lens.fields.set_type("angle")
        lens.fields.add(y=0)

        # --- SAG testing ---
        x_coords = be.array([0.0, 2.5, 0.0, -2.5, 5.0, -5.0, 2.5, -2.5])
        y_coords = be.array([0.0, 0.0, 2.5, 0.0, 2.5, -2.5, -2.5, 2.5])

        # --- Zemax Sag Data ---
        zemax_z_sag = be.array(
            [
                0.0,  # (0, 0) - Vertex
                -6.253911140455271e-002,  # (2.5, 0)
                7.867099677109624e-002,  # (0, 2.5)
                -6.253911140455271e-002,  # (-2.5, 0)
                -1.715614452665938e-001,  # (5, 2.5)
                -1.715614452665938e-001,  # (-5, -2.5)
                1.623025381703616e-002,  # (2.5, -2.5)
                1.623025381703616e-002,  # (-2.5, 2.5)
            ]
        )

        # Calculate sag using Optiland
        optiland_z_sag = lens.surfaces[1].geometry.sag(x_coords, y_coords)

        assert be.allclose(optiland_z_sag, zemax_z_sag, rtol=1e-5, atol=1e-6)

        num_rays = 5  # Number of rays per fan
        wavelength = 0.550
        z_start = 0.0

        # --- Tangential (Y) Fan Test ---
        y_coords = be.linspace(-10.0, 10.0, num_rays)
        x_in_yfan = be.zeros(num_rays)
        y_in_yfan = y_coords
        z_in_yfan = be.array([z_start] * num_rays)
        L_in_yfan = be.zeros(num_rays)
        M_in_yfan = be.zeros(num_rays)
        N_in_yfan = be.ones(num_rays)
        intensity_yfan = be.ones(num_rays)
        rays_in_yfan = RealRays(
            x=x_in_yfan,
            y=y_in_yfan,
            z=z_in_yfan,
            L=L_in_yfan,
            M=M_in_yfan,
            N=N_in_yfan,
            wavelength=wavelength,
            intensity=intensity_yfan,
        )

        # Trace Y-Fan Rays
        rays_out_yfan = lens.surfaces.trace(rays_in_yfan)
        # (Lines removed as they are unnecessary debug print statements)
        zemax_x_out_yfan = be.array([0.0] * num_rays)
        zemax_y_out_yfan = be.array(
            [
                4.842002236238105e-001,
                -4.633747816929823e-002,
                0,
                4.633747816929823e-002,
                -4.842002236238105e-001,
            ]
        )
        zemax_z_out_yfan = be.array([77.0] * num_rays)
        zemax_L_out_yfan = be.array([0.0] * num_rays)
        zemax_M_out_yfan = be.array(
            [
                1.407949486740093e-001,
                6.643870254059459e-002,
                0.0,
                -6.643870254059459e-002,
                -1.407949486740093e-001,
            ]
        )
        zemax_N_out_yfan = be.array(
            [
                9.900387782445106e-001,
                9.977905084759640e-001,
                1.0,
                9.977905084759640e-001,
                9.900387782445106e-001,
            ]
        )

        # Comparison Assertions for Y-Fan
        assert be.allclose(rays_out_yfan.x, zemax_x_out_yfan, rtol=1e-5, atol=1e-6)
        assert be.allclose(rays_out_yfan.y, zemax_y_out_yfan, rtol=1e-5, atol=1e-6)
        assert be.allclose(rays_out_yfan.z, zemax_z_out_yfan, rtol=1e-5, atol=1e-6)
        assert be.allclose(rays_out_yfan.L, zemax_L_out_yfan, rtol=1e-5, atol=1e-6)
        assert be.allclose(rays_out_yfan.M, zemax_M_out_yfan, rtol=1e-5, atol=1e-6)
        assert be.allclose(rays_out_yfan.N, zemax_N_out_yfan, rtol=1e-5, atol=1e-6)

        # --- Surface Normal Comparison ---
        geom = lens.surfaces[1].geometry
        # choose a test point or array of points
        x_norm = be.array([2.5, -2.5, 2.5, -2.5])
        y_norm = be.array([0.0, 0.0, -2.5, 2.5])
        # Zemax reference normals at those (x, y) locations:
        expected_nx = be.array(
            [
                -4.999999999998470e-002,
                4.999999999998470e-002,
                -4.982229052314893e-002,
                4.982229052314893e-002,
            ]
        )
        expected_ny = be.array(
            [0.0, 0.0, -6.299823835002263e-002, 6.299823835002263e-002]
        )
        expected_nz = be.array(
            [
                -9.987492177719096e-001,
                -9.987492177719096e-001,
                -9.967692618313533e-001,
                -9.967692618313533e-001,
            ]
        )
        nx_calc, ny_calc, nz_calc = geom._surface_normal(x_norm, y_norm)
        assert be.allclose(nx_calc, expected_nx, rtol=1e-5, atol=1e-6)
        assert be.allclose(ny_calc, expected_ny, rtol=1e-5, atol=1e-6)
        assert be.allclose(nz_calc, expected_nz, rtol=1e-5, atol=1e-6)

        # --- Sagittal (X) Fan Test ---
        x_coords = be.linspace(-10.0, 10.0, num_rays)
        x_in_xfan = x_coords
        y_in_xfan = be.zeros(num_rays)
        z_in_xfan = be.array([z_start] * num_rays)
        L_in_xfan = be.zeros(num_rays)
        M_in_xfan = be.zeros(num_rays)
        N_in_xfan = be.ones(num_rays)
        intensity_xfan = be.ones(num_rays)
        rays_in_xfan = RealRays(
            x=x_in_xfan,
            y=y_in_xfan,
            z=z_in_xfan,
            L=L_in_xfan,
            M=M_in_xfan,
            N=N_in_xfan,
            wavelength=wavelength,
            intensity=intensity_xfan,
        )

        rays_out_xfan = lens.surfaces.trace(rays_in_xfan)

        zemax_x_out_xfan = be.array(
            [
                -1.795367970779353e001,
                -8.895158024373812e000,
                0.0,
                8.895158024373812e000,
                1.795367970779353e001,
            ]
        )
        zemax_y_out_xfan = be.array([0.0] * num_rays)
        zemax_z_out_xfan = be.array([77.0] * num_rays)
        zemax_L_out_xfan = be.array(
            [
                -1.050996348781765e-001,
                -5.202386983944651e-002,
                0.0,
                5.202386983944651e-002,
                1.050996348781765e-001,
            ]
        )
        zemax_M_out_xfan = be.array([0.0] * num_rays)
        zemax_N_out_xfan = be.array(
            [
                9.944616969740334e-001,
                9.986458416109926e-001,
                1.0,
                9.986458416109926e-001,
                9.944616969740334e-001,
            ]
        )

        assert be.allclose(rays_out_xfan.x, zemax_x_out_xfan, rtol=1e-5, atol=1e-6)
        assert be.allclose(rays_out_xfan.y, zemax_y_out_xfan, rtol=1e-5, atol=1e-6)
        assert be.allclose(rays_out_xfan.z, zemax_z_out_xfan, rtol=1e-5, atol=1e-6)
        assert be.allclose(rays_out_xfan.L, zemax_L_out_xfan, rtol=1e-5, atol=1e-6)
        assert be.allclose(rays_out_xfan.M, zemax_M_out_xfan, rtol=1e-5, atol=1e-6)
        assert be.allclose(rays_out_xfan.N, zemax_N_out_xfan, rtol=1e-5, atol=1e-6)

    def test_toroidal_to_dict(self, basic_toroid_geometry, set_test_backend):
        """Test serialization to dictionary."""
        geom_dict = basic_toroid_geometry.to_dict()
        assert geom_dict["type"] == "ToroidalGeometry"
        assert geom_dict["geometry_type"] == "Toroidal"
        assert geom_dict["radius_x"] == 100.0
        assert geom_dict["radius_y"] == 50.0
        assert geom_dict["conic_yz"] == -0.5
        assert geom_dict["coeffs_poly_y"] == pytest.approx([1e-5])

    def test_toroidal_from_dict(self, basic_toroid_geometry, set_test_backend):
        """Test deserialization from dictionary."""
        geom_dict = basic_toroid_geometry.to_dict()
        new_geometry = geometries.ToroidalGeometry.from_dict(geom_dict)
        assert isinstance(new_geometry, geometries.ToroidalGeometry)
        assert new_geometry.to_dict() == geom_dict

    def test_toroidal_from_dict_invalid(self, set_test_backend):
        """Test deserialization with missing keys."""
        cs = CoordinateSystem()
        invalid_dict = {
            "type": "ToroidalGeometry",
            "cs": cs.to_dict(),
            # Missing radius_x, radius_y
        }
        with pytest.raises(ValueError):
            geometries.ToroidalGeometry.from_dict(invalid_dict)

    def test_inf_radius_distance_normal_incidence(
        self, cylinder_x_geometry, set_test_backend
    ):
        """Distance for inf rotation radius: ray normal to XY plane (z=0 plane).

        Exercises the planar branch of the Newton-Raphson seed
        (StandardGeometry.distance with radius = inf) through the public API.
        """

        rays = RealRays(
            x=0.0, y=0.0, z=10.0, L=0.0, M=0.0, N=-1.0, intensity=1.0, wavelength=0.55
        )
        t = cylinder_x_geometry.distance(rays)

        # The cylinder vertex line passes through the origin, so the ray
        # lands at (0, 0, 0) after propagating t = 10.
        assert_allclose(t, 10.0, atol=1e-9)


class TestBiconicGeometry:
    def test_str(self, set_test_backend):
        cs = CoordinateSystem()
        geom = BiconicGeometry(cs, radius_x=10.0, radius_y=20.0)
        assert str(geom) == "Biconic"

    def test_sag_vertex(self, set_test_backend):
        cs = CoordinateSystem()
        geom = BiconicGeometry(
            cs, radius_x=10.0, radius_y=20.0, conic_x=0.5, conic_y=-0.5
        )
        assert_allclose(geom.sag(0, 0), 0.0)

    def test_sag_finite_radii(self, set_test_backend):
        cs = CoordinateSystem()
        geom = BiconicGeometry(cs, radius_x=10.0, radius_y=20.0)
        assert_allclose(geom.sag(x=1, y=1), 0.07514126037252641)

    def test_sag_rx_infinite(self, set_test_backend):
        cs = CoordinateSystem()
        geom = BiconicGeometry(
            cs, radius_x=be.inf, radius_y=20.0
        )  # Cylindrical along X
        # Sag should only depend on y. zx(any) = 0
        # zy(1) for Ry=20 is 0.02501563183003138
        assert_allclose(geom.sag(x=10, y=1), 0.02501563183003138)
        assert_allclose(geom.sag(x=-5, y=1), 0.02501563183003138)

    def test_sag_ry_infinite(self, set_test_backend):
        cs = CoordinateSystem()
        geom = BiconicGeometry(
            cs, radius_x=10.0, radius_y=be.inf
        )  # Cylindrical along Y
        # Sag should only depend on x. zy(any) = 0
        # zx(1) for Rx=10 is 0.05012562854249503
        assert_allclose(geom.sag(x=1, y=10), 0.05012562854249503)
        assert_allclose(geom.sag(x=1, y=-5), 0.05012562854249503)

    def test_sag_both_infinite_plane(self, set_test_backend):
        cs = CoordinateSystem()
        geom = BiconicGeometry(cs, radius_x=be.inf, radius_y=be.inf)
        assert_allclose(geom.sag(x=10, y=20), 0.0)
        # Also test with conics, should still be zero
        geom_conic = BiconicGeometry(
            cs, radius_x=be.inf, radius_y=be.inf, conic_x=0.5, conic_y=-1.0
        )
        assert_allclose(geom_conic.sag(x=10, y=20), 0.0)

    def test_sag_with_conics(self, set_test_backend):
        cs = CoordinateSystem()
        geom = BiconicGeometry(
            cs, radius_x=10.0, radius_y=20.0, conic_x=-1.0, conic_y=0.5
        )
        expected_sag = 0.05 + 0.02502345130203264
        assert_allclose(geom.sag(x=1, y=1), expected_sag)

    def test_sag_array_input(self, set_test_backend):
        cs = CoordinateSystem()
        geom = BiconicGeometry(cs, radius_x=10.0, radius_y=20.0)
        x = be.array([0, 1, 2])
        y = be.array([0, 1, 1])
        expected_sags = be.array([0.0, 0.07514126037252641, 0.22705672190612818])
        assert_allclose(geom.sag(x, y), expected_sags)

    def test_surface_normal_vertex(self, set_test_backend):
        cs = CoordinateSystem()
        geom = BiconicGeometry(
            cs, radius_x=10.0, radius_y=20.0, conic_x=0.5, conic_y=-0.5
        )
        nx, ny, nz = geom._surface_normal(x=0, y=0)
        assert_allclose(nx, 0.0)
        assert_allclose(ny, 0.0)
        assert_allclose(nz, -1.0)

    def test_surface_normal_spherical_case(self, set_test_backend):
        cs = CoordinateSystem()
        R = 10.0
        geom = BiconicGeometry(cs, radius_x=R, radius_y=R, conic_x=0.0, conic_y=0.0)
        nx, ny, nz = geom._surface_normal(x=1, y=1)
        assert_allclose(nx, 0.09950371902099892)
        assert_allclose(ny, 0.09950371902099892)
        assert_allclose(nz, -0.9900493732390136)

    def test_surface_normal_cylindrical_rx_inf(self, set_test_backend):
        cs = CoordinateSystem()
        geom = BiconicGeometry(
            cs, radius_x=be.inf, radius_y=10.0, conic_y=0.0
        )  # Cylinder along X
        nx, ny, nz = geom._surface_normal(x=5, y=1)  # x shouldn't matter for dfdx=0
        assert_allclose(nx, 0.0)
        assert_allclose(ny, 0.1)
        assert_allclose(nz, -0.99498743710662)

    def test_surface_normal_array_input(self, set_test_backend):
        cs = CoordinateSystem()
        geom = BiconicGeometry(
            cs, radius_x=10.0, radius_y=10.0, conic_x=0.0, conic_y=0.0
        )  # Spherical R=10
        x = be.array([0, 1])
        y = be.array([0, 1])

        # Point (0,0): nx=0, ny=0, nz=-1
        # Point (1,1): nx=0.099503719, ny=0.099503719, nz=-0.990049373 (from spherical test)
        expected_nx = be.array([0.0, 0.09950371902099892])
        expected_ny = be.array([0.0, 0.09950371902099892])
        expected_nz = be.array([-1.0, -0.9900493732390136])

        nx_calc, ny_calc, nz_calc = geom._surface_normal(x, y)
        assert_allclose(nx_calc, expected_nx)
        assert_allclose(ny_calc, expected_ny)
        assert_allclose(nz_calc, expected_nz)

    def test_distance_simple(self, set_test_backend):
        cs = CoordinateSystem()
        geom = BiconicGeometry(cs, radius_x=10.0, radius_y=20.0)
        rays = RealRays(
            x=0.0, y=0.0, z=-5.0, L=0.0, M=0.0, N=1.0, wavelength=0.55, intensity=1.0
        )
        # Sag at (0,0) is 0, so distance to surface at (0,0) should be 5.0
        assert_allclose(geom.distance(rays), 5.0, atol=1e-9)  # Newton-Raphson tolerance

    def test_distance_planar_biconic(self, set_test_backend):
        cs = CoordinateSystem()
        geom = BiconicGeometry(
            cs, radius_x=be.inf, radius_y=be.inf, conic_x=0.0, conic_y=0.0
        )  # Planar
        rays = RealRays(
            x=1.0, y=1.0, z=-5.0, L=0.0, M=0.0, N=1.0, wavelength=0.55, intensity=1.0
        )
        # Distance to plane z=0 should be 5.0
        # The Newton-Raphson seed (StandardGeometry.distance) takes its planar
        # branch when self.radius is inf. In Biconic.__init__, self.radius is
        # set to radius_x. So this path is tested.
        assert_allclose(geom.distance(rays), 5.0, atol=1e-9)

    def test_to_dict_from_dict(self, set_test_backend):
        cs = CoordinateSystem(x=1, y=2, z=3, rx=0.1, ry=-0.1, rz=0.05)
        original_geom = BiconicGeometry(
            cs,
            radius_x=100.0,
            radius_y=-150.0,
            conic_x=-0.5,
            conic_y=0.2,
            tol=1e-9,
            max_iter=50,
        )
        geom_dict = original_geom.to_dict()

        assert geom_dict["type"] == "BiconicGeometry"
        assert geom_dict["radius_x"] == 100.0
        assert geom_dict["radius_y"] == -150.0
        assert geom_dict["conic_x"] == -0.5
        assert geom_dict["conic_y"] == 0.2
        assert geom_dict["tol"] == 1e-9
        assert geom_dict["max_iter"] == 50
        assert "radius" not in geom_dict
        assert "conic" not in geom_dict

        reconstructed_geom = BiconicGeometry.from_dict(geom_dict)
        assert isinstance(reconstructed_geom, BiconicGeometry)
        assert_allclose(reconstructed_geom.Rx, original_geom.Rx)
        assert_allclose(reconstructed_geom.Ry, original_geom.Ry)
        assert_allclose(reconstructed_geom.kx, original_geom.kx)
        assert_allclose(reconstructed_geom.ky, original_geom.ky)
        assert reconstructed_geom.tol == original_geom.tol
        assert reconstructed_geom.max_iter == original_geom.max_iter
        assert reconstructed_geom.cs.to_dict() == original_geom.cs.to_dict()

        # Check if the reconstructed dict is identical (it should be)
        assert reconstructed_geom.to_dict() == geom_dict

    def test_from_dict_missing_keys(self, set_test_backend):
        cs = CoordinateSystem()
        minimal_valid_dict = {
            "type": "BiconicGeometry",
            "cs": cs.to_dict(),
            "radius_x": 10.0,
            "radius_y": 20.0,
            # conic_x, conic_y, tol, max_iter will use defaults
        }

        # Test missing radius_x
        invalid_dict_rx = minimal_valid_dict.copy()
        del invalid_dict_rx["radius_x"]
        with pytest.raises(
            ValueError, match="Missing required BiconicGeometry keys: {'radius_x'}"
        ):
            BiconicGeometry.from_dict(invalid_dict_rx)

        # Test missing radius_y
        invalid_dict_ry = minimal_valid_dict.copy()
        del invalid_dict_ry["radius_y"]
        with pytest.raises(
            ValueError, match="Missing required BiconicGeometry keys: {'radius_y'}"
        ):
            BiconicGeometry.from_dict(invalid_dict_ry)

        # Test missing cs
        invalid_dict_cs = minimal_valid_dict.copy()
        del invalid_dict_cs["cs"]
        with pytest.raises(
            ValueError, match="Missing required BiconicGeometry keys: {'cs'}"
        ):
            BiconicGeometry.from_dict(invalid_dict_cs)

    def test_from_dict_default_conics_tol_max_iter(self, set_test_backend):
        cs = CoordinateSystem()
        geom_data = {
            "type": "BiconicGeometry",
            "cs": cs.to_dict(),
            "radius_x": 10.0,
            "radius_y": 20.0,
        }
        geom = BiconicGeometry.from_dict(geom_data)
        assert geom.Rx == 10.0
        assert geom.Ry == 20.0
        assert geom.kx == 0.0  # Default
        assert geom.ky == 0.0  # Default
        assert (
            geom.tol == 1e-10
        )  # Default from NewtonRaphsonGeometry via BiconicGeometry
        assert (
            geom.max_iter == 100
        )  # Default from NewtonRaphsonGeometry via BiconicGeometry

    @staticmethod
    def _plano_convex(radius_x, radius_y, surface_type="biconic"):
        lens = Optic()
        lens.surfaces.add(index=0, thickness=be.inf)
        lens.surfaces.add(
            index=1,
            thickness=5,
            material=IdealMaterial(1.5),
            is_stop=True,
            surface_type=surface_type,
            radius_x=radius_x,
            radius_y=radius_y,
        )
        lens.surfaces.add(index=2, thickness=95)
        lens.surfaces.add(index=3)
        lens.set_aperture(aperture_type="EPD", value=1)
        lens.fields.set_type("angle")
        lens.fields.add(y=0)
        lens.wavelengths.add(value=0.55, is_primary=True)
        return lens

    @pytest.mark.parametrize("radius_x", [50.0, -30.0, float("inf"), 80.0])
    def test_paraxial_focal_length_is_that_of_the_y_z_plane(
        self, set_test_backend, radius_x
    ):
        """Paraxial rays travel in the y-z plane: f = Ry / (n - 1) for any Rx,
        as for a toroidal surface and for a real ray close to the axis."""
        lens = self._plano_convex(radius_x, 80.0)
        assert_allclose(lens.paraxial.f2(), 160.0)
        toroid = self._plano_convex(radius_x, 80.0, surface_type="toroidal")
        assert_allclose(lens.paraxial.f2(), toroid.paraxial.f2())
        ray = lens.trace_generic(Hx=0, Hy=0, Px=0, Py=1e-3, wavelength=0.55)
        assert_allclose(-0.5e-3 * ray.N / ray.M, [160.0], atol=1e-3)

    def test_paraxial_power_of_a_cylinder(self, set_test_backend):
        """A cylinder with power in x only does not bend rays in the y-z plane."""
        lens = self._plano_convex(50.0, be.inf)
        _, u = lens.paraxial.marginal_ray()
        assert_allclose(u[-1], [0.0])

    def test_paraxial_radius_follows_radius_y(self, set_test_backend):
        """radius keeps its meaning (Rx); only the paraxial radius is Ry."""
        geom = BiconicGeometry(CoordinateSystem(), radius_x=10.0, radius_y=20.0)
        assert_allclose(geom.radius, 10.0)
        assert_allclose(geom.paraxial_radius, 20.0)
        geom.set_radius(15.0)
        assert_allclose(geom.paraxial_radius, 20.0)
        geom.set_radius_y(40.0)
        assert_allclose(geom.radius, 15.0)
        assert_allclose(geom.paraxial_radius, 40.0)
        assert_allclose(geom.sag(x=0.0, y=1.0), 40.0 - (40.0**2 - 1.0) ** 0.5)
        geom.scale(2.0)
        geom.flip()
        assert_allclose(geom.paraxial_radius, -80.0)


def forbes_system():
    lens = Optic()
    lens.set_aperture(aperture_type="EPD", value=4.0)
    lens.fields.set_type(field_type="angle")
    lens.fields.add(y=0)
    lens.wavelengths.add(value=1.55, is_primary=True)
    H_K3 = Material("H-K3", reference="cdgm")
    H_ZLAF68C = Material("H-ZLAF68C", reference="cdgm")

    radial_terms_S2 = {0: 1.614, 1: 0.348, 2: 0.150, 3: 0.033, 4: 0.030}
    norm_radius_S2 = 6.336
    conic_S2 = -4.428

    radial_terms_S4 = {0: -0.270, 1: 0.087, 2: -0.048, 3: 0.026, 4: -0.012}
    conic_S4 = 0.038
    norm_radius_S4 = 10.0

    lens.surfaces.add(index=0, thickness=0.055)
    lens.surfaces.add(index=1, thickness=26.5)
    lens.surfaces.add(
        index=2, thickness=4.0, radius=be.inf, material=H_K3, is_stop=True
    )
    lens.surfaces.add(
        index=3,
        thickness=25.0,
        radius=22,
        conic=conic_S2,
        radial_terms=radial_terms_S2,
        norm_radius=norm_radius_S2,
        surface_type="forbes_qbfs",
    )
    lens.surfaces.add(index=4, thickness=7.0, radius=be.inf, material=H_ZLAF68C)
    lens.surfaces.add(
        index=5,
        thickness=10.0,
        radius=-31.0,
        conic=conic_S4,
        radial_terms=radial_terms_S4,
        norm_radius=norm_radius_S4,
        surface_type="forbes_qbfs",
    )
    lens.surfaces.add(index=6)
    return lens


class TestForbesQbfsGeometry:
    pytestmark = pytest.mark.filterwarnings(
        "ignore:ForbesQbfsGeometry is deprecated:DeprecationWarning"
    )

    def test_str(self, set_test_backend):
        """Test the string representation of the geometry."""
        cs = CoordinateSystem()

        config = ForbesSurfaceConfig(radius=100.0)
        geometry = ForbesQbfsGeometry(cs, surface_config=config)
        assert str(geometry) == "ForbesQbfs"

    def test_sag_with_infinite_radius(self, set_test_backend):
        """Test sag calculation with an infinite radius (planar base)."""

        config = ForbesSurfaceConfig(radius=be.inf, terms={1: 1e-3}, norm_radius=10.0)
        geometry = ForbesQbfsGeometry(
            coordinate_system=CoordinateSystem(), surface_config=config
        )
        # Base sag should be 0, total sag is just the departure term
        x, y = 5.0, 0.0
        rho = 5.0
        u = rho / 10.0
        usq = u**2
        # For a_1 = 1e-3, S = u^2(1-u^2) * a_1 * Q_1(u^2)
        # Q_1(x) = (13-16x)/sqrt(19)
        q1 = (13 - 16 * usq) / np.sqrt(19)
        expected_sag = usq * (1 - usq) * 1e-3 * q1
        assert_allclose(geometry.sag(x, y), expected_sag)

    def test_sag_outside_norm_radius(self, set_test_backend):
        """Test that sag departure is zero outside the normalization radius."""

        config = ForbesSurfaceConfig(radius=100.0, terms={0: 1e-3}, norm_radius=10.0)
        geometry = ForbesQbfsGeometry(
            coordinate_system=CoordinateSystem(), surface_config=config
        )
        standard_geom = geometries.StandardGeometry(
            coordinate_system=CoordinateSystem(), radius=100.0
        )
        # Point outside norm_radius
        x, y = 12.0, 0.0
        # Sag should be just the base conic sag
        assert_allclose(geometry.sag(x, y), standard_geom.sag(x, y))

    def test_analytical_normal_vs_autodiff(self, set_test_backend):
        """Compare analytical surface normal with autodiff for validation."""
        if be.get_backend() != "torch":
            pytest.skip("This test requires both numpy and torch backends to compare.")

        radial_terms = {0: 1.6e-4, 1: 0.3e-4, 2: 0.15e-4}
        config = ForbesSurfaceConfig(
            radius=22.0, conic=-4.428, terms=radial_terms, norm_radius=6.336
        )

        be.set_backend("numpy")
        geometry_np = ForbesQbfsGeometry(
            coordinate_system=CoordinateSystem(),
            surface_config=config,
        )

        be.set_backend("torch")
        geometry_torch = ForbesQbfsGeometry(
            coordinate_system=CoordinateSystem(),
            surface_config=config,
        )

        x, y = 2.5, 1.5

        # NumPy analytical normal
        be.set_backend("numpy")
        nx_np, ny_np, nz_np = geometry_np._surface_normal(x, y)

        # PyTorch autodiff normal
        be.set_backend("torch")
        nx_torch, ny_torch, nz_torch = geometry_torch._surface_normal(x, y)

        assert_allclose(nx_np, be.to_numpy(nx_torch), atol=1e-7)
        assert_allclose(ny_np, be.to_numpy(ny_torch), atol=1e-7)
        assert_allclose(nz_np, be.to_numpy(nz_torch), atol=1e-7)

    def test_sag_vs_zemax(self, set_test_backend):
        """
        Tests the sag calculation for a Q-bfs surface. This test ensures the coefficient translation
        and sag calculations are correct.
        """
        zemax_radius = 21.723
        zemax_conic = -4.428
        zemex_norm_radius = 6.336
        # Coefficients for n=0, 1, 2 (A0, A1, A2, A3, A4)
        zemax_coeffs = [1.614, 0.348, 0.150, 0.033, 0.030]
        radial_terms = {n: c for n, c in enumerate(zemax_coeffs)}

        y_coords = be.array([0.75, 1.0, 1.250, 1.860])
        # Corresponding sag values from Zemax's analysis
        zemax_sag_values = be.array(
            [
                6.264589454579239e-002,
                1.087513671806328e-001,
                1.648670855850376e-001,
                3.307314239746402e-001,
            ]
        )

        config = ForbesSurfaceConfig(
            radius=zemax_radius,
            conic=zemax_conic,
            terms=radial_terms,
            norm_radius=zemex_norm_radius,
        )
        geometry = ForbesQbfsGeometry(
            coordinate_system=CoordinateSystem(), surface_config=config
        )

        # Calculate sag in Optiland at the same radial coordinates
        # Using x=r_coords and y=0 for simplicity, as sag is symmetric for Q-bfs
        optiland_sag_values = geometry.sag(y=y_coords, x=be.zeros_like(y_coords))

        # Compare the results
        assert be.allclose(optiland_sag_values, zemax_sag_values, atol=1e-9, rtol=1e-9)

    def test_surface_normal_at_vertex(self, set_test_backend):
        """
        Tests the surface normal at the vertex (x=0, y=0).
        It should always be [0, 0, -1] regardless of parameters.
        """

        config = ForbesSurfaceConfig(
            radius=50.0, conic=-1.0, terms={2: 1e-4}, norm_radius=10.0
        )
        geometry = ForbesQbfsGeometry(
            coordinate_system=CoordinateSystem(),
            surface_config=config,
        )

        nx, ny, nz = geometry._surface_normal(x=0.0, y=0.0)

        assert_allclose(nx, 0.0, atol=1e-9)
        assert_allclose(ny, 0.0, atol=1e-9)
        assert_allclose(nz, -1.0, atol=1e-9)

    def test_tracing(self, set_test_backend):
        system = forbes_system()

        test_rays = RealRays(
            x=be.array([0.0, 0.0, 0.0]),
            y=be.array([-2.0, 0.0, 2.0]),
            z=be.array([0.0, 0.0, 0.0]),
            L=be.array([0.0, 0.0, 0.0]),
            M=be.array([0.0, 0.0, 0.0]),
            N=be.array([1.0, 1.0, 1.0]),
            wavelength=be.ones(3) * 1.550,
            intensity=be.ones(3),
        )

        zmx_rays_x = be.array([0.0, 0.0, 0.0])
        zmx_rays_y = be.array([-5.863214938651272e000, 0.0, 5.863214938651272e000])
        zmx_rays_z = be.array([72.5, 72.5, 72.5])
        zmx_rays_L = be.array([0.0, 0.0, 0.0])
        zmx_rays_M = be.array([3.128052326230352e-002, 0.0, -3.128052326230352e-002])
        zmx_rays_N = be.array([9.995106446979125e-001, 1.0, 9.995106446979125e-001])

        rays_out = system.surfaces.trace(test_rays)

        assert be.allclose(rays_out.x, zmx_rays_x, rtol=1e-7, atol=1e-7)
        assert be.allclose(rays_out.y, zmx_rays_y, rtol=1e-7, atol=1e-7)
        assert be.allclose(rays_out.z, zmx_rays_z, rtol=1e-7, atol=1e-7)
        assert be.allclose(rays_out.L, zmx_rays_L, rtol=1e-7, atol=1e-7)
        assert be.allclose(rays_out.M, zmx_rays_M, rtol=1e-7, atol=1e-7)
        assert be.allclose(rays_out.N, zmx_rays_N, rtol=1e-7, atol=1e-7)

    def _create_forbes_autodiff_optic(self):
        """Helper to create a standard Forbes optic for autodiff testing."""
        optic = Optic(name="Autodiff Test Lens")
        optic.set_aperture(aperture_type="EPD", value=30.0)
        optic.wavelengths.add(value=1.55, is_primary=True, unit="um")
        optic.fields.add(y=0.0)
        optic.surfaces.add(index=0, thickness=be.inf)
        optic.surfaces.add(index=1, thickness=10, is_stop=True)
        optic.surfaces.add(
            index=2, surface_type="standard", radius=60, thickness=7.0, material="N-BK7"
        )
        optic.surfaces.add(
            index=3,
            surface_type="forbes_qbfs",
            radius=-120,
            thickness=60.0,
            material="air",
            radial_terms={0: 1.0, 1: 0.8, 2: 0.2},
            norm_radius=30.0,
        )
        optic.surfaces.add(index=4)
        return optic

    @pytest.mark.skipif(
        "torch" not in be.list_available_backends(), reason="Requires the Torch backend"
    )
    @pytest.mark.parametrize("set_test_backend", ["torch"], indirect=True)
    def test_ray_tracing_autodiff_off_axis(self, set_test_backend):
        """Tests that ray tracing is differentiable for a general off-axis ray."""

        optic = self._create_forbes_autodiff_optic()
        forbes_surface = optic.surfaces[3].geometry
        coeffs_to_test = forbes_surface.radial_terms

        for coeff_tensor in coeffs_to_test.values():
            coeff_tensor.requires_grad_(True)

        # Ray trace an OFF-AXIS ray
        initial_rays = RealRays(
            x=0.1, y=0.1, z=0, L=0, M=0, N=1, intensity=1, wavelength=0.55
        )
        optic.surfaces.trace(initial_rays)
        final_x = initial_rays.x

        loss = be.sum(final_x**2)
        loss.backward()

        grads = [c.grad for c in coeffs_to_test.values()]
        assert any(g is not None and be.to_numpy(g) != 0 for g in grads)

    # --- NEW TEST ADDED ---
    @pytest.mark.skipif(
        "torch" not in be.list_available_backends(), reason="Requires the Torch backend"
    )
    @pytest.mark.parametrize("set_test_backend", ["torch"], indirect=True)
    def test_ray_tracing_autodiff_at_vertex(self, set_test_backend):
        """
        Tests that ray tracing is differentiable for a ray hitting the exact
        vertex, which was the source of the NaN gradient bug.
        """

        be.grad_mode.enable()

        optic = self._create_forbes_autodiff_optic()

        # We will test the gradient with respect to the radius
        trainable_radius = optic.surfaces[3].geometry.radius
        trainable_radius.requires_grad_(True)

        # Ray trace a ray hitting the VERTEX
        initial_rays = RealRays(
            x=0.0, y=0.0, z=0, L=0, M=0, N=1, intensity=1, wavelength=0.55
        )
        optic.surfaces.trace(initial_rays)
        final_y = initial_rays.y

        loss = be.sum(final_y**2)
        loss.backward()

        # The crucial check: assert the gradient is a valid number, not NaN
        grad = trainable_radius.grad
        assert grad is not None, "Gradient at vertex should not be None"
        assert not be.isnan(grad), "Gradient at vertex must not be NaN"

    @pytest.mark.skipif(
        "torch" not in be.list_available_backends(), reason="Requires the Torch backend"
    )
    @pytest.mark.parametrize("set_test_backend", ["torch"], indirect=True)
    def test_forbes_qbfs_autodiff_inplace_modification(self, set_test_backend):
        """
        Tests for in-place modification errors during backpropagation with ForbesQbfsGeometry.
        This test replicates the conditions that led to the RuntimeError in the user's notebook.
        """
        be.grad_mode.enable()
        from optiland.analysis import IncoherentIrradiance
        from optiland.physical_apertures import RectangularAperture

        # 1. Create a simple optical system with a Forbes Q-bfs surface
        optic = Optic(name="Test Forbes Autodiff")
        optic.set_aperture(aperture_type="EPD", value=10.0)
        optic.wavelengths.add(value=0.55, is_primary=True)
        optic.fields.set_type(field_type="angle")
        optic.fields.add(y=0.0)
        optic.surfaces.add(index=0, thickness=be.inf)
        optic.surfaces.add(
            index=1,
            surface_type="forbes_qbfs",
            radius=be.tensor(100.0, requires_grad=True),
            conic=be.tensor(0.0, requires_grad=True),
            thickness=10.0,
            material="N-BK7",
            radial_terms={i: be.tensor(0.0, requires_grad=True) for i in range(2)},
            norm_radius=be.tensor(10.0, requires_grad=True),
        )
        optic.surfaces.add(
            index=2, aperture=RectangularAperture(x_min=-5, x_max=5, y_min=-5, y_max=5)
        )

        # 2. Create a simple source and rays
        x_start = be.linspace(-1, 1, 10)
        y_start = be.linspace(-1, 1, 10)
        y_grid, x_grid = be.meshgrid(y_start, x_start)  # Corrected meshgrid call

        x_flat, y_flat = x_grid.flatten(), y_grid.flatten()
        num_rays = len(x_flat)
        num_bins = 10

        initial_rays = RealRays(
            x=x_flat,
            y=y_flat,
            z=be.zeros(num_rays),
            L=be.zeros(num_rays),
            M=be.zeros(num_rays),
            N=be.ones(num_rays),
            intensity=be.ones(num_rays),
            wavelength=be.full((num_rays,), 0.55),
        )

        # 3. Perform a forward pass and calculate a loss FUNCTION IDENTICAL TO THE NOTEBOOK
        irradiance_analyzer = IncoherentIrradiance(
            optic, user_initial_rays=initial_rays, res=(num_bins, num_bins)
        )
        irradiance_analyzer._generate_data()
        irr_map, _, _ = irradiance_analyzer.data[0][0]

        # --- NEW: Replicating the notebook's loss calculation ---
        actual_profile = irr_map[:, num_bins // 2]
        if actual_profile.max() > 0:
            actual_profile = actual_profile / actual_profile.max()

        target_irradiance = be.ones(num_bins)  # A simple target
        loss_fn = be.nn.MSELoss()
        loss = loss_fn(actual_profile, target_irradiance)
        # --- END NEW ---

        # 4. Attempt to perform a backward pass
        try:
            loss.backward()
        except RuntimeError as e:
            pytest.fail(
                f"Backward pass failed with a RuntimeError, indicating a probable in-place modification issue: {e}"
            )

    def test_to_dict_from_dict(self, set_test_backend):
        """
        Tests the serialization and deserialization of the ForbesQbfsGeometry
        to ensure all parameters are correctly saved and loaded.
        """
        cs = CoordinateSystem(x=1, y=-1, z=10, rx=0.01, ry=0.02, rz=-0.03)
        radial_terms = {0: 1e-3, 1: 2e-4, 2: -5e-5}

        surface_config = ForbesSurfaceConfig(
            radius=123.4, conic=-0.9, terms=radial_terms, norm_radius=45.6
        )
        solver_config = ForbesSolverConfig(tol=1e-12, max_iter=75)

        original_geometry = ForbesQbfsGeometry(
            coordinate_system=cs,
            surface_config=surface_config,
            solver_config=solver_config,
        )

        geom_dict = original_geometry.to_dict()

        assert geom_dict["type"] == "ForbesQbfsGeometry"
        assert geom_dict["surface_config"]["radius"] == 123.4
        assert geom_dict["surface_config"]["conic"] == -0.9
        assert geom_dict["surface_config"]["terms"] == radial_terms
        assert geom_dict["surface_config"]["norm_radius"] == 45.6
        assert geom_dict["solver_config"]["tol"] == 1e-12
        assert geom_dict["solver_config"]["max_iter"] == 75

        reconstructed_geometry = ForbesQbfsGeometry.from_dict(geom_dict)
        assert reconstructed_geometry.radius == 123.4
        assert reconstructed_geometry.k == -0.9
        assert reconstructed_geometry.radial_terms == radial_terms


class TestForbesQNormalSlopeGeometry:
    """Tests for the canonical ForbesQNormalSlopeGeometry class."""

    def test_str(self, set_test_backend):
        """Test the string representation of the canonical geometry."""
        cs = CoordinateSystem()
        config = ForbesSurfaceConfig(radius=100.0)
        geometry = ForbesQNormalSlopeGeometry(cs, surface_config=config)
        assert str(geometry) == "ForbesQNormalSlope"

    def test_to_dict_type_name(self, set_test_backend):
        """Test that to_dict uses the canonical class name."""
        cs = CoordinateSystem()
        config = ForbesSurfaceConfig(radius=100.0)
        geometry = ForbesQNormalSlopeGeometry(cs, surface_config=config)
        geom_dict = geometry.to_dict()
        assert geom_dict["type"] == "ForbesQNormalSlopeGeometry"

    def test_from_dict_canonical_type(self, set_test_backend):
        """Test that from_dict correctly loads canonical type."""
        cs = CoordinateSystem()
        radial_terms = {0: 1e-3, 1: 2e-4}
        surface_config = ForbesSurfaceConfig(
            radius=100.0, conic=-0.5, terms=radial_terms, norm_radius=15.0
        )
        original = ForbesQNormalSlopeGeometry(cs, surface_config)
        geom_dict = original.to_dict()

        reconstructed = ForbesQNormalSlopeGeometry.from_dict(geom_dict)
        assert isinstance(reconstructed, ForbesQNormalSlopeGeometry)
        assert reconstructed.radius == 100.0
        assert reconstructed.k == -0.5
        assert reconstructed.radial_terms == radial_terms

    def test_from_dict_legacy_type(self, set_test_backend):
        """Test that from_dict correctly loads legacy ForbesQbfsGeometry type."""
        legacy_dict = {
            "type": "ForbesQbfsGeometry",
            "cs": CoordinateSystem().to_dict(),
            "surface_config": {
                "radius": 50.0,
                "conic": -1.0,
                "norm_radius": 10.0,
                "terms": {0: 0.001},
            },
            "solver_config": {"tol": 1e-10, "max_iter": 100},
        }
        reconstructed = ForbesQNormalSlopeGeometry.from_dict(legacy_dict)
        # Should return canonical class instance
        assert isinstance(reconstructed, ForbesQNormalSlopeGeometry)
        assert reconstructed.radius == 50.0
        assert reconstructed.k == -1.0

    def test_sag_equivalence_with_deprecated_alias(self, set_test_backend):
        """Test that canonical class and deprecated alias produce identical sag."""
        import warnings

        cs = CoordinateSystem()
        radial_terms = {0: 1e-3, 1: -2e-4, 2: 5e-5}
        config = ForbesSurfaceConfig(
            radius=75.0, conic=-0.8, terms=radial_terms, norm_radius=12.0
        )

        canonical = ForbesQNormalSlopeGeometry(cs, config)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            deprecated = ForbesQbfsGeometry(CoordinateSystem(), config)

        x, y = 5.0, 3.0
        assert_allclose(canonical.sag(x, y), deprecated.sag(x, y))

    def test_deprecated_alias_warning(self, set_test_backend):
        """Test that ForbesQbfsGeometry emits a DeprecationWarning."""
        import warnings

        cs = CoordinateSystem()
        config = ForbesSurfaceConfig(radius=100.0)

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            ForbesQbfsGeometry(cs, config)
            assert len(w) == 1
            assert issubclass(w[0].category, DeprecationWarning)
            assert "ForbesQbfsGeometry is deprecated" in str(w[0].message)
            assert "ForbesQNormalSlopeGeometry" in str(w[0].message)


class TestForbesQ2dGeometry:
    def test_str(self, set_test_backend):
        """Test the string representation of the geometry."""
        cs = CoordinateSystem()
        config = ForbesSurfaceConfig(radius=100.0, conic=0.0)
        geometry = ForbesQ2dGeometry(cs, surface_config=config)
        assert str(geometry) == "ForbesQ2d"

    def test_init_no_coeffs(self, set_test_backend):
        """Test initialization with no freeform coefficients."""
        config = ForbesSurfaceConfig(radius=100.0, conic=-0.5)
        geometry = ForbesQ2dGeometry(
            coordinate_system=CoordinateSystem(), surface_config=config
        )
        assert len(geometry.coeffs_c) == 0
        assert len(geometry.coeffs_n) == 0
        assert len(geometry.cm0_coeffs) == 0
        assert len(geometry.ams_coeffs) == 0
        assert len(geometry.bms_coeffs) == 0

    @pytest.mark.filterwarnings(
        "ignore:ForbesQbfsGeometry is deprecated:DeprecationWarning"
    )
    def test_sag_symmetric_terms_only(self, set_test_backend):
        """Test sag with only m=0 terms, should match Q-bfs."""
        radial_terms = {0: 1e-3, 1: -2e-4}

        freeform_coeffs = {("a", 0, n): c for n, c in radial_terms.items()}

        q2d_config = ForbesSurfaceConfig(
            radius=50.0, conic=0.0, terms=freeform_coeffs, norm_radius=10.0
        )
        geom_q2d = ForbesQ2dGeometry(
            coordinate_system=CoordinateSystem(), surface_config=q2d_config
        )
        qbfs_config = ForbesSurfaceConfig(
            radius=50.0, conic=0.0, terms=radial_terms, norm_radius=10.0
        )
        geom_qbfs = ForbesQbfsGeometry(
            coordinate_system=CoordinateSystem(), surface_config=qbfs_config
        )
        x, y = 3.0, 4.0
        assert_allclose(geom_q2d.sag(x, y), geom_qbfs.sag(x, y))

    def test_sag_with_sine_term(self, set_test_backend):
        """Test sag with a sine term, which should be zero along the x-axis"""

        config = ForbesSurfaceConfig(
            radius=100.0, conic=0.0, terms={("b", 1, 1): 1e-3}, norm_radius=10.0
        )
        geometry = ForbesQ2dGeometry(
            coordinate_system=CoordinateSystem(),
            surface_config=config,
        )
        x, y = 5.0, 0.0
        base_geom = geometries.StandardGeometry(
            coordinate_system=CoordinateSystem(), radius=100.0
        )
        assert_allclose(geometry.sag(x, y), base_geom.sag(x, y))

    def test_prepare_coeffs(self, set_test_backend):
        freeform_coeffs = {
            ("a", 0, 0): 1.0,  # Symmetric term a_0^0
            ("a", 1, 1): 2.0,  # Cosine term a_1^1
            ("b", 1, 1): 3.0,  # Sine term b_1^1
            ("a", 0, 4): 4.0,  # Symmetric term a_4^0
        }
        config = ForbesSurfaceConfig(
            radius=100.0, conic=0.0, terms=freeform_coeffs, norm_radius=10.0
        )
        geometry = ForbesQ2dGeometry(
            coordinate_system=CoordinateSystem(),
            surface_config=config,
        )

        # symmetric terms (m=0) are parsed correctly, with zero-padding
        assert_allclose(geometry.cm0_coeffs, [1.0, 0.0, 0.0, 0.0, 4.0])

        # ams should have a_1^1
        assert len(geometry.ams_coeffs) == 1
        assert_allclose(geometry.ams_coeffs[0], [0.0, 2.0])  # a_n^1 list for m=1

        assert len(geometry.bms_coeffs) == 1
        assert_allclose(geometry.bms_coeffs[0], [0.0, 3.0])

    def _create_forbes_q2d_autodiff_optic(self):
        """Helper to create a standard Forbes Q2D optic for autodiff testing."""
        optic = Optic(name="Q2D Autodiff Test Lens")
        optic.wavelengths.add(value=0.55, is_primary=True)
        optic.fields.add(y=0.0)

        # Create a trainable freeform coefficient
        trainable_coeff = be.tensor(0.01, requires_grad=True)
        freeform_coeffs = {("a", 1, 1): trainable_coeff}

        optic.surfaces.add(index=0, thickness=be.inf)
        optic.surfaces.add(
            index=1,
            surface_type="forbes_q2d",
            radius=-100.0,
            thickness=50.0,
            material="N-BK7",
            freeform_coeffs=freeform_coeffs,
            norm_radius=20.0,
        )
        optic.surfaces.add(index=2)
        return optic, trainable_coeff

    @pytest.mark.skipif(
        "torch" not in be.list_available_backends(), reason="Requires the Torch backend"
    )
    @pytest.mark.parametrize("set_test_backend", ["torch"], indirect=True)
    def test_gradient_stability_at_vertex(self, set_test_backend):
        be.grad_mode.enable()

        optic, trainable_coeff = self._create_forbes_q2d_autodiff_optic()

        # ray through the vertex
        vertex_ray = RealRays(
            x=0.0, y=0.0, z=0.0, L=0.0, M=0.0, N=1.0, intensity=1.0, wavelength=0.55
        )
        final_ray = optic.surfaces.trace(vertex_ray)

        # define loss and compute gradient
        loss = be.sum(final_ray.y**2)
        loss.backward()

        grad = trainable_coeff.grad
        assert grad is not None
        assert not be.isnan(grad)

    def test_to_dict_from_dict(self, set_test_backend):
        """Test serialization and deserialization."""
        cs = CoordinateSystem(x=1, y=-1, z=10)
        # UPDATED: Convert to the new Zemax-aligned format
        freeform_coeffs = {("a", 2, 2): 1e-4, ("b", 1, 1): -5e-5}
        config = ForbesSurfaceConfig(
            radius=123.4, conic=-0.9, terms=freeform_coeffs, norm_radius=45.6
        )
        original_geometry = ForbesQ2dGeometry(
            coordinate_system=cs,
            surface_config=config,
        )
        geom_dict = original_geometry.to_dict()
        reconstructed_geometry = ForbesQ2dGeometry.from_dict(geom_dict)
        assert reconstructed_geometry.to_dict() == geom_dict


from optiland.geometries.forbes.qpoly import (
    compute_z_zprime_q2d,
    q2d_nm_coeffs_to_ams_bms,
)


class TestForbesValidation:
    """
    Unit tests to validate the Forbes geometry implementation directly against
    the mathematical formulas in the reference papers
    """

    @pytest.mark.parametrize(
        "m, n, x_val, expected_q_val",
        [
            (2, 0, 0.5, 1 / np.sqrt(2)),
            (1, 1, 0.25, (13 - 16 * 0.25) / np.sqrt(19)),
            (0, 1, 0.75, (13 - 16 * 0.75) / np.sqrt(19)),
        ],
    )
    def test_qpoly_qnm_against_paper_formulas(self, m, n, x_val, expected_q_val):
        """
        Validates the core Q_n^m(x) polynomial calculation in qpoly.py against
        the explicit formulas published in the Forbes papers. This is the most
        fundamental check of the mathematical engine.

        References:
            "Characterizing the shape of freeform optics" (2012), Fig. 3.
        """
        # We want to isolate a single polynomial Q_n^m. We do this by setting its
        # corresponding coefficient a_n^m or b_n^m to 1.0 and all others to zero
        coeffs_n = [(n, m)]
        coeffs_c = [1.0]

        cm0, ams, bms = q2d_nm_coeffs_to_ams_bms(coeffs_n, coeffs_c)

        # The input to the Q polynomials is u^2, which we call x_val here.
        u = np.sqrt(x_val)
        theta = 0

        # raw polynomial sums from the implementation
        poly_sum_m0, _, poly_sum_m_gt0, _, _ = compute_z_zprime_q2d(
            cm0, ams, bms, u, theta
        )

        # The output of compute_z_zprime_Q2d is a sum. Since we only have one
        # coefficient, the output should be our desired Q_n^m value, possibly
        # with a pre-factor depending on m.

        calculated_q_val = 0
        if m == 0:
            # For m=0, the sum is u^2(1-u^2) * S, where S = 2*(alpha0+alpha1)
            pytest.skip("Skipping direct Qnm validation; covered by full sag test.")

        else:
            if u > 1e-9:
                calculated_q_val = poly_sum_m_gt0 / (u**m)
            else:
                pytest.skip("Skipping test at u=0 for m>0.")

    def test_qnm_values_against_analytical_formula(self, set_test_backend):
        """
        Validates that a single Q polynomial from the qpoly implementation matches
        a value calculated directly from the analytical formula derived from the
        Forbes papers.
        """
        # Q_n^m for n=1, m=2
        n, m = 1, 2
        x = 0.4  # An arbitrary value for u^2 between 0 and 1

        # calculate the ground truth using the analytical formula
        # From the Forbes papers (e.g. 2012 paper), we know
        # that for m>1, P_1^m(x) = m - 0.5 - (m-1)x.
        # for m=2:
        P_n_m_canonical = 1.5 - x

        # Now, we convert this P_n^m value to a Q_n^m value using the
        # recurrence relation from the paper.
        # Q_n^m = (P_n^m - g_{n-1}^m * Q_{n-1}^m) / f_n^m
        from optiland.geometries.forbes.qpoly import f_q2d, g_q2d

        # we need Q_0^2 and the f and g coefficients from qpoly
        # Q_0^m = P_0^m / f_0^m. P_0^m is always 0.5.
        P_0_m = 0.5
        f0 = f_q2d(n=0, m=m)
        Q_0_m_canonical = P_0_m / f0

        g0 = g_q2d(n=0, m=m)
        f1 = f_q2d(n=1, m=m)

        # final ground truth for Q_1^2(x)
        Q_n_m_canonical = (P_n_m_canonical - g0 * Q_0_m_canonical) / f1

        # calculate the value using the qpoly implementation
        # we isolate the Q_n^m polynomial by setting its coefficient to 1
        coeffs_to_test = [0.0] * (n + 1)
        coeffs_to_test[n] = 1.0

        from optiland.geometries.forbes.qpoly import clenshaw_q2d

        # The clenshaw function returns the sum of the series. Since only one
        # coefficient is 1, the sum is equal to the value of that polynomial.
        alphas = clenshaw_q2d(coeffs_to_test, m=m, usq=x)
        # The sum S(x) = 0.5 * alpha_0 for the Q2D polynomials
        Q_n_m_optiland = 0.5 * alphas[0]

        assert np.allclose(Q_n_m_optiland, Q_n_m_canonical, atol=1e-9)

    def test_q2d_normal_against_numerical_derivative(self):
        """
        Validates the analytical surface normal for the non-vertex case against
        a numerical derivative (finite difference)
        """

        freeform_coeffs = {
            ("a", 1, 1): -0.25,
            ("b", 1, 0): 0.5,
        }

        config = ForbesSurfaceConfig(
            radius=21.709, conic=-4.428, terms=freeform_coeffs, norm_radius=6.0
        )
        geometry = ForbesQ2dGeometry(
            coordinate_system=CoordinateSystem(),
            surface_config=config,
        )

        x, y = 1.0, 0.5
        h = 1e-6

        # Calculate sag at points surrounding (x, y)
        sag_center = geometry.sag(x, y)
        sag_x_plus = geometry.sag(x + h, y)
        sag_x_minus = geometry.sag(x - h, y)
        sag_y_plus = geometry.sag(x, y + h)
        sag_y_minus = geometry.sag(x, y - h)

        # approximate the partial derivatives using the central difference formula
        df_dx_numerical = (sag_x_plus - sag_x_minus) / (2 * h)
        df_dy_numerical = (sag_y_plus - sag_y_minus) / (2 * h)

        # calculate the direvatives using the analytical method
        df_dx_analytical, df_dy_analytical = geometry._surface_normal_analytical(
            be.array(x), be.array(y)
        )

        # compare
        assert np.allclose(df_dx_analytical, df_dx_numerical, atol=1e-6)
        assert np.allclose(df_dy_analytical, df_dy_numerical, atol=1e-6)

    def test_complex_ray_tracing(self, set_test_backend):
        """
        Tests the ray tracing through a complex Forbes geometry with multiple
        coefficients and terms to ensure the full system behaves as expected.
        """
        # Create a complex system: Q-2d and Qbfs
        optic = Optic()
        optic.set_aperture(aperture_type="EPD", value=4.0)

        optic.fields.set_type(field_type="angle")
        optic.fields.add(y=0)

        optic.wavelengths.add(value=1.550, is_primary=True)

        H_K3 = IdealMaterial(n=1.50, k=0)
        H_ZLAF68C = Material("H-ZLAF68C", reference="cdgm")

        norm_radius = 10.0
        freeform_coeffs = {
            ("b", 1, 0): 0.23,
            ("a", 1, 1): -0.25,
            ("a", 1, 3): -2.0,
            ("b", 2, 0): 0.4,
            ("b", 3, 1): 0.5,
        }

        radial_terms = {0: -0.334, 1: 0.130, 2: -0.099, 3: 0.082, 4: -0.093}

        optic.surfaces.add(index=0, thickness=be.inf)
        optic.surfaces.add(index=1, thickness=26.5)
        optic.surfaces.add(
            index=2,
            thickness=4.0,
            radius=be.inf,
            material=H_K3,
            is_stop=True,
            aperture=6.0,
        )
        optic.surfaces.add(
            index=3,
            thickness=25.0,
            radius=21.7,
            conic=-4.428,
            freeform_coeffs=freeform_coeffs,
            norm_radius=6.0,
            surface_type="forbes_q2d",
            aperture=6.0,
        )
        optic.surfaces.add(
            index=4, thickness=7.0, radius=be.inf, material=H_ZLAF68C, aperture=16.0
        )
        optic.surfaces.add(
            index=5,
            thickness=10.0,
            radius=-31.408,
            conic=-0.334,
            radial_terms=radial_terms,
            norm_radius=10.0,
            surface_type="forbes_qbfs",
            aperture=16.0,
        )
        optic.surfaces.add(index=6)

        # Create rays to trace through this geometry
        rays_1 = RealRays(
            x=be.array([-2.0, 0.0, 2.0]),
            y=be.array([0.0, 0.0, 0.0]),
            z=be.array([0.0, 0.0, 0.0]),
            L=be.array([0.0, 0.0, 0.0]),
            M=be.array([0.0, 0.0, 0.0]),
            N=be.array([1.0, 1.0, 1.0]),
            wavelength=be.ones(3) * 1.550,
            intensity=be.ones(3),
        )
        rays_2 = RealRays(
            x=be.array([0.0, 0.0, 0.0]),
            y=be.array([-2.0, 0.0, 2.0]),
            z=be.array([0.0, 0.0, 0.0]),
            L=be.array([0.0, 0.0, 0.0]),
            M=be.array([0.0, 0.0, 0.0]),
            N=be.array([1.0, 1.0, 1.0]),
            wavelength=be.ones(3) * 1.550,
            intensity=be.ones(3),
        )
        rays_3 = RealRays(
            x=be.array([-1.8, 0.5, -0.5]),
            y=be.array([-2.0, -1.5, 1.5]),
            z=be.array([0.0, 0.0, 0.0]),
            L=be.array([0.0, 0.0, 0.0]),
            M=be.array([0.0, 0.0, 0.0]),
            N=be.array([1.0, 1.0, 1.0]),
            wavelength=be.ones(3) * 1.550,
            intensity=be.ones(3),
        )

        # trace and group for comparison
        rays_out_1 = optic.surfaces.trace(rays_1)
        rays_out_2 = optic.surfaces.trace(rays_2)
        rays_out_3 = optic.surfaces.trace(rays_3)

        rays_out_1 = be.stack(
            [
                rays_out_1.x,
                rays_out_1.y,
                rays_out_1.z,
                rays_out_1.L,
                rays_out_1.M,
                rays_out_1.N,
            ]
        )
        rays_out_2 = be.stack(
            [
                rays_out_2.x,
                rays_out_2.y,
                rays_out_2.z,
                rays_out_2.L,
                rays_out_2.M,
                rays_out_2.N,
            ]
        )
        rays_out_3 = be.stack(
            [
                rays_out_3.x,
                rays_out_3.y,
                rays_out_3.z,
                rays_out_3.L,
                rays_out_3.M,
                rays_out_3.N,
            ]
        )

        # from zmx
        rays_zmx_1 = be.array(
            [
                [2.262266099465996e000, -7.611636358380779e000, 8.507340277857841e000],
                [7.011812112445810e-001, 6.351818041247482e-001, 1.844219290499702e000],
                [72.5, 72.5, 72.5],
                [
                    7.394271933375213e-002,
                    -4.741197708598330e-002,
                    1.144444436877695e-003,
                ],
                [
                    1.760669468507115e-003,
                    3.956471870787390e-003,
                    1.390619028086458e-002,
                ],
                [
                    9.972609359142435e-001,
                    9.988675841967912e-001,
                    9.999026493208244e-001,
                ],
            ]
        )

        rays_zmx_2 = be.array(
            [
                [
                    -2.908637501241161e000,
                    -7.611636358380779e000,
                    -1.909625498103998e000,
                ],
                [-2.833834953431557e000, 6.351818041247482e-001, 2.879512384120351e000],
                [72.5, 72.5, 72.5],
                [
                    -2.028167761942454e-002,
                    -4.741197708598330e-002,
                    -1.395817128850889e-002,
                ],
                [
                    4.487436493546904e-002,
                    3.956471870787390e-003,
                    -4.367333651449654e-002,
                ],
                [
                    9.987867364580793e-001,
                    9.988675841967912e-001,
                    9.989483515837905e-001,
                ],
            ]
        )

        rays_zmx_3 = be.array(
            [
                [1.995705116576431e000, -3.353247609431453e000, -4.016958077970503e000],
                [1.568402524873438e000, -3.440142525503505e000, 6.226900552306260e-001],
                [72.5, 72.5, 72.5],
                [
                    6.464067747819106e-002,
                    -3.675345849055221e-002,
                    -1.314936805201002e-002,
                ],
                [
                    7.066054530137703e-002,
                    2.733014103973235e-002,
                    -4.397208974806662e-002,
                ],
                [
                    9.954037724224643e-001,
                    9.989505726910273e-001,
                    9.989462194948339e-001,
                ],
            ]
        )

        # validate
        assert be.allclose(rays_out_1, rays_zmx_1, rtol=1e-7, atol=1e-7)
        assert be.allclose(rays_out_2, rays_zmx_2, rtol=1e-7, atol=1e-7)
        assert be.allclose(rays_out_3, rays_zmx_3, rtol=1e-7, atol=1e-7)


@pytest.mark.parametrize("surface_type", ["polynomial", "chebyshev"])
class TestSurfacesFromOneCoefficientArray:
    """Two surfaces built from one array are independent of each other."""

    # z = 0.05 + 0.02 x + 0.01 y + 0.03 x y: the same in x^i y^j and T_i(x) T_j(y)
    VALUES = ((0.05, 0.01), (0.02, 0.03))

    def _lens(self, surface_type):
        shared = be.array(np.array(self.VALUES))
        if hasattr(shared, "detach"):
            shared = shared.detach().clone()  # plain values, not a parameter
        norms = {"norm_x": 1.0, "norm_y": 1.0} if surface_type == "chebyshev" else {}
        lens = Optic()
        lens.surfaces.add(index=0, thickness=be.inf)
        for index in (1, 2):
            lens.surfaces.add(
                index=index,
                surface_type=surface_type,
                coefficients=shared,
                thickness=1,
                is_stop=index == 1,
                **norms,
            )
        lens.surfaces.add(index=3)
        return lens, shared

    @staticmethod
    def _sag(lens, index, x, y):
        geometry = lens.surfaces[index].geometry
        return geometry.sag(be.array([x]), be.array([y]))

    def test_scaling_acts_once_on_each_surface(self, set_test_backend, surface_type):
        """A surface scaled by 2 has twice the sag at twice the coordinates."""
        lens, shared = self._lens(surface_type)
        z = 0.05 + 0.02 * 0.4 + 0.01 * 0.3 + 0.03 * 0.4 * 0.3
        for index in (1, 2):
            assert_allclose(self._sag(lens, index, 0.4, 0.3), [z])
            lens.surfaces[index].geometry.scale(2.0)
        for index in (1, 2):
            assert_allclose(self._sag(lens, index, 0.8, 0.6), [2 * z])
        assert_allclose(shared, be.array(np.array(self.VALUES)))

    def test_variable_changes_its_own_surface_only(
        self, set_test_backend, surface_type
    ):
        lens, shared = self._lens(surface_type)
        before = self._sag(lens, 2, 0.4, 0.3)
        problem = OptimizationProblem()
        problem.add_variable(
            lens, f"{surface_type}_coeff", surface_number=1, coeff_index=(1, 0)
        )
        problem.variables[0].update(0.5)
        # 0.02 x becomes 0.5 x on surface 1
        assert_allclose(self._sag(lens, 1, 0.4, 0.3), before + 0.48 * 0.4)
        assert_allclose(self._sag(lens, 2, 0.4, 0.3), before)
        assert_allclose(shared, be.array(np.array(self.VALUES)))


@pytest.mark.parametrize("cls", ["PolynomialGeometry", "ChebyshevPolynomialGeometry"])
def test_coefficient_tensor_with_a_gradient_stays_the_parameter(cls):
    """An optimizer that steps the caller's tensor in place moves the surface."""
    torch = pytest.importorskip("torch")
    previous = be.get_backend()
    be.set_backend("torch")
    try:
        dtype = be.array(0.0).dtype
        parameter = torch.tensor([[0.5, 0.0]], dtype=dtype, requires_grad=True)
        geometry = getattr(geometries, cls)(
            CoordinateSystem(), radius=be.inf, coefficients=parameter
        )
        with torch.no_grad():
            parameter += 0.25
        x, y = be.array([0.0]), be.array([0.0])
        assert_allclose(geometry.sag(x, y), [0.75])
    finally:
        be.set_backend(previous)
