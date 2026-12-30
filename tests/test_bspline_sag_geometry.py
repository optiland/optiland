"""Tests for BSplineSagGeometry: bicubic B-spline freeform sag on a conic."""

from __future__ import annotations
import warnings

import numpy as np
import pytest

import optiland.backend as be
from optiland.coordinate_system import CoordinateSystem
from optiland.geometries import BaseGeometry, BSplineSagGeometry
from optiland.rays import RealRays
from tests.utils import assert_allclose

DOMAIN = (-6.0, 5.0, -4.0, 7.0)


def _coeffs(ny=7, nx=8, seed=0, amp=0.05):
    return amp * np.random.default_rng(seed).standard_normal((ny, nx))


def _geo(radius=50.0, conic=-0.3, coeffs=None, **kw):
    coeffs = _coeffs() if coeffs is None else coeffs
    return BSplineSagGeometry(
        CoordinateSystem(), radius, DOMAIN, coeffs, conic=conic, **kw
    )


def _departure(geo, x, y):
    return [be.to_numpy(v) for v in geo._departure(be.array(x), be.array(y))]


def test_constant_coefficients_give_constant_departure(set_test_backend):
    geo = _geo(coeffs=np.full((6, 9), 0.7))
    rng = np.random.default_rng(1)
    x = rng.uniform(DOMAIN[0], DOMAIN[1], 200)
    y = rng.uniform(DOMAIN[2], DOMAIN[3], 200)
    z, dzdx, dzdy = _departure(geo, x, y)
    assert_allclose(z, 0.7, atol=1e-13)
    assert_allclose(dzdx, 0.0, atol=1e-12)
    assert_allclose(dzdy, 0.0, atol=1e-12)


def test_c2_continuity_across_knots(set_test_backend):
    geo = _geo()
    mx, _ = geo._num_spans
    knot = DOMAIN[0] + 3 * (DOMAIN[1] - DOMAIN[0]) / mx  # interior x-knot
    h = 1e-3
    y = np.full(5, 1.3)

    def f(x):
        return _departure(geo, np.asarray(x), y)[0]

    xs = knot + h * np.arange(-2, 3)
    v = f(xs)
    left = (v[0] - 2 * v[1] + v[2]) / h**2
    right = (v[2] - 2 * v[3] + v[4]) / h**2
    # A jump in f'' would be O(1); the one-sided estimates differ by O(h) only.
    assert abs(left - right) < 0.05 * max(1.0, abs(left))
    # f' continuous
    d = _departure(geo, np.array([knot - 1e-9, knot + 1e-9]), y[:2])[1]
    assert_allclose(d[0], d[1], atol=1e-6)


def test_derivatives_match_finite_differences(set_test_backend):
    geo = _geo()
    rng = np.random.default_rng(2)
    x = rng.uniform(-5.5, 4.5, 50)
    y = rng.uniform(-3.5, 6.5, 50)
    h = 1e-6
    _, dzdx, dzdy = _departure(geo, x, y)
    fdx = (_departure(geo, x + h, y)[0] - _departure(geo, x - h, y)[0]) / (2 * h)
    fdy = (_departure(geo, x, y + h)[0] - _departure(geo, x, y - h)[0]) / (2 * h)
    assert_allclose(dzdx, fdx, atol=1e-7)
    assert_allclose(dzdy, fdy, atol=1e-7)


def test_normal_matches_sag_gradient(set_test_backend):
    geo = _geo()
    x, y = np.array([1.0, -2.0]), np.array([2.0, 3.0])
    h = 1e-6
    sag = lambda a, b: be.to_numpy(geo.sag(be.array(a), be.array(b)))  # noqa: E731
    gx = (sag(x + h, y) - sag(x - h, y)) / (2 * h)
    gy = (sag(x, y + h) - sag(x, y - h)) / (2 * h)
    nx, ny, nz = (be.to_numpy(v) for v in geo._surface_normal(be.array(x), be.array(y)))
    mag = np.sqrt(gx**2 + gy**2 + 1)
    assert_allclose(nx, gx / mag, atol=1e-7)
    assert_allclose(ny, gy / mag, atol=1e-7)
    assert_allclose(nz, -1 / mag, atol=1e-7)


@pytest.mark.parametrize("radius", [50.0, np.inf])
def test_intersection_matches_brute_force(set_test_backend, radius):
    geo = _geo(radius=radius)
    rng = np.random.default_rng(3)
    n = 20
    x0 = rng.uniform(-3, 3, n)
    y0 = rng.uniform(-2, 4, n)
    L = rng.uniform(-0.1, 0.1, n)
    M = rng.uniform(-0.1, 0.1, n)
    N = np.sqrt(1 - L**2 - M**2)
    rays = RealRays(x0, y0, np.full(n, -5.0), L, M, N, np.ones(n), np.full(n, 0.55))
    t = be.to_numpy(geo.distance(rays))

    ts = np.linspace(0, 40, 40001)
    for i in range(n):
        xs, ys, zs = x0[i] + ts * L[i], y0[i] + ts * M[i], -5.0 + ts * N[i]
        f = be.to_numpy(geo.sag(be.array(xs), be.array(ys))) - zs
        k = np.flatnonzero(np.sign(f[:-1]) != np.sign(f[1:]))[0]
        lo, hi = ts[k], ts[k + 1]
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            fm = be.to_numpy(
                geo.sag(be.array([x0[i] + mid * L[i]]), be.array([y0[i] + mid * M[i]]))
            )[0] - (-5.0 + mid * N[i])
            if np.sign(fm) == np.sign(f[k]):
                lo = mid
            else:
                hi = mid
        assert abs(t[i] - 0.5 * (lo + hi)) < 1e-8


def test_hit_outside_domain_is_invalid(set_test_backend):
    geo = _geo()
    rays = RealRays(
        np.array([0.0, DOMAIN[1] + 1.0]),
        np.array([0.0, 0.0]),
        np.full(2, -5.0),
        np.zeros(2),
        np.zeros(2),
        np.ones(2),
        np.ones(2),
        np.full(2, 0.55),
    )
    t = be.to_numpy(geo.distance(rays))
    assert np.isfinite(t[0]) and np.isnan(t[1])


@pytest.mark.parametrize(("factor", "shape"), [(2, (7, 8)), (3, (5, 6)), (4, (4, 4))])
def test_refine_preserves_sag(set_test_backend, factor, shape):
    ny, nx = shape
    geo = _geo(coeffs=_coeffs(ny, nx, seed=4))
    fine = geo.refine(factor)
    assert fine.coefficients.shape == ((ny - 3) * factor + 3, (nx - 3) * factor + 3)
    rng = np.random.default_rng(5)
    x = rng.uniform(DOMAIN[0], DOMAIN[1], 300)
    y = rng.uniform(DOMAIN[2], DOMAIN[3], 300)
    a = be.to_numpy(geo.sag(be.array(x), be.array(y)))
    b = be.to_numpy(fine.sag(be.array(x), be.array(y)))
    assert_allclose(a, b, atol=1e-12)
    assert geo.coefficients.shape == (ny, nx)  # original unchanged


def test_refine_rejects_bad_factor():
    with pytest.raises(ValueError, match="factor"):
        _geo().refine(1)


def test_clear_aperture_must_lie_in_domain():
    _geo(aperture_radius=4.0)
    with pytest.raises(ValueError, match="clear aperture"):
        _geo(aperture_radius=4.5)  # y0 = -4


def test_bad_inputs():
    with pytest.raises(ValueError, match="domain"):
        BSplineSagGeometry(CoordinateSystem(), 50, (1, 0, 0, 1), _coeffs())
    with pytest.raises(ValueError, match="4 x 4"):
        BSplineSagGeometry(CoordinateSystem(), 50, DOMAIN, np.zeros((3, 5)))


def test_dict_round_trip(set_test_backend):
    geo = _geo(aperture_radius=3.0)
    other = BaseGeometry.from_dict(geo.to_dict())
    assert isinstance(other, BSplineSagGeometry)
    assert other.domain == geo.domain and other.aperture_radius == 3.0
    x, y = be.array([1.0, -2.0]), be.array([0.5, 3.0])
    assert_allclose(other.sag(x, y), geo.sag(x, y), atol=1e-14)


def test_scale_and_flip(set_test_backend):
    geo = _geo()
    x, y = be.array([1.0]), be.array([2.0])
    base = float(be.to_numpy(geo.sag(x, y))[0])
    geo.flip()
    assert_allclose(geo.sag(x, y), -base, atol=1e-13)
    geo.flip()
    geo.scale(2.0)
    assert_allclose(geo.sag(2 * x, 2 * y), 2 * base, atol=1e-12)


def test_gradient_wrt_coefficients_torch():
    torch = pytest.importorskip("torch")
    be.set_backend("torch")
    try:
        be.set_precision("float64")
        c = torch.tensor(_coeffs(), requires_grad=True)
        geo = BSplineSagGeometry(CoordinateSystem(), 50.0, DOMAIN, c, conic=-0.3)
        rays = RealRays(
            [0.5, -1.0], [1.0, 2.0], [-5.0, -5.0], [0.0, 0.0], [0.0, 0.0],
            [1.0, 1.0], [1.0, 1.0], [0.55, 0.55],
        )  # fmt: skip
        t = geo.distance(rays)
        t.sum().backward()
        assert c.grad is not None and torch.isfinite(c.grad).all()
        # t = sag + 5 for axial rays, so dt/dc is the basis weight
        # and its sum over c is the partition of unity (= 1) per ray.
        assert_allclose(c.grad.sum().item(), 2.0, atol=1e-6)
    finally:
        be.set_backend("numpy")


def test_axis_handles_nan(set_test_backend):
    geo = _geo()
    mx, _ = geo._num_spans
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        idx, basis, dbasis = geo._axis(be.array([np.nan]), DOMAIN[0], DOMAIN[1], mx)
    assert be.to_numpy(idx)[0] == 0
    assert np.isnan(be.to_numpy(basis)).all()
    assert np.isnan(be.to_numpy(dbasis)).all()
