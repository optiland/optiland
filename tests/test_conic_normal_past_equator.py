"""Tests for the surface normal of a conic past its widest point (the equator).

``surface_normal`` takes the side of the equator from z, so it is right on the
whole surface of a sphere or ellipsoid, not only on the half next to the vertex.
The expected values come from geometry: the aplanatic points of a sphere, the
tangents of a parametrized ellipsoid, and Snell's law with the gradient of the
implicit surface.
"""

from __future__ import annotations

import numpy as np
import pytest

import optiland.backend as be
import optiland.surfaces._chunked_trace as chunked
import optiland.surfaces._trace_plan as plan
from optiland.backend.numpy_backend import _trace_kernel as kernel
from optiland.coordinate_system import CoordinateSystem
from optiland.geometries import EvenAsphere, SagErrorGeometry, StandardGeometry
from optiland.materials import IdealMaterial
from optiland.optic import Optic
from optiland.rays import RealRays

from .trace_plan_test_utils import _assert_same, _state
from .utils import assert_allclose, assert_bits_equal

N_INDEX = 1.5
THETAS = np.deg2rad([0.0, 20.0, 40.0, 60.0, 75.0, 85.0, 89.0, 91.0, 95.0, 105.0, 115.0])
PHIS = np.deg2rad([0.0, 90.0, 180.0, 270.0, 33.0])


def _rays(*columns) -> RealRays:
    """RealRays from eight columns, as arrays of the active backend."""
    return RealRays(*(be.array(np.asarray(c, dtype=float)) for c in columns))


def _np(values) -> np.ndarray:
    """A stack of backend arrays as one NumPy array."""
    return np.stack([np.asarray(be.to_numpy(v), dtype=float) for v in values])


def _ellipsoid_points(radius: float, k: float, theta, phi) -> tuple:
    """Points (x, y, z) of the conic surface, from its ellipsoid parametrization."""
    z0 = radius / (1 + k)
    b = abs(radius) / np.sqrt(1 + k)
    return (
        b * np.sin(theta) * np.cos(phi),
        b * np.sin(theta) * np.sin(phi),
        z0 * (1 - np.cos(theta)),
    )


def _aplanatic(radius: float) -> tuple:
    """Rays through the aplanatic points of a sphere, and the point they meet.

    For ``radius > 0`` air goes to glass: rays aimed at the point ``n R`` past
    the centre leave the surface toward the point ``R / n`` past the centre. For
    ``radius < 0`` glass goes to air: rays leave the point ``R / n`` past the
    centre and appear to come from the point ``n R`` past it. The centre is at
    z = R. Do not aim rays at the centre: past the equator they would travel
    backwards.

    Args:
        radius: The signed radius of the sphere.

    Returns:
        The rays, the hit points, and the point that the outgoing lines contain.
    """
    n = N_INDEX
    theta, phi = np.meshgrid(THETAS, PHIS)
    theta, phi = theta.ravel(), phi.ravel()
    hit = np.stack(_ellipsoid_points(radius, 0.0, theta, phi))
    far = np.array([0.0, 0.0, radius * (1 + n)])[:, None]
    near = np.array([0.0, 0.0, radius * (1 + 1 / n)])[:, None]
    if radius > 0:
        direction = far - hit
        direction /= np.linalg.norm(direction, axis=0)
        start, target = hit - 1.2 * radius * direction, near
    else:
        direction = hit - near
        direction /= np.linalg.norm(direction, axis=0)
        start, target = np.repeat(near, hit.shape[1], axis=1), far
    m = theta.size
    return _rays(*start, *direction, np.ones(m), np.full(m, 0.55)), hit, target


@pytest.mark.parametrize("radius", [1.0, -1.0, 12.5, -7.0])
def test_aplanatic_sphere(set_test_backend: None, radius: float) -> None:
    """Every ray meets the aplanatic point, also past the equator."""
    rays, hit, target = _aplanatic(radius)
    glass, air = IdealMaterial(N_INDEX), IdealMaterial(1.0)
    pre, post = (air, glass) if radius > 0 else (glass, air)
    optic = Optic()
    optic.surfaces.add(index=0, thickness=np.inf, material=pre)
    optic.surfaces.add(index=1, radius=radius, thickness=1.0, material=post)
    optic.surfaces.add(index=2, material=post)
    optic.surfaces[1].trace(rays)
    assert_allclose(_np((rays.x, rays.y, rays.z)), hit, rtol=0, atol=1e-9 * abs(radius))
    pos, d = _np((rays.x, rays.y, rays.z)), _np((rays.L, rays.M, rays.N))
    rel = target - pos
    miss = rel - np.sum(rel * d, axis=0) * d
    assert_allclose(np.linalg.norm(miss, axis=0) / abs(radius), 0.0, rtol=0, atol=1e-9)
    assert np.any(hit[2] / radius > 1.0)  # rays that enter past the widest point


@pytest.mark.parametrize("radius", [5.0, -5.0])
@pytest.mark.parametrize("k", [-0.6, -0.25, 0.5, 3.0])
def test_normal_is_perpendicular_to_the_surface(
    set_test_backend: None, radius: float, k: float
) -> None:
    """The normal is a unit vector perpendicular to the finite tangents."""
    theta, phi = np.meshgrid(
        np.deg2rad([5.0, 45.0, 89.0, 100.0, 135.0, 160.0]),
        np.deg2rad([0.0, 70.0, 200.0]),
    )
    theta, phi = theta.ravel(), phi.ravel()
    geometry = StandardGeometry(CoordinateSystem(), radius=radius, conic=k)
    ones = np.ones_like(theta)
    w = 0.55 * ones
    rays = _rays(
        *_ellipsoid_points(radius, k, theta, phi), 0 * ones, 0 * ones, ones, ones, w
    )
    normal = _np(geometry.surface_normal(rays))
    h = 1e-6

    def point(dt: float, dp: float) -> np.ndarray:
        return np.stack(_ellipsoid_points(radius, k, theta + dt, phi + dp))

    for tangent in ((point(h, 0) - point(-h, 0)), (point(0, h) - point(0, -h))):
        length = np.maximum(np.linalg.norm(tangent, axis=0), 1e-12)
        assert_allclose(
            np.sum(normal * tangent, axis=0) / length, 0.0, rtol=0, atol=1e-7
        )
    assert_allclose(np.linalg.norm(normal, axis=0), 1.0, rtol=0, atol=1e-12)
    assert np.all(normal[2][theta < np.deg2rad(89.5)] < 0)  # as before the equator
    assert np.all(normal[2][theta > np.deg2rad(90.5)] > 0)


@pytest.mark.parametrize("radius", [8.0, -8.0, 10.0])
@pytest.mark.parametrize("k", [-2.0, -1.0, -0.5, 0.0, 0.5])
def test_normal_before_the_equator_is_bit_identical(
    set_test_backend: None, radius: float, k: float
) -> None:
    """Where the sag sheet exists, the normal is that of the old expression."""
    x = be.array([0.0, 1.0, -2.0, 0.3, 3.0])
    y = be.array([0.0, 2.0, 0.5, -1.7, -1.0])
    z = np.array([0.0, 3.0, 0.2, -0.4, 1.0])  # any z before the equator
    assert np.all((1 + k) * z / radius <= 1)
    geometry = StandardGeometry(CoordinateSystem(), radius=radius, conic=k)
    got = geometry.surface_normal(
        _rays(be.to_numpy(x), be.to_numpy(y), z, 0, 0, 1, 1, 0.55)
    )
    # The expression of ``surface_normal`` before the fix.
    r = geometry.radius
    denom = r * be.sqrt(1 - (1 + geometry.k) * (x**2 + y**2) / r**2)
    dfdx, dfdy = x / denom, y / denom
    mag = be.sqrt(dfdx**2 + dfdy**2 + (-1) ** 2)
    for a, b in zip(got, (dfdx / mag, dfdy / mag, -1 / mag), strict=True):
        assert_bits_equal(a, b)


def test_flat_surface_and_nan_z(set_test_backend: None) -> None:
    """A flat surface has the normal (0, 0, -1), and a NaN z keeps the sag sheet."""
    x, y, z = [0.0, 1.5, -2.0], [0.0, -1.0, 0.5], [0.0, 0.3, -0.7]
    flat = StandardGeometry(CoordinateSystem(), be.inf)
    got = _np(flat.surface_normal(_rays(x, y, z, 0, 0, 1, 1, 0.55)))
    assert_allclose(got, np.array([[0.0] * 3, [0.0] * 3, [-1.0] * 3]), rtol=0, atol=0)
    sphere = StandardGeometry(CoordinateSystem(), radius=5.0)
    nz = _np(
        sphere.surface_normal(_rays([1.0], [0.5], [np.nan], [0], [0], [1], [1], [0.55]))
    )[2]
    assert nz[0] < 0


def test_sag_error_base_normals_use_the_sag_sheet(set_test_backend: None) -> None:
    """``SagErrorGeometry`` evaluates its base on the sag sheet (z = sag)."""
    x, y = be.array([1.0, -2.5, 3.0]), be.array([0.5, 1.5, -2.0])
    base = StandardGeometry(CoordinateSystem(), radius=6.0, conic=-0.5)
    want = _np(base._normal_components(x, y))
    for coefficients in (np.zeros(9), np.eye(9)[4] * 1e-9):
        geometry = SagErrorGeometry(base, be.array(coefficients), 5.0)
        assert_allclose(_np(geometry._surface_normal(x, y)), want, rtol=0, atol=1e-7)


@pytest.mark.parametrize("compiled", [True, False], ids=["compiled", "python"])
@pytest.mark.parametrize("radius", [5.0, -5.0])
def test_kernel_normal_function(compiled: bool, radius: float) -> None:
    """``_conic_normal`` of the kernel gives ``StandardGeometry.surface_normal``.

    It runs compiled and as the Python function that numba compiles, which is the
    only one of the two that a debugger or the coverage tool can follow.
    """
    be.set_backend("numpy")
    k = 0.5
    points = _ellipsoid_points(radius, k, THETAS, np.deg2rad(33.0))
    row = np.zeros(1 + max(kernel.RADIUS, kernel.ONE_PLUS_K, kernel.RADIUS_SQUARED))
    row[kernel.RADIUS] = radius
    row[kernel.ONE_PLUS_K] = 1 + k
    row[kernel.RADIUS_SQUARED] = radius * radius
    normal = tuple(np.empty_like(THETAS) for _ in range(3))
    function = kernel._conic_normal
    (function if compiled else function.py_func)(points, normal, row, THETAS.size)
    geometry = StandardGeometry(CoordinateSystem(), radius=radius, conic=k)
    want = geometry.surface_normal(_rays(*points, *np.ones((5, THETAS.size))))
    assert_allclose(np.stack(normal), _np(want), rtol=0, atol=1e-12)
    assert np.any(normal[2] > 0) and np.any(normal[2] < 0)


def _kernel_and_generic(monkeypatch: pytest.MonkeyPatch, build, make_rays) -> tuple:
    """The same trace with the compiled kernel and without it, bit for bit equal.

    Returns:
        The optic of the trace with the kernel, and its rays.
    """
    results = []
    original = plan.trace_with_plan

    def spy(*args, **kwargs):
        results.append(original(*args, **kwargs))
        return results[-1]

    monkeypatch.setattr(plan, "trace_with_plan", spy)
    monkeypatch.setattr(chunked, "_MIN_RAYS", 10**12)
    states, first = {}, None
    for enabled in (True, False):
        monkeypatch.setattr(plan, "_ENABLED", enabled)
        optic, rays = build(), make_rays()
        optic.surfaces.trace(rays, record=True)
        states[enabled] = _state(optic, rays)
        first = first or (optic, rays)
    assert results == [True, False]  # the kernel ran for the first trace only
    _assert_same(states[True], states[False])
    return first


@pytest.mark.parametrize("radius", [4.0, -4.0])
@pytest.mark.parametrize("k", [-0.5, 0.0, 0.5])
def test_kernel_past_the_equator(
    monkeypatch: pytest.MonkeyPatch, radius: float, k: float
) -> None:
    """The kernel equals the generic trace, and both obey Snell's law.

    The expected direction comes from the gradient of the implicit surface at
    the recorded local intercepts, with the normal turned toward the ray.
    """
    theta, phi = np.meshgrid(np.deg2rad(np.linspace(0, 150, 15)), PHIS)
    theta, phi = theta.ravel(), phi.ravel()
    hit = np.stack(_ellipsoid_points(radius, k, theta, phi))
    if radius > 0:  # from outside, toward a point behind the surface
        d = np.array([0.0, 0.0, 7.0 * radius])[:, None] - hit
        d /= np.linalg.norm(d, axis=0)
        start = hit - 1.1 * radius * d
    else:  # from inside, away from a point near the far end of the axis
        start = np.zeros_like(hit)
        start[2] = 1.9 * radius / (1 + k)
        d = hit - start
        d /= np.linalg.norm(d, axis=0)
    assert np.all(d[2] > 0)
    m = theta.size

    def build() -> Optic:
        optic = Optic()
        optic.surfaces.add(index=0, thickness=np.inf)
        optic.surfaces.add(
            index=1,
            radius=radius,
            conic=k,
            thickness=30.0,
            is_stop=True,
            material=IdealMaterial(N_INDEX),
        )
        optic.surfaces.add(index=2, material=IdealMaterial(N_INDEX))
        return optic

    def make_rays() -> RealRays:
        return _rays(*start, *d, np.ones(m), np.full(m, 0.55))

    optic, rays = _kernel_and_generic(monkeypatch, build, make_rays)
    surface = optic.surfaces[1]  # at the origin: global is local
    x, y, z = _np((surface.x, surface.y, surface.z))
    side = (1 + k) * z / radius
    assert np.any(side > 1.0) and np.any(side < 1.0)
    if k < 0:  # past z = R, but before the equator at z = R / (1 + k)
        assert np.any((z / radius > 1.0) & (side < 1.0))
    gradient = np.stack([x / radius, y / radius, (1 + k) * z / radius - 1.0])
    gradient /= np.linalg.norm(gradient, axis=0)
    cos_i = np.sum(gradient * d, axis=0)
    gradient = gradient * np.sign(cos_i)
    cos_i = np.abs(cos_i)
    eta = 1.0 / N_INDEX
    cos_t = np.sqrt(1 - eta**2 * (1 - cos_i**2))
    expected = eta * d + (cos_t - eta * cos_i) * gradient
    got = _np((surface.L, surface.M, surface.N))
    # Total internal reflection gives NaN in both.
    ok = np.isfinite(expected[0])
    assert np.array_equal(ok, np.isfinite(got[0])) and ok.sum() > m // 2
    assert_allclose(got[:, ok], expected[:, ok], rtol=0, atol=1e-9)


def test_even_asphere_without_coefficients_near_the_equator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A hit within the Newton tolerance of the equator: kernel equals Python.

    An EvenAsphere keeps the sag-sheet normal in both.
    """

    def build() -> Optic:
        optic = Optic()
        optic.surfaces.add(index=0, thickness=np.inf)
        optic.surfaces.add(index=1, radius=0.001, thickness=1.0, is_stop=True)
        optic.surfaces[1].geometry = EvenAsphere(
            optic.surfaces[1].geometry.cs, radius=0.001, conic=0.0, coefficients=[]
        )
        optic.surfaces[1].material_post = IdealMaterial(N_INDEX)
        optic.surfaces.add(index=2, material=IdealMaterial(N_INDEX))
        return optic

    def make_rays() -> RealRays:
        return _rays(
            [0.002], [0.0], [0.00100000004], [-1.0], [0.0], [0.0], [1.0], [0.55]
        )

    optic, _ = _kernel_and_generic(monkeypatch, build, make_rays)
    assert abs(float(be.to_numpy(optic.surfaces[1].z)[0]) - 0.001) < 1e-8


def test_torch_gradient_past_the_equator() -> None:
    """The height of a refracted ray past the equator, and its derivative in R.

    The height is compared with the aplanatic geometry, the derivative with a
    central finite difference.
    """
    torch = pytest.importorskip("torch")
    be.set_backend("torch")
    be.set_device("cpu")
    be.grad_mode.enable()
    be.set_precision("float64")
    try:
        theta, n = np.deg2rad(105.0), N_INDEX
        hit = np.array([np.sin(theta), 0.0, 1 - np.cos(theta)])
        d = np.array([0.0, 0.0, 1 + n]) - hit
        d /= np.linalg.norm(d)
        start = hit - 1.2 * d

        def height(radius_value: float):
            radius = torch.tensor(radius_value, dtype=torch.float64, requires_grad=True)
            geometry = StandardGeometry(CoordinateSystem(), radius=radius, conic=0.0)
            rays = RealRays(*start, *d, 1.0, 0.55)
            t = geometry.distance(rays)
            rays.x, rays.y, rays.z = (
                rays.x + t * rays.L,
                rays.y + t * rays.M,
                rays.z + t * rays.N,
            )
            assert float(be.to_numpy(rays.z)[0]) > radius_value  # past the equator
            rays.refract(*geometry.surface_normal(rays), 1.0, n)
            return rays.x + (2.0 - rays.z) / rays.N * rays.L, radius

        value, radius = height(1.0)
        focus_z = 1 + 1 / n  # the aplanatic ray passes through this point
        expected = hit[0] * (2.0 - focus_z) / (hit[2] - focus_z)
        assert float(be.to_numpy(value)[0]) == pytest.approx(expected, rel=1e-9)
        value.sum().backward()
        eps = 1e-6
        numeric = (float(height(1 + eps)[0]) - float(height(1 - eps)[0])) / (2 * eps)
        assert float(radius.grad) == pytest.approx(numeric, rel=1e-5, abs=1e-8)
    finally:
        be.set_backend("numpy")
