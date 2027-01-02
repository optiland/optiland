"""Unit tests for the GridSagGeometry class."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from scipy.interpolate import RegularGridInterpolator

import optiland.backend as be
from optiland.coordinate_system import CoordinateSystem
from optiland.geometries.grid_sag import GridSagGeometry
from optiland.optic import Optic
from optiland.rays.real_rays import RealRays
from optiland.wavefront import OPD

from .utils import assert_allclose

GRID = np.linspace(-20.0, 20.0, 41)
GRID_X, GRID_Y = np.meshgrid(GRID, GRID)
CURVED_SAG = GRID_X**2 / 80 + GRID_Y**2 / 90 + 0.3 * np.sin(GRID_X / 2)


@pytest.fixture
def sample_grid_geometry(set_test_backend):
    """Returns a sample GridSagGeometry instance for testing."""
    cs = CoordinateSystem()
    x_coords = [-1.0, 0.0, 1.0]
    y_coords = [-1.0, 0.0, 1.0]
    sag_values = [[0.1, 0.2, 0.1], [0.2, 0.4, 0.2], [0.1, 0.2, 0.1]]  # A simple hill
    return GridSagGeometry(cs, x_coords, y_coords, sag_values)


def test_grid_sag_geometry_init(sample_grid_geometry):
    """Test the initialization of the GridSagGeometry class."""
    assert sample_grid_geometry is not None
    assert be.array_equal(sample_grid_geometry.x_grid, be.asarray([-1.0, 0.0, 1.0]))
    assert be.array_equal(sample_grid_geometry.y_grid, be.asarray([-1.0, 0.0, 1.0]))
    assert be.array_equal(
        sample_grid_geometry.sag_grid,
        be.asarray([[0.1, 0.2, 0.1], [0.2, 0.4, 0.2], [0.1, 0.2, 0.1]]),
    )


def test_grid_sag_sag_calculation(set_test_backend):
    """Test the sag calculation for the GridSagGeometry."""
    cs = CoordinateSystem()
    x_coords = [0.0, 1.0]
    y_coords = [0.0, 1.0]
    sag_values = [[0.0, 0.1], [0.2, 0.3]]
    geometry = GridSagGeometry(cs, x_coords, y_coords, sag_values)

    # Test interpolation
    assert be.isclose(geometry.sag(0.5, 0.5), be.asarray(0.15))
    # Test on grid points
    assert be.isclose(geometry.sag(0.0, 0.0), be.asarray(0.0))
    assert be.isclose(geometry.sag(1.0, 1.0), be.asarray(0.3))
    # Test out of bounds
    assert be.isnan(geometry.sag(-1.0, 0.5))


def test_grid_sag_distance_and_normal(set_test_backend):
    """Test the distance and surface normal calculations."""
    cs = CoordinateSystem()
    x_coords = [-1.0, 1.0]
    y_coords = [-1.0, 1.0]
    # A simple plane tilted in x
    sag_values = [[-0.1, 0.1], [-0.1, 0.1]]
    geometry = GridSagGeometry(cs, x_coords, y_coords, sag_values)

    # Ray starting at (0, 0, -1) and traveling along +z
    rays = RealRays(
        x=[0.0],
        y=[0.0],
        z=[-1.0],
        L=[0.0],
        M=[0.0],
        N=[1.0],
        intensity=1.0,
        wavelength=0.55,
    )

    distance = geometry.distance(rays)
    dtype = rays.x.dtype
    assert be.allclose(distance, be.asarray([1.0], dtype=dtype), atol=1e-5)

    # Move ray to the surface and check normal
    rays.z = rays.z + distance
    nx, ny, nz = geometry.surface_normal(rays)

    # Expected normal for sag = 0.1*x is (-0.1, 0, 1) normalized
    expected_norm_mag = be.sqrt(be.asarray(0.1**2 + 1, dtype=dtype))
    expected_nx = -0.1 / expected_norm_mag
    assert be.allclose(nx, be.asarray([expected_nx], dtype=dtype), atol=1e-5)
    assert be.allclose(ny, be.asarray([0.0], dtype=dtype), atol=1e-5)
    assert be.allclose(nz, be.asarray([1 / expected_norm_mag], dtype=dtype), atol=1e-5)


def test_grid_sag_serialization(set_test_backend):
    """Test the to_dict and from_dict methods."""
    cs = CoordinateSystem()
    x_coords = [-1.0, 0.0, 1.0]
    y_coords = [-1.0, 0.0, 1.0]
    sag_values = [[0.1, 0.2, 0.1], [0.2, 0.4, 0.2], [0.1, 0.2, 0.1]]
    geometry = GridSagGeometry(cs, x_coords, y_coords, sag_values)

    data = geometry.to_dict()
    new_geometry = GridSagGeometry.from_dict(data)

    assert isinstance(new_geometry, GridSagGeometry)
    assert be.array_equal(new_geometry.x_grid, geometry.x_grid)
    assert be.array_equal(new_geometry.y_grid, geometry.y_grid)
    assert be.array_equal(new_geometry.sag_grid, geometry.sag_grid)


def test_grid_sag_flip(sample_grid_geometry):
    """Test the flip method."""
    original_sag = be.copy(sample_grid_geometry.sag_grid)
    sample_grid_geometry.flip()
    assert be.array_equal(sample_grid_geometry.sag_grid, -original_sag)


def _rays(origins, directions):
    """Returns rays from (n, 3) arrays of origins and direction cosines."""
    return RealRays(*np.transpose(origins), *np.transpose(directions), 1.0, 0.55)


def _bisect_distance(origin, direction, sag_values):
    """Finds the distance to the grid with SciPy interpolation and bisection."""
    sag = RegularGridInterpolator((GRID, GRID), sag_values, bounds_error=False)

    def gap(t):
        x, y, z = (origin + np.atleast_1d(t)[:, None] * direction).T
        return sag(np.column_stack([y, x])) - z

    steps = np.linspace(0.0, 700.0, 14001)
    values = gap(steps)
    crossings = np.flatnonzero(values[:-1] * values[1:] < 0)
    assert crossings.size == 1
    low, high = steps[crossings[0]], steps[crossings[0] + 1]
    for _ in range(60):
        mid = 0.5 * (low + high)
        if gap(mid)[0] * values[crossings[0]] > 0:
            low = mid
        else:
            high = mid
    return low


def _count_iterations(geometry, rays):
    """Returns how often ``distance`` interpolates the grid."""
    calls = []
    interpolate = geometry._interpolate

    def counting(x, y):
        calls.append(None)
        return interpolate(x, y)

    geometry._interpolate = counting
    geometry.distance(rays)
    geometry._interpolate = interpolate
    return len(calls)


def _fold_mirror(distance, **surface):
    """Returns a 45 degree fold mirror behind a stop."""
    lens = Optic()
    lens.surfaces.add(index=0, thickness=be.inf)
    lens.surfaces.add(index=1, thickness=distance, is_stop=True)
    lens.surfaces.add(
        index=2, material="mirror", rx=np.pi / 4, thickness=-20, **surface
    )
    lens.surfaces.add(index=3)
    lens.set_aperture("EPD", 10)
    lens.fields.set_type("angle")
    lens.fields.add(y=0)
    lens.wavelengths.add(0.55, is_primary=True)
    lens.trace(Hx=0, Hy=0, wavelength=0.55, num_rays=6, distribution="hexapolar")
    return lens.surfaces.y[2]


@pytest.mark.parametrize("distance", [30, 50])
def test_fold_mirror_loses_no_rays(set_test_backend, distance):
    """Rays that start off the grid footprint must still hit a fold mirror."""
    flat = _fold_mirror(distance)
    grid = _fold_mirror(
        distance,
        surface_type="grid_sag",
        x_coordinates=GRID,
        y_coordinates=GRID,
        sag_values=1e-3 * np.cos(GRID_X / 5),
    )

    assert not be.any(be.isnan(grid))
    assert_allclose(grid, flat, atol=1e-2)


def test_oblique_hits_match_bisection(set_test_backend):
    """Distances agree with an independent solution for oblique rays."""
    origins = np.array(
        [
            [2.0, -3.0, -10.0],  # starts over the grid
            [-30.0, 4.0, -15.0],  # starts beside the grid
            [-45.0, -38.0, -25.0],  # steep, starts beside a corner
            [-24.0, 1.0, -4.0],  # meets the plane z = 0 beside the grid
            [-300.0, 2.0, -400.0],  # starts far away
        ]
    )
    targets = np.array(
        [
            [5.0, 1.0, 0.8],
            [-12.0, 6.0, 2.0],
            [-18.0, -15.0, 6.0],
            [-18.0, 0.0, 4.0],
            [3.0, -7.0, 0.6],
        ]
    )
    directions = targets - origins
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    geometry = GridSagGeometry(CoordinateSystem(), GRID, GRID, CURVED_SAG)

    distance = geometry.distance(_rays(origins, directions))

    expected = [
        _bisect_distance(origin, direction, CURVED_SAG)
        for origin, direction in zip(origins, directions, strict=True)
    ]
    assert_allclose(distance, expected, atol=1e-4)


def test_missed_rays_are_nan(set_test_backend):
    """A ray that does not meet the grid is lost, without a warning."""
    origins = np.array([[60.0, 0.0, -10.0], [60.0, 60.0, -10.0], [0.0, 30.0, -10.0]])
    directions = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    geometry = GridSagGeometry(CoordinateSystem(), GRID, GRID, CURVED_SAG)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        distance = geometry.distance(_rays(origins, directions))

    assert be.all(be.isnan(distance))


def test_unconverged_ray_from_off_the_grid_is_nan(set_test_backend):
    """A ray that needs the edge sag has no distance until it converges."""
    geometry = GridSagGeometry(CoordinateSystem(), GRID, GRID, CURVED_SAG, max_iter=1)
    rays = _rays([[-30.0, 4.0, -15.0]], [[0.6, 0.0, 0.8]])

    assert be.all(be.isnan(geometry.distance(rays)))


def test_missed_ray_does_not_add_iterations(set_test_backend):
    """One lost ray must not keep the solver running for the whole bundle."""
    geometry = GridSagGeometry(CoordinateSystem(), GRID, GRID, CURVED_SAG)
    hit, miss = [1.0, 2.0, -10.0], [60.0, 0.0, -10.0]
    axis = [0.0, 0.0, 1.0]

    alone = _count_iterations(geometry, _rays([hit], [axis]))
    with_miss = _count_iterations(geometry, _rays([hit, miss], [axis, axis]))

    assert alone < 10
    assert with_miss <= alone + 1

    distance = geometry.distance(_rays([hit, miss], [axis, axis]))
    assert_allclose(distance[0], geometry.distance(_rays([hit], [axis]))[0], atol=1e-6)


def test_gradients_with_a_missed_ray(set_test_backend):
    """Torch gradients of valid rays stay finite when another ray misses."""
    if be.get_backend() != "torch":
        pytest.skip("Gradients require the torch backend")
    be.grad_mode.enable()

    def distance(sag_values, x0):
        geometry = GridSagGeometry(CoordinateSystem(), GRID, GRID, sag_values)
        rays = _rays(
            [[0.4, 2.3, -10.0], [-30.0, 4.3, -15.0], [60.0, 0.0, -10.0]],
            [[0.0, 0.0, 1.0], [0.6, 0.0, 0.8], [0.0, 0.0, 1.0]],
        )
        rays.x = rays.x + x0
        return geometry.distance(rays)[:2].sum()

    sag_values = be.asarray(CURVED_SAG).clone().requires_grad_(True)
    x0 = be.zeros(3).requires_grad_(True)
    distance(sag_values, x0).backward()

    assert be.all(be.isfinite(sag_values.grad))
    assert be.all(be.isfinite(x0.grad))

    step = 1e-4
    shift = be.asarray([step, step, step])
    numeric_x = (distance(sag_values, shift) - distance(sag_values, -shift)) / (
        2 * step
    )
    assert_allclose(x0.grad.sum(), numeric_x, rtol=1e-4, atol=1e-6)

    change = be.asarray(np.full_like(CURVED_SAG, step))
    numeric_sag = (
        distance(sag_values + change, x0) - distance(sag_values - change, x0)
    ) / (2 * step)
    assert_allclose(sag_values.grad.sum(), numeric_sag, rtol=1e-4, atol=1e-6)


def _grid_singlet(**surface_1):
    """Build a singlet whose first surface is configured by ``surface_1``."""
    lens = Optic()
    lens.surfaces.add(index=0, thickness=be.inf)
    kw = {"thickness": 5, "material": "N-BK7", "is_stop": True}
    lens.surfaces.add(index=1, **{**kw, **surface_1})
    lens.surfaces.add(index=2, radius=-50, thickness=45)
    lens.surfaces.add(index=3)
    lens.set_aperture("EPD", 10)
    lens.fields.set_type("angle")
    lens.fields.add(x=0, y=0)
    lens.fields.add(x=0, y=5)
    lens.wavelengths.add(0.55, is_primary=True)
    return lens


def test_grid_sag_vertex_radius_estimation(set_test_backend):
    """Vertex radius matches analytical curvature across grid layouts."""
    cs = CoordinateSystem()

    # Odd uniform grid with vertex on a grid node
    x = np.linspace(-10.0, 10.0, 21)
    X, Y = np.meshgrid(x, x)
    geom = GridSagGeometry(cs, x, x, (X**2 + Y**2) / 100.0)
    assert_allclose(geom.radius, 50.0, rtol=1e-6)

    # Flip and scale update the estimated vertex radius consistently
    geom.flip()
    assert_allclose(geom.radius, -50.0, rtol=1e-6)
    geom.scale(2.0)
    assert_allclose(geom.radius, -100.0, rtol=1e-6)

    # Even grid where (0, 0) lies between grid nodes, and non-uniform spacing
    x_even = np.linspace(-10.0, 10.0, 20)
    Xe, Ye = np.meshgrid(x_even, x_even)
    geom_even = GridSagGeometry(cs, x_even, x_even, (Xe**2 + Ye**2) / 100.0)
    assert_allclose(geom_even.radius, 50.0, rtol=1e-6)

    x_nonunif = np.array([-10.0, -2.0, 0.0, 1.0, 5.0])
    y_nonunif = np.array([-8.0, -1.0, 0.0, 3.0, 9.0])
    Xn, Yn = np.meshgrid(x_nonunif, y_nonunif)
    geom_nonunif = GridSagGeometry(cs, x_nonunif, y_nonunif, (Xn**2 + Yn**2) / 100.0)
    assert_allclose(geom_nonunif.radius, 50.0, rtol=1e-6)


def _even_asphere_sag(X, Y, radius, conic=0.0, a4=0.0, a6=0.0):
    """Sag of an even asphere with its vertex at the origin."""
    r2 = X**2 + Y**2
    c = 1.0 / radius
    base = c * r2 / (1.0 + np.sqrt(1.0 - (1.0 + conic) * c**2 * r2))
    return base + a4 * r2**2 + a6 * r2**3


def test_grid_sag_vertex_radius_noisy_fine_grid(set_test_backend):
    """Measurement noise on a finely sampled grid barely moves the radius."""
    cs = CoordinateSystem()
    x = np.linspace(-5.0, 5.0, 101)  # 0.1 mm spacing
    X, Y = np.meshgrid(x, x)
    clean = _even_asphere_sag(X, Y, 50.0)
    rng = np.random.default_rng(1637)
    radii = [
        float(GridSagGeometry(cs, x, x, clean + rng.normal(0, 10e-6, X.shape)).radius)
        for _ in range(10)
    ]
    # Three-point differences at the vertex gave 39 mm to 72 mm here
    assert_allclose(radii, np.full(10, 50.0), rtol=2e-3)


def test_grid_sag_vertex_radius_asphere(set_test_backend):
    """Conic and fourth-order terms do not shift the vertex radius."""
    cs = CoordinateSystem()
    x = np.linspace(-5.0, 5.0, 101)
    X, Y = np.meshgrid(x, x)

    parabola = _even_asphere_sag(X, Y, 50.0, conic=-1.0, a4=1e-4)
    assert_allclose(GridSagGeometry(cs, x, x, parabola).radius, 50.0, rtol=1e-9)

    # A sixth-order term is outside the fit and shifts it only slightly
    asphere = _even_asphere_sag(X, Y, 50.0, conic=0.5, a4=-2e-4, a6=-1e-7)
    assert_allclose(GridSagGeometry(cs, x, x, asphere).radius, 50.0, rtol=2e-4)

    # A coarse grid still holds enough samples for the quartic fit
    x_coarse = np.linspace(-10.0, 10.0, 21)
    Xc, Yc = np.meshgrid(x_coarse, x_coarse)
    coarse = _even_asphere_sag(Xc, Yc, 50.0, conic=-1.0, a4=1e-4)
    assert_allclose(
        GridSagGeometry(cs, x_coarse, x_coarse, coarse).radius, 50.0, rtol=1e-9
    )


def test_grid_sag_vertex_radius_small_grids(set_test_backend):
    """Grids with three or four samples along an axis use a lower order."""
    cs = CoordinateSystem()
    x3 = np.array([-1.0, 0.0, 1.0])
    x4 = np.array([-1.5, -0.5, 0.5, 1.5])
    y = np.linspace(-5.0, 5.0, 21)
    for x in (x3, x4):
        X, Y = np.meshgrid(x, y)
        sag = _even_asphere_sag(X, Y, 50.0, conic=-1.0)
        assert_allclose(GridSagGeometry(cs, x, y, sag).radius, 50.0, rtol=1e-9)


def test_grid_sag_vertex_radius_degenerate_cases(set_test_backend):
    """Flat, tilted, 2x2, and off-axis grids report infinite vertex radius."""
    cs = CoordinateSystem()
    x = np.linspace(-5.0, 5.0, 11)
    X, Y = np.meshgrid(x, x)

    # Flat and tilted planes
    assert bool(be.isinf(GridSagGeometry(cs, x, x, np.zeros_like(X)).radius))
    assert bool(be.isinf(GridSagGeometry(cs, x, x, 0.1 * X - 0.2 * Y + 3.0).radius))

    # 2x2 bilinear grid
    geom_2x2 = GridSagGeometry(cs, [-1.0, 1.0], [-1.0, 1.0], [[0.0, 0.1], [0.2, 0.3]])
    assert bool(be.isinf(geom_2x2.radius))

    # Grid that does not cover the optical axis (0, 0)
    x_off = np.array([1.0, 2.0, 3.0])
    Xo, Yo = np.meshgrid(x_off, x_off)
    geom_off = GridSagGeometry(cs, x_off, x_off, (Xo**2 + Yo**2) / 100.0)
    assert bool(be.isinf(geom_off.radius))


def test_grid_sag_paraxial_info_and_opd(set_test_backend, capsys):
    """f2(), info(), and OPD work on a singlet with a GridSagGeometry surface."""
    x = np.linspace(-10.0, 10.0, 21)
    X, Y = np.meshgrid(x, x)
    sag = (X**2 + Y**2) / 100.0

    ref = _grid_singlet(radius=50.0)
    lens = _grid_singlet(
        surface_type="grid_sag",
        x_coordinates=x,
        y_coordinates=x,
        sag_values=sag,
    )

    assert_allclose(lens.paraxial.f2(), ref.paraxial.f2(), rtol=1e-6)

    lens.info()
    out = capsys.readouterr().out
    assert "Grid Sag" in out

    opd = OPD(lens, (0, 0), 0.55)
    assert bool(be.isfinite(opd.rms()))
