from __future__ import annotations

import numpy as np
import pytest
from numba import njit

import optiland.backend as be
from optiland import scatter
from optiland.optic import Optic
from optiland.rays import RealRays
from tests.utils import assert_allclose


class TestGetPointLambertian:
    def test_point_within_unit_disk(self):
        for _ in range(1000):
            x, y = scatter.get_point_lambertian()
            assert x**2 + y**2 <= 1

    def test_randomness(self):
        points = [scatter.get_point_lambertian() for _ in range(1000)]
        unique_points = set(points)
        assert len(unique_points) == 1000

    def test_output_type(self):
        x, y = scatter.get_point_lambertian()
        assert isinstance(x, float)
        assert isinstance(y, float)


class TestGetPointGaussian:
    def test_output_type(self):
        x, y = scatter.get_point_gaussian(1)
        assert isinstance(x, float)
        assert isinstance(y, float)

    def test_randomness(self):
        points = [scatter.get_point_gaussian(1) for _ in range(1000)]
        unique_points = set(points)
        assert len(unique_points) == 1000


class TestScatter:
    def test_output_type(self):
        L, M, N, nx, ny, nz = be.random.rand(6)
        s = scatter.scatter(L, M, N, nx, ny, nz, scatter.get_point_lambertian)
        assert isinstance(s, be.ndarray)

    def test_randomness(self):
        L, M, N, nx, ny, nz = be.random.rand(6)
        points = [
            scatter.scatter(L, M, N, nx, ny, nz, scatter.get_point_lambertian)
            for _ in range(1000)
        ]
        unique_points = list(set(tuple(point) for point in points))
        assert len(unique_points) == 1000

    def test_large_L(self):
        nx = 0.1
        ny = 0.3
        nz = be.sqrt(1 - nx**2 - ny**2)
        L = 0.99999
        M = 0.0
        N = be.sqrt(1 - L**2)
        s = scatter.scatter(L, M, N, nx, ny, nz, scatter.get_point_lambertian)
        assert be.isclose(be.linalg.norm(s), 1)

    def test_output_unit_vector(self):
        for _ in range(1000):
            L, M, N, nx, ny, nz = be.random.rand(6)

            mag = be.sqrt(L**2 + M**2 + N**2)
            L /= mag
            M /= mag
            N /= mag

            mag = be.sqrt(nx**2 + ny**2 + nz**2)
            nx /= mag
            ny /= mag
            nz /= mag

            s = scatter.scatter(L, M, N, nx, ny, nz, scatter.get_point_lambertian)
            assert be.isclose(be.linalg.norm(s), 1)


class TestFuncWrapper:
    def test_output_type(self):
        func = scatter.get_point_lambertian
        wrapped_func = scatter.func_wrapper(func)
        assert callable(wrapped_func)

    def test_output(self):
        func = scatter.get_point_lambertian
        wrapped_func = scatter.func_wrapper(func)
        out = wrapped_func()
        assert isinstance(out, tuple)


class TestScatterParallel:
    def test_output_type(self):
        L, M, N, nx, ny, nz = be.random.rand(6, 10)
        s = scatter.scatter_parallel(L, M, N, nx, ny, nz, scatter.get_point_lambertian)
        assert isinstance(s, be.ndarray)

    def test_randomness(self):
        L, M, N, nx, ny, nz = be.random.rand(6, 1000)
        points = scatter.scatter_parallel(
            L,
            M,
            N,
            nx,
            ny,
            nz,
            scatter.get_point_lambertian,
        )
        unique_points = list(set(tuple(point) for point in points))
        assert len(unique_points) == 1000

    def test_output_unit_vector(self):
        L, M, N, nx, ny, nz = be.random.rand(6, 1000)

        mag = be.sqrt(L**2 + M**2 + N**2)
        L /= mag
        M /= mag
        N /= mag

        mag = be.sqrt(nx**2 + ny**2 + nz**2)
        nx /= mag
        ny /= mag
        nz /= mag

        s = scatter.scatter_parallel(L, M, N, nx, ny, nz, scatter.get_point_lambertian)
        assert be.allclose(be.linalg.norm(s, axis=1), 1)


class TestLamberianBSDF:
    def test_output_type(self):
        scatterer = scatter.LambertianBSDF()
        x = be.random.rand(100)
        L, M, N, nx, ny, nz = be.random.rand(6, 100)
        rays = RealRays(x, x, x, L, M, N, x, x)
        s = scatterer.scatter(rays, nx, ny, nz)
        assert isinstance(s, RealRays)

    def test_output_unit_vector(self):
        scatterer = scatter.LambertianBSDF()
        x = be.random.rand(100)
        L, M, N, nx, ny, nz = be.random.rand(6, 100)

        mag = be.sqrt(L**2 + M**2 + N**2)
        L /= mag
        M /= mag
        N /= mag

        mag = be.sqrt(nx**2 + ny**2 + nz**2)
        nx /= mag
        ny /= mag
        nz /= mag

        rays = RealRays(x, x, x, L, M, N, x, x)
        rays_out = scatterer.scatter(rays, nx, ny, nz)

        mag = rays_out.L**2 + rays_out.M**2 + rays_out.N**2
        assert be.allclose(mag, 1)


class TestGaussianBSDF:
    def test_output(self):
        scatterer = scatter.GaussianBSDF(sigma=0.01)
        x = be.random.rand(100)
        L, M, N, nx, ny, nz = be.random.rand(6, 100)

        mag = be.sqrt(L**2 + M**2 + N**2)
        L /= mag
        M /= mag
        N /= mag

        mag = be.sqrt(nx**2 + ny**2 + nz**2)
        nx /= mag
        ny /= mag
        nz /= mag

        rays = RealRays(x, x, x, L, M, N, x, x)
        rays_out = scatterer.scatter(rays, nx, ny, nz)

        mag = rays_out.L**2 + rays_out.M**2 + rays_out.N**2
        assert be.allclose(mag, 1)
        assert isinstance(rays_out, RealRays)


# Sample sizes are fixed and every statistical tolerance is at least 5 standard
# errors.


def _rays(n, direction):
    zeros = be.zeros(n)
    L, M, N = (be.ones(n) * float(c) for c in direction)
    return RealRays(zeros, zeros, zeros, L, M, N, be.ones(n), be.ones(n) * 0.55)


def _trace_ray(surfaces):
    """Trace one marginal-zone ray and return its direction cosines."""
    optic = Optic()
    optic.surfaces.add(index=0, thickness=np.inf)
    for index, kwargs in enumerate(surfaces, start=1):
        optic.surfaces.add(index=index, **kwargs)
    optic.surfaces.add(index=len(surfaces) + 1)
    optic.set_aperture("EPD", 10)
    optic.set_field_type("angle")
    optic.add_field(y=0)
    optic.add_wavelength(0.55, is_primary=True)
    ray = optic.trace_generic(0, 0, 0, 0.8, 0.55)
    return np.array([be.to_numpy(c)[0] for c in (ray.L, ray.M, ray.N)])


@njit
def _disk_centre():
    return 0.0, 0.0


class TestOutgoingSide:
    @pytest.mark.parametrize(
        "surfaces",
        [
            pytest.param(
                [
                    {
                        "radius": 50,
                        "thickness": 5,
                        "material": "N-BK7",
                        "is_stop": True,
                    },
                    {"radius": -50, "thickness": 45},
                ],
                id="lens",
            ),
            pytest.param(
                [
                    {
                        "radius": -200,
                        "thickness": -50,
                        "material": "mirror",
                        "is_stop": True,
                    },
                    {"radius": -100, "thickness": 80, "material": "mirror"},
                ],
                id="second-mirror",
            ),
            pytest.param(
                [
                    {"thickness": -50, "material": "mirror", "is_stop": True},
                    {"surface_type": "paraxial", "f": -100, "thickness": -50},
                ],
                id="thin-lens-after-mirror",
            ),
        ],
    )
    def test_narrow_gaussian_follows_specular_or_refracted_ray(
        self, set_test_backend, surfaces
    ):
        plain = _trace_ray(surfaces)
        # scatter at the first surface of the lens, else at the second surface
        index = 0 if surfaces[0]["thickness"] > 0 else 1
        surfaces = list(surfaces)
        surfaces[index] = {**surfaces[index], "bsdf": scatter.GaussianBSDF(1e-6)}

        assert_allclose(_trace_ray(surfaces), plain, atol=1e-4)

    def test_normal_against_the_ray(self):
        s = scatter.scatter(0.0, 0.6, 0.8, 0.0, 0.0, -1.0, _disk_centre)

        assert_allclose(s, [0.0, 0.6, 0.8])

    def test_normal_along_x(self, set_test_backend):
        rays = _rays(100, (0.6, 0.8, 0))
        scatter.GaussianBSDF(0.01).scatter(rays, 1.0, 0.0, 0.0)

        assert_allclose(rays.L, np.full(100, 0.6), atol=0.1)
        assert_allclose(rays.M, np.full(100, 0.8), atol=0.1)
        assert_allclose(rays.L**2 + rays.M**2 + rays.N**2, np.ones(100))


class TestScatterDistribution:
    def test_lambertian_is_centred_on_the_normal(self, set_test_backend):
        n = 100_000
        # outgoing ray at 60 degrees, travelling against the surface normal
        rays = _rays(n, (0, np.sin(np.pi / 3), -np.cos(np.pi / 3)))
        scatter.LambertianBSDF().scatter(rays, 0.0, 0.0, 1.0)
        M, N = be.to_numpy(rays.M), be.to_numpy(rays.N)

        assert np.all(N <= 0)
        # standard errors: 0.5 / sqrt(n) for M, sqrt(1/18 / n) for the cosine
        assert_allclose(np.mean(M), 0.0, atol=0.01)
        assert_allclose(np.mean(-N), 2 / 3, atol=0.005)

    def test_gaussian_spread_about_the_specular_ray(self, set_test_backend):
        n, sigma = 100_000, 0.01
        rays = _rays(n, (0, 0.6, 0.8))
        scatter.GaussianBSDF(sigma).scatter(rays, 0.0, 0.0, 1.0)

        # standard errors: sigma / sqrt(n) and sigma / sqrt(2 n)
        for values, mean in ((be.to_numpy(rays.L), 0.0), (be.to_numpy(rays.M), 0.6)):
            assert_allclose(np.mean(values), mean, atol=6 * sigma / np.sqrt(n))
            assert_allclose(np.std(values), sigma, atol=6 * sigma / np.sqrt(2 * n))

    def test_samples_past_the_horizon_are_drawn_again(self, set_test_backend):
        # a wide spread about a grazing ray puts about half the samples past
        # the horizon, where the outgoing direction would have no real N
        rays = _rays(1000, (0, 0.99, np.sqrt(1 - 0.99**2)))
        scatter.GaussianBSDF(0.1).scatter(rays, 0.0, 0.0, 1.0)
        L, M, N = (be.to_numpy(c) for c in (rays.L, rays.M, rays.N))

        assert np.all(N >= 0)
        assert_allclose(L**2 + M**2 + N**2, np.ones(1000))

    @pytest.mark.parametrize(
        "bsdf", [scatter.LambertianBSDF(), scatter.GaussianBSDF(0.01)]
    )
    @pytest.mark.parametrize("component", ["L", "normal"])
    def test_nan_input_gives_nan(self, set_test_backend, bsdf, component):
        rays = _rays(3, (0, 0, 1))
        nan = be.array([0.0, np.nan, 0.0])
        nx = be.zeros(3)
        if component == "L":
            rays.L = nan
        else:
            nx = nan
        bsdf.scatter(rays, nx, 0.0, 1.0)

        out = np.array([be.to_numpy(c) for c in (rays.L, rays.M, rays.N)])
        assert np.all(np.isnan(out[:, 1]))
        assert np.all(np.isfinite(out[:, [0, 2]]))

    @pytest.mark.parametrize(
        "bsdf", [scatter.LambertianBSDF(), scatter.GaussianBSDF(0.1)]
    )
    def test_seeded_torch_run_repeats(self, set_test_backend, bsdf):
        if be.get_backend() != "torch":
            pytest.skip("the numba kernel keeps its own generator")
        torch = pytest.importorskip("torch")

        def run():
            torch.manual_seed(1618)
            rays = _rays(1000, (0, 0.6, 0.8))
            bsdf.scatter(rays, 0.0, 0.0, 1.0)
            return np.array([be.to_numpy(c) for c in (rays.L, rays.M, rays.N)])

        np.testing.assert_array_equal(run(), run())

    def test_custom_bsdf_needs_numpy_on_other_backends(self, set_test_backend):
        class CustomBSDF(scatter.BaseBSDF):
            scattering_function = staticmethod(_disk_centre)

        rays = _rays(3, (0, 0, 1))
        if be.get_backend() == "numpy":
            CustomBSDF().scatter(rays, 0.0, 0.0, 1.0)
            assert_allclose(be.to_numpy(rays.N), np.ones(3))
        else:
            with pytest.raises(NotImplementedError, match="NumPy backend"):
                CustomBSDF().scatter(rays, 0.0, 0.0, 1.0)
