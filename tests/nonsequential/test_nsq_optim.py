"""Tests for the differentiable detector losses and ``NSQOptimizationProblem`` (C6a)."""

from __future__ import annotations

import time

import numpy as np
import pytest

import optiland.backend as be
from optiland.coordinate_system import CoordinateSystem
from optiland.geometries import BSplineSagGeometry
from optiland.nonsequential import (
    CollimatedSourceConfig,
    IrradianceDetectorConfig,
    LensConfig,
    NSQOptimizationProblem,
    NSQScene,
    Spectrum,
    SurfaceConfig,
    efficiency,
    refine_coefficients,
    target_irradiance_loss,
    uniformity_loss,
)
from optiland.nonsequential.results.irradiance_map import IrradianceMap
from tests.utils import assert_allclose


def _map(values) -> IrradianceMap:
    """An IrradianceMap carrying ``values`` (ny, nx) as the flux buffer."""
    values = np.asarray(values, dtype=float)
    ny, nx = values.shape
    return IrradianceMap(
        irradiance=values,
        x_coords=np.arange(nx, dtype=float),
        y_coords=np.arange(ny, dtype=float),
        total_flux=float(values.sum()),
        num_rays_hit=1,
        data=be.array(values.ravel()),
    )


# ---------------------------------------------------------------------------
# Losses against hand-computed values (both backends)
# ---------------------------------------------------------------------------

IMG = np.array([[1.0, 3.0], [2.0, 4.0]])
TGT = np.array([[4.0, 1.0], [1.0, 4.0]])


def test_mse_normalized(set_test_backend):
    p, q = IMG / IMG.sum(), TGT / TGT.sum()
    expected = np.mean((p - q) ** 2)
    got = target_irradiance_loss(_map(IMG), None, TGT, metric="mse")
    assert_allclose(got, expected)


def test_mse_unnormalized(set_test_backend):
    expected = np.mean((IMG - TGT) ** 2)
    got = target_irradiance_loss(_map(IMG), None, TGT, metric="mse", normalize=False)
    assert_allclose(got, expected)


def test_kl_normalized(set_test_backend):
    p, q = IMG / IMG.sum(), TGT / TGT.sum()
    expected = np.sum(q * np.log(q / p))
    got = target_irradiance_loss(_map(IMG), None, TGT, metric="kl")
    assert_allclose(got, expected, rtol=1e-9)


def test_loss_zero_when_image_equals_target(set_test_backend):
    assert_allclose(target_irradiance_loss(_map(IMG), None, IMG), 0.0, atol=1e-20)
    assert_allclose(
        target_irradiance_loss(_map(IMG), None, 7.0 * IMG, metric="kl"), 0.0, atol=1e-9
    )


def test_target_callable_and_shape_error(set_test_backend):
    got = target_irradiance_loss(_map(IMG), None, lambda ny, nx: TGT)
    assert_allclose(got, target_irradiance_loss(_map(IMG), None, TGT))
    with pytest.raises(ValueError, match="does not match"):
        target_irradiance_loss(_map(IMG), None, np.ones((3, 3)))
    with pytest.raises(ValueError, match="metric"):
        target_irradiance_loss(_map(IMG), None, TGT, metric="l1")


def test_uniformity(set_test_backend):
    expected = np.var(IMG) / np.mean(IMG) ** 2
    assert_allclose(uniformity_loss(_map(IMG)), expected)
    assert_allclose(uniformity_loss(_map(np.full((3, 3), 2.0))), 0.0, atol=1e-20)
    mask = np.array([[True, True], [False, False]])
    sub = IMG[mask]
    assert_allclose(uniformity_loss(_map(IMG), mask=mask), sub.var() / sub.mean() ** 2)


def test_efficiency(set_test_backend):
    assert_allclose(efficiency(_map(IMG), total_flux_in=20.0), IMG.sum() / 20.0)
    with pytest.raises(ValueError, match="total_flux_in"):
        efficiency(_map(IMG))


def test_loss_resolves_detector_from_simulation_result():
    class _Sim:
        detectors = {"A": _map(IMG), "B": _map(TGT)}
        total_flux_in = 20.0

    with pytest.raises(ValueError, match="detector="):
        uniformity_loss(_Sim())
    assert_allclose(efficiency(_Sim(), "B"), TGT.sum() / 20.0)


def test_loss_has_gradient_through_buffer():
    be.set_backend("torch")
    be.set_precision("float64")
    try:
        data = be.array(IMG.ravel()).detach().clone().requires_grad_(True)
        imap = _map(IMG)
        imap.data = data
        target_irradiance_loss(imap, None, TGT).backward()
        assert data.grad is not None
        assert float(be.sum(be.abs(data.grad))) > 0.0
    finally:
        be.set_backend("numpy")


# ---------------------------------------------------------------------------
# Optimization problem (torch only)
# ---------------------------------------------------------------------------

DOMAIN = (-8.0, 8.0, -8.0, 8.0)


@pytest.fixture
def torch_backend():
    pytest.importorskip("torch")
    be.set_backend("torch")
    be.set_precision("float64")
    be.set_device("cpu")
    be.grad_mode.enable()
    yield
    be.set_backend("numpy")


def _blob(ny: int, nx: int) -> np.ndarray:
    y, x = np.mgrid[:ny, :nx]
    r2 = ((x - 0.35 * nx) / (0.15 * nx)) ** 2 + ((y - 0.5 * ny) / (0.15 * ny)) ** 2
    return np.exp(-0.5 * r2) + 0.05


def _scene_fn(params, stage):
    """Collimated beam, flat front, B-spline back face, Gaussian-splat detector."""
    geom = BSplineSagGeometry(
        CoordinateSystem(),
        radius=float("inf"),
        domain=DOMAIN,
        coefficients=params["c"],
        aperture_radius=6.0,
        tol=1e-7,
        max_iter=20,
    )
    scene = NSQScene()
    scene.add_source(
        "S",
        CoordinateSystem(z=-5.0),
        CollimatedSourceConfig(
            spectrum=Spectrum.monochromatic(0.55), total_flux=1.0, aperture_radius=4.0
        ),
    )
    scene.add_lens(
        "L",
        CoordinateSystem(z=0.0),
        LensConfig(
            r1=1e6,
            r2=-50.0,
            thickness=5.0,
            material="N-BK7",
            front_aperture_radius=6.0,
            back=SurfaceConfig(geometry=geom),
        ),
    )
    n = stage.resolution or 16
    scene.add_detector(
        "D",
        CoordinateSystem(z=60.0),
        IrradianceDetectorConfig(
            width=16.0,
            height=16.0,
            num_pixels_x=n,
            num_pixels_y=n,
            splat="gaussian",
            splat_sigma=1.0,
        ),
    )
    return scene


def _problem(**kw) -> NSQOptimizationProblem:
    kw.setdefault("num_rays", 500)
    kw.setdefault("resolution", 8)
    params = kw.pop("params", {"c": np.zeros((4, 4))})
    return NSQOptimizationProblem(
        _scene_fn,
        params,
        lambda r: target_irradiance_loss(r, "D", _blob),
        **kw,
    )


def test_gradient_matches_central_finite_difference(torch_backend):
    rng = np.random.default_rng(0)
    c0 = 0.02 * rng.standard_normal((4, 4))
    prob = _problem(params={"c": c0}, seed_schedule="fixed", seed=7)
    loss, grads = prob.loss_and_grads()
    g = grads["c"].numpy()
    assert np.isfinite(g).all() and np.abs(g).max() > 0.0
    h = 1e-4
    for idx in [(1, 1), (2, 1), (0, 3)]:
        vals = []
        for sign in (+1, -1):
            c = c0.copy()
            c[idx] += sign * h
            p = _problem(params={"c": c}, seed_schedule="fixed", seed=7)
            vals.append(p.evaluate(seed=7))
        fd = (vals[0] - vals[1]) / (2 * h)
        assert g[idx] == pytest.approx(fd, rel=1e-4, abs=1e-12), idx


def test_fixed_seed_is_deterministic(torch_backend):
    runs = []
    for _ in range(2):
        prob = _problem(seed_schedule="fixed", seed=3, num_rays=200)
        runs.append(prob.run(steps=2, lr=0.05))
    assert runs[0] == runs[1]


def test_fresh_vs_fixed_seed(torch_backend):
    fixed = _problem(seed_schedule="fixed", seed=3)
    fresh = _problem(seed_schedule="fresh", seed=3)
    # Same parameters before the first update: step 0 uses the base seed in both.
    assert fixed._seed_for(0) == fresh._seed_for(0) == 3
    assert {fixed._seed_for(i) for i in range(4)} == {3}
    assert [fresh._seed_for(i) for i in range(4)] == [3, 4, 5, 6]
    # Zero parameters do not move on step 0, so the loss differs only through the seed.
    a = fixed.evaluate(seed=3)
    b = fixed.evaluate(seed=4)
    assert a != b
    with pytest.raises(ValueError, match="seed_schedule"):
        _problem(seed_schedule="other")


def test_step_requires_optimizer(torch_backend):
    with pytest.raises(RuntimeError, match="configure_optimizer"):
        _problem().step()


def test_requires_gradient_backend():
    be.set_backend("numpy")
    with pytest.raises(RuntimeError, match="gradients"):
        _problem()


def test_ray_schedule_applies_at_steps_and_refines(torch_backend, monkeypatch):
    calls = []
    original = BSplineSagGeometry.refine

    def spy(self, factor=2):
        calls.append((len(calls), tuple(self.coefficients.shape), factor))
        return original(self, factor)

    monkeypatch.setattr(BSplineSagGeometry, "refine", spy)

    seen = []

    def scene_fn(params, stage):
        seen.append((stage.num_rays, stage.resolution, tuple(params["c"].shape)))
        return _scene_fn(params, stage)

    schedule = {
        2: {"num_rays": 300, "resolution": 12, "refine": {"c": 2}},
        3: {"refine": ["c"]},
    }
    prob = NSQOptimizationProblem(
        scene_fn,
        {"c": np.zeros((4, 4))},
        lambda r: target_irradiance_loss(r, "D", _blob),
        num_rays=200,
        resolution=8,
        ray_schedule=schedule,
    )
    first = prob.params["c"]
    prob.run(steps=4, lr=0.02)
    assert seen[:2] == [(200, 8, (4, 4))] * 2
    assert seen[2] == (300, 12, (5, 5))
    assert seen[3] == (300, 12, (7, 7))
    assert [(c[1], c[2]) for c in calls] == [((4, 4), 2), ((5, 5), 2)]
    assert prob.params["c"] is not first
    assert prob.stage.refinements == {"c": 2}
    assert len(prob.history) == 4 and np.isfinite(prob.history).all()
    # The optimizer was rebuilt over the new tensor and updated it.
    assert prob._optimizer.param_groups[0]["params"][0] is prob.params["c"]


def test_refine_coefficients_preserves_surface(torch_backend):
    rng = np.random.default_rng(1)
    c = 0.05 * rng.standard_normal((5, 5))
    cs = CoordinateSystem()
    coarse = BSplineSagGeometry(cs, float("inf"), DOMAIN, c)
    fine = BSplineSagGeometry(cs, float("inf"), DOMAIN, refine_coefficients(c, 2))
    xs = np.linspace(-6, 6, 9)
    x, y = np.meshgrid(xs, xs)
    assert_allclose(
        fine.sag(be.array(x.ravel()), be.array(y.ravel())),
        coarse.sag(be.array(x.ravel()), be.array(y.ravel())),
        atol=1e-9,
    )


def test_caustic_converges_on_coarse_target(torch_backend):
    """CI-light caustic: coefficient grid 4x4, 16x16 target, 2e3 rays, 25 Adam steps."""
    prob = _problem(num_rays=2000, resolution=16, seed_schedule="fresh", seed=0)
    initial = prob.evaluate(seed=123)
    t0 = time.perf_counter()
    prob.run(steps=25, lr=0.05)
    wall = time.perf_counter() - t0
    final = prob.evaluate(seed=123)  # same fresh seed, so a like-for-like score
    assert initial / final >= 3.0, (initial, final)
    assert wall <= 30.0, wall
