"""C2: batched, culled scene intersection agrees with the per-component loop.

The reference below is the pre-C2 ``intersect_scene`` loop: every component's
``intersect`` over every ray, nearest hit by a strict ``t < t_min`` update.
:class:`SceneIntersector` must return the same component index for every
ray, and the same distance and normals, on both backends, through each of its
paths: culled pairs, dense one-primitive-at-a-time, dense batched pairs and
the per-component fallback.

Kramer Harrison, 2026
"""

from __future__ import annotations

import numpy as np
import pytest

import optiland.backend as be
from optiland.backend.utils import to_numpy
from optiland.coordinate_system import CoordinateSystem
from optiland.nonsequential import MirrorConfig, NSQScene
from optiland.nonsequential.backends import _intersect
from optiland.nonsequential.backends._intersect import (
    SceneIntersector,
    batched_kernel,
    register_batched_kernel,
)
from optiland.nonsequential.backends.torch_backend import TorchBackend
from optiland.nonsequential.components.base import _get_transform
from optiland.nonsequential.components.geometry.analytic.annulus import (
    AnnularPlaneGeometry,
)
from optiland.nonsequential.components.geometry.analytic.frustum import (
    CylindricalFrustumGeometry,
)
from optiland.nonsequential.components.geometry.analytic.plane import (
    FinitePlaneGeometry,
    PlaneGeometry,
)
from optiland.nonsequential.components.geometry.analytic.sphere import (
    SphereGeometry,
)
from optiland.nonsequential.components.reflective import ReflectiveComponent
from optiland.nonsequential.ray_bundle import NSQRayBundle
from optiland.nonsequential.testing.scenes import lens_scene, surface_count_scene
from tests.nonsequential._c2_scenes import (
    baffles_scene,
    ball_lens_scene,
    curved_mirrors_scene,
    rotated_world_scene,
)
from tests.utils import assert_allclose


def _reference(rays: NSQRayBundle, components: list) -> tuple:
    """The pre-C2 per-component nearest-hit loop."""
    n = rays.num_rays
    t_min = be.ones(n) * be.inf
    normals = be.zeros((n, 3))
    n_geom = be.zeros((n, 3))
    comp_idx = np.full(n, -1, dtype=np.int32)
    t_min_np = np.full(n, np.inf)
    for i, comp in enumerate(components):
        t_c, normals_c, hit_c, n_geom_c = comp.intersect(rays)
        t_c_np = to_numpy(t_c)
        better_np = to_numpy(hit_c).astype(bool) & (t_c_np < t_min_np)
        better = be.array(better_np)
        t_min = be.where(better, t_c, t_min)
        normals = be.where(better[:, None], normals_c, normals)
        n_geom = be.where(better[:, None], n_geom_c, n_geom)
        t_min_np = np.where(better_np, t_c_np, t_min_np)
        comp_idx = np.where(better_np, i, comp_idx)
    return t_min, normals, comp_idx, n_geom


def _random_rays(
    n: int, centre: np.ndarray, spread: object, seed: int, bias: object = 0.0
) -> NSQRayBundle:
    """Rays from a box around ``centre``, random directions; 10% dead.

    ``bias`` is added to the Gaussian direction before normalizing.
    """
    rng = np.random.default_rng(seed)
    pos = centre + np.asarray(spread) * rng.uniform(-1.0, 1.0, size=(n, 3))
    d = rng.normal(size=(n, 3)) + np.asarray(bias)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    alive = rng.uniform(size=n) > 0.1
    ones = np.ones(n)
    rays = NSQRayBundle(
        x=pos[:, 0].copy(),
        y=pos[:, 1].copy(),
        z=pos[:, 2].copy(),
        L=d[:, 0].copy(),
        M=d[:, 1].copy(),
        N=d[:, 2].copy(),
        flux=ones.copy(),
        wavelength=0.55 * ones,
        n_current=ones.copy(),
        bounce=np.zeros(n, dtype=np.int32),
        alive=alive,
    )
    if be.get_backend() == "torch":
        rays = TorchBackend()._ensure_torch_bundle(rays)
    return rays


def _assert_same(got: tuple, ref: tuple) -> None:
    t, normals, comp_idx, n_geom = got
    t_ref, normals_ref, comp_ref, n_geom_ref = ref
    np.testing.assert_array_equal(comp_idx, comp_ref)
    hit = comp_ref >= 0
    assert hit.any() and (~hit).any()
    t_np = to_numpy(t)
    assert np.all(np.isinf(t_np[~hit]))
    assert_allclose(t_np[hit], to_numpy(t_ref)[hit], rtol=1e-12, atol=0.0)
    assert_allclose(to_numpy(normals), to_numpy(normals_ref), rtol=1e-12, atol=1e-15)
    assert_allclose(to_numpy(n_geom), to_numpy(n_geom_ref), rtol=1e-12, atol=1e-15)


def _many_planes_scene() -> NSQScene:
    """Six overlapping tilted finite planes: a dense group of K > 4."""
    scene = NSQScene()
    for i in range(6):
        scene.add_component(
            f"P{i}",
            ReflectiveComponent(
                CoordinateSystem(z=2.0 * i, rx=0.1 * i, ry=-0.05 * i),
                FinitePlaneGeometry(width=40.0, height=40.0),
                reflectance=0.5,
            ),
        )
    return scene


def _multi_kind_scene() -> NSQScene:
    """Two of every remaining kind: spheres, frustums, infinite planes."""
    scene = NSQScene()
    parts = [
        ("S1", CoordinateSystem(z=4.0), SphereGeometry(radius=3.0)),
        ("S2", CoordinateSystem(x=2.0, z=9.0), SphereGeometry(radius=2.0)),
        (
            "F1",
            CoordinateSystem(z=0.0),
            CylindricalFrustumGeometry(
                r_front=8.0, r_back=10.0, z_front=-5.0, z_back=15.0
            ),
        ),
        (
            "F2",
            CoordinateSystem(y=1.0, z=2.0, rx=0.2),
            CylindricalFrustumGeometry(
                r_front=5.0, r_back=3.0, z_front=0.0, z_back=6.0
            ),
        ),
        ("P1", CoordinateSystem(z=12.0, ry=0.3), PlaneGeometry()),
        ("P2", CoordinateSystem(z=-6.0), PlaneGeometry()),
        (
            "A1",
            CoordinateSystem(z=7.0),
            AnnularPlaneGeometry(inner_radius=1.0, outer_radius=6.0),
        ),
        (
            "A2",
            CoordinateSystem(z=8.0, rx=-0.1),
            AnnularPlaneGeometry(inner_radius=0.5, outer_radius=4.0, z_offset=0.2),
        ),
    ]
    for name, cs, geometry in parts:
        scene.add_component(name, ReflectiveComponent(cs, geometry, reflectance=0.5))
    return scene


_SCENES = {
    "curved_mirrors": (curved_mirrors_scene, np.array([0.0, 0.0, 10.0]), 60.0),
    "ball_lens": (ball_lens_scene, np.array([0.0, 0.0, 10.0]), 20.0),
    "baffles": (baffles_scene, np.array([0.0, 0.0, 15.0]), 15.0),
    "rotated_world": (rotated_world_scene, np.array([3.0, -2.0, 60.0]), 30.0),
    "lens": (lens_scene, np.array([0.0, 0.0, 0.0]), 15.0),
    "decoys": (
        lambda: surface_count_scene(12),
        np.array([3250.0, 0.0, 0.0]),
        np.array([3300.0, 5.0, 1.0]),
    ),
    "many_planes": (_many_planes_scene, np.array([0.0, 0.0, 5.0]), 10.0),
    "multi_kind": (_multi_kind_scene, np.array([0.0, 0.0, 4.0]), 12.0),
}


@pytest.mark.parametrize("name", sorted(_SCENES))
def test_matches_per_component_loop(set_test_backend, name: str) -> None:
    """Every ray's nearest hit equals the pre-C2 loop's, on both backends."""
    build, centre, spread = _SCENES[name]
    components = build().surfaces
    bias = (0.0, 0.0, 20.0) if name == "decoys" else 0.0
    rays = _random_rays(4000, centre, spread, seed=len(name), bias=bias)
    intersector = SceneIntersector.from_components(components)
    # Run twice: the second call exercises the skipped-culling path of
    # groups that were dense on the first.
    for _ in range(2):
        _assert_same(intersector.intersect(rays), _reference(rays, components))


def test_sorted_reduction_matches(set_test_backend, monkeypatch) -> None:
    """The sort-based reduction (large scenes) agrees with the dense one."""
    monkeypatch.setattr(_intersect, "_DENSE_REDUCE_LIMIT", 0)
    components = _multi_kind_scene().surfaces
    rays = _random_rays(3000, np.array([0.0, 0.0, 4.0]), 12.0, seed=12)
    intersector = SceneIntersector.from_components(components)
    _assert_same(intersector.intersect(rays), _reference(rays, components))


class _OverridingComponent(ReflectiveComponent):
    """A component that overrides ``intersect`` itself."""

    def intersect(self, rays: NSQRayBundle) -> tuple:
        return super().intersect(rays)


def test_component_overriding_intersect_is_called(set_test_backend) -> None:
    """A component with its own ``intersect`` is never batched past it."""
    comp = _OverridingComponent(
        CoordinateSystem(z=2.0), FinitePlaneGeometry(aperture_radius=3.0), 1.0
    )
    components = [comp, *lens_scene().surfaces]
    intersector = SceneIntersector.from_components(components)
    assert intersector.fallback_indices == [0]
    rays = _random_rays(3000, np.zeros(3), 10.0, seed=13)
    _assert_same(intersector.intersect(rays), _reference(rays, components))


def test_all_dead_rays_hit_nothing(set_test_backend) -> None:
    """A bundle with no alive ray returns only misses."""
    components = lens_scene().surfaces
    rays = _random_rays(50, np.zeros(3), 5.0, seed=1)
    rays.alive = be.array(np.zeros(50, dtype=bool))
    t, normals, comp_idx, _ = SceneIntersector.from_components(components).intersect(
        rays
    )
    assert np.all(comp_idx == -1)
    assert np.all(np.isinf(to_numpy(t)))
    assert np.all(to_numpy(normals) == 0.0)


def test_ties_go_to_the_lowest_component_index() -> None:
    """Coincident surfaces resolve to the first component, as before."""
    scene = NSQScene()
    for name in ("A", "B", "C"):
        scene.add_mirror(
            name,
            CoordinateSystem(z=5.0),
            MirrorConfig(radius=float("inf"), reflectance=0.5, aperture_radius=10.0),
        )
    rays = _random_rays(500, np.array([0.0, 0.0, -2.0]), 1.0, seed=3)
    _, _, comp_idx, _ = SceneIntersector.from_components(scene.surfaces).intersect(rays)
    _, _, comp_ref, _ = _reference(rays, scene.surfaces)
    np.testing.assert_array_equal(comp_idx, comp_ref)
    assert set(np.unique(comp_idx)) <= {-1, 0}


class _CustomPlane(PlaneGeometry):
    """A geometry subclass the batched kernels do not know."""


def _custom_scene() -> list:
    scene = NSQScene()
    scene.add_component(
        "custom",
        ReflectiveComponent(CoordinateSystem(z=3.0), _CustomPlane(), reflectance=1.0),
    )
    scene.add_mirror(
        "M",
        CoordinateSystem(z=6.0),
        MirrorConfig(radius=-50.0, reflectance=1.0, aperture_radius=4.0),
    )
    return scene.surfaces


def test_unknown_geometry_takes_the_fallback_path(set_test_backend) -> None:
    """A geometry with no batched kernel is traced per component."""
    components = _custom_scene()
    intersector = SceneIntersector.from_components(components)
    assert intersector.fallback_indices == [0]
    rays = _random_rays(2000, np.array([0.0, 0.0, 4.0]), 4.0, seed=9)
    _assert_same(intersector.intersect(rays), _reference(rays, components))


def test_unregistered_kind_takes_the_fallback_path(set_test_backend) -> None:
    """A kind without a registered kernel (e.g. a new IR kind) falls back."""
    components = _custom_scene()[1:]
    transforms = [_get_transform(c.cs) for c in components]
    intersector = SceneIntersector(components, ["sag_newton"], transforms)
    assert batched_kernel("sag_newton") is None
    assert intersector.fallback_indices == [0]
    rays = _random_rays(2000, np.array([0.0, 0.0, 4.0]), 4.0, seed=10)
    _assert_same(intersector.intersect(rays), _reference(rays, components))


def test_registered_kernel_is_used(monkeypatch) -> None:
    """Registering a kernel for a kind routes its primitives through it."""
    monkeypatch.setattr(
        _intersect, "_BATCHED_KERNELS", dict(_intersect._BATCHED_KERNELS)
    )
    calls = []

    class _Spy(type(batched_kernel("plane"))):
        def group_key(self, geometry):
            calls.append(type(geometry).__name__)
            return "infinite" if type(geometry) is _CustomPlane else None

        def local_bound(self, geometry):
            return None

    register_batched_kernel("custom_plane", _Spy())
    components = _custom_scene()
    transforms = [_get_transform(c.cs) for c in components]
    intersector = SceneIntersector(components, ["custom_plane", "conic"], transforms)
    assert calls == ["_CustomPlane"]
    assert intersector.fallback_indices == []
    rays = _random_rays(1000, np.array([0.0, 0.0, 4.0]), 4.0, seed=11)
    _assert_same(intersector.intersect(rays), _reference(rays, components))


def test_torch_gradient_matches_per_component_loop() -> None:
    """d(t, normals)/d(radius) through the batched path equals the loop's."""
    torch = pytest.importorskip("torch")
    be.set_backend("torch")
    be.set_device("cpu")
    be.set_precision("float64")
    try:
        grads = []
        for use_batched in (True, False):
            radius = torch.tensor(-60.0, dtype=torch.float64, requires_grad=True)
            scene = NSQScene()
            scene.add_mirror(
                "M1",
                CoordinateSystem(z=10.0, rx=0.05),
                MirrorConfig(radius=radius, reflectance=1.0, aperture_radius=8.0),
            )
            scene.add_mirror(
                "M2",
                CoordinateSystem(z=20.0),
                MirrorConfig(
                    radius=80.0, conic=-0.5, reflectance=1.0, aperture_radius=8.0
                ),
            )
            rays = _random_rays(3000, np.array([0.0, 0.0, 0.0]), 3.0, seed=4)
            rays.L, rays.M, rays.N = (
                be.array(np.zeros(3000)),
                be.array(np.zeros(3000)),
                be.array(np.ones(3000)),
            )
            if use_batched:
                out = SceneIntersector.from_components(scene.surfaces).intersect(rays)
            else:
                out = _reference(rays, scene.surfaces)
            t, normals, comp_idx, _ = out
            hit = torch.as_tensor(comp_idx >= 0)
            loss = (t[hit] ** 2).sum() + (normals[hit] ** 2 * 3.0).sum()
            (grad,) = torch.autograd.grad(loss, radius)
            grads.append(float(grad))
        assert np.isfinite(grads[0]) and grads[0] != 0.0
        assert_allclose(grads[0], grads[1], rtol=1e-12, atol=0.0)
    finally:
        be.set_backend("numpy")


def test_backend_overriding_intersect_scene_is_honoured() -> None:
    """A backend subclass with its own ``intersect_scene`` keeps being used."""
    from optiland.nonsequential.backends.numpy_backend import NumpyBackend  # noqa: PLC0415

    calls = []

    class _Custom(NumpyBackend):
        def intersect_scene(self, rays, components):
            calls.append(rays.num_rays)
            return super().intersect_scene(rays, components)

    scene = lens_scene()
    ref = scene.trace(num_rays=500, seed=2, backend=NumpyBackend(seed=2))
    got = scene.trace(num_rays=500, seed=2, backend=_Custom(seed=2))
    assert calls
    assert got.total_flux_detected == ref.total_flux_detected
