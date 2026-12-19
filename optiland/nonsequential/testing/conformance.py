"""Conformance scenes: the shared scene list a backend must reproduce.

Kramer Harrison, 2026
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from optiland.nonsequential.testing import scenes as _s

if TYPE_CHECKING:
    from collections.abc import Callable

    from optiland.nonsequential.scene import NSQScene
    from optiland.nonsequential.tracer import SimulationResult


@dataclass(frozen=True)
class GradientParam:
    """One differentiable leaf of a gradient conformance scene.

    Attributes:
        name: Parameter label used in reports.
        get: Returns the leaf's current value (a float) from a built scene.
        set: Writes a value (a float or a ``torch.Tensor`` leaf) into a built
            scene.
        step: Central finite-difference step ``h`` for this leaf.
    """

    name: str
    get: Callable[[NSQScene], float]
    set: Callable[[NSQScene, Any], None]
    step: float


@dataclass(frozen=True)
class ConformanceScene:
    """A scene, its trace settings and what to compare.

    Attributes:
        name: Unique scene name.
        build: Builds a fresh scene (called once per trace).
        num_rays: Rays per trace.
        seed: Base RNG seed. The reference traces with ``seed``; the test
            backend with ``seed + seed_offset``.
        level: ``"forward"`` compares detector maps; ``"gradient"`` compares
            analytic and finite-difference gradients of ``metric``.
        max_depth: Maximum surface interactions per ray.
        params: Gradient leaves (gradient level only).
        metric: ``SimulationResult -> scalar`` whose gradient is compared
            (gradient level only). Must keep the autograd graph, e.g. a
            detector's ``total_flux``.
    """

    name: str
    build: Callable[[], NSQScene]
    num_rays: int
    seed: int
    level: Literal["forward", "gradient"]
    max_depth: int
    params: tuple[GradientParam, ...] = ()
    metric: Callable[[SimulationResult], Any] | None = None


def _total_flux_d(result: SimulationResult):
    return result.detectors["D"].total_flux


def _component(scene: NSQScene, name: str):
    return scene.component_registry.get(name).surfaces[0]


def _slab_k_param() -> GradientParam:
    def get(scene: NSQScene) -> float:
        return float(_component(scene, "entry").material_back.optiland_material._k)

    def set_(scene: NSQScene, value: Any) -> None:
        for name in ("entry", "exit"):
            comp = _component(scene, name)
            for mat in (comp.material_front, comp.material_back):
                if hasattr(mat.optiland_material, "_k"):
                    mat.optiland_material._k = value

    return GradientParam("k", get, set_, step=1e-7)


def _scatter_param(component: str) -> GradientParam:
    return GradientParam(
        "scatter_fraction",
        lambda scene: float(_component(scene, component).scatter_fraction),
        lambda scene, v: setattr(_component(scene, component), "scatter_fraction", v),
        step=0.02,
    )


def conformance_scenes() -> list[ConformanceScene]:
    """The scenes every backend is held to.

    The list holds the v2 validation scenes (one per
    ``tests/nonsequential/validation`` benchmark), the benchmark-harness
    scenes, and the gradient scenes. Each has a fixed seed, a light ray count
    and a level, so a full run stays well under a couple of minutes.

    Returns:
        New :class:`ConformanceScene` objects, forward scenes first.
    """
    fwd = "forward"
    n = 40_000
    forward = [
        ("absorbing_slab", _s.absorbing_slab_scene, n, 4),
        ("ar_coating", _s.ar_coating_scene, n, 4),
        ("fresnel_sweep", _s.fresnel_sweep_scene, n, 2),
        ("inverse_square", _s.inverse_square_scene, n, 2),
        ("lambertian_cos4", _s.lambertian_cos4_scene, n, 2),
        ("thin_lens_focus", _s.thin_lens_focus_scene, n, 4),
        ("tir_critical_angle", _s.tir_critical_angle_scene, n, 2),
        ("window_transmittance", _s.window_transmittance_scene, n, 40),
        ("bench_surface_count", lambda: _s.surface_count_scene(8), n, 4),
        ("bench_cavity", lambda: _s.cavity_scene(tilt_deg=1.5), 20_000, 24),
        ("bench_lens", _s.lens_scene, n, 4),
    ]
    scenes = [
        ConformanceScene(name, build, rays, 1000 + i, fwd, depth)
        for i, (name, build, rays, depth) in enumerate(forward)
    ]
    scenes += [
        ConformanceScene(
            "gradient_absorption_k",
            lambda: _s.absorbing_slab_scene(splat="bilinear"),
            10_000,
            2001,
            "gradient",
            4,
            params=(_slab_k_param(),),
            metric=_total_flux_d,
        ),
        ConformanceScene(
            "gradient_scatter_refractive",
            lambda: _s.scatter_fraction_scene(0.3, "refractive"),
            10_000,
            2002,
            "gradient",
            16,
            params=(_scatter_param("IF"),),
            metric=_total_flux_d,
        ),
        ConformanceScene(
            "gradient_scatter_reflective",
            lambda: _s.scatter_fraction_scene(0.3, "reflective"),
            10_000,
            2003,
            "gradient",
            16,
            params=(_scatter_param("M"),),
            metric=_total_flux_d,
        ),
    ]
    return scenes
