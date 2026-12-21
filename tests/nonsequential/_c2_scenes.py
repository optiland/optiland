"""Fixed-seed scenes for the C2 engine-equivalence test.

C2 batches intersection by primitive kind, caches transforms and removes host
round-trips. None of that may change a result beyond float64 rounding, so
``test_nsq_c2_equivalence.py`` traces every scene listed here and compares
its detector and ledger totals with totals the pre-change engine stored in
``data/c2_pre_change_totals.json``.

The list holds every conformance scene (one per ``validation/`` benchmark,
the benchmark-harness scenes and the gradient scenes, traced forward), the
IR-table scenes, the validation invariant scenes, and extra scenes that put
every batched primitive kind (plane, conic, sphere, annulus, frustum) and
every component kind (refractive, reflective, absorbing) through the
intersection dispatch, including tilted, curved and overlapping primitives
and bounded splitting.

Regenerate the stored totals only from the pre-change engine::

    python -m tests.nonsequential.test_nsq_c2_equivalence --regenerate

Kramer Harrison, 2026
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from optiland.coordinate_system import CoordinateSystem
from optiland.nonsequential import (
    VACUUM,
    CollimatedSourceConfig,
    IrradianceDetectorConfig,
    LensConfig,
    MirrorConfig,
    NSQMaterial,
    NSQScene,
    PointSourceConfig,
    RefractiveComponent,
    Spectrum,
)
from optiland.nonsequential.components.absorbing import AbsorbingComponent
from optiland.nonsequential.components.geometry.analytic.annulus import (
    AnnularPlaneGeometry,
)
from optiland.nonsequential.components.geometry.analytic.frustum import (
    CylindricalFrustumGeometry,
)
from optiland.nonsequential.components.geometry.analytic.plane import (
    FinitePlaneGeometry,
)
from optiland.nonsequential.components.geometry.analytic.sphere import (
    SphereGeometry,
)
from optiland.nonsequential.components.reflective import ReflectiveComponent
from optiland.nonsequential.ir.scene_ir import SamplingPolicy
from optiland.nonsequential.testing import conformance_scenes

if TYPE_CHECKING:
    from collections.abc import Callable

_MONO = Spectrum.monochromatic(0.55)


@dataclass(frozen=True)
class EquivalenceScene:
    """One fixed-seed trace whose totals must not move.

    Attributes:
        name: Unique key in the stored JSON.
        build: Builds a fresh scene.
        num_rays: Rays launched.
        seed: RNG seed.
        max_depth: Bounce cap.
    """

    name: str
    build: Callable[[], NSQScene]
    num_rays: int
    seed: int
    max_depth: int = 16


def _detector(scene: NSQScene, name: str, z: float, size: float, **cs) -> None:
    scene.add_detector(
        name,
        CoordinateSystem(z=z, **cs),
        IrradianceDetectorConfig(
            width=size, height=size, num_pixels_x=24, num_pixels_y=24, splat="hard"
        ),
    )


def curved_mirrors_scene() -> NSQScene:
    """Concave ellipsoid, convex sphere and hyperboloid mirrors, tilted.

    Every mirror is a ``conic`` primitive with a different curvature and
    conic constant, so the batched conic kernel sees mixed parameters in one
    call, and the tilts exercise the cached rotation matrices.
    """
    scene = NSQScene()
    scene.add_source(
        "S",
        CoordinateSystem(z=-20.0),
        CollimatedSourceConfig(spectrum=_MONO, total_flux=1.0, aperture_radius=6.0),
    )
    scene.add_mirror(
        "M1",
        CoordinateSystem(z=40.0, rx=float(np.radians(8.0))),
        MirrorConfig(radius=-150.0, conic=-0.4, reflectance=0.9, aperture_radius=15.0),
    )
    scene.add_mirror(
        "M2",
        CoordinateSystem(y=-14.0, z=-5.0, rx=float(np.radians(-10.0))),
        MirrorConfig(radius=200.0, conic=0.0, reflectance=0.8, aperture_radius=12.0),
    )
    scene.add_mirror(
        "M3",
        CoordinateSystem(y=4.0, z=-30.0, ry=float(np.radians(5.0))),
        MirrorConfig(radius=300.0, conic=-2.2, reflectance=0.95, aperture_radius=30.0),
    )
    _detector(scene, "D", 100.0, 120.0)
    _detector(scene, "B", -40.0, 120.0)
    return scene


def ball_lens_scene() -> NSQScene:
    """Refractive sphere (ball lens) and an apertured absorbing sphere cap."""
    glass = NSQMaterial.from_glass("N-BK7")
    scene = NSQScene()
    scene.add_source(
        "S",
        CoordinateSystem(z=-30.0),
        CollimatedSourceConfig(spectrum=_MONO, total_flux=1.0, aperture_radius=4.0),
    )
    scene.add_component(
        "ball",
        RefractiveComponent(
            CoordinateSystem(z=0.0),
            SphereGeometry(radius=5.0),
            material_front=VACUUM,
            material_back=glass,
        ),
    )
    scene.add_component(
        "cap",
        AbsorbingComponent(
            cs=CoordinateSystem(x=6.0, z=25.0),
            geometry=SphereGeometry(radius=4.0, aperture_radius=3.0),
        ),
    )
    _detector(scene, "D", 40.0, 30.0)
    _detector(scene, "B", -40.0, 60.0)
    return scene


def baffles_scene() -> NSQScene:
    """Point source in a tube: frustum, annulus and finite-plane primitives.

    Includes a rectangular and a circular finite plane (two plane variants)
    and a reflective annulus, so overlapping primitives of the same and of
    different kinds compete for the nearest hit.
    """
    scene = NSQScene()
    scene.add_source(
        "S",
        CoordinateSystem(),
        PointSourceConfig(spectrum=_MONO, total_flux=1.0, half_angle_deg=40.0),
    )
    scene.add_component(
        "tube",
        ReflectiveComponent(
            CoordinateSystem(z=0.0),
            CylindricalFrustumGeometry(r_front=6.0, r_back=9.0, z_front=2.0, z_back=30.0),
            reflectance=0.7,
        ),
    )
    scene.add_component(
        "stop",
        AbsorbingComponent(
            cs=CoordinateSystem(z=15.0),
            geometry=AnnularPlaneGeometry(inner_radius=3.0, outer_radius=8.0),
        ),
    )
    scene.add_component(
        "ring_mirror",
        ReflectiveComponent(
            CoordinateSystem(z=22.0, rx=float(np.radians(3.0))),
            AnnularPlaneGeometry(inner_radius=1.5, outer_radius=2.5, z_offset=0.5),
            reflectance=0.6,
        ),
    )
    scene.add_component(
        "rect",
        AbsorbingComponent(
            cs=CoordinateSystem(x=1.0, z=26.0),
            geometry=FinitePlaneGeometry(width=1.5, height=3.0),
        ),
    )
    scene.add_component(
        "disc",
        ReflectiveComponent(
            CoordinateSystem(y=-1.0, z=27.0, ry=float(np.radians(20.0))),
            FinitePlaneGeometry(aperture_radius=1.0),
            reflectance=0.5,
        ),
    )
    _detector(scene, "D", 32.0, 30.0)
    return scene


def _invariant_lens(rim: bool = False) -> NSQScene:
    scene = NSQScene()
    scene.add_source(
        "S",
        CoordinateSystem(),
        CollimatedSourceConfig(spectrum=_MONO, total_flux=1.0, aperture_radius=8.0),
    )
    scene.add_lens(
        "L1",
        CoordinateSystem(z=50.0),
        LensConfig(
            r1=60.0,
            r2=-60.0,
            thickness=6.0,
            material="N-BK7",
            front_aperture_radius=12.0,
            back_aperture_radius=10.0 if rim else None,
        ),
    )
    _detector(scene, "D1", 200.0, 40.0)
    return scene


def splitting_lens_scene() -> NSQScene:
    """Lens with bounded splitting (NumPy-only spawned children)."""
    scene = _invariant_lens(rim=True)
    scene.sampling_policy = SamplingPolicy(split_depth=2, split_budget=8.0)
    return scene


def absorber_lens_scene() -> NSQScene:
    """Energy-closure lens scene with an off-axis absorbing baffle."""
    scene = _invariant_lens()
    scene.add_component(
        "baffle",
        AbsorbingComponent(
            cs=CoordinateSystem(x=3.0, z=25.0),
            geometry=FinitePlaneGeometry(width=20, height=20),
        ),
    )
    return scene


def rotated_world_scene() -> NSQScene:
    """The rigid-transform invariant scene, built in a rotated world frame."""
    world = CoordinateSystem(x=3.0, y=-2.0, z=7.0, rx=0.3, ry=-0.2, rz=0.4)
    scene = NSQScene()

    def cs(z: float) -> CoordinateSystem:
        return CoordinateSystem(z=z, reference_cs=world)

    scene.add_source(
        "S",
        cs(0.0),
        CollimatedSourceConfig(spectrum=_MONO, total_flux=1.0, aperture_radius=8.0),
    )
    scene.add_lens(
        "L1",
        cs(50.0),
        LensConfig(
            r1=60.0,
            r2=-60.0,
            thickness=6.0,
            material="N-BK7",
            front_aperture_radius=12.0,
        ),
    )
    scene.add_detector(
        "D1",
        cs(200.0),
        IrradianceDetectorConfig(
            width=40, height=40, num_pixels_x=32, num_pixels_y=32, splat="hard"
        ),
    )
    return scene


def equivalence_scenes() -> list[EquivalenceScene]:
    """Every scene the C2 equivalence test traces, in a fixed order.

    Returns:
        New :class:`EquivalenceScene` objects with unique names.
    """
    from tests.nonsequential._ir_scenes import IR_SCENES  # noqa: PLC0415

    scenes = [
        EquivalenceScene(
            f"conformance/{cs.name}", cs.build, cs.num_rays, cs.seed, cs.max_depth
        )
        for cs in conformance_scenes()
    ]
    scenes += [
        EquivalenceScene(f"ir/{name}", build, 20_000, 77 + i)
        for i, (name, build) in enumerate(sorted(IR_SCENES.items()))
    ]
    scenes += [
        EquivalenceScene("extra/curved_mirrors", curved_mirrors_scene, 20_000, 5),
        EquivalenceScene("extra/ball_lens", ball_lens_scene, 20_000, 6),
        EquivalenceScene("extra/baffles", baffles_scene, 20_000, 7, max_depth=24),
        EquivalenceScene("extra/splitting_lens", splitting_lens_scene, 5_000, 3),
        EquivalenceScene("extra/absorber_lens", absorber_lens_scene, 20_000, 1),
        EquivalenceScene("extra/rotated_world", rotated_world_scene, 20_000, 1),
        EquivalenceScene(
            "extra/shallow_depth", _invariant_lens, 10_000, 1, max_depth=1
        ),
    ]
    return scenes
