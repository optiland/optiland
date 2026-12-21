"""Parametrized NSQ scenes for the benchmark harness and the conformance kit.

Each builder isolates one performance axis (surface count, ray count, trace
depth) so the harness can vary that axis alone while holding the others
fixed.

Kramer Harrison, 2026
"""

from __future__ import annotations

import numpy as np

from optiland.backend.utils import to_numpy
from optiland.coatings import SimpleCoating
from optiland.coordinate_system import CoordinateSystem
from optiland.materials import IdealMaterial
from optiland.nonsequential import (
    VACUUM,
    CollimatedSourceConfig,
    ExtendedSourceConfig,
    IrradianceDetectorConfig,
    LambertianBSDF,
    LensConfig,
    MirrorConfig,
    NSQMaterial,
    NSQScene,
    PointSourceConfig,
    ReflectiveComponent,
    RefractiveComponent,
    Spectrum,
)
from optiland.nonsequential.components.geometry.analytic.plane import PlaneGeometry

_SPECTRUM = Spectrum.monochromatic(0.55)
# A constant-index material (rather than a catalog glass) so the ray count
# sweep exercises the same code path on both backends -- catalog dispersion
# formulas are not yet guaranteed torch-tensor-safe, which is an unrelated,
# pre-existing gap outside this harness's scope.
_LENS_MATERIAL = NSQMaterial(optiland_material=IdealMaterial(n=1.5))


def surface_count_scene(num_surfaces: int, beam_radius: float = 5.0) -> NSQScene:
    """Scene whose primitive count is the only thing that varies.

    A collimated beam travels down +z toward a detector. ``num_surfaces``
    decoy flat mirrors are placed along the way, offset far enough off-axis
    (``x = 500 * i`` mm) that no ray ever hits one -- their only effect is to
    make ``intersect_scene`` walk a longer component list every bounce, which
    is exactly the O(rays x surfaces) cost this harness measures.

    Args:
        num_surfaces: Number of decoy mirrors to add ahead of the detector.
        beam_radius: Collimated beam semi-diameter [mm].

    Returns:
        A validated NSQScene ready to trace.
    """
    scene = NSQScene()
    scene.add_source(
        "S",
        CoordinateSystem(z=-10.0),
        CollimatedSourceConfig(
            spectrum=_SPECTRUM, total_flux=1.0, aperture_radius=beam_radius
        ),
    )
    for i in range(num_surfaces):
        scene.add_mirror(
            f"decoy_{i}",
            CoordinateSystem(x=500.0 * (i + 1), z=10.0),
            MirrorConfig(radius=float("inf"), reflectance=0.9, aperture_radius=5.0),
        )
    scene.add_detector(
        "D",
        CoordinateSystem(z=100.0),
        IrradianceDetectorConfig(
            width=4 * beam_radius,
            height=4 * beam_radius,
            num_pixels_x=64,
            num_pixels_y=64,
        ),
    )
    return scene


def cavity_scene(
    reflectance: float = 0.98, beam_radius: float = 3.0, tilt_deg: float = 0.0
) -> NSQScene:
    """Two-mirror cavity that forces many bounces per ray.

    A collimated beam launched from between two facing flat mirrors
    retroreflects back and forth at normal incidence. A transmissive
    (``absorb=False``) detector samples the beam on every pass without
    terminating it, so the ray keeps bouncing until Russian roulette or
    ``max_depth`` ends it -- letting the harness isolate per-bounce cost by
    sweeping ``max_depth`` alone on a fixed two-surface scene.

    Args:
        reflectance: Mirror reflectance (constant, both mirrors).
        beam_radius: Collimated beam semi-diameter [mm].
        tilt_deg: Tilt of the beam about x [deg]. At 0 every pass of a ray
            lands on the same detector pixel; a small tilt walks the ray
            across the detector so successive passes land on different
            pixels.

    Returns:
        A validated NSQScene ready to trace.
    """
    scene = NSQScene()
    scene.add_source(
        "S",
        CoordinateSystem(z=0.0, rx=float(np.radians(tilt_deg))),
        CollimatedSourceConfig(
            spectrum=_SPECTRUM, total_flux=1.0, aperture_radius=beam_radius
        ),
    )
    scene.add_mirror(
        "M_far",
        CoordinateSystem(z=50.0),
        MirrorConfig(
            radius=float("inf"), reflectance=reflectance, aperture_radius=20.0
        ),
    )
    scene.add_mirror(
        "M_near",
        CoordinateSystem(z=-50.0),
        MirrorConfig(
            radius=float("inf"), reflectance=reflectance, aperture_radius=20.0
        ),
    )
    scene.add_detector(
        "D",
        CoordinateSystem(z=25.0),
        IrradianceDetectorConfig(
            width=4 * beam_radius,
            height=4 * beam_radius,
            num_pixels_x=32,
            num_pixels_y=32,
            absorb=False,
        ),
    )
    return scene


def lens_scene(aperture_radius: float = 12.5) -> NSQScene:
    """Single lens + detector, used to sweep ray count at fixed geometry.

    Args:
        aperture_radius: Front/back semi-diameter of the lens [mm].

    Returns:
        A validated NSQScene ready to trace.
    """
    scene = NSQScene()
    scene.add_source(
        "S",
        CoordinateSystem(z=-25.0),
        CollimatedSourceConfig(
            spectrum=_SPECTRUM,
            total_flux=1.0,
            aperture_radius=aperture_radius * 0.8,
        ),
    )
    scene.add_lens(
        "L",
        CoordinateSystem(z=0.0),
        LensConfig(
            r1=100.0,
            r2=-100.0,
            thickness=5.0,
            material=_LENS_MATERIAL,
            front_aperture_radius=aperture_radius,
        ),
    )
    scene.add_detector(
        "D",
        CoordinateSystem(z=150.0),
        IrradianceDetectorConfig(
            width=4 * aperture_radius,
            height=4 * aperture_radius,
            num_pixels_x=64,
            num_pixels_y=64,
        ),
    )
    return scene


# ---------------------------------------------------------------------------
# Validation scenes
#
# One representative parameter set from each ``tests/nonsequential/validation``
# benchmark module. Detectors are sized so that many bins are lit at the
# light ray counts the conformance kit uses; the physics is otherwise the
# scene the matching validation test builds.
# ---------------------------------------------------------------------------


class ConstantMaterial:
    """Bare stand-in exposing only ``n()``/``k()`` for a fixed (n, k) pair.

    ``k`` (or ``n``) may be a ``torch.Tensor``, so the extinction coefficient
    can be a gradient leaf. Assign ``scene``-reachable instances' ``_k`` to
    change it after construction.
    """

    def __init__(self, n: float, k) -> None:
        """Store the index and extinction coefficient."""
        self._n = n
        self._k = k
        self.name = "const"

    def n(self, wavelength_um):
        """Refractive index (independent of wavelength)."""
        return self._n

    def k(self, wavelength_um):
        """Extinction coefficient (independent of wavelength)."""
        return self._k


def _add_collimated(scene: NSQScene, z: float, radius: float) -> None:
    scene.add_source(
        "S",
        CoordinateSystem(z=z),
        CollimatedSourceConfig(
            spectrum=_SPECTRUM, total_flux=1.0, aperture_radius=radius
        ),
    )


def _add_hard_detector(
    scene: NSQScene,
    name: str,
    cs: CoordinateSystem,
    size: float,
    n: int,
    splat: str = "hard",
) -> None:
    scene.add_detector(
        name,
        cs,
        IrradianceDetectorConfig(
            width=size, height=size, num_pixels_x=n, num_pixels_y=n, splat=splat
        ),
    )


def absorbing_slab_scene(
    k=1e-5, thickness: float = 5.0, splat: str = "hard"
) -> NSQScene:
    """Collimated beam through a slab of absorbing medium (Beer-Lambert).

    Args:
        k: Extinction coefficient (float or ``torch.Tensor``).
        thickness: Slab thickness [mm].
        splat: Detector splat mode; gradients need ``"bilinear"`` (``"hard"``
            is forward-only).

    Returns:
        The scene. Component names are ``"entry"`` and ``"exit"``.
    """
    material = NSQMaterial(optiland_material=ConstantMaterial(1.001, k))
    scene = NSQScene()
    _add_collimated(scene, 0.0, 3.0)
    for name, z, front, back in (
        ("entry", 10.0, VACUUM, material),
        ("exit", 10.0 + thickness, material, VACUUM),
    ):
        scene.add_component(
            name,
            RefractiveComponent(
                CoordinateSystem(z=z),
                PlaneGeometry(),
                material_front=front,
                material_back=back,
            ),
        )
    _add_hard_detector(
        scene, "D", CoordinateSystem(z=10.0 + thickness + 0.5), 8.0, 8, splat
    )
    return scene


def ar_coating_scene(r_coating: float = 0.02, t_coating: float = 0.98) -> NSQScene:
    """Coated vacuum/N-BK7 interface with reflected and transmitted detectors."""
    scene = NSQScene()
    _add_collimated(scene, -5.0, 1.0)
    scene.add_component(
        "I",
        RefractiveComponent(
            cs=CoordinateSystem(z=0.0),
            geometry=PlaneGeometry(),
            material_front=VACUUM,
            material_back=NSQMaterial.from_glass("N-BK7"),
            coating=SimpleCoating(reflectance=r_coating, transmittance=t_coating),
        ),
    )
    _add_hard_detector(scene, "R", CoordinateSystem(z=-15.0), 4.0, 8)
    _add_hard_detector(scene, "T", CoordinateSystem(z=15.0), 4.0, 8)
    return scene


def _tilted_interface_scene(theta_deg: float, front, back) -> NSQScene:
    scene = NSQScene()
    _add_collimated(scene, 0.0, 3.0)
    rx = float(np.radians(theta_deg))
    scene.add_component(
        "IF",
        RefractiveComponent(
            CoordinateSystem(z=10.0, rx=rx),
            PlaneGeometry(),
            material_front=front,
            material_back=back,
        ),
    )
    _add_hard_detector(scene, "D", CoordinateSystem(z=10.5, rx=rx), 12.0, 8)
    return scene


def fresnel_sweep_scene(theta_deg: float = 45.0) -> NSQScene:
    """Vacuum to N-BK7 single interface at ``theta_deg`` incidence."""
    return _tilted_interface_scene(theta_deg, VACUUM, NSQMaterial.from_glass("N-BK7"))


def tir_critical_angle_scene(offset_deg: float = -2.0) -> NSQScene:
    """N-BK7 to vacuum interface ``offset_deg`` from the critical angle."""
    glass = NSQMaterial.from_glass("N-BK7")
    n = float(to_numpy(glass.n(0.55)).ravel()[0])
    theta_c = float(np.degrees(np.arcsin(1.0 / n)))
    return _tilted_interface_scene(theta_c + offset_deg, glass, VACUUM)


def inverse_square_scene(distance: float = 20.0) -> NSQScene:
    """Isotropic point source and a flat patch facing it."""
    scene = NSQScene()
    scene.add_source(
        "S",
        CoordinateSystem(),
        PointSourceConfig(spectrum=_SPECTRUM, total_flux=2.0, half_angle_deg=180.0),
    )
    _add_hard_detector(scene, "D", CoordinateSystem(z=distance), 20.0, 8)
    return scene


def lambertian_cos4_scene(distance: float = 30.0) -> NSQScene:
    """Small Lambertian disc illuminating a parallel plane (cos^4 falloff)."""
    scene = NSQScene()
    scene.add_source(
        "S",
        CoordinateSystem(),
        ExtendedSourceConfig(
            spectrum=_SPECTRUM,
            total_flux=1.0,
            width=0.2,
            height=0.2,
            half_angle_deg=90.0,
        ),
    )
    scene.add_detector(
        "D",
        CoordinateSystem(z=distance),
        IrradianceDetectorConfig(
            width=40, height=40, num_pixels_x=20, num_pixels_y=5, splat="hard"
        ),
    )
    return scene


def thin_lens_focus_scene() -> NSQScene:
    """Biconvex N-BK7 lens with the detector at the paraxial focus."""
    r1, r2, thickness = 100.0, -100.0, 1.0
    n = float(to_numpy(NSQMaterial.from_glass("N-BK7").n(0.55)).ravel()[0])
    z_focus = thickness / 2.0 + 1.0 / ((n - 1.0) * (1.0 / r1 - 1.0 / r2))
    scene = NSQScene()
    _add_collimated(scene, 0.0, 2.0)
    scene.add_lens(
        "L",
        CoordinateSystem(z=0.0),
        LensConfig(
            r1=r1,
            r2=r2,
            thickness=thickness,
            material="N-BK7",
            front_aperture_radius=10.0,
        ),
    )
    _add_hard_detector(scene, "D", CoordinateSystem(z=z_focus), 0.04, 16)
    return scene


def window_transmittance_scene(glass: str = "N-BK7") -> NSQScene:
    """Plane-parallel uncoated window (many internal reflections)."""
    scene = NSQScene()
    _add_collimated(scene, 0.0, 3.0)
    scene.add_lens(
        "W",
        CoordinateSystem(z=10.0),
        LensConfig(
            r1=1.0e9,
            r2=1.0e9,
            thickness=2.0,
            material=glass,
            front_aperture_radius=10.0,
        ),
    )
    _add_hard_detector(scene, "D", CoordinateSystem(z=50.0), 8.0, 8)
    return scene


def scatter_fraction_scene(
    scatter_fraction: float = 0.3, kind: str = "refractive"
) -> NSQScene:
    """Lambertian-scattering interface (``"refractive"`` or ``"reflective"``).

    Args:
        scatter_fraction: Scatter probability (float or ``torch.Tensor``).
        kind: ``"refractive"`` (vacuum/N-BK7 plane, transmissive lobe) or
            ``"reflective"`` (diffuse mirror). The scattering component is
            named ``"IF"`` or ``"M"`` respectively.

    Returns:
        The scene, with detector ``"D"``.
    """
    scene = NSQScene()
    _add_collimated(scene, 0.0, 3.0)
    if kind == "refractive":
        scene.add_component(
            "IF",
            RefractiveComponent(
                CoordinateSystem(z=10.0),
                PlaneGeometry(),
                material_front=VACUUM,
                material_back=NSQMaterial.from_glass("N-BK7"),
                bsdf=LambertianBSDF(reflectance_value=0.0, transmissive_fraction=0.9),
                scatter_fraction=scatter_fraction,
            ),
        )
        det_cs = CoordinateSystem(z=200.0)
    else:
        scene.add_component(
            "M",
            ReflectiveComponent(
                CoordinateSystem(z=10.0),
                PlaneGeometry(),
                reflectance=1.0,
                bsdf=LambertianBSDF(reflectance_value=1.0, transmissive_fraction=0.0),
                scatter_fraction=scatter_fraction,
            ),
        )
        det_cs = CoordinateSystem(z=0.0, rx=3.14159265)
    scene.add_detector(
        "D",
        det_cs,
        IrradianceDetectorConfig(width=400, height=400, num_pixels_x=8, num_pixels_y=8),
    )
    return scene
