"""Scenes for the IR table and medium-topology tests (C1b, C1c).

Each builder exercises a lowering path the validation scenes alone leave
thin: polychromatic catalog glass, a cemented doublet, a coated interface, a
mirror with a spectral reflectance callable, a transmissive Lambertian lobe
on a volume boundary.

Kramer Harrison, 2026
"""

from __future__ import annotations

import numpy as np

from optiland.coatings import SimpleCoating
from optiland.coordinate_system import CoordinateSystem
from optiland.nonsequential import (
    VACUUM,
    CollimatedSourceConfig,
    DoubletConfig,
    IrradianceDetectorConfig,
    LambertianBSDF,
    LensConfig,
    MirrorConfig,
    NSQMaterial,
    NSQScene,
    PointSourceConfig,
    RefractiveComponent,
    Spectrum,
    SurfaceConfig,
)
from optiland.nonsequential.components.geometry.analytic.plane import PlaneGeometry

_VISIBLE = Spectrum(wavelengths=np.array([0.45, 0.55, 0.65]), weights=np.ones(3))


def add_detector(scene: NSQScene, name: str, z: float, size: float = 60.0) -> None:
    scene.add_detector(
        name,
        CoordinateSystem(z=z),
        IrradianceDetectorConfig(
            width=size, height=size, num_pixels_x=16, num_pixels_y=16
        ),
    )


def polychromatic_lens() -> NSQScene:
    """N-BK7 biconvex lens under a three-line visible source."""
    scene = NSQScene()
    scene.add_source(
        "S",
        CoordinateSystem(z=-10.0),
        CollimatedSourceConfig(spectrum=_VISIBLE, total_flux=1.0, aperture_radius=8),
    )
    scene.add_lens(
        "L",
        CoordinateSystem(z=0.0),
        LensConfig(
            r1=50.0, r2=-50.0, thickness=5.0, material="N-BK7", front_aperture_radius=10
        ),
    )
    add_detector(scene, "D", 40.0)
    add_detector(scene, "B", -20.0)
    return scene


def cemented_doublet() -> NSQScene:
    """Crown/flint doublet: one interface bounds two volumes."""
    scene = NSQScene()
    scene.add_source(
        "S",
        CoordinateSystem(z=-10.0),
        PointSourceConfig(spectrum=_VISIBLE, total_flux=1.0, half_angle_deg=20.0),
    )
    scene.add_doublet(
        "D",
        CoordinateSystem(z=10.0),
        DoubletConfig(
            r1=50.0,
            r2=-40.0,
            r3=-200.0,
            thickness1=4.0,
            thickness2=2.0,
            material1="N-BK7",
            material2="N-SF2",
            aperture_radius=10.0,
        ),
    )
    add_detector(scene, "D", 60.0, size=200.0)
    add_detector(scene, "B", -20.0, size=200.0)
    return scene


def coated_window() -> NSQScene:
    """Lossy coating on the entrance face of a glass slab."""
    glass = NSQMaterial.from_glass("N-BK7")
    scene = NSQScene()
    scene.add_source(
        "S",
        CoordinateSystem(z=-5.0),
        CollimatedSourceConfig(spectrum=_VISIBLE, total_flux=1.0, aperture_radius=2),
    )
    scene.add_component(
        "entry",
        RefractiveComponent(
            CoordinateSystem(z=0.0),
            PlaneGeometry(),
            material_front=VACUUM,
            material_back=glass,
            coating=SimpleCoating(transmittance=0.97, reflectance=0.02),
            name="entry",
        ),
    )
    scene.add_component(
        "exit",
        RefractiveComponent(
            CoordinateSystem(z=3.0),
            PlaneGeometry(),
            material_front=glass,
            material_back=VACUUM,
            name="exit",
        ),
    )
    add_detector(scene, "T", 10.0)
    add_detector(scene, "R", -10.0)
    return scene


def spectral_mirror() -> NSQScene:
    """Flat mirror whose reflectance is a callable of wavelength."""
    scene = NSQScene()
    scene.add_source(
        "S",
        CoordinateSystem(z=-5.0),
        CollimatedSourceConfig(
            spectrum=Spectrum(wavelengths=np.linspace(0.4, 0.8, 9), weights=np.ones(9)),
            total_flux=1.0,
            aperture_radius=2,
        ),
    )
    scene.add_mirror(
        "M",
        CoordinateSystem(z=20.0),
        MirrorConfig(
            radius=float("inf"),
            reflectance=lambda wl: 0.85 + 0.1 * np.sin(6.0 * wl),
            aperture_radius=10.0,
        ),
    )
    add_detector(scene, "D", -10.0)
    return scene


def scattering_lens() -> NSQScene:
    """Lens whose back face carries a transmissive Lambertian lobe."""
    scene = NSQScene()
    scene.add_source(
        "S",
        CoordinateSystem(z=-10.0),
        CollimatedSourceConfig(
            spectrum=Spectrum.monochromatic(0.55), total_flux=1.0, aperture_radius=6
        ),
    )
    scene.add_lens(
        "L",
        CoordinateSystem(z=0.0),
        LensConfig(
            r1=80.0,
            r2=-80.0,
            thickness=6.0,
            material="N-BK7",
            front_aperture_radius=10,
            back=SurfaceConfig(
                bsdf=LambertianBSDF(reflectance_value=0.9, transmissive_fraction=0.5),
                scatter_fraction=0.3,
            ),
        ),
    )
    add_detector(scene, "D", 30.0, size=200.0)
    add_detector(scene, "B", -30.0, size=200.0)
    return scene


IR_SCENES = {
    "polychromatic_lens": polychromatic_lens,
    "cemented_doublet": cemented_doublet,
    "coated_window": coated_window,
    "spectral_mirror": spectral_mirror,
    "scattering_lens": scattering_lens,
}
