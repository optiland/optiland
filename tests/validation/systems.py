"""Optiland systems and helpers shared by the validation cases."""

from __future__ import annotations

import numpy as np

import optiland.backend as be
from optiland.materials import IdealMaterial
from optiland.optic import Optic
from optiland.physical_apertures import RadialAperture
from optiland.rays import RealRays

WAVELENGTH = 0.55


def build(surfaces, epd=10.0, field=0.0, wavelength=WAVELENGTH) -> Optic:
    """An optic from surface keyword dicts, with the object at infinity."""
    optic = Optic()
    # An optic is positioned either by thickness or by absolute coordinates.
    absolute = "z" in surfaces[0]
    optic.surfaces.add(
        index=0, **({"z": -be.inf} if absolute else {"thickness": be.inf})
    )
    for index, surface in enumerate(surfaces, start=1):
        surface = dict(surface)
        if isinstance(surface.get("material"), float):
            surface["material"] = IdealMaterial(n=surface["material"])
        optic.surfaces.add(index=index, is_stop=index == 1, **surface)
    image = {"z": surfaces[-1]["z"] + 20.0} if absolute else {}
    optic.surfaces.add(index=len(surfaces) + 1, **image)
    optic.set_aperture(aperture_type="EPD", value=epd)
    optic.fields.set_type("angle")
    optic.fields.add(y=0)
    if field:
        optic.fields.add(y=field)
    optic.wavelengths.add(value=wavelength, is_primary=True)
    return optic


def parabola(epd=10.0, focal_length=100.0, defocus=0.0, obscuration=0.0) -> Optic:
    """A paraboloid mirror, imaging a star perfectly at its focus."""
    mirror = {
        "radius": -2 * focal_length,
        "conic": -1.0,
        "thickness": -focal_length - defocus,
        "material": "mirror",
    }
    if obscuration:
        mirror["aperture"] = RadialAperture(r_max=be.inf, r_min=obscuration * epd / 2)
    return build([mirror], epd=epd)


def trace(optic, position, direction, wavelength=WAVELENGTH, skip=1) -> np.ndarray:
    """Trace explicit rays from global coordinates, bypassing ray generation.

    ``skip=1`` skips the object surface. A larger value starts the rays inside
    the system.

    Returns:
        Array of shape (rays, 7): x, y, z, L, M, N and optical path length.
    """
    p = np.atleast_2d(np.asarray(position, dtype=float))
    d = np.atleast_2d(np.asarray(direction, dtype=float))
    d = d / np.linalg.norm(d, axis=1, keepdims=True)
    p, d = np.broadcast_arrays(p, d)
    one = np.ones(len(p))
    rays = RealRays(*p.T, *d.T, one, wavelength * one)
    optic.surfaces.trace(rays, skip=skip)
    columns = (rays.x, rays.y, rays.z, rays.L, rays.M, rays.N, rays.opd)
    return np.stack([be.to_numpy(c) for c in columns], axis=1)


def index_after(optic, k: int, wavelength: float) -> float:
    """Refractive index after surface ``k``."""
    n = optic.surfaces[k].material_post.n(wavelength)
    return float(np.ravel(be.to_numpy(n))[0])
