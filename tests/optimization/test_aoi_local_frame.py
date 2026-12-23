"""The angle of incidence uses the surface normal in the surface's local frame."""

from __future__ import annotations

import numpy as np

import optiland.backend as be
from optiland.materials import IdealMaterial
from optiland.optic import Optic
from optiland.optimization._batched_extract import _extract_aoi
from optiland.optimization.operand.ray import RayOperand
from optiland.samples.objectives import DoubleGauss
from tests.utils import assert_allclose


def test_angle_of_incidence_of_a_tilted_decentered_surface(
    set_test_backend: None,
) -> None:
    """AOI from the traced directions alone, for the operand and the batched path.

    The normal is parallel to n1 * k1 - n2 * k2 (Snell's law in vector form), so
    the AOI is the angle between k1 and that vector, whatever the tilt and the
    decenter of the surface. The recorded intercepts are global, so the normal
    needs the rays in the local frame.
    """
    n_index = 1.5
    optic = Optic()
    optic.surfaces.add(index=0, thickness=np.inf)
    optic.surfaces.add(index=1, thickness=7.0, is_stop=True)
    optic.surfaces.add(
        index=2, radius=15.0, thickness=20.0, material=IdealMaterial(n_index),
        rx=0.15, ry=-0.1, dx=0.3, dy=-0.4,
    )  # fmt: skip
    optic.surfaces.add(index=3)
    optic.set_aperture(aperture_type="EPD", value=6.0)
    optic.fields.set_type("angle")
    optic.fields.add(y=0)
    optic.fields.add(y=4)
    optic.wavelengths.add(0.55, is_primary=True)
    aoi = RayOperand.AOI(optic, 2, 0.0, 1.0, 0.3, 0.6, 0.55)
    sg = optic.surfaces
    k1 = np.array([float(v[1, 0]) for v in (sg.L, sg.M, sg.N)])
    k2 = np.array([float(v[2, 0]) for v in (sg.L, sg.M, sg.N)])
    v = k1 - n_index * k2
    expected = np.degrees(np.arccos(abs(k1 @ v) / np.linalg.norm(v)))
    assert expected > 5.0
    assert_allclose(aoi, expected, rtol=1e-7, atol=0)
    batched = _extract_aoi(sg, {"surface_number": 2, "wavelength": 0.55}, 0)
    assert_allclose(batched, expected, rtol=1e-7, atol=0)


def test_angle_of_incidence_of_a_centred_surface_far_from_the_origin(
    set_test_backend: None,
) -> None:
    """The AOI of a hit whose global z is larger than the radius of the surface.

    Surface 5 of the double Gauss has a radius of 24 mm and its vertex is farther
    than that from the origin. A global z would look like a hit past the widest
    point of the sphere, where the normal has the opposite sign in z.
    """
    optic = DoubleGauss()
    wavelength = optic.primary_wavelength
    aoi = RayOperand.AOI(optic, 5, 0.0, 1.0, 0.3, 0.6, wavelength)
    sg = optic.surfaces
    surface = sg[5]
    assert float(sg.z[5, 0]) > float(surface.geometry.radius)
    k1 = np.array([float(v[4, 0]) for v in (sg.L, sg.M, sg.N)])
    k2 = np.array([float(v[5, 0]) for v in (sg.L, sg.M, sg.N)])
    n1 = be.to_numpy(surface.material_pre.n(wavelength)).item()
    n2 = be.to_numpy(surface.material_post.n(wavelength)).item()
    v = n1 * k1 - n2 * k2
    expected = np.degrees(np.arccos(abs(k1 @ v) / np.linalg.norm(v)))
    assert_allclose(aoi, expected, rtol=1e-7, atol=0)
    batched = _extract_aoi(sg, {"surface_number": 5, "wavelength": wavelength}, 0)
    assert_allclose(batched, expected, rtol=1e-7, atol=0)
