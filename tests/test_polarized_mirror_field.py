"""An ideal mirror reflects a polarized field as a perfect conductor does."""

from __future__ import annotations

import numpy as np
import pytest

import optiland.backend as be
from optiland.coatings import CartesianJonesCoating, FresnelCoating, SimpleCoating
from optiland.materials import IdealMaterial
from optiland.optic import Optic
from optiland.psf import FFTPSF, HuygensPSF
from optiland.rays import PolarizedRays, create_polarization

from .utils import assert_allclose

AZIMUTHS = np.radians([0.0, 30.0, 45.0, 90.0, 135.0, 250.0])


def _flat_mirror(coating=None):
    optic = Optic()
    optic.surfaces.add(index=0, thickness=1)
    optic.surfaces.add(index=1, material="mirror", coating=coating)
    return optic.surfaces[1]


def _cone(aoi):
    """Rays that hit the plane z = 0 with one angle in several planes."""
    zero, one = be.array(np.zeros(6)), be.array(np.ones(6))
    k = np.stack(
        [
            np.sin(aoi) * np.cos(AZIMUTHS),
            np.sin(aoi) * np.sin(AZIMUTHS),
            np.full(6, np.cos(aoi)),
        ],
        axis=1,
    )
    rays = PolarizedRays(
        zero, zero, zero, *(be.array(c) for c in k.T), one, one * 0.55
    )
    return rays, k


@pytest.mark.parametrize("aoi", [0.0, 1e-3, 0.1, np.pi / 4, 1.4])
@pytest.mark.parametrize(
    "coating",
    [None, SimpleCoating(0.0, 1.0), CartesianJonesCoating()],
    ids=["uncoated", "simple", "cartesian"],
)
def test_reflected_field_of_an_ideal_conductor(set_test_backend, coating, aoi):
    rays, k = _cone(aoi)
    field = np.cross(k, [0.3, 1.0, 0.2])

    _flat_mirror(coating).trace(rays)

    # The field along the surface is reversed, the normal component is kept.
    out = be.to_numpy(rays.get_output_field(be.to_complex(be.array(field))))
    assert_allclose(be.array(out.real), be.array(field * [-1.0, -1.0, 1.0]))
    assert_allclose(be.array(out.imag), 0.0)


@pytest.mark.parametrize("aoi", [0.1, np.pi / 4])
def test_ideal_mirror_is_the_limit_of_a_metal(set_test_backend, aoi):
    air, metal = IdealMaterial(1.0), IdealMaterial(1.0, 1e9)
    ideal, _ = _cone(aoi)
    coated, _ = _cone(aoi)

    zero, one = be.array(np.zeros(6)), be.array(np.ones(6))

    _flat_mirror().trace(ideal)
    coated.reflect(zero, zero, one)
    FresnelCoating(air, metal).reflect(coated, zero, zero, one)

    difference = be.to_complex(ideal.p) - be.to_complex(coated.p)
    assert_allclose(be.abs(difference), 0.0, atol=1e-7)


@pytest.mark.parametrize("psf_type", [FFTPSF, HuygensPSF])
def test_vectorial_strehl_of_a_parabola(set_test_backend, psf_type):
    """The F/10 parabola is perfect on axis; only cos(u) projection is lost."""
    optic = Optic()
    optic.surfaces.add(index=0, thickness=be.inf)
    optic.surfaces.add(
        index=1,
        radius=-200.0,
        conic=-1,
        thickness=-100.0,
        material="mirror",
        is_stop=True,
    )
    optic.surfaces.add(index=2)
    optic.set_aperture("EPD", 10)
    optic.fields.set_type("angle")
    optic.fields.add(y=0)
    optic.wavelengths.add(0.55, is_primary=True)
    optic.updater.set_polarization(create_polarization("H"))

    sizes = {"num_rays": 32}
    sizes["grid_size" if psf_type is FFTPSF else "image_size"] = 64
    psf = psf_type(optic, (0, 0), 0.55, **sizes)

    assert float(psf.strehl_ratio()) == pytest.approx(1.0, abs=2e-3)
