"""The diffraction cutoff and the spot transform of GeometricMTF."""

from __future__ import annotations

import numpy as np
import pytest

import optiland.backend as be
from optiland.mtf import GeometricMTF
from optiland.optic import Optic
from optiland.samples.objectives import CookeTriplet
from optiland.utils import get_working_FNO

from .utils import assert_allclose

WAVELENGTH = 0.5
OPTIONS = {"num_rays": 16, "num_points": 16}

pytestmark = pytest.mark.parametrize(
    "set_test_backend", be.list_available_backends(), indirect=True
)


def _relay() -> Optic:
    """A paraxial f = 50 lens at 1:1, with object and image 100 mm away."""
    lens = Optic()
    lens.surfaces.add(index=0, thickness=100)
    lens.surfaces.add(
        index=1, surface_type="paraxial", f=50, thickness=100, is_stop=True
    )
    lens.surfaces.add(index=2)
    lens.set_aperture("EPD", 10)
    lens.fields.set_type("object_height")
    lens.fields.add(y=0)
    lens.wavelengths.add(WAVELENGTH, is_primary=True)
    return lens


def _steep_sphere() -> Optic:
    """A sphere of radius 10 lit 24 mm wide: every marginal ray misses it."""
    lens = Optic()
    lens.surfaces.add(index=0, thickness=be.inf)
    lens.surfaces.add(index=1, radius=10, thickness=28, material="N-BK7", is_stop=True)
    lens.surfaces.add(index=2)
    lens.set_aperture("EPD", 24)
    lens.fields.set_type("angle")
    lens.fields.add(y=0)
    lens.wavelengths.add(WAVELENGTH, is_primary=True)
    return lens


def test_finite_conjugate_cutoff(set_test_backend):
    """The marginal ray goes from height 5 to the axis 100 mm behind the lens.

    So tan(u) = 5 / 100, and the working F-number is 1 / (2 sin(u)).
    """
    mtf = GeometricMTF(_relay(), **OPTIONS)

    sine = 0.05 / np.sqrt(1 + 0.05**2)
    cutoff = 2 * sine / (WAVELENGTH * 1e-3)  # 199.75, not the 400 of f / EPD
    assert_allclose(mtf.cutoff_freq, cutoff)
    assert_allclose(mtf.max_freq, cutoff)


def test_infinite_conjugate_cutoff(set_test_backend):
    lens = CookeTriplet()
    mtf = GeometricMTF(lens, **OPTIONS)

    wavelength = lens.primary_wavelength
    fno = get_working_FNO(lens, (0, 0), wavelength)
    assert_allclose(mtf.cutoff_freq, 1 / (wavelength * 1e-3 * fno))


def test_cutoff_does_not_depend_on_the_fields(set_test_backend):
    on_axis = GeometricMTF(CookeTriplet(), [(0, 0)], **OPTIONS)
    off_axis = GeometricMTF(CookeTriplet(), [(0, 1)], **OPTIONS)

    assert_allclose(off_axis.cutoff_freq, on_axis.cutoff_freq)


def test_scaled_curve_uses_the_new_cutoff(set_test_backend):
    scaled = GeometricMTF(_relay(), scale=True, **OPTIONS)
    unscaled = GeometricMTF(_relay(), scale=False, **OPTIONS)

    u = np.clip(be.to_numpy(scaled.freq) / be.to_numpy(scaled.cutoff_freq), 0, 1)
    limit = 2 / np.pi * (np.arccos(u) - u * np.sqrt(1 - u**2))
    for curve, raw in zip(scaled.mtf[0], unscaled.mtf[0], strict=True):
        assert_allclose(curve, be.to_numpy(raw) * limit, atol=1e-6)


def test_paraxial_cutoff_if_the_working_fno_fails(set_test_backend):
    lens = _steep_sphere()
    with pytest.raises(ValueError, match="Working F/#"):
        get_working_FNO(lens, (0, 0), WAVELENGTH)

    mtf = GeometricMTF(lens, **OPTIONS)

    fno = lens.paraxial.FNO()
    assert_allclose(mtf.cutoff_freq, 1 / (WAVELENGTH * 1e-3 * fno))


def test_explicit_max_freq_is_kept(set_test_backend):
    mtf = GeometricMTF(_relay(), max_freq=30.0, **OPTIONS)

    assert mtf.max_freq == 30.0
    assert_allclose(mtf.freq[-1], 30.0)


def test_transform_equals_the_direct_sum_per_frequency(set_test_backend):
    mtf = GeometricMTF(CookeTriplet(), [(0, 1)], num_rays=16, num_points=31)
    spot = mtf.data[0][0]

    curve = mtf._compute_field_data(spot.y, mtf.freq, 1)

    counts, centers, _ = (
        be.to_numpy(a).astype(float) for a in mtf._line_spread(spot.y)
    )
    expected = [
        abs(np.sum(counts * np.exp(2j * np.pi * v * centers))) / counts.sum()
        for v in be.to_numpy(mtf.freq)
    ]
    assert_allclose(curve, np.array(expected), atol=1e-10)
