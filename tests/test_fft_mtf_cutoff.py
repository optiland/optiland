"""Default FFTMTF cutoff for a pupil that an aperture clips."""

from __future__ import annotations

import numpy as np
import pytest

import optiland.backend as be
from optiland.mtf import FFTMTF, VectorialFFTMTF
from optiland.optic import Optic
from optiland.physical_apertures import RadialAperture
from optiland.rays import PolarizationState
from optiland.utils import get_working_FNO
from tests.utils import assert_allclose

WAVELENGTH = 0.6328


def _singlet(r_max=None, r_min=0.0, epd=10.0):
    """100 mm singlet whose stop passes a disc of radius r_max (None: no aperture)."""
    aperture = None if r_max is None else RadialAperture(r_max=r_max, r_min=r_min)
    optic = Optic()
    optic.surfaces.add(index=0, radius=np.inf, thickness=np.inf)
    optic.surfaces.add(
        index=1,
        radius=102.4,
        thickness=3.58,
        material="N-BK7",
        is_stop=True,
        aperture=aperture,
    )
    optic.surfaces.add(index=2, radius=-102.4, thickness=98.806)
    optic.surfaces.add(index=3)
    optic.set_aperture("EPD", epd)
    optic.fields.set_type("angle")
    optic.fields.add(y=0.0)
    optic.wavelengths.add(WAVELENGTH, is_primary=True)
    return optic


def _full_pupil_cutoff(optic):
    """Diffraction cutoff in cycles/mm from the on-axis working F/#."""
    fno = get_working_FNO(optic, (0, 0), WAVELENGTH)
    return float(be.to_numpy(1 / (WAVELENGTH * 1e-3 * fno)))


def _last_nonzero_frequency(mtf):
    """Highest tangential frequency at which the computed MTF is above noise."""
    data = be.to_numpy(mtf.mtf[0][0])
    freq = be.to_numpy(mtf.freq_tang[0])
    return freq[np.nonzero(data > 1e-9)[0].max()]


@pytest.mark.parametrize("r_max", [None, 5.0])
def test_clear_pupil_keeps_the_f_number_cutoff(set_test_backend, r_max):
    optic = _singlet(r_max)
    mtf = FFTMTF(optic)
    assert_allclose(mtf.max_freq, _full_pupil_cutoff(optic), rtol=1e-12, atol=0)


@pytest.mark.parametrize("r_max", [2.5, 1.0])
def test_cutoff_follows_an_aperture_that_clips_the_pupil(set_test_backend, r_max):
    mtf = FFTMTF(_singlet(r_max))
    # The same lens stopped down to the clipped pupil has the true cutoff. The
    # 2 mm pupil spans about a dozen pupil lags, so its sampling is coarse.
    expected = _full_pupil_cutoff(_singlet(epd=2 * r_max))
    assert float(be.to_numpy(mtf.max_freq)) == pytest.approx(expected, rel=0.12)
    # The range still covers the computed MTF and does not run far past it.
    last = _last_nonzero_frequency(mtf)
    assert last <= float(be.to_numpy(mtf.max_freq)) <= 1.1 * last


def test_central_obscuration_does_not_shrink_the_cutoff(set_test_backend):
    clear = FFTMTF(_singlet(5.0))
    obscured = FFTMTF(_singlet(5.0, r_min=2.5))
    assert_allclose(obscured.max_freq, clear.max_freq, rtol=1e-12, atol=0)


def test_central_obscuration_keeps_the_clipped_cutoff(set_test_backend):
    clipped = FFTMTF(_singlet(2.5))
    obscured = FFTMTF(_singlet(2.5, r_min=1.0))
    assert_allclose(obscured.max_freq, clipped.max_freq, rtol=1e-12, atol=0)


def test_explicit_max_freq_is_left_alone(set_test_backend):
    mtf = FFTMTF(_singlet(2.5), max_freq=50.0)
    assert float(be.to_numpy(mtf.max_freq)) == 50.0


def test_vectorial_cutoff_follows_the_aperture(set_test_backend):
    optic = _singlet(2.5)
    state = PolarizationState(
        is_polarized=True, Ex=1.0, Ey=0.0, phase_x=0.0, phase_y=0.0
    )
    optic.updater.set_polarization(state)
    mtf = FFTMTF(optic)
    assert isinstance(mtf, VectorialFFTMTF)
    expected = _full_pupil_cutoff(_singlet(epd=5.0))
    assert float(be.to_numpy(mtf.max_freq)) == pytest.approx(expected, rel=0.1)
