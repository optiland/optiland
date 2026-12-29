"""Tests for the warning of HuygensMTF about a PSF grid smaller than the spot."""

from __future__ import annotations

import re
import warnings

import numpy as np
import pytest

import optiland.backend as be
from optiland.mtf import FFTMTF, HuygensMTF
from optiland.optic import Optic
from optiland.rays import PolarizationState
from optiland.rays.ray_aiming._warnings import silence_aiming_warnings
from optiland.samples.objectives import CookeTriplet, HeliarLens, TessarLens
from optiland.samples.telescopes import HubbleTelescope
from tests.utils import assert_allclose

GRID_WARNING = "PSF grid is too small"


def _singlet(epd: float) -> Optic:
    """A singlet with strong spherical aberration, on axis."""
    optic = Optic()
    optic.surfaces.add(index=0, thickness=be.inf)
    optic.surfaces.add(index=1, radius=50, thickness=5, material="N-BK7", is_stop=True)
    optic.surfaces.add(index=2, radius=-50, thickness=45)
    optic.surfaces.add(index=3)
    optic.set_aperture("EPD", epd)
    optic.fields.set_type("angle")
    optic.fields.add(y=0)
    optic.wavelengths.add(0.55, is_primary=True)
    return optic


def _mtf_with_grid_warnings(optic, **kwargs):
    """The HuygensMTF of a lens and its warnings about the grid."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        mtf = HuygensMTF(optic, **kwargs)
    return mtf, [w for w in caught if GRID_WARNING in str(w.message)]


def _values(mtf):
    return [be.to_numpy(curve) for field in mtf.mtf for curve in field]


def test_warns_once_and_says_what_to_change(set_test_backend):
    _, caught = _mtf_with_grid_warnings(_singlet(14), num_rays=32)

    assert len(caught) == 1
    assert issubclass(caught[0].category, UserWarning)
    assert caught[0].filename == __file__
    message = str(caught[0].message)
    assert "field (0, 0)" in message
    assert re.search(r"image_size=\d+", message)
    assert re.search(r"num_rays=\d+", message)
    assert message.index("SampledMTF") < message.index("image_size=")


@pytest.mark.parametrize(
    "lens, fields",
    [
        (CookeTriplet, [(0, 0)]),
        (HeliarLens, "all"),
        (TessarLens, "all"),
        (HubbleTelescope, "all"),
    ],
)
def test_well_corrected_lens_does_not_warn(set_test_backend, lens, fields):
    _, caught = _mtf_with_grid_warnings(lens(), fields=fields, num_rays=32)

    assert not caught


def test_silent_scope_does_not_warn_or_trace(set_test_backend, monkeypatch):
    mtf, _ = _mtf_with_grid_warnings(_singlet(14), num_rays=32, image_size=32)
    calls = []
    monkeypatch.setattr(mtf.optic, "trace", lambda *a, **k: calls.append(a))

    with silence_aiming_warnings(), warnings.catch_warnings():
        warnings.simplefilter("error")
        mtf._warn_if_grid_truncates_spot()

    assert not calls


def test_warning_does_not_change_the_mtf(set_test_backend):
    optic = _singlet(14)
    warned, caught = _mtf_with_grid_warnings(optic, num_rays=32, image_size=32)
    with silence_aiming_warnings():
        silent, no_warning = _mtf_with_grid_warnings(optic, num_rays=32, image_size=32)

    assert caught and not no_warning
    for a, b in zip(_values(warned), _values(silent), strict=True):
        assert_allclose(a, b)


def test_vectorial_mtf_warns(set_test_backend):
    optic = _singlet(14)
    optic.updater.set_polarization(
        PolarizationState(is_polarized=True, Ex=1.0, Ey=0.0, phase_x=0.0, phase_y=0.0)
    )

    _, caught = _mtf_with_grid_warnings(optic, num_rays=32, image_size=32)

    assert len(caught) == 1


def test_following_the_advice_gives_a_correct_mtf(set_test_backend):
    optic = _singlet(4)
    truncated, caught = _mtf_with_grid_warnings(optic, num_rays=32)
    message = str(caught[0].message)
    image_size = int(re.search(r"image_size=(\d+)", message).group(1))
    # 32 rays already cover this grid, so the message leaves num_rays alone.
    assert "num_rays" not in message

    mtf, caught = _mtf_with_grid_warnings(optic, num_rays=32, image_size=image_size)

    assert not caught
    fft = FFTMTF(optic)
    freq = [5.0, 10.0]

    def at(result):
        return np.interp(
            freq, be.to_numpy(result.freq[0]), be.to_numpy(result.mtf[0][0])
        )

    # Grids that hold the whole spot of the sample lenses agree with FFTMTF
    # within 0.034.
    assert_allclose(at(mtf), at(fft), atol=0.035)
    assert at(truncated)[0] - at(fft)[0] > 0.2  # the small grid is far off
