"""Point spread functions, Strehl ratio and MTF of ideal pupils."""

from __future__ import annotations

import numpy as np

import optiland.backend as be
from optiland.mtf import FFTMTF
from optiland.psf import FFTPSF, HuygensPSF
from optiland.samples.objectives import DoubleGauss

from . import references as ref
from .case import case
from .cases_rays import DECIMAL, DOUBLE_GAUSS, as_conics
from .systems import parabola

AREA = "Diffraction"
GOODMAN = "Goodman, *Introduction to Fourier Optics*"
SAMPLING = "pixelated pupil edge, 128 samples across"
FNO = 10.0
LAMBDA = 0.55  # µm


def _defocused(waves: float):
    """A perfect F/10 mirror with ``waves`` of defocus at the pupil edge.

    The relation ``W = defocus / (8 N^2)`` needs the defocus to be small against
    the focal length, so the mirror is large: here the ratio is at most 1e-4.
    """
    defocus = waves * 8 * FNO**2 * LAMBDA * 1e-3
    return parabola(epd=1000.0, focal_length=1000.0 * FNO, defocus=defocus)


def fft_psf(num_rays=128, **pupil) -> FFTPSF:
    return FFTPSF(
        parabola(**pupil), (0, 0), LAMBDA, num_rays=num_rays, grid_size=8 * num_rays
    )


def fft_profile(num_rays=128, obscuration=0.0):
    """Radii in µm, and the PSF along +y with a peak of 1."""
    psf = fft_psf(num_rays, obscuration=obscuration)
    # A symmetric pupil: the two axes have the same pitch.
    pitch = float(psf._get_pixel_pitch()[1])
    center = psf.grid_size // 2
    profile = be.to_numpy(psf.psf)[center : center + 40, center]
    return np.arange(40) * pitch, profile / profile[0]


@case(
    area=AREA,
    kind="exact",
    quantity="FFT PSF of a perfect F/10 mirror, out to the fourth dark ring",
    source=f"Airy pattern; {GOODMAN}",
    tolerance=2e-3,
    why=SAMPLING,
    unit="of peak",
)
def fft_psf_airy():
    radius, profile = fft_profile()
    return profile, ref.airy(radius, LAMBDA, FNO)


@case(
    area=AREA,
    kind="exact",
    quantity="FFT PSF with a 40 % central obscuration",
    source="Annular Airy pattern; Born & Wolf, *Principles of Optics*",
    tolerance=2e-3,
    why=SAMPLING,
    unit="of peak",
)
def fft_psf_annular():
    radius, profile = fft_profile(obscuration=0.4)
    return profile, ref.annular_airy(radius, LAMBDA, FNO, 0.4)


@case(
    area=AREA,
    kind="exact",
    quantity="Huygens PSF of a perfect F/10 mirror",
    source=f"Airy pattern; {GOODMAN}",
    tolerance=2e-3,
    why=SAMPLING,
    unit="of peak",
)
def huygens_psf_airy():
    psf = HuygensPSF(parabola(), (0, 0), LAMBDA, num_rays=128, image_size=17)
    radius = np.arange(9) * float(be.to_numpy(psf.pixel_pitch)) * 1e3
    return be.to_numpy(psf.psf)[8:, 8] / 100, ref.airy(radius, LAMBDA, FNO)


@case(
    area=AREA,
    kind="exact",
    quantity="On-axis intensity with 1/4, 1/2 and 3/4 wave of defocus",
    source="[sin(πW)/(πW)]²; Born & Wolf, *Principles of Optics*",
    tolerance=3e-3,
    why=SAMPLING,
    unit="of peak",
)
def defocused_strehl():
    waves = (0.25, 0.5, 0.75)
    actual = []
    for w in waves:
        psf = FFTPSF(_defocused(w), (0, 0), LAMBDA, num_rays=128, grid_size=512)
        center = psf.grid_size // 2
        actual.append(float(be.to_numpy(psf.psf)[center, center]) / 100)
    return actual, [ref.defocus_strehl(w) for w in waves]


def _fft_mtf(optic):
    """Frequencies up to cutoff, the tangential MTF there, and the cutoff."""
    mtf = FFTMTF(optic, num_rays=128, grid_size=1024)
    frequency = be.to_numpy(mtf.freq[0])
    cutoff = 1 / (LAMBDA * 1e-3 * FNO)
    keep = frequency <= cutoff
    return frequency[keep], be.to_numpy(mtf.mtf[0][0])[keep], cutoff


@case(
    area=AREA,
    kind="exact",
    quantity="FFT MTF of a perfect F/10 mirror, zero to cutoff",
    source=f"Autocorrelation of a circle; {GOODMAN}",
    tolerance=2e-3,
    why=SAMPLING,
    unit="",
)
def fft_mtf_circular():
    frequency, mtf, cutoff = _fft_mtf(parabola())
    return mtf, ref.circular_mtf(frequency, cutoff)


@case(
    area=AREA,
    kind="exact",
    quantity="FFT MTF with 2 waves of defocus, through its contrast reversals",
    source="Hopkins, *Proc. R. Soc. A* **231**, 91 (1955), overlap integral",
    tolerance=2e-3,
    why=SAMPLING,
    unit="",
)
def fft_mtf_defocused():
    waves = 2.0
    frequency, mtf, cutoff = _fft_mtf(_defocused(waves))
    return mtf, ref.defocused_mtf(frequency, cutoff, waves)


@case(
    area=AREA,
    kind="independent",
    quantity="Double Gauss on axis, FFT MTF to 60 cycles/mm at three wavelengths",
    source="Pupil autocorrelation; optical paths from the " + DECIMAL,
    tolerance=5e-3,
    why=SAMPLING,
    unit="",
)
def double_gauss_axial_mtf():
    actual, expected = [], []
    for wavelength in (0.4861, 0.5876, 0.6563):
        optic = DoubleGauss()
        surfaces = as_conics(optic, DOUBLE_GAUSS, wavelength)
        # The aperture is set by the F-number; CODE V confirms the value.
        edge = float(be.to_numpy(optic.paraxial.EPD())) / 2
        fan = [
            ref.trace_ray((0.0, h, -1.0), (0.0, 0.0, 1.0), surfaces)
            for h in np.linspace(0, edge, 41)
        ]
        _, y, _, _, m, _, path = np.array(fan).T
        mtf = FFTMTF(
            optic, fields=[(0, 0)], wavelength=wavelength, num_rays=128, grid_size=1024
        )
        frequency = be.to_numpy(mtf.freq_tang[0])
        shown = frequency <= 60
        actual.append(be.to_numpy(mtf.mtf[0][0])[shown])
        expected.append(
            ref.axial_mtf(frequency[shown], wavelength * 1e-3, -m, path - m * y)
        )
    return np.concatenate(actual), np.concatenate(expected)
