"""The FFT MTF of a lens at one frequency, for the ``mtf`` metric."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

import optiland.backend as be
from optiland.mtf import FFTMTF

if TYPE_CHECKING:
    from optiland.optic import Optic

# How to notice, and cure, a pupil that is sampled too coarsely.
_MIN_CENTRAL_ENERGY = 0.5
_REFINEMENTS = 2


def _array(values: Any) -> np.ndarray:
    return np.asarray(be.to_numpy(values), dtype=float)


def _spills(psf: np.ndarray) -> bool:
    """Whether a point spread function is too wide for its window.

    The pupil is then sampled too coarsely, the pattern wraps around, and the
    MTF is wrong. Energy that is spread evenly puts 75 % outside the central
    half of the window. The MTF is still right to 0.01 at 60 %.
    """
    quarter = len(psf) // 4
    inner = psf[quarter:-quarter, quarter:-quarter]
    return bool(inner.sum() < _MIN_CENTRAL_ENERGY * psf.sum())


def resolved_fft_mtf(optic: Optic, wavelength: float, num_rays: int) -> Any:
    """Calculate the FFT MTF of all fields, sampled finely enough for the blur.

    Args:
        optic: The lens.
        wavelength: Wavelength in um.
        num_rays: Pupil sampling to start with, as in ``FFTMTF``.

    Returns:
        The ``FFTMTF``.

    Raises:
        ValueError: If the blur is too large for the finest sampling tried.
    """
    source = FFTMTF(optic, wavelength=wavelength, num_rays=num_rays)
    for refinement in range(_REFINEMENTS + 1):
        if refinement:
            source = FFTMTF(
                optic,
                wavelength=wavelength,
                num_rays=2 * source.num_rays,
                grid_size=2 * source.grid_size,
            )
        if not any(_spills(_array(psf)) for psf in source.psf):
            return source
    raise ValueError("the image is too blurred to calculate an MTF")


def mtf_at(source: Any, frequency: float, steps: Any, line: np.ndarray) -> float:
    """Evaluate the MTF at exactly one frequency.

    ``source.mtf`` holds it only at multiples of one frequency step. A contrast
    curve has kinks where it touches zero, so interpolating it is not safe.

    Args:
        source: The ``FFTMTF``.
        frequency: Frequency in cycles/mm.
        steps: Frequency axis of ``source`` for the azimuth wanted.
        line: Line spread function: the PSF summed across that azimuth.

    Returns:
        The MTF, 0 above the cutoff.
    """
    step = float(_array(steps)[1])
    if frequency >= step * (source.num_rays - 1):
        return 0.0  # Above the cutoff.
    position = np.arange(len(line)) - len(line) // 2
    phase = 2 * np.pi * frequency / step * position / len(line)
    return float(min(1.0, abs(np.exp(-1j * phase) @ line) / line.sum()))
