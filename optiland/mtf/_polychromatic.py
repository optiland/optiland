"""Sum of the optical transfer functions (OTF) of several wavelengths.

Shared by the FFT, sampled and geometric MTFs, so that the weighting, the lateral
color and the diffraction limit of a spectrum have one home. The Huygens MTF
transforms an image that is already the sum over the wavelengths.

Kramer Harrison, 2026
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import optiland.backend as be
from optiland.psf._fft_sampling import pupil_direction_matrix
from optiland.psf._polychromatic import PSFSpectrum

if TYPE_CHECKING:
    from collections.abc import Sequence

    from optiland._types import BEArray
    from optiland.optic import Optic
    from optiland.utils import WavelengthPoint
    from optiland.wavefront import Wavefront


def combine_otfs(
    otfs: Sequence[BEArray],
    powers: Sequence[float | BEArray],
    paths: Sequence[BEArray] | None = None,
) -> BEArray:
    """Return the MTF of the incoherent sum of monochromatic images.

    ``MTF = |sum_i P_i OTF_i exp(-2 pi i f . r_i)| / sum_i P_i``. The phases of the
    OTFs count, so this is lower than the mean of the monochromatic MTFs unless
    the images are centred and symmetric.

    Args:
        otfs (Sequence[BEArray]): The complex OTF of each wavelength, 1 at zero
            frequency.
        powers (Sequence[float | BEArray]): The power ``P_i`` of each wavelength in
            the image, in any unit. An OTF without power is not used.
        paths (Sequence[BEArray], optional): The product ``f . r_i`` in cycles, where
            ``r_i`` is the point about which ``OTF_i`` is taken. Defaults to None,
            one point for all.

    Returns:
        BEArray: The MTF, zero if there is no power.
    """
    if len(otfs) == 1:
        return be.abs(otfs[0])
    amplitude, total = 0.0, 0.0
    for i, (otf, power) in enumerate(zip(otfs, powers, strict=True)):
        if power == 0:
            continue
        phase = 1.0 if paths is None else be.exp(-2j * be.pi * paths[i])
        amplitude = amplitude + power * otf * phase
        total = total + power
    if total == 0:
        return be.zeros_like(be.abs(otfs[0]))
    return be.abs(amplitude / total)


def lateral_shifts(wavefront: Wavefront) -> list[tuple[BEArray, BEArray]]:
    """Return the image shift of each wavelength along the frequency directions.

    A pupil autocorrelation at the lag ``d`` (normalized pupil coordinates) is the
    OTF at the image frequency ``f = -A d / wavelength``, with ``A`` from
    `pupil_direction_matrix`. The minus sign makes a pupil field ``exp(-i 2 pi
    opd)`` and its copy at ``+d``, as in the FFT of a PSF, and the conjugate field
    and its copy at ``-d``, as in `SampledMTF`, the OTF of the same image. A lag
    along pupil X or Y is therefore a frequency along minus the first or second
    column of ``A``. For a skew field that is not exactly image x or y.

    The slope of a curved image surface over the shift itself is neglected.

    Args:
        wavefront (Wavefront): The data of all wavelengths at one field.

    Returns:
        list[tuple[BEArray, BEArray]]: For each wavelength, the components in mm of
        its `PSFSpectrum.offsets` along the frequencies of pupil X (sagittal) and
        pupil Y (tangential).
    """
    field = wavefront.fields[0].coord
    shifts = []
    offsets = PSFSpectrum(wavefront).offsets
    for point, (x, y) in zip(wavefront.wavelengths, offsets, strict=True):
        a = pupil_direction_matrix(wavefront.optic, field, point.value)
        along_x, along_y = (
            -(a[0, k] * x + a[1, k] * y) / be.sqrt(a[0, k] ** 2 + a[1, k] ** 2)
            for k in range(2)
        )
        shifts.append((along_x, along_y))
    return shifts


def diffraction_limit(frequency: BEArray, cutoff: float | BEArray) -> BEArray:
    """Return the MTF of an unaberrated clear circular pupil.

    ``MTF(u) = (2 / pi) (arccos(u) - u sqrt(1 - u^2))`` with ``u = f / cutoff``,
    and zero above the cutoff.

    Args:
        frequency (BEArray): The spatial frequencies.
        cutoff (float | BEArray): The cutoff frequency in the same unit.

    Returns:
        BEArray: The MTF at each frequency.
    """
    ratio = be.clip(frequency / cutoff, 0.0, 1.0)
    phi = be.arccos(ratio)
    return (2 / be.pi) * (phi - be.cos(phi) * be.sin(phi))


def polychromatic_diffraction_limit(
    optic: Optic,
    spectrum: Sequence[WavelengthPoint],
    frequency: BEArray,
    cutoffs: Sequence[float | BEArray],
) -> BEArray:
    """Return the mean of the diffraction limits, weighted by on-axis power.

    Args:
        optic (Optic): The optical system.
        spectrum (Sequence[WavelengthPoint]): The wavelengths and weights.
        frequency (BEArray): The spatial frequencies.
        cutoffs (Sequence[float | BEArray]): The cutoff of each wavelength.

    Returns:
        BEArray: The MTF at each frequency.
    """
    limits = [diffraction_limit(frequency, cutoff) for cutoff in cutoffs]
    if len(limits) == 1:
        return limits[0]
    powers = []
    for point in spectrum:
        # The shares need no fine sampling: they depend on the absorption only.
        rays = optic.trace(0, 0, point.value, num_rays=6, distribution="hexapolar")
        powers.append(point.weight * be.sum(rays.i[rays.i > 0]))
    return combine_otfs(limits, powers)
