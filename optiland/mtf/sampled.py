"""Sampled Modulation Transfer Function (MTF) Module.

This module provides the SampledMTF class for computing the MTF
of an optical system based on sampled wavefront data.

Kramer Harrison, 2025
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import optiland.backend as be
from optiland.psf._fft_sampling import pupil_frequency_steps
from optiland.psf._polychromatic import reference_index, resolve_spectrum
from optiland.wavefront import Wavefront
from optiland.zernike import ZernikeFit

from ._polychromatic import combine_otfs, lateral_shifts

if TYPE_CHECKING:
    from optiland._types import BEArray


class _SampledPupil:
    """The pupil function of one wavelength and its overlap with a shifted copy.

    Args:
        wavefront (Wavefront): The wavefront data, with one field.
        wavelength (float): The wavelength in µm.
        zernike_type (str): The type of the Zernike polynomials.
        zernike_terms (int): The number of Zernike terms of the fit.

    Attributes:
        x (be.ndarray): The normalized x-coordinates of the pupil samples.
        y (be.ndarray): The normalized y-coordinates.
        opd (be.ndarray): The OPD in waves.
        intensity (be.ndarray): The intensity of each pupil sample.
        zernike_fit (ZernikeFit): The fit to the OPD.
        amplitude (be.ndarray): The complex pupil function.
        power (be.ndarray): The sum of the intensities.
    """

    def __init__(self, wavefront, wavelength, zernike_type, zernike_terms):
        field = wavefront.fields[0].coord
        data = wavefront.get_data(field, wavelength)
        self.opd = data.opd
        self.intensity = data.intensity
        self.x = wavefront.distribution.x
        self.y = wavefront.distribution.y

        # The on-axis XPD and XPL do not describe the foreshortened pupil seen
        # off axis, so the shift is calibrated with rays at this field. With
        # two samples across the pupil, one step is the whole diameter. The
        # sample count of the wavefront cancels out of the shift.
        self._bandwidth_y, self._bandwidth_x = pupil_frequency_steps(
            wavefront.optic, field, wavelength, num_rays=2
        )

        self.zernike_fit = ZernikeFit(
            self.x, self.y, self.opd, zernike_type, zernike_terms
        )
        self.amplitude = be.sqrt(self.intensity) * be.exp(1j * 2 * be.pi * self.opd)
        self.power = be.sum(self.intensity)

    def otf(self, fx: float, fy: float) -> float | BEArray:
        """Returns the complex OTF about the image point of the wavelength.

        Args:
            fx (float): The frequency along the sagittal axis in cycles/mm.
            fy (float): The frequency along the tangential axis in cycles/mm.

        Returns:
            float | be.ndarray: The OTF, 1 at zero frequency, or 0 for a pupil
            without light.
        """
        # Avoid division by zero
        if self.power == 0:
            return 0.0

        # The pupil radius is 1, so its diameter is 2.
        delta_x_norm = 2 * fx / self._bandwidth_x
        delta_y_norm = 2 * fy / self._bandwidth_y

        eval_x_shifted_norm = self.x - delta_x_norm
        eval_y_shifted_norm = self.y - delta_y_norm

        r_shifted_norm = be.sqrt(eval_x_shifted_norm**2 + eval_y_shifted_norm**2)
        phi_shifted_norm = be.arctan2(eval_y_shifted_norm, eval_x_shifted_norm)

        opd_shifted_waves = self.zernike_fit.zernike.poly(
            r_shifted_norm, phi_shifted_norm
        )

        mask_outside_pupil = r_shifted_norm > 1.0

        P2_conj = be.sqrt(self.intensity) * be.exp(-1j * 2 * be.pi * opd_shifted_waves)
        P2_conj = be.where(mask_outside_pupil, 0.0 + 0.0j, P2_conj)

        return be.sum(self.amplitude * P2_conj) / self.power


class SampledMTF:
    """Sampled Modulation Transfer Function (MTF) class.

    This class calculates the MTF of an optical system from sampled wavefront
    data. It utilizes Zernike polynomial fitting to represent the wavefront
    aberrations. The fit is evaluated on the pupil and on a shifted copy of it,
    and the OTF is their normalized overlap.

    A spatial frequency ``f`` shifts the pupil, in normalized pupil coordinates
    (radius 1), by ``2 * f / B`` along one pupil axis. ``B`` is the frequency
    that corresponds to the full pupil diameter along that axis, at this field:
    ``n * |du| / wavelength``, where ``du`` is the difference of the direction
    cosines of the two opposite marginal rays, projected onto the image
    surface's tangent plane at the chief ray, and ``n`` is the image-space
    index. It is obtained from the same ray-based calibration as the frequency
    axes of the FFT MTF. A frequency along image y (tangential) shifts along
    pupil Y, and one along image x (sagittal) along pupil X, so pupil
    foreshortening off axis is included.

    With several wavelengths, the complex OTFs are added, each weighted by the
    wavelength weight times the transmitted power, and shifted by the lateral color
    of its wavelength.

    Note:
        Two approximations remain. Amplitude differences between the pupil and
        its shifted copy are ignored, and the shifted pupil is clipped to the
        unit circle instead of the vignetted outline, so results for a
        vignetted or obscured pupil are not reliable. The mapping from pupil
        coordinates to direction cosines is taken as affine, with each pupil
        axis mapped onto one image axis, which is approximate for skew fields
        and strongly tilted systems.

    Args:
        optic (Optic): The optical system.
        field (tuple): The field point (Hx, Hy) at which to calculate the MTF.
        wavelength (str, float or list): The wavelength (in µm) at which to
            calculate the MTF. Can be 'primary' to use the optic's primary
            wavelength, 'all' to use the wavelengths and weights of the optic,
            or a list of values with equal weights.
        num_rays (int, optional): The number of rings to trace for the
            wavefront analysis. Defaults to 128 in each axis.
        distribution (str, optional): The distribution of rays in the pupil.
            Defaults to 'uniform'.
        zernike_terms (int, optional): The number of Zernike terms to use for
            the wavefront fit. Defaults to 37.
        zernike_type (str, optional): The type of Zernike polynomials to use
            ('fringe', 'standard', etc.). Defaults to 'fringe'.

    Attributes:
        optic (Optic): The optical system.
        field (tuple): The field point (Hx, Hy).
        wavelength (float): The wavelength (in µm) used for calculation. With
            several wavelengths, the reference: the primary wavelength if it is
            included, otherwise the first one. The attributes `opd_waves`,
            `intensity`, `zernike_fit`, `P1` and `otf_at_zero` then belong to it.
        num_rays (int): The number of rays used for wavefront analysis.
        distribution (str): The ray distribution in the pupil.
        zernike_terms (int): The number of Zernike terms for the fit.
        zernike_type (str): The type of Zernike polynomials used.
        x_norm (be.ndarray): Normalized x-coordinates of pupil samples.
        y_norm (be.ndarray): Normalized y-coordinates of pupil samples.
        opd_waves (be.ndarray): Optical Path Difference (OPD) in waves.
        intensity (be.ndarray): Intensity at each pupil sample point.
        zernike_fit (ZernikeFit): The Zernike fit object.
        P1 (be.ndarray): The complex pupil function.
        xpd (float): Exit pupil diameter in mm. If zero, the MTF is zero at
            every non-zero frequency.
        xpl (float): Exit pupil distance in mm, positive when the pupil lies
            before the image. Informational; the pupil shift does not use it.
        otf_at_zero (float): The value of the Optical Transfer Function (OTF)
            at zero frequency, equivalent to the sum of intensities.
    """

    def __init__(
        self,
        optic,
        field,
        wavelength: str | float | list[float],
        num_rays=128,
        distribution="uniform",
        zernike_terms=37,
        zernike_type="fringe",
    ):
        """Initializes the SampledMTF instance.

        Traces the wavefront at the field, and the marginal rays that calibrate
        spatial frequencies to pupil shifts.

        Args:
            optic (Optic): The optical system.
            field (tuple): The field point (Hx, Hy), normalized.
            wavelength (str, float or list): The wavelength in µm, 'primary',
                'all' or a list of values.
            num_rays (int, optional): The pupil sampling parameter of the
                wavefront, interpreted by ``distribution``. Defaults to 128.
            distribution (str, optional): The pupil distribution. Defaults to
                'uniform'.
            zernike_terms (int, optional): The number of Zernike terms of the
                fit. Defaults to 37.
            zernike_type (str, optional): The Zernike convention. Defaults to
                'fringe'.

        Raises:
            ValueError: If the marginal rays that calibrate a pupil axis cannot
                be traced, or if no wavelength has a weight above zero.

        Warns:
            UserWarning: If a marginal ray is clipped or fails to trace, so
                that the calibration of an axis does not use the full pupil.
        """
        self.optic = optic
        self.field = field
        self._spectrum = resolve_spectrum(optic, wavelength)
        values = [point.value for point in self._spectrum]
        self._reference_index = reference_index(optic, values)
        self.wavelength = values[self._reference_index]
        self.num_rays = num_rays
        self.distribution = distribution
        self.zernike_terms = zernike_terms
        self.zernike_type = zernike_type

        wf = Wavefront(
            optic,
            fields=[self.field],
            wavelengths=values,
            num_rays=self.num_rays,
            distribution=self.distribution,
        )
        self._pupils = [
            _SampledPupil(wf, value, zernike_type, zernike_terms) for value in values
        ]
        self._shifts = lateral_shifts(wf) if len(values) > 1 else None

        self.x_norm = wf.distribution.x
        self.y_norm = wf.distribution.y
        pupil = self._pupils[self._reference_index]
        self.opd_waves = pupil.opd
        self.intensity = pupil.intensity
        self.zernike_fit = pupil.zernike_fit
        self.P1 = pupil.amplitude
        self.otf_at_zero = pupil.power

        # XPD/XPL are purely axial distances, never real-space coordinates, so
        # the unfolded axial scalar remains valid on folded paths.
        self.xpd = self.optic.paraxial.XPD()
        self.xpl = -self.optic.paraxial.XPL()

    def calculate_mtf(self, frequencies):
        """Calculates the Modulation Transfer Function (MTF) for given spatial
        frequencies.

        The method computes the MTF by determining the Optical Transfer Function (OTF)
        from the overlap integral of the pupil function with a shifted version of
        itself. The shift corresponds to the spatial frequency being evaluated.
        The MTF is the absolute value of the normalized OTF.

        Args:
            frequencies (list[tuple[float, float]] or be.ndarray): A list or array of
                tuples, where each tuple `(fx, fy)` represents a spatial frequency
                pair in cycles per mm for which to calculate the MTF.

        Returns:
            list[float]: A list of MTF values corresponding to each input frequency
            pair. The MTF values are dimensionless and range from 0 to 1.

        Notes:
            The calculation involves:

            1. Retrieving the exit pupil diameter (XPD). If XPD is near zero,
               MTF is 0 for non-zero frequencies and 1 for zero frequency.
            2. For each frequency pair (fx, fy), the OTF is built up as follows:

               a. Reading the frequency that spans the pupil diameter along each
                  axis at this field, calibrated at construction.
               b. Converting each frequency to a shift in normalized pupil
                  coordinates, ``2 * f / B``.
               c. Determining the shifted normalized coordinates for pupil evaluation.
               d. Evaluating the Optical Path Difference (OPD) at these shifted
                  coordinates using the Zernike polynomial fit of the wavefront.
               e. Masking points where the shifted evaluation falls outside the
                  unit circle (i.e., outside the pupil).
               f. Computing the complex conjugate of the pupil function at the
                  shifted coordinates (P2_conj).
               g. Calculating the OTF element as the product of the original complex
                  pupil function (P1) and P2_conj.
               h. Summing the OTF elements over all pupil sample points to get the
                  total OTF value for the given frequency.
               i. Normalizing the OTF value by otf_at_zero (the OTF at zero frequency).
               j. The MTF is the absolute value of this normalized OTF, or of
                  the weighted sum over the wavelengths.
        """
        xpd_is_zero = self.xpd == 0.0

        # The public attributes describe the reference wavelength. A caller may
        # have replaced them since construction.
        pupil = self._pupils[self._reference_index]
        pupil.x, pupil.y = self.x_norm, self.y_norm
        pupil.intensity, pupil.zernike_fit = self.intensity, self.zernike_fit
        pupil.amplitude, pupil.power = self.P1, self.otf_at_zero

        powers = [
            point.weight * pupil.power
            for point, pupil in zip(self._spectrum, self._pupils, strict=True)
        ]

        mtf_results = []

        for fx, fy in frequencies:
            if xpd_is_zero:
                if fx == 0.0 and fy == 0.0:
                    mtf_results.append(1.0)
                else:
                    mtf_results.append(0.0)
                continue

            otfs = [pupil.otf(fx, fy) for pupil in self._pupils]
            paths = self._shifts and [fx * x + fy * y for x, y in self._shifts]
            mtf_results.append(combine_otfs(otfs, powers, paths))

        return mtf_results
