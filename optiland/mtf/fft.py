"""Fast Fourier Transform Modulation Transfer Function (FFTMTF) Module.

This module provides the ScalarFFTMTF, VectorialFFTMTF (via factory), and
FFTMTF factory class for computing the MTF of an optical system using FFT
techniques.

Kramer Harrison, 2025
"""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING

import optiland.backend as be
from optiland.psf._fft_sampling import pupil_frequency_steps
from optiland.psf.fft import ScalarFFTPSF, calculate_grid_size
from optiland.utils import get_working_FNO

from ._polychromatic import combine_otfs, lateral_shifts
from .base import BaseMTF

if TYPE_CHECKING:
    from optiland._types import BEArray


def _longest_chord(mask: BEArray) -> float:
    """Returns the longest first-to-last span of True samples down one column.

    The span runs between the outermost transmitting samples, so a blocked
    centre inside it does not shorten it. Spans are counted in samples.
    """
    n = mask.shape[0]
    index = be.linspace(0, n - 1, n)
    _, rows = be.meshgrid(index, index)
    missing = be.full_like(rows, -1.0)
    last = be.nanmax(be.where(mask, rows, missing), axis=0)
    first = (n - 1) - be.nanmax(be.where(mask, (n - 1) - rows, missing), axis=0)
    return float(be.max(be.maximum(last - first, be.zeros_like(last))))


def _clear_disc_chord(n: int) -> float:
    """Returns the chord of the unclipped ``n`` x ``n`` pupil grid of the PSF."""
    x = be.linspace(-1, 1, n)
    x, y = be.meshgrid(x, x)
    return _longest_chord(x**2 + y**2 <= 1)


def _otf_at_lags(psf: BEArray, axis: int, lags: BEArray, num_rays: int) -> BEArray:
    """Returns the complex OTF of a monochromatic FFT PSF at any pupil lag.

    The Fourier transform of the line spread function is evaluated directly, so a
    whole lag gives the FFT value. Between them this is the trigonometric
    interpolation of the pupil autocorrelation. Its error stays close to the one
    that the pupil sampling causes at whole lags, which that of a linear or cubic
    interpolation exceeds for strongly aberrated pupils.

    Args:
        psf (BEArray): The PSF, with its image point at sample ``size // 2``.
        axis (int): 0 for tangential frequencies (rows), 1 for sagittal ones.
        lags (BEArray): The lags in pupil samples, not negative.
        num_rays (int): The number of pupil samples across the diameter.

    Returns:
        BEArray: The OTF about the image point, 1 at zero lag.
    """
    size = psf.shape[0]
    line = be.sum(psf, axis=1 - axis)
    samples = be.arange(size) - size // 2
    kernel = be.to_complex(be.exp(-2j * be.pi / size * be.outer(lags, samples)))
    otf = be.matmul(kernel, be.to_complex(line)) / be.sum(line)
    # Beyond, the sampled pupil and its copy do not overlap. The transform would
    # repeat, because the PSF is sampled.
    return otf * (lags < num_rays)


class ScalarFFTMTF(BaseMTF):
    """Scalar Fast Fourier Transform Modulation Transfer Function class.

    This class calculates and visualizes the Modulation Transfer Function (MTF)
    of an optic using the scalar FFT method. It is intended for use with
    unpolarized optical systems. Use the `FFTMTF` factory to automatically
    select between scalar and vectorial implementations based on the optic's
    polarization state.

    Args:
        optic (Optic): The optic for which to calculate the MTF.
        fields (str or list, optional): The field coordinates for which to
            calculate the MTF. Defaults to 'all'.
        wavelength (str, float or list, optional): 'primary', a value in µm,
            'all' (the wavelengths and weights of the optic) or a list of values
            with equal weights. Several wavelengths give the polychromatic MTF.
            Defaults to 'primary'.
        num_rays (int, optional): The number of rays to use for the PSF
            calculation, which is then used for MTF. Defaults to 128.
        grid_size (int or None, optional): The size of the grid used for the PSF/MTF
            calculation. If `None`, the grid size will be calculated from `num_rays`
            as documented in `optiland.psf.fft.ScalarFFTPSF`. Defaults to `None`.
        max_freq (str or float, optional): The maximum frequency for the MTF
            calculation. 'cutoff' uses the on-axis diffraction cutoff of the
            full pupil, scaled by the widest part of the pupil that transmits
            light for any field. With several wavelengths, the highest cutoff
            applies. Defaults to 'cutoff'.
        strategy (str): The calculation strategy to use. Supported options are
            "chief_ray", "centroid_sphere", and "best_fit_sphere".
            Defaults to "chief_ray".
        remove_tilt (bool): If True, removes tilt from the OPD data. The
            piston stays. Defaults to False.
        **kwargs: Additional keyword arguments passed to the strategy.

    Attributes:
        num_rays (int): The number of rays used for the MTF calculation.
        grid_size (int): The size of the grid used for the MTF calculation.
        max_freq (float): The maximum frequency for the MTF calculation.
        FNO (list): The working F-number for each field, at
            `resolved_wavelength`.
        psf (list): List of PSF data for each field. With several wavelengths,
            the monochromatic PSF at `resolved_wavelength`. See
            `optiland.psf.FFTPSF` for the polychromatic one.
        mtf (list): List of MTF data ([tangential, sagittal]) for each field.
        freq_tang (list): Tangential frequency axes in cycles/mm, measured
            along the local image-surface tangent plane at the chief ray. With
            several wavelengths, all share the axis of the largest frequency
            step, which reaches the highest cutoff.
        freq_sag (list): Sagittal frequency axes in cycles/mm on the same plane.
        freq (list): Backward-compatible alias for ``freq_tang``.
    """

    _psf_class = ScalarFFTPSF

    def __init__(
        self,
        optic,
        fields: str | list = "all",
        wavelength: str | float | list[float] = "primary",
        num_rays=128,
        grid_size=None,
        max_freq="cutoff",
        strategy="chief_ray",
        remove_tilt=False,
        **kwargs,
    ):
        if grid_size is None:
            self.num_rays, self.grid_size = calculate_grid_size(num_rays)
        else:
            self.num_rays = num_rays
            self.grid_size = grid_size

        super().__init__(optic, fields, wavelength, strategy, remove_tilt, **kwargs)

        self.FNO = [
            get_working_FNO(self.optic, field, self.resolved_wavelength)
            for field in self.resolved_fields
        ]

        if max_freq == "cutoff":
            cutoff = max(self._get_cutoffs())
            self.max_freq = cutoff * self._get_transmitting_fraction()
        else:
            self.max_freq = max_freq

        n_fields = len(self.resolved_fields)
        self.freq_tang = [
            be.arange(self.grid_size // 2) * self._get_mtf_units_tang(k)
            for k in range(n_fields)
        ]
        self.freq_sag = [
            be.arange(self.grid_size // 2) * self._get_mtf_units_sag(k)
            for k in range(n_fields)
        ]
        # Backward-compatible alias (tangential is the primary reference).
        self.freq = self.freq_tang

    def _calculate_psf(self):
        """Calculates the monochromatic PSFs and their frequency steps.

        A polychromatic `FFTPSF` is not used, because its image covers one full
        period of the shortest wavelength only and cuts off the others.
        """
        values = self._wavelength_values()
        # One list per field, with one entry per wavelength.
        self._psfs = [
            [self._create_psf(field, value) for value in values]
            for field in self.resolved_fields
        ]
        self.psf = [psfs[self._reference_index].psf for psfs in self._psfs]
        self._pupil_masks = [
            be.sum(be.stack([be.abs(pupil) for pupil in psf.pupils]), axis=0) > 0
            for psfs in self._psfs
            for psf in psfs
        ]
        self._native_steps = [
            [self._get_mtf_frequency_steps(field, value) for value in values]
            for field in self.resolved_fields
        ]
        self._frequency_steps = [
            tuple(max(step[axis] for step in steps) for axis in range(2))
            for steps in self._native_steps
        ]

    def _create_psf(self, field: tuple[float, float], wavelength: float):
        """Returns the FFT PSF of one field and wavelength."""
        return self._psf_class(
            self.optic,
            field,
            wavelength,
            self.num_rays,
            self.grid_size,
            self.strategy,
            self.remove_tilt,
            **self.strategy_kwargs,
        )

    def _get_transmitting_fraction(self):
        """Returns the widest transmitting part of the pupil as a fraction.

        Each field's pupil mask gives a tangential (pupil Y) and a sagittal
        (pupil X) chord. Dividing by the chord of the clear pupil grid gives 1
        for an unclipped pupil. An aperture that blocks the pupil edge lowers it.
        """
        clear = _clear_disc_chord(self.num_rays)
        return max(
            _longest_chord(chord_mask) / clear
            for mask in self._pupil_masks
            for chord_mask in (mask, be.transpose(mask))
        )

    def _plot_field_mtf(self, ax, field_index, mtf_field_data, color):
        """Plots the MTF data for a single field for ScalarFFTMTF.

        Args:
            ax (matplotlib.axes.Axes): The matplotlib axes object.
            field_index (int): The index of the current field in self.resolved_fields.
            mtf_field_data (list): A list containing tangential and sagittal
                                   MTF data (be.ndarray) for the field.
            color (str): The color to use for plotting this field.
        """
        current_field_label_info = self.resolved_fields[field_index]

        # Plot tangential MTF (uses the image-plane-corrected frequency axis)
        ax.plot(
            be.to_numpy(self.freq_tang[field_index]),
            be.to_numpy(mtf_field_data[0]),
            label=(
                f"Hx: {current_field_label_info[0]:.1f}, "
                f"Hy: {current_field_label_info[1]:.1f}, Tangential"
            ),
            color=color,
            linestyle="-",
        )
        # Both axes use their own projected pupil bandwidth.
        ax.plot(
            be.to_numpy(self.freq_sag[field_index]),
            be.to_numpy(mtf_field_data[1]),
            label=(
                f"Hx: {current_field_label_info[0]:.1f}, "
                f"Hy: {current_field_label_info[1]:.1f}, Sagittal"
            ),
            color=color,
            linestyle="--",
        )

    def _generate_mtf_data(self):
        """Generates the MTF data for each field.

        The OTF is computed as the 2D FFT of the PSF. The DC component (zero
        spatial frequency) is located at index ``(grid_size // 2, grid_size // 2)``
        after ``fftshift``. The tangential and sagittal MTF slices are extracted
        from that center outward and normalized by the DC value so that MTF(0) = 1,
        consistent with the incoherent imaging convention used by OpticStudio.

        Returns:
            list: A list of MTF data for each field. Each element is a list
                ``[tangential_mtf, sagittal_mtf]`` where each is a 1-D array of
                length ``grid_size // 2`` with values in ``[0, 1]``.
        """
        if len(self._spectrum) > 1:
            return [
                self._polychromatic_mtf(k) for k in range(len(self.resolved_fields))
            ]
        mtf_data = [be.abs(be.fft.fftshift(be.fft.fft2(psf))) for psf in self.psf]
        mtf = []
        center = self.grid_size // 2
        for data in mtf_data:
            # Extract 1-D slices from the DC bin outward, clipped to grid_size // 2
            tangential = data[center:, center][:center]
            sagittal = data[center, center:][:center]

            # Normalize by the DC value (OTF at zero frequency = total PSF power).
            # Physical MTF must satisfy MTF(0) = 1; the DC bin is always the maximum
            # for a well-behaved incoherent system.
            dc_value = data[center, center]
            if dc_value == 0:
                norm_tangential = be.zeros_like(tangential)
                norm_sagittal = be.zeros_like(sagittal)
            else:
                norm_tangential = tangential / dc_value
                norm_sagittal = sagittal / dc_value

            # Guard against floating-point overshoot beyond the physical [0, 1] range.
            norm_tangential = be.clip(norm_tangential, 0.0, 1.0)
            norm_sagittal = be.clip(norm_sagittal, 0.0, 1.0)

            mtf.append([norm_tangential, norm_sagittal])
        return mtf

    def _polychromatic_mtf(self, k: int) -> list[BEArray]:
        """Returns the tangential and sagittal MTF of field k over the spectrum.

        Each OTF is taken about its own image point, where it is smooth, at the
        frequencies of the common axis. Its lateral color follows as a phase.
        """
        psfs = self._psfs[k]
        # The transmitted power of a wavelength is the sum over the common pupil grid.
        powers = [
            point.weight * sum(be.sum(be.abs(pupil) ** 2) for pupil in psf.pupils)
            for point, psf in zip(self._spectrum, psfs, strict=True)
        ]
        # Every PSF is the `Wavefront` of its wavelength. This one has them all.
        wavefront = copy.copy(psfs[self._reference_index])
        wavefront.wavelengths = self._spectrum
        wavefront.data = {key: data for psf in psfs for key, data in psf.data.items()}
        sagittal, tangential = zip(*lateral_shifts(wavefront), strict=True)

        mtf = []
        for axis, shifts in enumerate((tangential, sagittal)):
            frequency = be.arange(self.grid_size // 2) * self._frequency_steps[k][axis]
            otfs = [
                _otf_at_lags(psf.psf, axis, frequency / steps[axis], self.num_rays)
                for psf, steps in zip(psfs, self._native_steps[k], strict=True)
            ]
            curve = combine_otfs(otfs, powers, [frequency * shift for shift in shifts])
            mtf.append(be.clip(curve, 0.0, 1.0))
        return mtf

    def _get_mtf_frequency_steps(
        self, field: tuple[float, float], wavelength: float | None = None
    ) -> tuple[BEArray, BEArray]:
        """Calibrate pupil autocorrelation lags to image-space frequencies.

        A pair of ray directions separated by ``du`` gives an image-plane
        spatial frequency ``n * du_parallel / wavelength``. Project the two
        opposite marginal-ray differences onto the image surface's tangent
        plane at the chief ray. One pupil lag spans 1 / (num_rays - 1) of
        each diameter. Zero-padding interpolates the PSF, not these MTF units.

        This retains separate tangential (pupil Y) and sagittal (pupil X)
        bandwidths, including anamorphism and the local slope of a curved
        image. A mean F/# and an on-axis/off-axis F/# ratio cannot determine
        either directional bandwidth in general. Like the pupil FFT itself,
        this calibration assumes approximately affine pupil-to-cosine mapping.
        See `optiland.psf._fft_sampling.pupil_frequency_steps`.

        An edge pair with a clipped or non-finite ray is replaced by a pair at
        a smaller pupil fraction. If no fraction works, the clipped full-pupil
        pair is used if it is finite. One axis never borrows the bandwidth of
        the other.

        Args:
            field: The normalized (Hx, Hy) field coordinates.
            wavelength: The wavelength in µm. Defaults to `resolved_wavelength`.

        Returns:
            The tangential and sagittal frequency steps in cycles/mm.

        Raises:
            ValueError: If the chief ray is not finite, or if an axis has no
                usable edge pair.

        Warns:
            UserWarning: If an axis does not use an unclipped full-pupil pair.
        """
        return pupil_frequency_steps(
            self.optic,
            field,
            self.resolved_wavelength if wavelength is None else wavelength,
            self.num_rays,
        )

    def _get_mtf_units_tang(self, k):
        """Return the tangential frequency step in cycles/mm for field k."""
        return self._frequency_steps[k][0]

    def _get_mtf_units_sag(self, k):
        """Return the sagittal frequency step in cycles/mm for field k."""
        return self._frequency_steps[k][1]


class FFTMTF:
    """Factory class for generating either a Vectorial or Scalar FFT MTF.

    This class inspects the optical system's polarization state to determine
    which FFT MTF implementation to instantiate. If polarization is enabled,
    it returns a `VectorialFFTMTF`. Otherwise, it returns a `ScalarFFTMTF`.

    Args:
        optic (Optic): The optical system object.
        fields (str or list, optional): The field coordinates for which to
            calculate the MTF. Defaults to 'all'.
        wavelength (str, float or list, optional): 'primary', a value in µm,
            'all' or a list of values. Defaults to 'primary'.
        num_rays (int, optional): The number of rays to use for the PSF
            calculation. Defaults to 128.
        grid_size (int or None, optional): The FFT grid size. Defaults to None.
        max_freq (str or float, optional): The maximum frequency for the MTF
            calculation. Defaults to 'cutoff'.
        strategy (str): The wavefront calculation strategy. Defaults to
            "chief_ray".
        remove_tilt (bool): If True, removes tilt from OPD. Defaults to False.
        **kwargs: Additional keyword arguments passed to the strategy.
    """

    def __new__(
        cls,
        optic,
        fields: str | list = "all",
        wavelength: str | float | list[float] = "primary",
        num_rays=128,
        grid_size=None,
        max_freq="cutoff",
        strategy="chief_ray",
        remove_tilt=False,
        **kwargs,
    ):
        if optic.polarization_state is not None:
            from optiland.mtf.vectorial_fft import VectorialFFTMTF

            return VectorialFFTMTF(
                optic=optic,
                fields=fields,
                wavelength=wavelength,
                num_rays=num_rays,
                grid_size=grid_size,
                max_freq=max_freq,
                strategy=strategy,
                remove_tilt=remove_tilt,
                **kwargs,
            )
        else:
            return ScalarFFTMTF(
                optic=optic,
                fields=fields,
                wavelength=wavelength,
                num_rays=num_rays,
                grid_size=grid_size,
                max_freq=max_freq,
                strategy=strategy,
                remove_tilt=remove_tilt,
                **kwargs,
            )
