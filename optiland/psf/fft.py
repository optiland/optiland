"""FFT Point Spread Function (PSF) Module

This module provides functionality for simulating and analyzing the Point
Spread Function (PSF) of optical systems using the Fast Fourier Transform
(FFT). It includes capabilities for generating PSF from given wavefront
aberrations and calculating the Strehl ratio. Visualization is handled by
the base class.

Kramer Harrison, 2023
"""

from __future__ import annotations

import warnings
from functools import cached_property

import numpy as np

import optiland.backend as be
from optiland.psf._fft_sampling import max_adjacent_opd_step, pupil_frequency_steps
from optiland.psf.base import BasePSF
from optiland.rays.ray_aiming._warnings import aiming_warnings_silenced


def calculate_grid_size(num_rays) -> tuple[int, int]:
    """Calculates the effective pupil sampling and grid size based on the number of
    rays.

    See https://ansyshelp.ansys.com/public/account/secured?returnurl=/Views/Secured/Zemax/v251/en/OpticStudio_User_Guide/OpticStudio_Help/topics/FFT_PSF.html
    for details on OpticStudio's FFT PSF sampling behavior.

    Args:
        num_rays (int): The number of rays used to sample the pupil.

    Returns:
        tuple[int, int]: A two-element tuple of

        - the effective pupil sampling size, i.e. the number of rays used to
          sample the pupil in one dimension, and
        - the grid size used for FFT computation.
    """
    effective_pupil_sampling = np.floor(32 * 2 ** ((np.log2(num_rays) - 5) / 2)).astype(
        int
    )
    grid_size = num_rays * 2

    return effective_pupil_sampling, grid_size


class ScalarFFTPSF(BasePSF):
    """Class representing the scalar Fast Fourier Transform (FFT) PSF.

    This class computes the PSF of an optical system by taking the Fourier
    Transform of the pupil function. It inherits common visualization and
    initialization functionalities from `BasePSF`.

    If no grid size is specified, OpticStudio's FFT PSF sampling behavior is
    emulated by scaling down the number of rays in the pupil and using a
    grid size of `num_rays * 2`.

    The pixel pitch of an FFT is proportional to the wavelength, so the FFTs of
    several wavelengths cannot be added. Their fields are evaluated by matrix
    DFTs instead, on one grid of `grid_size` samples per axis. Its extent is the
    largest that holds no alias of any wavelength, which the shortest wavelength
    and the lateral color limit.

    Args:
        optic (Optic): The optical system object, containing properties like
            paraxial data and surface information.
        field (tuple): The field point (e.g., (Hx, Hy) in normalized field
            coordinates) at which to compute the PSF.
        wavelength (str | float | list[float]): 'all' (the wavelengths and
            weights of the optic), 'primary', a value in micrometers, or a list
            of values with equal weights. Several wavelengths give the
            polychromatic PSF, see `BasePSF`.
        num_rays (int, optional): The number of rays used to sample the pupil
            plane along one dimension. The pupil will be a grid of
            `num_rays` x `num_rays`. Defaults to 128.
        grid_size (int, optional): The size of the grid used for FFT
            computation (includes zero-padding). This determines the
            resolution of the PSF. Defaults to 1024. If not specified,
            it is calculated based on `num_rays`.
        strategy (str): The calculation strategy to use. Supported options are
            "chief_ray", "centroid_sphere", and "best_fit_sphere".
            Defaults to "chief_ray".
        remove_tilt (bool): If True, removes tilt from the OPD data. The
            piston stays. Defaults to False.
        **kwargs: Additional keyword arguments passed to the strategy.

    Attributes:
        pupils (list[be.ndarray]): A list of complex-valued pupil functions,
            one for each wavelength used in the `Wavefront` parent, in the
            order of `wavelengths`. Each pupil is a 2D array.
        psf (be.ndarray): The computed Point Spread Function. This is a 2D
            array representing the intensity distribution in the image plane,
            normalized such that a diffraction-limited system has a peak of 100.
        grid_size (int): The size of the grid used for FFT computation.
        num_rays (int): The number of rays used to sample the pupil. This is
                        the `num_rays` passed during initialization and used
                        by `Wavefront` for generating OPD/intensity data.
    """

    def __init__(
        self,
        optic,
        field,
        wavelength: str | float | list[float],
        num_rays=128,
        grid_size=None,
        strategy="chief_ray",
        remove_tilt=False,
        **kwargs,
    ):
        """Build pupil samples and compute the scalar FFT PSF.

        When ``grid_size`` is omitted, pupil sampling is scaled to emulate
        OpticStudio FFT PSF behavior (``grid_size = num_rays * 2`` after
        adjustment).

        Args:
            optic (Optic): The optical system.
            field (tuple): Field point (e.g. ``(Hx, Hy)``) at which to compute
                the PSF.
            wavelength (str | float | list[float]): ``'all'``, ``'primary'``,
                a wavelength in micrometers or a list of them.
            num_rays (int, optional): Pupil samples along one dimension.
                Defaults to 128. Must be at least 32 when ``grid_size`` is
                omitted.
            grid_size (int, optional): FFT grid size including zero-padding.
                Defaults to a value derived from ``num_rays``.
            strategy (str): Wavefront reference strategy. Defaults to
                ``"chief_ray"``.
            remove_tilt (bool): If True, remove tilt from the OPD. The
                piston stays. Defaults to False.
            **kwargs: Extra keyword arguments forwarded to the strategy.

        Raises:
            ValueError: If ``num_rays`` is too small when ``grid_size`` is
                omitted, or if ``grid_size`` is smaller than ``num_rays``.
        """
        if grid_size is None:
            if num_rays < 32:
                raise ValueError(
                    "num_rays must be at least 32 if grid_size is not specified."
                )
            num_rays, grid_size = calculate_grid_size(num_rays)
        elif grid_size < num_rays:
            raise ValueError(
                f"Grid size ({grid_size}) must be greater than or equal to the "
                f"number of rays ({num_rays})."
            )

        super().__init__(
            optic=optic,
            field=field,
            wavelength=wavelength,
            num_rays=num_rays,
            strategy=strategy,
            remove_tilt=remove_tilt,
            **kwargs,
        )
        self.grid_size = grid_size
        self.pupils = self._generate_pupils()
        self._warn_if_undersampled()
        self.psf = self._compute_psf()

    def _generate_pupils(self):
        """Generates complex pupil functions for each wavelength.

        For the specified wavelength, this method:
        1. Obtains wavefront data (Optical Path Difference - OPD, intensity)
           at the exit pupil using the `get_data` method from `Wavefront`.
        2. Creates a 2D grid representing the pupil, sampled with `self.num_rays`
           points across its diameter.
        3. Populates the grid with complex values: `A * exp(j * phi)`, where
           amplitude `A` is derived from ray intensity and phase `phi` from OPD.
           The OPD is converted to phase using the wavelength.

        Returns:
            list[be.ndarray]: A list of complex 2D arrays (shape:
            `num_rays` x `num_rays`), each representing the pupil function
            for a wavelength.
        """
        x = be.linspace(-1, 1, self.num_rays)
        x, y = be.meshgrid(x, x)
        x = x.ravel()
        y = y.ravel()
        R2 = x**2 + y**2

        field = self.fields[0]  # PSF contains a single field.
        pupils = []

        for wl in self.wavelengths:
            wavefront_data = self.get_data(field, wl)
            P = be.to_complex(be.zeros_like(x))

            amplitude = be.sqrt(wavefront_data.intensity)

            P[R2 <= 1] = be.to_complex(
                amplitude * be.exp(-1j * 2 * be.pi * wavefront_data.opd)
            )
            P = be.reshape(P, (self.num_rays, self.num_rays))
            pupils.append(P)

        return pupils

    def _warn_if_undersampled(self) -> None:
        """Warns if the pupil grid is too coarse for the wavefront.

        Skipped in optimization and tolerancing runs, which silence warnings.
        """
        if aiming_warnings_silenced():
            return
        field = self.fields[0]
        steps = []
        for wl in self.wavelengths:
            data = self.get_data(field, wl)
            step = max_adjacent_opd_step(data.opd, data.intensity, self.num_rays)
            steps.append((step, wl.value))

        step, wavelength = max(steps)
        if step <= 0.5:
            return
        hx, hy = (float(be.to_numpy(h)) for h in field.coord)
        warnings.warn(
            f"FFT pupil sampling is too coarse for field ({hx}, {hy}) at "
            f"{wavelength:.4f} um: the OPD changes by up to {step:.2f} waves "
            f"between adjacent samples (limit 0.5), with an effective pupil "
            f"sampling of {self.num_rays} rays. The result may be aliased. "
            "Use a higher num_rays, or HuygensPSF/HuygensMTF.",
            UserWarning,
            # The caller of the FFTPSF factory.
            stacklevel=4,
        )

    def _compute_psf(self):
        """Computes the PSF from the generated pupil functions via FFT.

        This involves:
        1. Padding the pupil functions with zeros up to `self.grid_size`.
           This padding determines the PSF's resolution.
        2. Calculating a normalization factor to ensure consistent Strehl ratio
           (diffraction-limited peak = 100%).
        3. For each (padded) pupil:
           a. Performing a 2D FFT and applying `fftshift` to center it.
           b. Calculating the squared magnitude (intensity) of the result.
        4. Normalizing the final PSF using the pre-calculated factor.

        Returns:
            be.ndarray: The computed 2D PSF (shape: `grid_size` x `grid_size`),
            normalized so that a diffraction-limited system's peak is 100.

        Raises:
            ValueError: If pupil functions have not been generated.
        """
        if not self.pupils:
            raise ValueError(
                "Pupil functions have not been generated prior to _compute_psf call."
            )
        if len(self.wavelengths) > 1:
            return self._compute_polychromatic_psf()

        pupils = self._pad_pupils()
        norm_factor = self._get_normalization()

        psf = []
        for pupil in pupils:
            amp = be.fft.fftshift(be.fft.fft2(pupil))
            psf.append(be.real(amp * be.conj(amp)))
        psf = be.stack(psf)

        return be.real(be.sum(psf, axis=0)) / norm_factor * 100

    def _compute_polychromatic_psf(self):
        """Computes the PSF of several wavelengths on one grid by matrix DFTs.

        Returns:
            be.ndarray: The computed 2D PSF (shape: `grid_size` x `grid_size`),
            normalized so that a diffraction-limited system's peak is 100.
        """
        # The grid keeps the ratio of the x and y extents of the FFT at the
        # reference wavelength.
        matrix = self._spectrum.matrices[self._spectrum.reference_index]
        # The steps are proportional to the column norms, see
        # `pupil_direction_matrix`. Only their ratio matters here.
        step_x, step_y = be.sqrt(be.sum(matrix**2, axis=0))
        aspect = (1 / step_x, 1 / step_y)
        scale = self._spectrum.alias_free_scale(self.num_rays, aspect)
        self._grid_pitch = [scale * extent / self.grid_size for extent in aspect]

        samples = be.arange(self.grid_size) - self.grid_size // 2
        x, y = (samples * pitch for pitch in self._grid_pitch)
        psf = self._spectrum.image(self._pupils_by_wavelength(), x, y)
        return psf / self._get_normalization() * 100

    def _pupils_by_wavelength(self) -> list[list]:
        """Groups `pupils`, which holds equally many entries per wavelength."""
        size = len(self.pupils) // len(self.wavelengths)
        return [self.pupils[i : i + size] for i in range(0, len(self.pupils), size)]

    def _pad_pupils(self):
        """Pads the pupil functions with zeros to match `self.grid_size`.

        Zero-padding in the spatial domain (pupil plane) before FFT leads to
        interpolation in the frequency domain (PSF plane). This effectively
        increases the sampling resolution of the computed PSF, showing more detail.

        Returns:
            list[be.ndarray]: A list of padded pupil functions (shape:
            `grid_size` x `grid_size`).

        Raises:
            ValueError: If any pupil's dimension (`num_rays`) is larger
                        than `grid_size`.
        """
        pupils_padded = []
        for pupil in self.pupils:
            pad_before = (self.grid_size - pupil.shape[0]) // 2
            pad_after = pad_before + (self.grid_size - pupil.shape[0]) % 2

            pupil = be.pad(
                pupil,
                ((pad_before, pad_after), (pad_before, pad_after)),
                mode="constant",
                constant_values=0,
            )

            pupils_padded.append(pupil)

        return pupils_padded

    def _get_normalization(self):
        """Calculates the normalization factor for the PSF.

        This factor ensures that an ideal, diffraction-limited system (no
        aberrations, uniform unit amplitude transmission across the pupil)
        would have a peak PSF intensity corresponding to a Strehl ratio of 1.0
        (or 100% when scaled by `_compute_psf`).

        The normalization is based on the peak intensity of a PSF computed
        from an idealized pupil: one with uniform amplitude (1.0) and zero
        phase within the aperture defined by the actual system's first pupil,
        and zero outside.

        Since the maximum of the PSF of an ideal pupil is always centered on (0, 0),
        the value of the propagation kernel is always 1 and therefore the Fourier
        integral just becomes a sum of the input field over all points. For a
        binary-valued aperture, this is the same as just counting all the non-zero
        pixels (summation) and taking the square of the value (to go from field to PSF)

        With several wavelengths it is the sum of their peaks, weighted like the
        PSF itself.

        Returns:
            float: The normalization factor.
        """
        peaks = [self._ideal_peak(pupils) for pupils in self._pupils_by_wavelength()]
        return self._spectrum.total(peaks)

    def _ideal_peak(self, pupils):
        """Peak of the unaberrated PSF of one wavelength.

        Args:
            pupils (list[be.ndarray]): The pupil functions of the wavelength.

        Returns:
            float: The number of transmitting pupil samples, squared.
        """
        return be.sum(be.abs(pupils[0]) > 0) ** 2

    @cached_property
    def _frequency_steps(self):
        """Image-plane frequency of one pupil sample along pupil Y and X.

        Cached, so that its warnings appear once for each PSF.
        """
        return pupil_frequency_steps(
            self.optic,
            self.fields[0].coord,
            self.wavelengths[0].value,
            self.num_rays,
        )

    def _get_psf_units(self, image):
        """Calculates the physical extent (units) of the PSF image for plotting.

        This method is called by `BasePSF.view()` to determine axis labels.
        It computes the total spatial width and height (in micrometers) of the
        provided PSF image data.

        Image-plane position is Fourier conjugate to the image-space direction
        cosines scaled by ``n / wavelength``, so the pixel pitch is set per
        axis by the direction-cosine step of one pupil sample, projected onto
        the image surface at the chief ray (see
        `optiland.psf._fft_sampling.pupil_frequency_steps`):
        ``dx = 1 / (grid_size * step_x)`` from pupil X (columns) and
        ``dy = 1 / (grid_size * step_y)`` from pupil Y (rows). This is the
        same calibration as the FFT MTF frequency axes. On axis, for a
        rotationally symmetric system, both reduce to
        ``wavelength * FNO_w / Q``, with ``FNO_w`` the working F-number and
        ``Q = grid_size / (num_rays - 1)``. With several wavelengths the pitches
        are those of the common grid.

        Args:
            image (be.ndarray): The PSF image data (often a
                zoomed/cropped version from `BasePSF.view`). Its shape is used
                to determine the total extent for labeling.

        Returns:
            tuple[numpy.ndarray, numpy.ndarray]: A tuple containing the physical
            total width and total height of the PSF image area, in micrometers.
            These are returned as NumPy arrays as `BasePSF.view` expects them
            for Matplotlib's `extent` argument.
        """
        if len(self.wavelengths) > 1:
            dx, dy = (pitch * 1e3 for pitch in self._grid_pitch)  # mm --> um
        else:
            step_y, step_x = self._frequency_steps
            # Frequency steps are in cycles/mm; pitches are in micrometers.
            dx = 1e3 / (self.grid_size * step_x)
            dy = 1e3 / (self.grid_size * step_y)

        x = be.to_numpy(image.shape[1] * dx)
        y = be.to_numpy(image.shape[0] * dy)

        return x, y


class FFTPSF:
    """Factory class for generating either a Vectorial or Scalar FFT PSF.

    This class inspects the optical system's polarization state to determine
    which FFT PSF implementation to instantiate. If polarization is enabled,
    it returns a `VectorialFFTPSF`. Otherwise, it returns a `ScalarFFTPSF`.

    Args:
        optic (Optic): The optical system object.
        field (tuple): The field point.
        wavelength (str | float | list[float]): 'all', 'primary', a wavelength
            in micrometers or a list of them.
        num_rays (int, optional): The number of rays to trace. Defaults to 128.
        grid_size (int, optional): The FFT grid size. Defaults to None.
        strategy (str): The wavefront calculation strategy. Defaults to "chief_ray".
        remove_tilt (bool): If True, removes tilt from OPD. Defaults to False.
        **kwargs: Additional keyword arguments.
    """

    def __new__(
        cls,
        optic,
        field,
        wavelength: str | float | list[float],
        num_rays=128,
        grid_size=None,
        strategy="chief_ray",
        remove_tilt=False,
        **kwargs,
    ):
        """Return a vectorial or scalar FFT PSF for the optic's polarization.

        Args:
            optic (Optic): The optical system.
            field (tuple): Field point at which to compute the PSF.
            wavelength (str | float | list[float]): ``'all'``, ``'primary'``,
                a wavelength in micrometers or a list of them.
            num_rays (int, optional): Pupil samples along one dimension.
                Defaults to 128.
            grid_size (int, optional): FFT grid size. Defaults to None.
            strategy (str): Wavefront calculation strategy. Defaults to
                ``"chief_ray"``.
            remove_tilt (bool): If True, remove tilt from OPD. Defaults to
                False.
            **kwargs: Extra keyword arguments forwarded to the concrete PSF.

        Returns:
            VectorialFFTPSF | ScalarFFTPSF: ``VectorialFFTPSF`` when the optic
            has a polarization state; otherwise ``ScalarFFTPSF``.
        """
        if optic.polarization_state is not None:
            from optiland.psf.vectorial_fft import VectorialFFTPSF

            return VectorialFFTPSF(
                optic=optic,
                field=field,
                wavelength=wavelength,
                num_rays=num_rays,
                grid_size=grid_size,
                strategy=strategy,
                remove_tilt=remove_tilt,
                **kwargs,
            )
        else:
            return ScalarFFTPSF(
                optic=optic,
                field=field,
                wavelength=wavelength,
                num_rays=num_rays,
                grid_size=grid_size,
                strategy=strategy,
                remove_tilt=remove_tilt,
                **kwargs,
            )
