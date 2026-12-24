"""MMDFT Point Spread Function (PSF) Module

This module provides functionality for simulating and analyzing the Point
Spread Function (PSF) of optical systems using the Matrix Multiply Discrete Fourier
Transform. It includes capabilities for generating a monochromatic or polychromatic
PSF at a desired image size and pixel pitch from given wavefront aberrations and
calculating the Strehl ratio. Visualization is handled by the base class.

Scott Paine, 2025
"""

from __future__ import annotations

from functools import cached_property

import optiland.backend as be
from optiland.psf._fft_sampling import pupil_frequency_steps
from optiland.psf.base import BasePSF
from optiland.psf.fft import calculate_grid_size


class MMDFTPSF(BasePSF):
    """Class representing the Matrix Multiply Discrete Fourier Transform (MMDFT) PSF.

    This class computes the PSF of an optical system by taking the Fourier
    Transform of the pupil function. It inherits common visualization and
    initialization functionalities from `BasePSF`.

    Args:
        optic (Optic): The optical system object, containing properties like
            paraxial data and surface information.
        field (tuple): The field point (e.g., (Hx, Hy) in normalized field
            coordinates) at which to compute the PSF.
        wavelength (str | float | list[float]): 'all' (the wavelengths and
            weights of the optic), 'primary', a value in micrometers, or a list
            of values with equal weights. Several wavelengths give the
            polychromatic PSF, see `BasePSF`. Defaults to 'all'.
        num_rays (int, optional): The number of rays used to sample the pupil
            plane along one dimension. The pupil will be a grid of
            `num_rays` x `num_rays`. Defaults to 128.
        image_size (int, optional): The size of the image plane, in pixels. If not
            specified, it is calculated based on `num_rays`.
        pixel_pitch (float, optional): The size of the pixels in the image plane. If
            not specified, it is calculated based on image_size.
        strategy (str): The calculation strategy to use. Supported options are
            "chief_ray", "centroid_sphere", and "best_fit_sphere".
            Defaults to "chief_ray".
        remove_tilt (bool): If True, removes tilt from the OPD data. The
            piston stays. Defaults to False.
        **kwargs: Additional keyword arguments passed to the strategy.

    Attributes:
        pupil (be.ndarray): The complex-valued pupil function, a 2D array. With
            several wavelengths, that of the reference wavelength.
        pupils (list[be.ndarray]): The pupil function of each wavelength, in the
            order of `wavelengths`.
        psf (be.ndarray): The computed Point Spread Function. This is a 2D
            array representing the intensity distribution in the image plane,
            normalized such that a diffraction-limited system has a peak of 100.
        image_size (int): The output size of the image after DFT calculation.
        pixel_pitch (float): The resolution of the image after DFT calculation,
            in micrometers, common to all wavelengths.
        num_rays (int): The number of rays used to sample the pupil. This is
                        the `num_rays` passed during initialization and used
                        by `Wavefront` for generating OPD/intensity data.
    """

    def __init__(
        self,
        optic,
        field,
        wavelength: str | float | list[float] = "all",
        num_rays=128,
        image_size=None,
        pixel_pitch=None,
        strategy="chief_ray",
        remove_tilt=False,
        **kwargs,
    ):
        """Build pupil samples and compute the MMDFT PSF on a discrete image grid.

        When both ``image_size`` and ``pixel_pitch`` are omitted, sampling
        follows the same OpticStudio-like grid sizing used by the scalar FFT
        PSF. Providing only one of them derives the other from working F/#.

        Args:
            optic (Optic): The optical system.
            field (tuple): Field point (e.g. ``(Hx, Hy)``) at which to compute
                the PSF.
            wavelength (str | float | list[float]): ``'all'``, ``'primary'``,
                a wavelength in micrometers or a list of them. Defaults to
                ``'all'``.
            num_rays (int, optional): Pupil samples along one dimension.
                Defaults to 128. Must be at least 32 when both image parameters
                are omitted.
            image_size (int, optional): Output image side length in pixels.
                Defaults to a value derived from ``num_rays`` or
                ``pixel_pitch``.
            pixel_pitch (float, optional): Image-plane pixel size. Defaults to
                a value derived from ``image_size`` or ``num_rays``.
            strategy (str): Wavefront reference strategy. Defaults to
                ``"chief_ray"``.
            remove_tilt (bool): If True, remove tilt from the OPD. The
                piston stays. Defaults to False.
            **kwargs: Extra keyword arguments forwarded to the strategy.

        Raises:
            ValueError: If ``num_rays`` is too small when both ``image_size``
                and ``pixel_pitch`` are omitted.
        """
        if image_size is None and pixel_pitch is None:
            if num_rays < 32:
                raise ValueError(
                    "num_rays must be at least 32 if image_size and pixel_pitch are "
                    "not specified."
                )
            num_rays, grid_size = calculate_grid_size(num_rays)

        super().__init__(
            optic=optic,
            field=field,
            wavelength=wavelength,
            num_rays=num_rays,
            strategy=strategy,
            remove_tilt=remove_tilt,
            **kwargs,
        )

        # General idea for below:
        #  - If only pixel_pitch is None, calculate based off of image_size, assuming
        #    image_size is full pad size
        #  - If only image_size is None, calculate based off of pixel_pitch,
        #    truncating any trailing decimals
        #  - If both pixel_pitch and image_size are none, set image_size = grid_size
        #    and solve for pixel_pitch
        # I would implement this as a function, but since it needs access to the FNO,
        # it has to happen after super() initialization, which requires knowing
        # num_rays ahead of time
        #
        # The equivalent padded DFT size along an axis is 1 / (pixel_pitch * step),
        # with `step` the image-plane frequency of one pupil sample along that
        # axis. On axis both steps equal 1 / (wavelength * FNO_w * (num_rays - 1)).
        # Off axis they differ; the larger step sets the alias-free limit.
        # The working F/# is no longer needed here, but computing it rejects
        # systems whose marginal rays fail to trace, as before.
        self._get_working_FNO()
        max_step = self._max_frequency_step()
        if pixel_pitch is None:
            if image_size is None:
                # Use grid_size above to set Q and therefore pixel pitch
                image_size = grid_size
            pixel_pitch = 1e3 / (image_size * max_step)

        # Below triggers only if pixel_pitch was given but image_size was not
        if image_size is None:
            # Use pixel_pitch to calculate max pad size and truncate the image
            # size to it
            # (relative slack absorbs round-off when the ratio is an integer)
            image_size = int(1e3 / (pixel_pitch * max_step) * (1 + 1e-9))

        self.image_size = image_size
        self.pixel_pitch = pixel_pitch
        self.pupils = [self._generate_pupil(wp.value) for wp in self.wavelengths]
        self.pupil = self.pupils[self._spectrum.reference_index]
        self.psf = self._compute_psf()

    def _generate_pupil(self, wavelength):
        """Generates the complex pupil function of a wavelength. Copied from FFTPSF.

        For the specified wavelength, this method:
        1. Obtains wavefront data (Optical Path Difference - OPD, intensity)
           at the exit pupil using the `get_data` method from `Wavefront`.
        2. Creates a 2D grid representing the pupil, sampled with `self.num_rays`
           points across its diameter.
        3. Populates the grid with complex values: `A * exp(j * phi)`, where
           amplitude `A` is derived from ray intensity and phase `phi` from OPD.
           The OPD is converted to phase using the wavelength.

        Args:
            wavelength (float): The wavelength in micrometers.

        Returns:
            be.ndarray: A complex 2D array (shape: `num_rays` x `num_rays`),
            representing the pupil function for the given wavelength.
        """
        x = be.linspace(-1, 1, self.num_rays)
        x, y = be.meshgrid(x, x)
        x = x.ravel()
        y = y.ravel()
        R2 = x**2 + y**2

        field = self.fields[0]  # PSF contains a single field.

        wavefront_data = self.get_data(field, wavelength)
        P = be.to_complex(be.zeros_like(x))

        amplitude = be.sqrt(wavefront_data.intensity)
        P[R2 <= 1] = be.to_complex(
            amplitude * be.exp(-1j * 2 * be.pi * wavefront_data.opd)
        )
        pupil = be.reshape(P, (self.num_rays, self.num_rays))

        return pupil

    def _compute_psf(self):
        """Computes the PSF from the generated pupil function via matrix DFTs.

        This involves:
        1. Evaluating the image field G of each wavelength on a grid with spacing
           `pixel_pitch` centred on the chief ray of the reference wavelength
           (see `optiland.psf._fft_sampling.image_field`). When the
           pupil-to-direction map is diagonal, this is the matrix
           triple-product G = L g R, where g is the pupil field.
        2. Taking the absolute square of the image field G to calculate intensity.
        3. Summing the wavelengths by their irradiance.
        4. Scaling the result by a calculated normalization factor to ensure
           consistent Strehl ratio (diffraction-limited peak = 100%).

        Returns:
            be.ndarray: The computed 2D PSF (shape: `image_size` x `image_size`),
            normalized so that a diffraction-limited system's peak is 100.
        """
        x = self._image_coordinates()
        psf = self._spectrum.image([[pupil] for pupil in self.pupils], x, x)

        return psf * 100 / self._get_normalization()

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
        peaks = [be.sum(be.abs(pupil) > 0) ** 2 for pupil in self.pupils]
        return self._spectrum.total(peaks)

    def strehl_ratio(self):
        """Computes the Strehl ratio of the PSF.

        The Strehl ratio is the ratio of the peak intensity of the aberrated
        PSF to the peak intensity of the diffraction-limited PSF.
        Assumes self.psf is normalized such that its peak would be 1.0 (or 100%)
        for a diffraction-limited system.

        Returns:
            float: The Strehl ratio.

        Raises:
            RuntimeError: If the PSF has not been computed.
        """
        if self.psf is None:
            raise RuntimeError("PSF has not been computed.")

        # Make sure to use max! The PSF may not be centered in the image plane
        return be.max(self.psf) / 100

    @cached_property
    def _frequency_steps(self) -> tuple[float, float]:
        """Image-plane frequency of one pupil sample along pupil Y and X.

        See `optiland.psf._fft_sampling.pupil_frequency_steps`. Cached, so that
        its warnings appear once for each PSF.

        Returns:
            tuple[float, float]: The steps along pupil Y and pupil X, in
            cycles/mm.
        """
        step_y, step_x = pupil_frequency_steps(
            self.optic,
            self.fields[0].coord,
            self.wavelengths[0].value,
            self.num_rays,
        )
        return float(be.to_numpy(step_y)), float(be.to_numpy(step_x))

    def _max_frequency_step(self) -> float:
        """The frequency step that sets the alias-free extent ``1 / step``.

        Returns:
            float: For one wavelength the larger of its two steps. For several,
            the inverse of the largest grid that fits all of them, including
            their lateral color. In cycles/mm.
        """
        if len(self.wavelengths) == 1:
            return max(self._frequency_steps)
        scale = self._spectrum.alias_free_scale(self.num_rays, (1.0, 1.0))
        return 1 / float(be.to_numpy(scale))

    def _image_coordinates(self) -> be.ndarray:
        """Coordinates of the output samples along either axis, in mm.

        The grid has ``image_size`` samples per axis spaced by exactly
        ``pixel_pitch``, with sample ``image_size // 2`` on the chief ray of
        the reference wavelength.

        In order to be in line with FFTPSF, the pupil is sampled by `num_rays`
        points across its diameter, assuming all rays trace through the
        system unclipped.

        Returns:
            be.ndarray: The coordinates, shape ``(image_size,)``.

        Raises:
            ValueError: If the image grid extends beyond the alias-free extent
                set by the pupil sampling along either axis, for any wavelength.
        """
        # The pupil field repeats in the image plane with a period of
        # 1 / step along each axis; the grid must stay within one period.
        # A relative slack of 1e-9 absorbs round-off when the default pitch
        # makes the pad size exactly `image_size`.
        pad_size = 1e3 / (self.pixel_pitch * self._max_frequency_step()) * (1 + 1e-9)
        if self.image_size > pad_size:
            max_size = int(pad_size)  # truncate
            raise ValueError(
                f"Supplied image_size of {self.image_size} not less than or equal to "
                f"calculated pad size of {max_size}. Consider increasing num_rays."
            )
        return (
            (be.arange(self.image_size) - self.image_size // 2)
            * self.pixel_pitch
            * 1e-3
        )

    def _get_psf_units(self, image):
        """Calculates the physical extent (units) of the PSF image for plotting.

        This method is called by `BasePSF.view()` to determine axis labels.
        It computes the total spatial width and height (in micrometers) of the
        provided PSF image data directly using the provided pixel_pitch.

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
        dx = self.pixel_pitch

        x = be.to_numpy(image.shape[1] * dx)
        y = be.to_numpy(image.shape[0] * dx)

        return x, y
