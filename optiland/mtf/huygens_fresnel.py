"""Huygens Modulation Transfer Function (HuygensMTF) Module.

This module provides the ScalarHuygensMTF, VectorialHuygensMTF (via factory),
and HuygensMTF factory class for computing the MTF of an optical system using
a Point Spread Function (PSF) derived from the Huygens-Fresnel principle.

Kramer Harrison, 2025
"""

from __future__ import annotations

import inspect
import math
import warnings

import optiland.backend as be
from optiland.coordinate_system import transform
from optiland.psf.huygens_fresnel import ScalarHuygensPSF
from optiland.rays.ray_aiming._warnings import aiming_warnings_silenced, field_text
from optiland.utils import get_working_FNO

from .base import BaseMTF

# Fraction of the geometric rays that may miss the PSF grid without a warning.
# On the sample lenses, fields with no rays outside match FFTMTF within 0.034,
# while fields with 11% or more outside are off by up to 0.48.
_MAX_OUTSIDE_FRACTION = 0.05


class ScalarHuygensMTF(BaseMTF):
    """Scalar Huygens Modulation Transfer Function class.

    This class calculates and visualizes the Modulation Transfer Function (MTF)
    of an optic using a Point Spread Function (PSF) derived from the
    Huygens-Fresnel principle. It is intended for use with unpolarized optical
    systems. Use the ``HuygensMTF`` factory to automatically select between
    scalar and vectorial implementations based on the optic's polarization
    state.

    Supports both the NumPy and PyTorch backends. The underlying Huygens-Fresnel
    summation uses Numba (NumPy) or batched tensor operations (PyTorch)
    transparently via the strategy pattern in ``ScalarHuygensPSF``.

    Args:
        optic (Optic): The optic for which to calculate the MTF.
        fields (str or list, optional): The field coordinates for which to
            calculate the MTF. Defaults to 'all'.
        wavelength (str, float or list, optional): 'primary', a value in µm,
            'all' (the wavelengths and weights of the optic) or a list of values
            with equal weights. Several wavelengths give the polychromatic MTF.
            Defaults to 'primary'.
        num_rays (int, optional): The number of rays to use for the HuygensPSF
            calculation along one dimension of the pupil grid. Defaults to 128.
        image_size (int, optional): The size of the image grid for PSF
            calculation and subsequent MTF. Defaults to 128. The pixels are
            1/8 of wavelength times F-number wide, and a ``UserWarning`` is
            issued if the grid is too small for the geometric spot.
        max_freq (str or float, optional): The maximum frequency for the MTF
            calculation in cycles/mm. If 'cutoff', it's determined by the
            diffraction limit (1 / (lambda * FNO)), the highest one if there
            are several wavelengths. Defaults to 'cutoff'.

    Attributes:
        num_rays (int): The number of rays used for the PSF calculation.
        image_size (int): The size of the grid used for the PSF/MTF calculation.
        max_freq (float): The maximum frequency for the MTF calculation
            (cycles/mm).
        FNO (list): The working F-number for each field, at
            `resolved_wavelength`.
        psf_data (list): List of 2D PSF data arrays for each field. With several
            wavelengths, the polychromatic PSF.
        psf_instances (list): List of PSF instances for each field.
        mtf (list): List of MTF data ([tangential, sagittal]) for each field.
        freq (be.ndarray): Array of frequency points for the MTF curve
            (cycles/mm).
    """

    def __init__(
        self,
        optic,
        fields: str | list = "all",
        wavelength: str | float | list[float] = "primary",
        num_rays=128,
        image_size=128,
        max_freq="cutoff",
    ):
        self.num_rays = num_rays
        self.image_size = image_size
        self.psf_instances = []

        super().__init__(optic, fields, wavelength)
        self._warn_if_grid_truncates_spot()

        self.FNO = [
            get_working_FNO(self.optic, field, self.resolved_wavelength)
            for field in self.resolved_fields
        ]

        if max_freq == "cutoff":
            self.max_freq = max(self._get_cutoffs())
        else:
            self.max_freq = max_freq

        n_fields = len(self.resolved_fields)
        self.freq_tang = [
            be.arange(self.image_size // 2) * self._get_mtf_units_tang(k)
            for k in range(n_fields)
        ]
        self.freq_sag = [
            be.arange(self.image_size // 2) * self._get_mtf_units_sag(k)
            for k in range(n_fields)
        ]
        # Backward-compatible alias (tangential is the primary reference).
        self.freq = self.freq_tang

    def _warn_if_grid_truncates_spot(self) -> None:
        """Warns if the PSF grid cuts off the geometric spot of any field.

        Light outside the grid is missing from the PSF, which makes the MTF
        wrong, often far too high. Nothing is traced in an optimization or
        tolerancing run.
        """
        if aiming_warnings_silenced():
            return

        affected = []  # (field, fraction outside, image_size that holds the spot)
        for field, psf in zip(self.resolved_fields, self.psf_instances, strict=True):
            distance = self._spot_distances(field, psf)
            if distance is None:
                continue
            pitch = float(be.to_numpy(psf.pixel_pitch))
            outside = distance > 0.5 * self.image_size * pitch
            fraction = float(be.to_numpy(be.sum(outside))) / be.size(distance)
            if fraction > _MAX_OUTSIDE_FRACTION:
                size = math.ceil(2.0 * float(be.to_numpy(be.max(distance))) / pitch)
                affected.append((field, fraction, size))
        if not affected:
            return

        worst = max(affected, key=lambda item: item[1])
        if len(affected) <= 3:
            where = ", ".join(
                f"{fraction:.0%} at field {field_text(*field)}"
                for field, fraction, _ in affected
            )
        else:
            where = (
                f"up to {worst[1]:.0%} at {len(affected)} fields, the worst "
                f"being {field_text(*worst[0])}"
            )
        image_size = max(size for _, _, size in affected)
        # The pupil sampling repeats the image every 8 * num_rays pixels, so
        # a larger grid also needs more rays.
        num_rays = math.ceil(image_size / 8)
        advice = f"image_size={image_size} or more"
        if num_rays > self.num_rays:
            advice += f" with num_rays={num_rays} or more"

        # Point at the caller, also when the factory sits in between.
        frame, stacklevel = inspect.currentframe(), 1
        while frame is not None and frame.f_code.co_filename == __file__:
            frame, stacklevel = frame.f_back, stacklevel + 1

        # FFTMTF is no way out: its default sampling is too coarse for such a
        # spot too, and its own warning sends the user here.
        warnings.warn(
            "HuygensMTF: the PSF grid is too small for the geometric spot, so the "
            f"MTF is wrong, often far too high. Rays outside the grid: {where}. "
            "Use SampledMTF instead, or enlarge the grid to "
            f"{advice}, which can be slow.",
            UserWarning,
            stacklevel=stacklevel,
        )

    def _spot_distances(self, field, psf):
        """Distances of the geometric spot rays from the PSF grid centre.

        Args:
            field (tuple): The field coordinates ``(Hx, Hy)``.
            psf (ScalarHuygensPSF): The PSF of the field.

        Returns:
            be.ndarray or None: The larger of the x and y distances of each
            transmitted ray at each wavelength, in mm in the image frame, or
            None if no ray is transmitted.
        """
        distances = []
        for wavelength in self._wavelength_values():
            rays = self.optic.trace(*field, wavelength, 6, "hexapolar")
            valid = (
                (rays.i > 0)
                & be.isfinite(rays.x)
                & be.isfinite(rays.y)
                & be.isfinite(rays.z)
            )
            if not be.any(valid):
                continue
            x, y, _ = transform(
                rays.x[valid],
                rays.y[valid],
                rays.z[valid],
                self.optic.image_surface,
                is_global=True,
            )
            distances.append(be.maximum(be.abs(x - psf.cx), be.abs(y - psf.cy)))
        return be.concatenate(distances) if distances else None

    def _psf_wavelength(self) -> str | float | list[float]:
        """Returns the ``wavelength`` argument of the PSFs."""
        if len(self._spectrum) == 1:
            return self.resolved_wavelength
        return self.wavelength

    def _calculate_psf(self):
        """Calculates and stores the Point Spread Functions (PSFs).

        This method uses the resolved field points and wavelength from BaseMTF,
        and explicitly uses the scalar Huygens PSF implementation. It populates
        ``self.psf_data`` with 2D PSF arrays and ``self.psf_instances`` with
        the ``ScalarHuygensPSF`` objects.
        """
        self.psf_data = []
        self.psf_instances = []

        # Pre-calculate normalization once (on-axis, same wavelengths)
        # This avoiding redundant PSF peak calculations for every field.
        norm_psf = ScalarHuygensPSF(
            optic=self.optic,
            field=(0, 0),
            wavelength=self._psf_wavelength(),
            num_rays=self.num_rays,
            image_size=self.image_size,
        )
        normalization = norm_psf.normalization

        for field_coord in self.resolved_fields:
            psf_calculator = ScalarHuygensPSF(
                optic=self.optic,
                field=field_coord,
                wavelength=self._psf_wavelength(),
                num_rays=self.num_rays,
                image_size=self.image_size,
                oversample=4.0,
                normalization=normalization,
            )
            self.psf_data.append(psf_calculator.psf)
            self.psf_instances.append(psf_calculator)

    def _generate_mtf_data(self):
        """Generates the MTF data for each field from the calculated PSFs.

        The calculation involves:
        1. Taking the 2D FFT of each PSF.
        2. Shifting the zero-frequency component to the center.
        3. Taking the absolute magnitude.
        4. Extracting tangential and sagittal slices.
        5. Normalizing these slices.

        Returns:
            list: A list of MTF data for each field. Each item is a list
                  containing the normalized tangential and sagittal MTF arrays.
        """
        mtf_results = []
        for psf_array in self.psf_data:
            otf = be.fft.fftshift(be.fft.fft2(psf_array))
            mtf_abs = be.abs(otf)

            # Determine center for slicing (PSF output is image_size x image_size).
            center_idx = self.image_size // 2

            # Extract tangential and sagittal MTF
            # Tangential: Column at center_idx, from center_idx downwards
            tangential_mtf = mtf_abs[center_idx:, center_idx]
            # Sagittal: Row at center_idx, from center_idx rightwards
            sagittal_mtf = mtf_abs[center_idx, center_idx:]

            # Ensure they are 1D arrays of expected length (image_size // 2)
            tangential_mtf = tangential_mtf[: self.image_size // 2]
            sagittal_mtf = sagittal_mtf[: self.image_size // 2]

            # Normalize MTF by its DC component (value at zero frequency)
            dc_value = mtf_abs[center_idx, center_idx]
            if dc_value == 0:
                norm_tangential = be.zeros_like(tangential_mtf)
                norm_sagittal = be.zeros_like(sagittal_mtf)
            else:
                norm_tangential = tangential_mtf / dc_value
                norm_sagittal = sagittal_mtf / dc_value

            # Ensure MTF <= 1 after normalization (can exceed due to numerical
            # precision).
            norm_tangential = be.clip(norm_tangential, 0.0, 1.0)
            norm_sagittal = be.clip(norm_sagittal, 0.0, 1.0)

            mtf_results.append([norm_tangential, norm_sagittal])

        return mtf_results

    def _plot_field_mtf(self, ax, field_index, mtf_field_data, color):
        """Plots the MTF data (tangential and sagittal) for a single field.

        Args:
            ax (matplotlib.axes.Axes): The matplotlib axes object.
            field_index (int): The index of the current field in
                self.resolved_fields.
            mtf_field_data (list): A list containing normalized tangential and
                sagittal MTF data (be.ndarray) for the field.
            color (str): The color to use for plotting this field.
        """
        current_field_label_info = self.resolved_fields[field_index]

        num_mtf_points = mtf_field_data[0].shape[0]
        freq_tang = self.freq_tang[field_index][:num_mtf_points]
        freq_sag = self.freq_sag[field_index][:num_mtf_points]

        ax.plot(
            be.to_numpy(freq_tang),
            be.to_numpy(mtf_field_data[0]),
            label=(
                f"Hx: {current_field_label_info[0]:.1f}, "
                f"Hy: {current_field_label_info[1]:.1f}, Tangential"
            ),
            color=color,
            linestyle="-",
        )
        ax.plot(
            be.to_numpy(freq_sag),
            be.to_numpy(mtf_field_data[1]),
            label=(
                f"Hx: {current_field_label_info[0]:.1f}, "
                f"Hy: {current_field_label_info[1]:.1f}, Sagittal"
            ),
            color=color,
            linestyle="--",
        )

    def _get_mtf_units_tang(self, k):
        """Tangential frequency step (cycles/mm).

        The Huygens PSF is sampled on the image surface at ``pixel_pitch``,
        so the discrete Fourier transform of the PSF is already in
        image-plane frequencies, with step ``1 / (image_size * pixel_pitch)``
        along both axes. Unlike ``FFTMTF``, which maps pupil lags to image
        frequencies, no chief-ray-frame correction applies.

        Args:
            k (int): Field index.

        Returns:
            float: Tangential frequency step in cycles/mm.

        Raises:
            ValueError: If the PSF pixel pitch is zero or None.
        """
        return self._get_mtf_units_sag(k)

    def _get_mtf_units_sag(self, k):
        """Sagittal frequency step (cycles/mm).

        The step of the discrete Fourier transform of the image-plane PSF,
        ``1 / (image_size * pixel_pitch)``, as for the tangential axis.

        Args:
            k (int): Field index.

        Returns:
            float: Sagittal frequency step in cycles/mm.

        Raises:
            ValueError: If the PSF pixel pitch is zero or None.
        """
        pixel_pitch_mm = self.psf_instances[k].pixel_pitch
        if pixel_pitch_mm is None or pixel_pitch_mm == 0:
            raise ValueError("Pixel pitch from HuygensPSF is invalid.")

        return 1.0 / (self.image_size * pixel_pitch_mm)


class VectorialHuygensMTF(ScalarHuygensMTF):
    """Vectorial Huygens Modulation Transfer Function class.

    This class calculates the MTF of an optical system using the vectorial
    Huygens-Fresnel method. It accounts for the full 3D electric field at the
    exit pupil and is intended for use with polarized optical systems. Use the
    ``HuygensMTF`` factory to automatically select between scalar and vectorial
    implementations based on the optic's polarization state.

    Inherits all constructor arguments and attributes from ``ScalarHuygensMTF``.
    """

    def _calculate_psf(self):
        """Calculates and stores the PSF using the vectorial Huygens method.

        This method uses the resolved field points and wavelength from BaseMTF,
        and explicitly uses the vectorial Huygens PSF implementation to account
        for polarization effects.
        """
        from optiland.psf.vectorial_huygens import VectorialHuygensPSF

        self.psf_data = []
        self.psf_instances = []

        # Pre-calculate normalization once (on-axis, same wavelengths)
        # This avoiding redundant PSF peak calculations for every field.
        norm_psf = VectorialHuygensPSF(
            optic=self.optic,
            field=(0, 0),
            wavelength=self._psf_wavelength(),
            num_rays=self.num_rays,
            image_size=self.image_size,
        )
        normalization = norm_psf.normalization

        for field_coord in self.resolved_fields:
            psf_calculator = VectorialHuygensPSF(
                optic=self.optic,
                field=field_coord,
                wavelength=self._psf_wavelength(),
                num_rays=self.num_rays,
                image_size=self.image_size,
                oversample=4.0,
                normalization=normalization,
            )
            self.psf_data.append(psf_calculator.psf)
            self.psf_instances.append(psf_calculator)


class HuygensMTF:
    """Factory class for generating either a Vectorial or Scalar Huygens MTF.

    This class inspects the optical system's polarization state to determine
    which Huygens MTF implementation to instantiate. If polarization is
    enabled, it returns a ``VectorialHuygensMTF``. Otherwise, it returns a
    ``ScalarHuygensMTF``.

    Args:
        optic (Optic): The optical system object.
        fields (str or list, optional): The field coordinates for which to
            calculate the MTF. Defaults to 'all'.
        wavelength (str, float or list, optional): 'primary', a value in µm,
            'all' or a list of values. Defaults to 'primary'.
        num_rays (int, optional): The number of rays to use for the PSF
            calculation. Defaults to 128.
        image_size (int, optional): The size of the image grid for PSF
            calculation and subsequent MTF. Defaults to 128.
        max_freq (str or float, optional): The maximum frequency for the MTF
            calculation in cycles/mm. Defaults to 'cutoff'.
    """

    def __new__(
        cls,
        optic,
        fields: str | list = "all",
        wavelength: str | float | list[float] = "primary",
        num_rays=128,
        image_size=128,
        max_freq="cutoff",
    ):
        if optic.polarization_state is not None:
            return VectorialHuygensMTF(
                optic=optic,
                fields=fields,
                wavelength=wavelength,
                num_rays=num_rays,
                image_size=image_size,
                max_freq=max_freq,
            )
        else:
            return ScalarHuygensMTF(
                optic=optic,
                fields=fields,
                wavelength=wavelength,
                num_rays=num_rays,
                image_size=image_size,
                max_freq=max_freq,
            )
