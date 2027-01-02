"""Backend-specific strategies for Huygens-Fresnel summation.

This module provides different strategies for computing the Huygens-Fresnel
diffraction integral, optimized for different computation backends (NumPy with
Numba, and PyTorch). This allows the main `HuygensPSF` class to remain
backend-agnostic, delegating the computationally intensive summation to the
appropriate strategy.

Each strategy is encapsulated in a class that inherits from the abstract base
class `HuygensFresnelSummation`, ensuring a consistent interface.

Kramer Harrison, 2025
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from numba import njit, prange

import optiland.backend as be
from optiland.backend._torch import loaded_torch
from optiland.wavefront.wavefront_data import (
    WavefrontData,
    _BeyondImageWavefrontData,
    _TelecentricWavefrontData,
)


def _require_sphere(data: WavefrontData) -> WavefrontData:
    """Return the data if its reference is a sphere, where the sum starts."""
    if data.reference_center is None:
        raise ValueError(
            "The Huygens PSF needs a wavefront on a reference sphere, but this "
            "one was measured against a plane: either afocal=True was given, or "
            "the exit pupil is too close to the image. Use FFTPSF with one "
            "wavelength instead."
        )
    return data


def _forward_inputs(data: WavefrontData, amplitude, opd) -> tuple:
    """Return the pupil amplitude and OPD for a sum that runs toward the image.

    Light reaches samples beyond the image only after it, so their sum has the
    kernel ``exp(-ikR)``. Its complex conjugate has the usual ``exp(+ikR)`` and
    the same intensity.
    """
    if isinstance(data, _BeyondImageWavefrontData):
        # The factor makes PyTorch compute the conjugate now, not only mark it.
        return 1.0 * be.conj(amplitude), -opd
    return amplitude, opd


def _summation_radius(data: WavefrontData) -> float:
    """Return the ``1 / R`` scale removed by ``PSFSpectrum`` for a Huygens sum.

    A finite reference sphere divides each pupil contribution by ``R``. The
    far-field sum for an exit pupil at infinity omits that factor, so its
    scale is ``1.0``.
    """
    if isinstance(data, _TelecentricWavefrontData):
        return 1.0
    return data.radius


def _sum_wavefront(
    strategy: HuygensFresnelSummation,
    image: tuple,
    data: WavefrontData,
    pupil_field: tuple,
    wavelength_mm,
):
    """Evaluate the Huygens sum that fits the reference of ``data``.

    An exit pupil at infinity has a reference sphere of infinite radius, where
    the sum becomes a sum of plane waves along the ray directions.
    """
    if isinstance(data, _TelecentricWavefrontData):
        return strategy.compute_plane_wave(
            image,
            (data.pupil_L, data.pupil_M, data.pupil_N),
            pupil_field,
            wavelength_mm,
            data.reference_center,
        )
    amplitude, opd = _forward_inputs(data, *pupil_field)
    return strategy.compute(
        *image,
        data.pupil_x,
        data.pupil_y,
        data.pupil_z,
        amplitude,
        opd,
        wavelength_mm,
        data.radius,
        data.reference_center,
    )


def _at_sphere_center(vertex: tuple, data: WavefrontData) -> tuple:
    """Shift the image surface vertex to the center of the reference sphere.

    A wave without OPD converges to that center. A tilted or decentered element
    moves it away from the vertex.

    Args:
        vertex: ``(x, y, z)`` global coordinates (mm) of shape ``(1, 1)``.
        data: The wavefront data whose reference sphere is used.

    Returns:
        tuple: The center of the sphere, in the form of ``vertex``.
    """
    # The reported center is a plain float. Shifting the vertex to it keeps the
    # gradient with respect to the image surface position.
    return tuple(
        v + (c - float(be.to_numpy(v)[0, 0]))
        for v, c in zip(vertex, data.reference_center, strict=True)
    )


class HuygensFresnelSummation(ABC):
    """Abstract base class for Huygens-Fresnel summation strategies."""

    @abstractmethod
    def compute(
        self,
        image_x,
        image_y,
        image_z,
        pupil_x,
        pupil_y,
        pupil_z,
        pupil_amp,
        pupil_opd,
        wavelength,
        Rp,
        reference_center,
    ):
        """
        Compute the point spread function using a specific backend strategy.

        Args:
            image_x, image_y, image_z: 2D arrays of image surface coords.
            pupil_x, pupil_y, pupil_z: 1D arrays of pupil plane coords.
            pupil_amp: 1D array of pupil plane amplitudes.
            pupil_opd: 1D array of optical path difference in mm.
            wavelength: Wavelength of the light in mm.
            Rp: Radius of the exit pupil reference sphere in mm.
            reference_center: Global coordinates of the reference sphere center.

        Returns:
            2D array of the point spread function.
        """
        pass  # pragma: no cover

    def compute_plane_wave(
        self, image, directions, pupil_field, wavelength, reference_center
    ):
        """Compute the point spread function for an exit pupil at infinity.

        The reference sphere has infinite radius, so each pupil sample adds a
        plane wave along its ray direction, with phase measured from the
        reference center and no ``1 / R`` factor.

        Args:
            image: ``(x, y, z)`` 2D arrays of image surface coords.
            directions: ``(L, M, N)`` 1D arrays of unit ray direction cosines.
            pupil_field: ``(amplitude, opd)`` 1D arrays of the pupil amplitudes
                and the optical path difference in mm.
            wavelength: Wavelength of the light in mm.
            reference_center: Global coordinates of the reference sphere center.

        Returns:
            2D array of the point spread function.

        Raises:
            NotImplementedError: If the strategy has no plane-wave sum.
        """
        raise NotImplementedError(
            f"{type(self).__name__} cannot sum a wavefront whose exit pupil is "
            "at infinity."
        )


class NumbaSummation(HuygensFresnelSummation):
    """Huygens-Fresnel summation using Numba for NumPy arrays."""

    def compute(
        self,
        image_x,
        image_y,
        image_z,
        pupil_x,
        pupil_y,
        pupil_z,
        pupil_amp,
        pupil_opd,
        wavelength,
        Rp,
        reference_center,
    ):
        """
        Compute the PSF using the Numba-jitted Huygens-Fresnel summation.
        """
        return self._huygens_fresnel_summation(
            be.to_numpy(image_x),
            be.to_numpy(image_y),
            be.to_numpy(image_z),
            be.to_numpy(pupil_x),
            be.to_numpy(pupil_y),
            be.to_numpy(pupil_z),
            be.to_numpy(pupil_amp),
            be.to_numpy(pupil_opd),
            wavelength,
            Rp,
            reference_center,
        )

    @staticmethod
    @njit(parallel=True, fastmath=True, cache=True)
    def _huygens_fresnel_summation(
        image_x,
        image_y,
        image_z,
        pupil_x,
        pupil_y,
        pupil_z,
        pupil_amp,
        pupil_opd,
        wavelength,
        Rp,
        reference_center,
    ):  # pragma: no cover
        """
        Compute the point spread function using the Huygens–Fresnel diffraction integral

        Args:
            image_x, image_y, image_z (np.ndarray): 2D arrays of image surface coords.
            pupil_x, pupil_y, pupil_z (np.ndarray): 1D arrays of pupil plane coords.
            pupil_amp (np.ndarray): 1D array of pupil plane amplitudes.
            pupil_opd (np.ndarray): 1D array of optical path difference in mm.
            wavelength (float): Wavelength of the light in mm.
            Rp (float): Radius of the exit pupil reference sphere in mm.
            reference_center (tuple[float, float, float]): Global coordinates of the
                reference sphere center.

        Returns:
            np.ndarray: 2D array of the point spread function.
        """
        k = 2.0 * np.pi / wavelength  # wavenumber
        xc, yc, zc = reference_center
        Nx, Ny = image_x.shape
        field = np.zeros((Nx, Ny), dtype=np.complex128)

        # Loop over all image points
        for ix in prange(Nx):
            for iy in range(Ny):
                x = image_x[ix, iy]
                y = image_y[ix, iy]
                z = image_z[ix, iy]
                sum_val = 0.0 + 0.0j  # initialize field sum for image point (x, y)

                # Loop over all pupil points
                for j in range(pupil_x.shape[0]):
                    u = pupil_x[j]
                    v = pupil_y[j]
                    w = pupil_z[j]

                    # Compute distance R from the pupil point to the image point
                    dx = x - u
                    dy = y - v
                    dz = z - w
                    R = np.sqrt(dx * dx + dy * dy + dz * dz)

                    # Spherical propagation kernel
                    wave = np.exp(1j * k * R) / R

                    # The reference sphere is centered at the image reference point,
                    # not at the global coordinate origin. Its inward unit normal
                    # points from the pupil sample toward that center.
                    nux = (xc - u) / Rp
                    nuy = (yc - v) / Rp
                    nuz = (zc - w) / Rp

                    # Compute the cosine of the angle between (P - Q) and pupil normal.
                    # P is the image point, Q is the pupil point
                    dot = dx * nux + dy * nuy + dz * nuz
                    cos_theta = dot / R
                    Q_obliq = 0.5 * (1.0 + cos_theta)  # obliquity factor

                    # Pupil function
                    pupil_phase = np.exp(-1j * k * pupil_opd[j])

                    # Add contribution to the field sum
                    sum_val += pupil_amp[j] * pupil_phase * wave * Q_obliq

                field[ix, iy] = sum_val

        # Compute psf as the squared magnitude of the field
        psf = np.abs(field) ** 2
        return psf

    def compute_plane_wave(
        self, image, directions, pupil_field, wavelength, reference_center
    ):
        """Compute the PSF for an exit pupil at infinity with Numba."""
        return self._plane_wave_summation(
            tuple(be.to_numpy(c) for c in image),
            tuple(be.to_numpy(c) for c in directions),
            tuple(be.to_numpy(c) for c in pupil_field),
            wavelength,
            reference_center,
        )

    @staticmethod
    @njit(parallel=True, fastmath=True, cache=True)
    def _plane_wave_summation(
        image, directions, pupil_field, wavelength, reference_center
    ):  # pragma: no cover
        """Sum plane waves along the pupil ray directions at each image point."""
        image_x, image_y, image_z = image
        pupil_L, pupil_M, pupil_N = directions
        pupil_amp, pupil_opd = pupil_field
        k = 2.0 * np.pi / wavelength
        xc, yc, zc = reference_center
        Nx, Ny = image_x.shape
        field = np.zeros((Nx, Ny), dtype=np.complex128)

        for ix in prange(Nx):
            for iy in range(Ny):
                dx = image_x[ix, iy] - xc
                dy = image_y[ix, iy] - yc
                dz = image_z[ix, iy] - zc
                sum_val = 0.0 + 0.0j

                for j in range(pupil_L.shape[0]):
                    phase = k * (
                        dx * pupil_L[j]
                        + dy * pupil_M[j]
                        + dz * pupil_N[j]
                        - pupil_opd[j]
                    )
                    sum_val += pupil_amp[j] * np.exp(1j * phase)

                field[ix, iy] = sum_val

        return np.abs(field) ** 2


class TorchSummation(HuygensFresnelSummation):
    """Huygens-Fresnel summation using PyTorch for tensor operations."""

    def __init__(self, batch_size=1024):
        """Prepare batched Torch summation on the active backend device.

        Args:
            batch_size (int, optional): Number of image points processed per
                Torch batch. Defaults to 1024.

        Raises:
            ImportError: If the PyTorch backend is not available.
        """
        if loaded_torch() is None:
            raise ImportError("PyTorch backend is not available.")
        self.batch_size = batch_size
        self.device = be.get_device()

    def compute(
        self,
        image_x,
        image_y,
        image_z,
        pupil_x,
        pupil_y,
        pupil_z,
        pupil_amp,
        pupil_opd,
        wavelength,
        Rp,
        reference_center,
    ):
        """
        Compute the PSF using the PyTorch Huygens-Fresnel summation.
        """
        torch = loaded_torch()
        # Convert inputs to torch tensors and move to the correct device
        image_x = be.to_tensor(image_x, device=self.device)
        image_y = be.to_tensor(image_y, device=self.device)
        image_z = be.to_tensor(image_z, device=self.device)
        pupil_x = be.to_tensor(pupil_x, device=self.device)
        pupil_y = be.to_tensor(pupil_y, device=self.device)
        pupil_z = be.to_tensor(pupil_z, device=self.device)
        pupil_amp = self._amplitude_tensor(pupil_amp)
        pupil_opd = be.to_tensor(pupil_opd, device=self.device)

        k = 2.0 * torch.pi / wavelength
        xc, yc, zc = reference_center

        # Reshape pupil data for vectorized operations
        pupil_x = pupil_x.reshape(1, -1)
        pupil_y = pupil_y.reshape(1, -1)
        pupil_z = pupil_z.reshape(1, -1)
        pupil_amp = pupil_amp.reshape(1, -1)
        pupil_opd = pupil_opd.reshape(1, -1)

        # Flatten image coordinates for batching
        image_x_flat = image_x.flatten()
        image_y_flat = image_y.flatten()
        image_z_flat = image_z.flatten()

        num_image_points = len(image_x_flat)
        field_flat = torch.zeros(
            num_image_points, dtype=be.get_complex_precision(), device=self.device
        )

        for i in range(0, num_image_points, self.batch_size):
            batch_end = min(i + self.batch_size, num_image_points)

            # Select batch of image points
            x = image_x_flat[i:batch_end].reshape(-1, 1)
            y = image_y_flat[i:batch_end].reshape(-1, 1)
            z = image_z_flat[i:batch_end].reshape(-1, 1)

            # Vectorized distance calculation
            dx = x - pupil_x
            dy = y - pupil_y
            dz = z - pupil_z
            R = torch.sqrt(dx**2 + dy**2 + dz**2)

            # Spherical propagation kernel
            wave = torch.exp(1j * k * R) / R

            # Inward unit normal of the reference sphere in global coordinates.
            nux = (xc - pupil_x) / Rp
            nuy = (yc - pupil_y) / Rp
            nuz = (zc - pupil_z) / Rp

            # Obliquity factor
            dot = dx * nux + dy * nuy + dz * nuz
            cos_theta = dot / R
            Q_obliq = 0.5 * (1.0 + cos_theta)

            # Pupil function
            pupil_phase = torch.exp(-1j * k * pupil_opd)

            # Sum contributions for the batch
            sum_val = torch.sum(pupil_amp * pupil_phase * wave * Q_obliq, dim=1)
            field_flat[i:batch_end] = sum_val

        # Reshape field and compute PSF
        field = field_flat.reshape(image_x.shape)
        psf = torch.abs(field) ** 2

        return psf

    def compute_plane_wave(
        self, image, directions, pupil_field, wavelength, reference_center
    ):
        """Compute the PSF for an exit pupil at infinity with PyTorch."""
        torch = loaded_torch()
        dx_flat, dy_flat, dz_flat = (
            (be.to_tensor(c, device=self.device) - c0).flatten()
            for c, c0 in zip(image, reference_center, strict=True)
        )
        pupil_L, pupil_M, pupil_N = (
            be.to_tensor(c, device=self.device).reshape(1, -1) for c in directions
        )
        pupil_amp = self._amplitude_tensor(pupil_field[0]).reshape(1, -1)
        pupil_opd = be.to_tensor(pupil_field[1], device=self.device).reshape(1, -1)
        k = 2.0 * torch.pi / wavelength

        num_image_points = len(dx_flat)
        field_flat = torch.zeros(
            num_image_points, dtype=be.get_complex_precision(), device=self.device
        )
        for i in range(0, num_image_points, self.batch_size):
            batch = slice(i, min(i + self.batch_size, num_image_points))
            dx = dx_flat[batch].reshape(-1, 1)
            dy = dy_flat[batch].reshape(-1, 1)
            dz = dz_flat[batch].reshape(-1, 1)
            phase = k * (dx * pupil_L + dy * pupil_M + dz * pupil_N - pupil_opd)
            field_flat[batch] = torch.sum(pupil_amp * torch.exp(1j * phase), dim=1)

        return torch.abs(field_flat.reshape(tuple(image[0].shape))) ** 2

    def _amplitude_tensor(self, pupil_amp):
        """Move the pupil amplitudes to the device, complex if they are complex.

        The amplitudes are complex in the vectorial case.
        """
        pupil_amp_np = be.to_numpy(pupil_amp)
        if np.iscomplexobj(pupil_amp_np):
            return loaded_torch().tensor(
                pupil_amp_np, device=self.device, dtype=be.get_complex_precision()
            )
        return be.to_tensor(pupil_amp, device=self.device)
