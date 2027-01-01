"""Huygens-Fresnel Point Spread Function (PSF) Module

This module provides functionality for simulating and analyzing the Point
Spread Function (PSF) of optical systems using the Huygens-Fresnel principle.
It includes capabilities for generating PSF for a given optical system.
Visualization and Strehl ratio calculation are primarily handled by the base
class. The PSF is normalized against the peak of an ideal diffraction-limited
system calculated using the same Huygens-Fresnel principle.

The module exposes:

- ``ScalarHuygensPSF``: scalar (intensity-only) Huygens PSF.
- ``HuygensPSF``: factory that automatically dispatches to
  ``VectorialHuygensPSF`` when a polarization state is set on the optic,
  and to ``ScalarHuygensPSF`` otherwise.

Kramer Harrison, 2025
"""

from __future__ import annotations

import math

import optiland.backend as be
from optiland.coordinate_system import transform
from optiland.psf._polychromatic import PSFSpectrum
from optiland.psf.base import BasePSF
from optiland.psf.huygens_fresnel_strategies import (
    NumbaSummation,
    TorchSummation,
    _at_sphere_center,
    _forward_inputs,
    _require_sphere,
)
from optiland.wavefront import Wavefront


def image_vertex_grid(optic) -> tuple:
    """(1, 1) image-point grids at the image surface's 3-D global vertex.

    The point is the full three-dimensional vertex of the image surface in
    the global frame -- not ``(0, 0, global_z)``, which is only equivalent
    while the image vertex sits on the global z axis. The Huygens
    normalization starts from it and moves to the center of the reference
    sphere, see ``_at_sphere_center``.

    Built by broadcasting the vertex coordinates onto a zero grid instead
    of ``be.full(...)``: the torch backend's ``full`` extracts a Python
    scalar from a tensor fill value, which would silently detach trainable
    image-vertex coordinates from the autograd graph. Broadcasting keeps
    the graph intact on every backend.

    Args:
        optic: The optical system whose image-surface vertex anchors the
            normalization.

    Returns:
        tuple: ``(image_x, image_y, image_z)`` arrays of shape ``(1, 1)``.
    """
    vx, vy, vz = optic.surfaces[-1].geometry.cs.position_in_gcs
    zero = be.zeros((1, 1))
    return zero + vx, zero + vy, zero + vz


class ScalarHuygensPSF(BasePSF):
    """Huygens PSF class using Huygens-Fresnel principle (scalar formulation).

    Computes PSF by integrating contributions from point sources across the
    exit pupil. The PSF is normalized such that the peak intensity of an
    equivalent diffraction-limited system (same pupil amplitude, zero phase error)
    would be 100.0. This makes the Strehl ratio (peak of actual PSF / 100.0,
    or value at PSF center / 100.0) meaningful.

    Inherits from `BasePSF` for common initialization (Wavefront setup) and
    visualization methods.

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
        image_size (int, optional): The size of the image grid for PSF
            calculation. Defaults to 128.
        strategy (str): The calculation strategy to use. Supported options are
            "chief_ray", "centroid_sphere", and "best_fit_sphere".
            Defaults to "chief_ray".
        remove_tilt (bool): If True, removes tilt from the OPD data. The
            piston stays. Defaults to False.
        oversample (float, optional): The oversampling ratio with respect to the
            optical cutoff. Impacts the extent of the image and is generally
            only used for MTF calculation. Defaults to None.
        pixel_pitch (float, optional): The pixel pitch of the image plane in mm.
            If provided, this will override the automatic extent calculation.
            Defaults to None.
        **kwargs: Additional keyword arguments passed to the strategy.

    The image grid is centred on the chief-ray intercept: sample
    ``image_size // 2`` (along each axis) is on the chief ray and samples are
    spaced by exactly ``pixel_pitch``, the convention of the FFT-based PSF. With
    several wavelengths it is the chief ray of the reference wavelength, and the
    automatic extent covers all of them.

    Attributes:
        normalization (float): The squared Huygens sum that maps to 100. With
            several wavelengths, both this value and the sum it divides are means
            over the wavelengths with the same irradiance weights.
    """

    def __init__(
        self,
        optic,
        field,
        wavelength: str | float | list[float],
        num_rays=128,
        image_size=128,
        strategy="chief_ray",
        remove_tilt=False,
        oversample: float = None,
        pixel_pitch: float = None,
        normalization: float = None,
        **kwargs,
    ):
        """Configure image sampling and compute the scalar Huygens PSF.

        Chooses a Numba or Torch pupil-to-image summation strategy from the
        active backend, then evaluates the PSF on the configured image grid.

        Args:
            optic (Optic): The optical system.
            field (tuple): Field point (e.g. ``(Hx, Hy)``) at which to compute
                the PSF.
            wavelength (str | float | list[float]): ``'all'``, ``'primary'``,
                a wavelength in micrometers or a list of them.
            num_rays (int, optional): Pupil samples along one dimension.
                Defaults to 128.
            image_size (int, optional): Side length of the square image grid
                in pixels. Defaults to 128.
            strategy (str): Wavefront reference strategy. Defaults to
                ``"chief_ray"``.
            remove_tilt (bool): If True, remove tilt from the OPD. The
                piston stays. Defaults to False.
            oversample (float, optional): Oversampling relative to the optical
                cutoff; mainly used for MTF. Defaults to None.
            pixel_pitch (float, optional): Image-plane pixel pitch in mm. When
                set, overrides automatic extent calculation. Defaults to None.
            normalization (float, optional): The squared Huygens sum that maps
                to 100, such as ``normalization`` of another PSF with the same
                wavelengths. Defaults to None, the on-axis ideal peak.
            **kwargs: Extra keyword arguments forwarded to the strategy.
        """
        super().__init__(
            optic=optic,
            field=field,
            wavelength=wavelength,
            num_rays=num_rays,
            strategy=strategy,
            remove_tilt=remove_tilt,
            **kwargs,
        )

        self.cx = None  # center of the image plane
        self.cy = None
        self.pixel_pitch = pixel_pitch  # pixel pitch of image plane in mm

        self.image_size = image_size
        self.oversample = oversample
        self.normalization = normalization

        self._summation_strategy = self._create_summation_strategy()
        radii = [
            _require_sphere(self.get_data(self.fields[0], wp)).radius
            for wp in self.wavelengths
        ]
        self._spectrum = PSFSpectrum(self, radii)
        self.psf = self._compute_psf()

    def _create_summation_strategy(self):
        """Factory method to create the appropriate summation strategy."""
        backend = be.get_backend()
        if backend == "numpy":
            return NumbaSummation()
        elif backend == "torch":
            try:
                return TorchSummation()
            except ImportError as e:
                raise ImportError(
                    "Torch backend selected, but PyTorch is not installed."
                ) from e
        else:
            raise ValueError(f"Unsupported backend for HuygensPSF: {backend}")

    def _determine_image_center(self):
        """Trace a ray bundle per wavelength and return its image intercepts.

        The intercepts, in the local frame of the image surface, measure the
        geometric spot used to size the automatic image extent. The grid
        centre itself is the chief-ray intercept, see
        ``_chief_ray_intercept``.

        Returns:
            tuple: ``(rx, ry)`` local image-surface coordinates (mm) of the
            transmitted rays, or ``([0.0], [0.0])`` if no ray is transmitted.
        """
        Hx, Hy = self.fields[0].coord
        spots = []
        for wp in self.wavelengths:
            rays = self.optic.trace(
                Hx, Hy, wavelength=wp.value, distribution="hexapolar", num_rays=6
            )
            # Use only rays with positive intensity (i > 0) to calculate the center
            valid = rays.i > 0
            if be.any(valid):
                x, y, z = rays.x[valid], rays.y[valid], rays.z[valid]
                surface = self.optic.image_surface
                spots.append(transform(x, y, z, surface, is_global=True))
        if not spots:
            # Handle case where no rays make it to the image plane
            return be.array([0.0]), be.array([0.0])

        rx, ry, _ = (be.concatenate(c) for c in zip(*spots, strict=True))
        return rx, ry

    def _chief_ray_intercept(self, rx, ry) -> tuple:
        """Return the chief-ray intercept on the image surface (local frame).

        The PSF grid is centred on the chief ray, the same reference as the
        FFT-based PSF. A chief ray that an aperture blocks, such as a central
        obscuration, still has a valid path and is used. If it fails to trace,
        the mean of the transmitted spot rays ``(rx, ry)`` is used instead.

        Args:
            rx: Local x coordinates (mm) of the transmitted spot rays.
            ry: Local y coordinates (mm) of the transmitted spot rays.

        Returns:
            tuple: ``(cx, cy)`` grid centre in the local image-surface frame,
            in mm.
        """
        Hx, Hy = self.fields[0].coord
        rays = self.optic.trace_generic(
            Hx=Hx, Hy=Hy, Px=0.0, Py=0.0, wavelength=self._spectrum.reference
        )
        x, y, z = (be.atleast_1d(c) for c in (rays.x, rays.y, rays.z))
        valid = be.isfinite(x[0]) and be.isfinite(y[0]) and be.isfinite(z[0])
        if not valid:
            return be.mean(rx), be.mean(ry)

        cx, cy, _ = transform(x, y, z, self.optic.image_surface, is_global=True)
        return be.atleast_1d(cx)[0], be.atleast_1d(cy)[0]

    def _get_image_extent(self) -> tuple[float, float, float, float]:
        """Calculate the extent of the image grid in mm.

        The grid has ``image_size`` samples per axis at exactly
        ``pixel_pitch``, with sample ``image_size // 2`` on the chief-ray
        intercept ``(cx, cy)``: sample ``i`` sits at
        ``cx + (i - image_size // 2) * pixel_pitch``. This is the FFT
        (``fftshift``) convention also assumed by
        ``BasePSF._cross_section_coordinates``, for even and odd sizes.

        The pixel pitch is the user-provided ``pixel_pitch`` if given.
        Otherwise it follows from the optical cutoff (oversample mode), or
        from the geometric/Airy half-extent (default mode), chosen so that
        the outermost samples on both sides of the chief ray lie at least
        that half-extent away from it.

        Returns:
            tuple: ``(xmin, xmax, ymin, ymax)`` pixel-edge extent of the grid
            in the local image-surface frame, in mm. Its width is exactly
            ``image_size * pixel_pitch``; for even sizes it is offset by half
            a pixel from the chief ray.
        """
        # Spot intercepts size the automatic extent; the grid is centred on
        # the chief ray.
        rx, ry = self._determine_image_center()
        self.cx, self.cy = self._chief_ray_intercept(rx, ry)

        # If pixel_pitch is provided, it is used as is. Otherwise, it is
        # calculated automatically.
        if self.pixel_pitch is None:
            if self.oversample is not None:
                self._extent_from_cutoff()  # sets self.pixel_pitch
            else:
                extent = self._extent_from_geometry(rx, ry)
                # Samples on the shorter side of the chief ray: (N - 1) // 2
                self.pixel_pitch = extent / max((self.image_size - 1) // 2, 1)

        # Pixel-edge extent of the grid, sample image_size // 2 on (cx, cy)
        half = self.image_size // 2
        xmin = self.cx - (half + 0.5) * self.pixel_pitch
        xmax = xmin + self.image_size * self.pixel_pitch
        ymin = self.cy - (half + 0.5) * self.pixel_pitch
        ymax = ymin + self.image_size * self.pixel_pitch

        return xmin, xmax, ymin, ymax

    def _extent_from_cutoff(self) -> float:
        """Compute half-extent based on cutoff frequency and oversampling ratio.

        This method determines the image plane extent by enforcing sampling
        criteria relative to the optical cutoff frequency. The cutoff frequency
        is defined by the system's effective F-number and the wavelength. With
        several wavelengths, the highest cutoff applies.
        The oversampling factor scales the cutoff to achieve finer-than-Nyquist
        sampling, ensuring that the PSF is adequately resolved on the image grid.
        """
        f_cutoff = 1.0 / min(
            self._get_working_FNO(wp.value) * wp.value * 1e-3 for wp in self.wavelengths
        )
        f_nyquist = self.oversample * f_cutoff
        self.pixel_pitch = 1.0 / (2 * f_nyquist)
        return 0.5 * self.image_size * self.pixel_pitch

    def _extent_from_geometry(self, rx, ry) -> float:
        """Compute half-extent based on geometric footprint and Airy disk.

        This method computes the extent of the image plane based on the geometric
        spot size, as well as a scaled ideal Airy disk at a given wavelength. The
        extent is defined as the maximum of the geometric extent and the ideal
        extent, ensuring that the PSF covers the area where the light is expected
        to be distributed. The geometric extent is the largest distance of the
        spot rays from the grid centre ``(cx, cy)`` (the chief-ray intercept). The
        ideal extent of each wavelength is measured around its own image point.
        """
        num_Airy_disks = 5.0  # how many Airy disk radii to include in half-extent
        extent_geometric = be.max(be.hypot(rx - self.cx, ry - self.cy))
        extent_ideal = max(
            num_Airy_disks
            * self._get_working_FNO(wp.value)  # effective F-number
            * 1.22
            * (wp.value * 1e-3)  # um --> mm
            + math.hypot(*(float(be.to_numpy(shift)) for shift in offset))
            for wp, offset in zip(self.wavelengths, self._spectrum.offsets, strict=True)
        )
        return max(extent_geometric, extent_ideal)

    def _get_image_coordinates(self):
        """Generate image coordinates for the PSF calculation.

        The samples are spaced by exactly ``pixel_pitch``, with sample
        ``image_size // 2`` on the chief-ray intercept (see
        ``_get_image_extent``). They are placed on the image surface in its
        local frame and transformed to the global frame, where the PSF is
        evaluated using the Huygens-Fresnel principle.

        Returns:
            tuple: ``(image_x, image_y, image_z)`` global coordinates (mm),
            each of shape ``(image_size, image_size)``.
        """
        self._get_image_extent()  # sets cx, cy and pixel_pitch
        half = self.image_size // 2
        offsets = (
            be.linspace(-half, self.image_size - 1 - half, self.image_size)
            * self.pixel_pitch
        )
        image_x, image_y = be.meshgrid(offsets + self.cx, offsets + self.cy)

        img_geometry = self.optic.image_surface.geometry
        image_z = img_geometry.sag(image_x, image_y)

        # transform image coordinates from local to global frame
        image_x, image_y, image_z = transform(
            image_x, image_y, image_z, self.optic.image_surface, is_global=False
        )

        image_x = be.reshape(image_x, (self.image_size, self.image_size))
        image_y = be.reshape(image_y, (self.image_size, self.image_size))
        image_z = be.reshape(image_z, (self.image_size, self.image_size))

        return image_x, image_y, image_z

    def _medium_wavelength_mm(self, wavelength_um):
        """Wavelength inside the image-space medium, in mm.

        The Huygens-Fresnel kernel propagates from the exit pupil to the image
        through the image-space medium, so its wavenumber is 2*pi*n / lambda_0.
        """
        n = be.abs(self.optic.image_surface.material_post.n(wavelength_um))
        return wavelength_um * 1e-3 / be.atleast_1d(n)[0]

    def _get_normalization(self):
        """Weighted mean over the wavelengths of the ideal on-axis peak."""
        peaks = [self._ideal_peak(wp.value) for wp in self.wavelengths]
        return self._spectrum.total(peaks)

    def _ideal_peak(self, wavelength_um):
        """Calculates the ideal peak of one wavelength for the normalization.

        This factor ensures that an ideal, diffraction-limited system (no
        aberrations, uniform unit amplitude transmission across the pupil)
        would have a peak PSF intensity corresponding to a Strehl ratio of 1.0
        (or 100% when scaled by `_compute_psf`).

        The normalization is based on the peak intensity of a PSF computed
        from an idealized pupil: one with uniform amplitude (1.0) and zero
        phase at the pupil samples that transmit light, and zero amplitude at
        blocked ones, such as those behind an obscuration.

        Args:
            wavelength_um (float): The wavelength in micrometers.

        Returns:
            float: The normalization factor.
        """
        if self.fields[0].coord == (0, 0):
            data = self.get_data((0, 0), wavelength_um)
        else:
            wf = Wavefront(
                self.optic,
                distribution="uniform",
                num_rays=self.num_rays,
                fields=[(0, 0)],
                wavelengths=[wavelength_um],
            )
            data = _require_sphere(wf.get_data((0, 0), wavelength_um))

        pupil_opd_ideal = be.zeros_like(data.opd)  # ideal case has no OPD
        image_x, image_y, image_z = _at_sphere_center(
            image_vertex_grid(self.optic), data
        )

        psf_max = self._summation_strategy.compute(
            image_x,
            image_y,
            image_z,
            data.pupil_x,
            data.pupil_y,
            data.pupil_z,
            be.ones_like(data.intensity) * (data.intensity > 0),
            pupil_opd_ideal,
            self._medium_wavelength_mm(wavelength_um),
            data.radius,
            data.reference_center,
        )

        return psf_max[0, 0]  # Normalize by the peak of the ideal PSF

    def _compute_psf(self):
        """Compute the PSF using the Huygens-Fresnel principle."""
        image = self._get_image_coordinates()
        sums = [self._huygens_intensity(wp.value, image) for wp in self.wavelengths]
        psf = self._spectrum.total(sums)

        # Normalize the PSF
        if self.normalization is None:
            self.normalization = self._get_normalization()
        return psf / self.normalization * 100.0

    def _huygens_intensity(self, wavelength_um, image):
        """Squared Huygens-Fresnel sum of one wavelength.

        Args:
            wavelength_um (float): The wavelength in micrometers.
            image (tuple): The global coordinates of the image points in mm.

        Returns:
            be.ndarray: The unnormalized 2D intensity.
        """
        data = self.get_data(self.fields[0], wavelength_um)
        wavelength_mm = self._medium_wavelength_mm(wavelength_um)
        return self._summation_strategy.compute(
            *image,
            data.pupil_x,
            data.pupil_y,
            data.pupil_z,
            # waves to mm in the image medium, so the pupil phase stays 2*pi*opd
            *_forward_inputs(data, be.sqrt(data.intensity), data.opd * wavelength_mm),
            wavelength_mm,
            data.radius,
            data.reference_center,
        )

    def _get_psf_units(self, image):
        """Calculates the physical extent (units) of the PSF image for plotting.

        This method is called by `BasePSF.view()` to determine axis labels.
        It computes the total spatial width and height (in micrometers) of the
        provided PSF image data.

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
        num_x, num_y = image.shape
        dx = self.pixel_pitch
        x = be.to_numpy(num_x * dx) * 1e3  # mm --> um
        y = be.to_numpy(num_y * dx) * 1e3  # mm --> um
        return x, y


class HuygensPSF:
    """Factory class for generating either a Vectorial or Scalar Huygens PSF.

    This class inspects the optical system's polarization state to determine
    which Huygens PSF implementation to instantiate. If polarization is enabled,
    it returns a ``VectorialHuygensPSF``. Otherwise, it returns a
    ``ScalarHuygensPSF``.

    Args:
        optic (Optic): The optical system object.
        field (tuple): The field point.
        wavelength (str | float | list[float]): 'all', 'primary', a wavelength
            in micrometers or a list of them.
        num_rays (int, optional): The number of rays to trace. Defaults to 128.
        image_size (int, optional): The size of the image grid. Defaults to 128.
        strategy (str): The wavefront calculation strategy. Defaults to
            "chief_ray".
        remove_tilt (bool): If True, removes tilt from OPD. Defaults to False.
        oversample (float, optional): Oversampling ratio for MTF use.
            Defaults to None.
        pixel_pitch (float, optional): Pixel pitch in mm. Defaults to None.
        **kwargs: Additional keyword arguments.
    """

    def __new__(
        cls,
        optic,
        field,
        wavelength: str | float | list[float],
        num_rays=128,
        image_size=128,
        strategy="chief_ray",
        remove_tilt=False,
        oversample: float = None,
        pixel_pitch: float = None,
        normalization: float = None,
        **kwargs,
    ):
        """Return a vectorial or scalar Huygens PSF for the optic's polarization.

        Args:
            optic (Optic): The optical system.
            field (tuple): Field point at which to compute the PSF.
            wavelength (str | float | list[float]): ``'all'``, ``'primary'``,
                a wavelength in micrometers or a list of them.
            num_rays (int, optional): Pupil samples along one dimension.
                Defaults to 128.
            image_size (int, optional): Image grid side length in pixels.
                Defaults to 128.
            strategy (str): Wavefront calculation strategy. Defaults to
                ``"chief_ray"``.
            remove_tilt (bool): If True, remove tilt from OPD. Defaults to
                False.
            oversample (float, optional): Oversampling ratio for MTF use.
                Defaults to None.
            pixel_pitch (float, optional): Pixel pitch in mm. Defaults to None.
            normalization (float, optional): See ``ScalarHuygensPSF``.
                Defaults to None.
            **kwargs: Extra keyword arguments forwarded to the concrete PSF.

        Returns:
            VectorialHuygensPSF | ScalarHuygensPSF: ``VectorialHuygensPSF``
            when the optic has a polarization state; otherwise
            ``ScalarHuygensPSF``.
        """
        if optic.polarization_state is not None:
            from optiland.psf.vectorial_huygens import VectorialHuygensPSF

            return VectorialHuygensPSF(
                optic=optic,
                field=field,
                wavelength=wavelength,
                num_rays=num_rays,
                image_size=image_size,
                strategy=strategy,
                remove_tilt=remove_tilt,
                oversample=oversample,
                pixel_pitch=pixel_pitch,
                normalization=normalization,
                **kwargs,
            )
        else:
            return ScalarHuygensPSF(
                optic=optic,
                field=field,
                wavelength=wavelength,
                num_rays=num_rays,
                image_size=image_size,
                strategy=strategy,
                remove_tilt=remove_tilt,
                oversample=oversample,
                pixel_pitch=pixel_pitch,
                normalization=normalization,
                **kwargs,
            )
