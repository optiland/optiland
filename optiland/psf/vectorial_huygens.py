"""Vectorial Huygens-Fresnel Point Spread Function (PSF) Module

This module provides the ``VectorialHuygensPSF`` class, which extends
``ScalarHuygensPSF`` to perform a full vectorial diffraction calculation using
the Huygens-Fresnel principle.  The PSF is computed by summing the intensity
contributions from all three Cartesian components (Ex, Ey, Ez) of the electric
field at the exit pupil, for each incoherent polarization state.  The result
is normalized so that an equivalent diffraction-limited system has a peak
intensity of 100.

Kramer Harrison, 2026
"""

from __future__ import annotations

import optiland.backend as be
from optiland.psf.huygens_fresnel import ScalarHuygensPSF, image_vertex_grid
from optiland.psf.huygens_fresnel_strategies import _forward_inputs, _require_sphere
from optiland.wavefront import Wavefront


class VectorialHuygensPSF(ScalarHuygensPSF):
    """Vectorial Huygens PSF using the full electric-field formulation.

    This class computes the PSF by integrating the three Cartesian components
    of the exit-pupil electric field (Ex, Ey, Ez) over all incoherent
    polarization states.  The total intensity at each image point is the
    incoherent sum of the squared-magnitude contributions from each component.

    The class inherits all geometry, coordinate, and visualisation logic from
    ``ScalarHuygensPSF`` and only overrides ``_huygens_intensity`` and
    ``_ideal_peak``.

    Args:
        optic (Optic): The optical system object.
        field (tuple): The field point (Hx, Hy) in normalised coordinates.
        wavelength (str | float | list[float]): ``'all'``, ``'primary'``, a
            wavelength in micrometers or a list of them.
        num_rays (int, optional): Pupil sampling grid size. Defaults to 128.
        image_size (int, optional): Image grid size. Defaults to 128.
        strategy (str): Wavefront reference strategy. Defaults to
            ``"chief_ray"``.
        remove_tilt (bool): Remove tilt from OPD. Defaults to
            ``False``.
        oversample (float, optional): Oversampling ratio for MTF use.
            Defaults to ``None``.
        pixel_pitch (float, optional): Pixel pitch in mm. Defaults to
            ``None``.
        **kwargs: Additional keyword arguments forwarded to ``BasePSF``.
    """

    def _huygens_intensity(self, wavelength_um, image):
        """Vectorial squared Huygens-Fresnel sum of one wavelength.

        For each incoherent polarization state and each Cartesian component of
        the exit-pupil electric field, the Huygens-Fresnel diffraction integral
        is evaluated on the image grid.  The resulting per-component intensities
        are summed incoherently.

        Args:
            wavelength_um (float): The wavelength in micrometers.
            image (tuple): The global coordinates of the image points in mm.

        Returns:
            be.ndarray: The unnormalised 2D intensity (shape: ``image_size`` ×
            ``image_size``).

        Raises:
            ValueError: If ``E_exits`` is not populated in the wavefront data.
        """
        Hx, Hy = self.fields[0].coord
        wavelength_mm = self._medium_wavelength_mm(wavelength_um)
        data = self.get_data((Hx, Hy), wavelength_um)

        if data.E_exits is None:
            raise ValueError(
                "E_exits must be populated in WavefrontData for "
                "VectorialHuygensPSF. Ensure you are using PolarizedRays."
            )

        pupil_x, pupil_y, pupil_z = data.pupil_x, data.pupil_y, data.pupil_z
        # waves to mm in the image medium, so the pupil phase stays 2*pi*opd
        pupil_opd = data.opd * wavelength_mm
        Rp = data.radius
        is_valid = data.intensity > 0

        psf = None
        for E_exit in data.E_exits:
            for i in range(3):
                amplitude = be.where(
                    is_valid, E_exit[..., i], be.zeros_like(E_exit[..., i])
                )
                amplitude, opd = _forward_inputs(data, amplitude, pupil_opd)
                component_psf = self._summation_strategy.compute(
                    *image,
                    pupil_x,
                    pupil_y,
                    pupil_z,
                    amplitude,
                    opd,
                    wavelength_mm,
                    Rp,
                    data.reference_center,
                )
                psf = component_psf if psf is None else psf + component_psf

        return psf

    def _ideal_peak(self, wavelength_um):
        """Compute the ideal vectorial peak of one wavelength.

        The normalization equals the ideal (zero-OPD) vectorial PSF value at
        the on-axis image centre, computed by running the Huygens-Fresnel
        integral with the actual exit-pupil electric-field amplitudes but with
        all optical path differences set to zero.  Summing across all three
        Cartesian components and all incoherent polarization states gives the
        diffraction-limited peak, which maps to a Strehl ratio of 1.0 (100%).

        Args:
            wavelength_um (float): The wavelength in micrometers.

        Returns:
            float | be.ndarray: The scalar normalization value.

        Raises:
            ValueError: If ``E_exits`` is not populated for the reference field.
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

        if data.E_exits is None:
            raise ValueError(
                "E_exits must be populated for VectorialHuygensPSF "
                "normalization. Ensure you are using PolarizedRays."
            )

        pupil_opd_ideal = be.zeros_like(data.opd)
        # Same corrected image reference point as the scalar Huygens PSF:
        # the shared helper keeps the two normalization paths identical and
        # gradient-safe.
        image_x, image_y, image_z = image_vertex_grid(self.optic)

        is_valid = data.intensity > 0
        norm = 0.0
        for E_exit in data.E_exits:
            for i in range(3):
                amplitude = be.where(
                    is_valid, E_exit[..., i], be.zeros_like(E_exit[..., i])
                )
                amplitude, opd = _forward_inputs(data, amplitude, pupil_opd_ideal)
                component_norm = self._summation_strategy.compute(
                    image_x,
                    image_y,
                    image_z,
                    data.pupil_x,
                    data.pupil_y,
                    data.pupil_z,
                    amplitude,
                    opd,
                    self._medium_wavelength_mm(wavelength_um),
                    data.radius,
                    data.reference_center,
                )
                norm = norm + component_norm[0, 0]

        return norm
