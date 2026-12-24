"""Incoherent sum of monochromatic diffraction images over a spectrum.

Shared by the FFT, MMDFT and Huygens PSFs, so that the wavelength weights, the
common image origin and the energy scaling of each wavelength have one home.

Kramer Harrison, 2026
"""

from __future__ import annotations

from functools import cached_property
from typing import TYPE_CHECKING

import optiland.backend as be
from optiland.coordinate_system import transform
from optiland.psf._fft_sampling import image_field, pupil_direction_matrix
from optiland.utils import (
    WavelengthPoint,
    active_wavelengths,
    resolve_wavelength,
    resolve_wavelengths,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from optiland._types import BEArray
    from optiland.optic import Optic
    from optiland.wavefront import Wavefront


def resolve_spectrum(
    optic: Optic, wavelength: str | float | list[float]
) -> list[WavelengthPoint]:
    """Resolve the ``wavelength`` argument of a PSF or an MTF.

    Args:
        optic (Optic): The optical system.
        wavelength (str | float | list[float]): 'all' for the wavelengths and
            weights of the optic, 'primary', one value, or a list of values with
            equal weights. Values are in micrometers.

    Returns:
        list[WavelengthPoint]: The wavelengths with a positive weight.

    Raises:
        ValueError: If no wavelength has a positive weight.
    """
    if isinstance(wavelength, list | tuple):
        points = resolve_wavelengths(optic, list(wavelength))
    elif isinstance(wavelength, str) and wavelength != "primary":
        points = resolve_wavelengths(optic, wavelength)
    else:
        # The weight of a single requested wavelength has no effect, so a
        # primary wavelength of weight zero stays usable.
        return [WavelengthPoint(resolve_wavelength(optic, wavelength), 1.0)]
    points = active_wavelengths(points)
    if not points:
        raise ValueError("At least one wavelength needs a weight above zero.")
    return points


def reference_index(optic: Optic, values: Sequence[float]) -> int:
    """Return which wavelength has its image point at the origin.

    Args:
        optic (Optic): The optical system.
        values (Sequence[float]): The wavelengths in micrometers.

    Returns:
        int: The index of the primary wavelength of the optic if it is included,
        otherwise 0.
    """
    if len(values) > 1:
        primary = optic.primary_wavelength
        # The slack covers a primary wavelength converted from another unit.
        is_primary = [abs(v - primary) <= 1e-9 * primary for v in values]
        if any(is_primary):
            return is_primary.index(True)
    return 0


class PSFSpectrum:
    """The wavelengths of a PSF on a common image grid.

    Traced quantities are evaluated on first use, so a single wavelength costs
    nothing that its PSF does not need.

    Args:
        wavefront (Wavefront): The PSF, with one field. Its wavelengths carry the
            weights.
        radii (Sequence[float], optional): The reference-sphere radius of each
            wavelength, for squared Huygens sums, see `weights`. Defaults to None.

    Attributes:
        reference_index (int): The index of the wavelength whose image point is
            the origin, see `reference_index`.
    """

    def __init__(self, wavefront: Wavefront, radii: Sequence[float] | None = None):
        # The PSF owns this object, so keeping a reference to it would be a cycle:
        # its arrays would stay in memory until the garbage collector runs.
        self._optic = wavefront.optic
        self._field = wavefront.fields[0].coord
        self._points = wavefront.wavelengths
        self._values = [point.value for point in self._points]
        self._centers = [
            wavefront.get_data(self._field, value).reference_center
            for value in self._values
        ]
        self._radii = [1.0] * len(self._values) if radii is None else radii
        self.reference_index = reference_index(self._optic, self._values)

    @property
    def reference(self) -> float:
        """float: The wavelength whose image point is the origin, in um."""
        return self._values[self.reference_index]

    @cached_property
    def matrices(self) -> list[BEArray]:
        """list[BEArray]: The `pupil_direction_matrix` of each wavelength.

        Raises:
            ValueError: If the chief ray of a wavelength is not finite, or if a
                pupil axis has no usable edge pair.

        Warns:
            UserWarning: If there are several wavelengths and a pupil axis of one
                of them does not use an unclipped full-pupil pair. The PSF of one
                wavelength warns through its frequency steps.
        """
        warn = len(self._values) > 1
        return [
            pupil_direction_matrix(self._optic, self._field, value, warn=warn)
            for value in self._values
        ]

    @cached_property
    def weights(self) -> list[float | BEArray]:
        """list: The factor from squared field to irradiance, scaled to sum 1.

        The wavelength weight ``w`` is the spectral power that enters the pupil.
        The engines sum unit-amplitude pupil samples without a physical
        prefactor, so equal powers give different integrals of the squared field
        ``|G|^2``. By Parseval, ``integral(|G|^2 dA) = sum(|g|^2) / |det S|``,
        where ``g`` is the pupil field and ``S = 2 A / ((num_rays - 1) *
        wavelength)`` maps a pupil sample step to image-plane frequency, with
        ``A`` from `matrices`. ``|det S| * |G|^2`` is therefore the irradiance
        for the transmitted power ``sum(|g|^2)``. ``num_rays`` is common to all
        wavelengths, which leaves ``w * |det A| / wavelength^2``.

        A Huygens sum also contains ``exp(ikR) / R``, which divides the field by
        the radius of the reference sphere. ``radii`` restores it.
        """
        if len(self._values) == 1:
            return [1.0]
        weights = []
        for point, a, radius in zip(
            self._points, self.matrices, self._radii, strict=True
        ):
            determinant = be.abs(a[0, 0] * a[1, 1] - a[0, 1] * a[1, 0])
            weights.append(point.weight * determinant * (radius / point.value) ** 2)
        total = sum(weights)
        return [weight / total for weight in weights]

    @cached_property
    def offsets(self) -> list[tuple[float | BEArray, float | BEArray]]:
        """list[tuple]: The image point ``(x, y)`` of each wavelength in mm.

        Each monochromatic field is centred on its own reference sphere, so the
        lateral color is only in the positions of the sphere centres. The offsets
        are the differences of those centres from that of the reference
        wavelength on the image surface, along its local axes.
        """
        if len(self._values) == 1:
            return [(0.0, 0.0)]
        points = [
            self._image_point(value, center)
            for value, center in zip(self._values, self._centers, strict=True)
        ]
        x0, y0 = points[self.reference_index]
        return [(x - x0, y - y0) for x, y in points]

    def _image_point(
        self, wavelength: float, center: tuple[float, float, float] | None
    ) -> tuple[BEArray, BEArray]:
        """Return where the reference sphere of a wavelength is centred.

        A best-fit sphere is centred at the focus of its wavelength, in front of or
        behind the image surface. The centre is moved along the chief ray to the
        surface, as the light is.

        `WavefrontData` reports the centre as plain floats. The chief ray supplies
        its dependence on the system parameters for automatic differentiation. That
        is exact for the "chief_ray" strategy. For the others the gradient leaves out
        the change of the centre relative to the chief ray.

        Args:
            wavelength (float): The wavelength in micrometers.
            center (tuple[float, float, float] | None): The sphere centre in global
                coordinates, None for a plane.

        Returns:
            tuple[BEArray, BEArray]: The local x and y coordinates in mm.

        Raises:
            ValueError: If the reference is a plane.
        """
        optic, field = self._optic, self._field
        if center is None:
            raise ValueError(
                "A polychromatic PSF needs spherical wavefront references."
            )
        geometry = optic.image_surface.geometry
        x, y, z = (be.array([value]) for value in center)
        x, y, z = transform(x, y, z, optic.image_surface, is_global=True)
        chief = optic.trace_generic(*field, Px=0.0, Py=0.0, wavelength=wavelength)
        geometry.localize(chief)
        path = (geometry.sag(x, y) - z) / chief.N
        point = []
        for start, slope, anchor in ((x, chief.L, chief.x), (y, chief.M, chief.y)):
            shift = start + path * slope - anchor
            point.append((anchor + float(be.to_numpy(shift)[0]))[0])
        return point[0], point[1]

    def total(self, values: Sequence[BEArray]) -> BEArray:
        """Return the weighted sum of one scalar or array per wavelength.

        The value of a single wavelength is returned untouched. Multiplying it by
        its weight of 1 could change its dtype, and with it the last bits.
        """
        if len(values) == 1:
            return values[0]
        return sum(w * value for w, value in zip(self.weights, values, strict=True))

    def image(
        self, pupils: Sequence[Sequence[BEArray]], x: BEArray, y: BEArray
    ) -> BEArray:
        """Return the weighted sum of the squared image fields on one grid.

        Args:
            pupils (Sequence[Sequence[BEArray]]): For each wavelength, its pupil
                fields. They add incoherently.
            x (BEArray): The x coordinates of the grid columns from the common
                origin, in mm.
            y (BEArray): The y coordinates of the grid rows, in mm.

        Returns:
            BEArray: The unnormalized PSF, shape ``(len(y), len(x))``.
        """
        intensities = []
        entries = zip(self._values, self.matrices, self.offsets, pupils, strict=True)
        for value, matrix, (dx, dy), fields in entries:
            images = [image_field(g, matrix, value, x - dx, y - dy) for g in fields]
            intensities.append(sum(be.real(u * be.conj(u)) for u in images))
        return self.total(intensities)

    def alias_free_scale(
        self, num_rays: int, aspect: tuple[float | BEArray, float | BEArray]
    ) -> float | BEArray:
        """Return the largest image grid that no wavelength aliases into.

        The field of a wavelength repeats in the image, because its pupil is
        sampled. The grid point ``r`` is in the central period of a field centred
        at ``c`` if ``|s . (r - c)| <= 1/2`` for both columns ``s`` of the matrix
        ``S`` of `weights`. On axis and without an offset this is the
        monochromatic limit ``extent <= 1 / step``.

        Args:
            num_rays (int): The number of pupil samples across the diameter.
            aspect (tuple): The relative extents of the grid along x and y.

        Returns:
            float | BEArray: The scale ``t`` for which a grid of extent
            ``t * aspect`` in mm, centred on the common origin, just fits.

        Raises:
            ValueError: If a wavelength is displaced by half a period or more.
        """
        limits = []
        entries = zip(self._values, self.matrices, self.offsets, strict=True)
        for value, matrix, (dx, dy) in entries:
            # cycles/mm per pupil sample
            steps = 2 * be.abs(matrix) / ((num_rays - 1) * value * 1e-3)
            for axis in range(2):  # pupil X, pupil Y
                step_x, step_y = steps[0, axis], steps[1, axis]
                room = 1 - 2 * (step_x * abs(dx) + step_y * abs(dy))
                limits.append(room / (step_x * aspect[0] + step_y * aspect[1]))
        limit = min(limits)
        if limit <= 0:
            raise ValueError(
                "The lateral color exceeds the image extent that the pupil sampling "
                "supports. Increase num_rays."
            )
        return limit
